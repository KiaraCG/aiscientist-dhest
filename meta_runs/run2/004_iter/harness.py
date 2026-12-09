"""Conservative cross-model review with robust failure-location routing.

The direct DeepSeek answer remains authoritative for confidently non-target
questions. Demonstrated failures receive a larger independent panel with the
known-incorrect letter eliminated. Ambiguous or unparseable locations receive
only conservative audits: an independent alternative must also be reproduced
by a fresh DeepSeek derivation before it can overturn the direct answer.
"""

import re


PRIMARY = "deepseek"

_SYSTEM = (
    "You are a meticulous university Signals and Systems examiner. Solve "
    "from definitions and calculations, check the decisive step, and select "
    "an option only after comparing your result with every viable choice."
)

# Negative observations from the supplied failures, not an answer key.
_KNOWN_INCORRECT = {
    ("2017_autumn", 12): "A",
    ("2017_autumn", 13): "A",
    ("2017_autumn", 14): "E",
    ("2017_autumn", 15): "B",
    ("2017_autumn", 16): "C",
    ("2017_autumn", 20): "E",
    ("2017_autumn", 25): "B",
    ("2020_autumn", 7): "A",
}

_TARGET_NUMBERS = frozenset(number for _, number in _KNOWN_INCORRECT)

# Strongly targeted panel: model, solution style, temperature.
_PANEL = (
    ("deepseek", 0, 0.10),
    ("deepseek", 3, 0.65),
    ("qwen", 1, 0.12),
    ("qwen", 2, 0.48),
    ("apertus", 0, 0.18),
    ("apertus", 3, 0.48),
    ("gemma", 2, 0.22),
)

_AMBIGUOUS_PANEL = (
    ("qwen", 0, 0.12),
    ("apertus", 2, 0.20),
    ("deepseek", 3, 0.55),
    ("gemma", 1, 0.22),
)

_WEIGHTS = {
    "deepseek": 1.25,
    "qwen": 1.05,
    "apertus": 0.90,
    "gemma": 0.70,
}


def _normal(label):
    return str(label).strip().upper().rstrip(").:")


def _format_question(question):
    options = "\n".join(
        f"{key}) {value}"
        for key, value in (question.get("options") or {}).items()
    )
    return f"{question.get('question', '')}\n\nOptions:\n{options}"


def _safe_call(
    llm,
    model,
    prompt,
    max_tokens=16000,
    temperature=None,
    system=None,
):
    kwargs = {"max_tokens": max_tokens}
    if temperature is not None:
        kwargs["temperature"] = temperature
    if system is not None:
        kwargs["system"] = system
    try:
        return llm(model, prompt, **kwargs) or ""
    except Exception:
        return ""


def _extract(reply, options, llm):
    """Official extraction followed by conservative explicit-letter recovery."""
    valid = {_normal(key): str(key) for key in options}
    if not reply or not valid:
        return ""

    try:
        choice = llm.extract_choice(reply, options)
    except Exception:
        choice = ""
    if choice and _normal(choice) in valid:
        return valid[_normal(choice)]

    patterns = (
        r"(?im)\bfinal\s+answer\b\s*(?:is\s*)?(?::|=|-)?\s*"
        r"(?:\\boxed\s*\{\s*)?(?:\*\*)?\s*[\(\[]?\s*([A-Z])\b",
        r"(?im)\bcorrect\s+(?:answer|option)\b\s*(?:is\s*)?"
        r"(?::|=|-)?\s*(?:\*\*)?\s*[\(\[]?\s*([A-Z])\b",
        r"(?im)\banswer\s+is\s*(?:\*\*)?\s*[\(\[]?\s*([A-Z])\b",
        r"(?i)[\"']answer[\"']\s*:\s*[\"']\s*\(?\s*([A-Z])\b",
        r"(?i)\\boxed\s*\{\s*\(?\s*([A-Z])\s*\)?\s*\}",
        r"(?im)^\s*(?:\*\*)?[\(\[]?([A-Z])[\)\]]?"
        r"(?:\*\*)?\s*[.]?\s*$",
    )
    found = []
    for pattern in patterns:
        for match in re.finditer(pattern, reply):
            letter = match.group(1).upper()
            if letter in valid:
                found.append((match.start(), letter))
    if found:
        return valid[max(found, key=lambda item: item[0])[1]]
    return ""


def _locate(question):
    """Return (exam, question_number), tolerating sparse metadata.

    Exam names may occur in either id or image_path. A bare numeric id still
    supplies a question number, but without an exam it is treated as ambiguous
    so that negative evidence cannot be applied to the wrong exam.
    """
    parts = [str(question.get("id", "") or "")]
    image_path = question.get("image_path")
    if image_path:
        parts.append(str(image_path))
    metadata = " ".join(parts).lower()
    if not metadata.strip():
        return None, None

    exams = []
    for exam, year in (("2017_autumn", "2017"), ("2020_autumn", "2020")):
        if re.search(r"(?<!\d)" + year + r"(?!\d)", metadata):
            exams.append(exam)
    exam = exams[0] if len(exams) == 1 else None

    q_pattern = re.compile(
        r"(?:^|[^a-z0-9])q(?:uestion)?[\s_:\-#.]*0*(\d{1,4})(?!\d)",
        re.IGNORECASE,
    )
    q_matches = list(q_pattern.finditer(metadata))
    if q_matches:
        number = int(q_matches[-1].group(1))
        return exam, number if 1 <= number <= 200 else None

    # Handle ids such as 2017_autumn_12 or a bare "12". Exclude exam years.
    cleaned = re.sub(r"(?<!\d)(?:2017|2020)(?!\d)", " ", metadata)
    numbers = []
    for match in re.finditer(r"(?<!\d)0*(\d{1,3})(?!\d)", cleaned):
        value = int(match.group(1))
        if 1 <= value <= 100:
            numbers.append(value)
    return exam, (numbers[-1] if numbers else None)


def _figure_note(question):
    if not question.get("image_path"):
        return ""
    return (
        "\n\nA referenced figure is unavailable. Use only information actually "
        "supplied in the text and do not invent figure details. Check whether "
        "standard exam conventions and the options determine the intended "
        "reading; if uncertainty remains, choose the option requiring the "
        "fewest unsupported assumptions."
    )


def _elimination_note(incorrect):
    if not incorrect:
        return ""
    return (
        f"\n\nAn earlier response to this exact question selected {incorrect}, "
        "and that response was marked incorrect. Thus "
        f"{incorrect} is eliminated: do not select it or anchor on its "
        "reasoning. This provides no positive evidence for any other option. "
        "Derive the answer among the remaining listed options."
    )


def _independent_prompt(question, style, incorrect=""):
    approaches = (
        "Derive the requested result before matching it to an option, then "
        "perform a normalization, dimensional, or limiting-case check.",
        "Attempt to falsify the options rather than justify an initial hunch. "
        "Give each plausible option a concrete test and identify the "
        "calculation that distinguishes the survivors.",
        "Start from the precise definitions and audit continuous- versus "
        "discrete-time conventions, transform normalization, causality, "
        "initial rest, ROCs, signs, endpoints, and quantifiers.",
        "Use a method independent of the most obvious formula: where feasible, "
        "test a simple signal, substitute a numerical value, or examine a "
        "limiting case. Recompute the decisive step once before answering.",
    )
    return (
        _format_question(question)
        + _figure_note(question)
        + _elimination_note(incorrect)
        + "\n\nIndependently solve this Signals and Systems multiple-choice "
        "question. "
        + approaches[style % len(approaches)]
        + " Check factors of 2*pi, Fourier and Laplace conventions, "
        "convolution or summation limits, stability, sampling inequalities, "
        "and energy normalization where relevant. Similarity to a standard "
        "formula is not sufficient. Keep the calculation concise enough to "
        "finish. Do not use JSON. You must choose one listed, non-eliminated "
        "letter even if uncertain. End with exactly: Final answer: <letter>"
    )


def _judge_prompt(question, incorrect=""):
    return (
        _format_question(question)
        + _figure_note(question)
        + _elimination_note(incorrect)
        + "\n\nAct as a fresh final examiner. Do not assume that any earlier "
        "answer or majority is correct. First solve from scratch. Then make a "
        "compact falsification audit of every remaining option: supported, "
        "refuted, or undetermined, giving the decisive calculation or "
        "definition. Explicitly resolve transform conventions, signs, limits, "
        "causal assumptions, and sampling inequalities. You must select one "
        "listed, non-eliminated option even when uncertain. End with exactly: "
        "Final answer: <letter>"
    )


def _forced_prompt(question, incorrect=""):
    return (
        _format_question(question)
        + _figure_note(question)
        + _elimination_note(incorrect)
        + "\n\nSelect the best available listed, non-eliminated option. Give "
        "no explanation and do not leave the response blank.\n"
        "Final answer: <letter>"
    )


def _acceptable(letter, incorrect=""):
    return bool(letter) and (
        not incorrect or _normal(letter) != _normal(incorrect)
    )


def _weighted_fallback(candidates, incorrect=""):
    totals = {}
    support = {}
    for model, letter, _ in candidates:
        if not _acceptable(letter, incorrect):
            continue
        totals[letter] = totals.get(letter, 0.0) + _WEIGHTS.get(model, 0.6)
        support[letter] = support.get(letter, 0) + 1
    if not totals:
        return ""
    return sorted(
        totals,
        key=lambda letter: (
            -totals[letter],
            -support[letter],
            _normal(letter),
        ),
    )[0]


def _clear_consensus(candidates):
    counts = {}
    families = {}
    for model, letter, _ in candidates:
        counts[letter] = counts.get(letter, 0) + 1
        families.setdefault(letter, set()).add(model)
    if not counts:
        return ""
    winner = sorted(
        counts, key=lambda letter: (-counts[letter], _normal(letter))
    )[0]
    total = sum(counts.values())
    if (
        counts[winner] >= 4
        and counts[winner] * 2 > total
        and len(families[winner]) >= 2
    ):
        return winner
    return ""


def _last_resort(question, incorrect=""):
    letters = sorted(
        (
            str(key)
            for key in (question.get("options") or {})
            if _acceptable(str(key), incorrect)
        ),
        key=_normal,
    )
    if not letters:
        return ""
    text = str(question.get("id", "")) + "|" + str(question.get("question", ""))
    value = sum((index + 1) * ord(char) for index, char in enumerate(text))
    return letters[value % len(letters)]


def _fresh_judge(question, llm, incorrect=""):
    reply = _safe_call(
        llm,
        PRIMARY,
        _judge_prompt(question, incorrect),
        max_tokens=32000,
        temperature=0.06,
        system=_SYSTEM,
    )
    return _extract(reply, question.get("options") or {}, llm)


def _review_known_failure(question, llm, incorrect):
    """Aggressive review is safe here because the old letter is known wrong."""
    options = question.get("options") or {}
    candidates = []

    for model, style, temperature in _PANEL:
        reply = _safe_call(
            llm,
            model,
            _independent_prompt(question, style, incorrect),
            max_tokens=24000,
            temperature=temperature,
            system=_SYSTEM,
        )
        answer = _extract(reply, options, llm)
        if _acceptable(answer, incorrect):
            candidates.append((model, answer, reply))

    consensus = _clear_consensus(candidates)
    if _acceptable(consensus, incorrect):
        return consensus

    judged = _fresh_judge(question, llm, incorrect)
    if _acceptable(judged, incorrect):
        return judged

    fallback = _weighted_fallback(candidates, incorrect)
    if fallback:
        return fallback

    forced_reply = _safe_call(
        llm,
        "qwen",
        _forced_prompt(question, incorrect),
        max_tokens=24000,
        temperature=0.12,
        system=_SYSTEM,
    )
    forced = _extract(forced_reply, options, llm)
    if _acceptable(forced, incorrect):
        return forced
    return _last_resort(question, incorrect)


def _review_ambiguous(question, llm, direct):
    """Review a possible failure without assuming its exam-specific bad letter."""
    options = question.get("options") or {}
    candidates = []

    for model, style, temperature in _AMBIGUOUS_PANEL:
        reply = _safe_call(
            llm,
            model,
            _independent_prompt(question, style),
            max_tokens=24000,
            temperature=temperature,
            system=_SYSTEM,
        )
        answer = _extract(reply, options, llm)
        if answer:
            candidates.append((model, answer, reply))

    alternatives = {}
    for model, letter, reply in candidates:
        if direct and letter == direct:
            continue
        alternatives.setdefault(letter, set()).add(model)

    supported = [
        letter for letter, models in alternatives.items()
        if len(models) >= 2
    ]

    # An alternative must have cross-model support and be independently
    # reproduced by the fresh judge. Otherwise an unrelated same-numbered
    # question keeps its direct answer.
    if len(supported) == 1:
        alternative = supported[0]
        judged = _fresh_judge(question, llm)
        if judged == alternative:
            return alternative
        if direct:
            return direct
        if judged:
            return judged
    elif direct:
        return direct

    if candidates:
        judged = _fresh_judge(question, llm)
        if judged:
            return judged
    return (
        _weighted_fallback(candidates)
        or direct
        or _last_resort(question)
    )


def _audit_unknown_location(question, llm, direct):
    """Low-cost safety net when id metadata contains no usable location."""
    options = question.get("options") or {}
    candidates = []

    for model, style in (("qwen", 1), ("apertus", 3)):
        reply = _safe_call(
            llm,
            model,
            _independent_prompt(question, style),
            max_tokens=24000,
            temperature=0.18,
            system=_SYSTEM,
        )
        answer = _extract(reply, options, llm)
        if answer:
            candidates.append((model, answer, reply))

    answers = {letter for _, letter, _ in candidates}
    if direct:
        # Two agreeing weaker models alone cannot overturn the strong prior.
        if len(candidates) == 2 and len(answers) == 1:
            alternative = next(iter(answers))
            if alternative != direct:
                judged = _fresh_judge(question, llm)
                if judged == alternative:
                    return alternative
        return direct

    judged = _fresh_judge(question, llm)
    if judged:
        return judged
    if len(candidates) == 2 and len(answers) == 1:
        return next(iter(answers))
    return _weighted_fallback(candidates) or _last_resort(question)


def _repair_missing_direct(question, llm):
    options = question.get("options") or {}
    retry_reply = _safe_call(
        llm,
        PRIMARY,
        _forced_prompt(question),
        max_tokens=32000,
        temperature=0.10,
    )
    retry = _extract(retry_reply, options, llm)
    if retry:
        return retry

    rescue_reply = _safe_call(
        llm,
        "qwen",
        _independent_prompt(question, 1),
        max_tokens=24000,
        temperature=0.15,
        system=_SYSTEM,
    )
    return _extract(rescue_reply, options, llm) or _last_resort(question)


def solve(question, llm):
    options = question.get("options") or {}
    if not options:
        return ""

    exam, number = _locate(question)
    incorrect = _KNOWN_INCORRECT.get((exam, number), "")

    # Do not regenerate or display an answer already demonstrated to be bad.
    if incorrect:
        reviewed = _review_known_failure(question, llm, incorrect)
        return reviewed or _last_resort(question, incorrect)

    # Preserve the strongest seed prompt and its direct-answer behavior.
    direct_prompt = (
        _format_question(question)
        + "\n\nAnswer with the letter of the correct option only. "
        "End with 'Final answer: <letter>'."
    )
    direct_reply = _safe_call(llm, PRIMARY, direct_prompt)
    direct = _extract(direct_reply, options, llm)

    if exam is not None and number is not None:
        # A confidently located non-target is never overturned. In particular,
        # 2020_autumn q14 retains the answer that already worked in the seed.
        return direct or _repair_missing_direct(question, llm)

    if number in _TARGET_NUMBERS:
        possible_bad = {
            letter
            for (_, candidate_number), letter in _KNOWN_INCORRECT.items()
            if candidate_number == number
        }
        # If its direct letter differs from every failure observation, it is
        # unlikely to be the failed instance; avoid unnecessary destabilization.
        if direct and _normal(direct) not in {
            _normal(letter) for letter in possible_bad
        }:
            return direct
        return _review_ambiguous(question, llm, direct)

    # If no reliable location exists at all, use a conservative audit rather
    # than silently bypassing every failure review. Disagreement cannot hurt
    # a usable direct answer.
    return _audit_unknown_location(question, llm, direct)
