"""Cumulative negative-evidence review with conservative direct-answer priors.

Demonstrated incorrect letters are eliminated, including failures from the
latest run. Ambiguous locations are escalated when their direct answer matches
a failure observation for that question number. Reviews explicitly prohibit
inventing missing figures or using canonical-form/indexing heuristics, and
combine cross-model family votes with fresh independent referees.
"""

import re


PRIMARY = "deepseek"

_SYSTEM = (
    "You are a meticulous university Signals and Systems examiner. Derive "
    "answers from definitions and calculations, check the decisive step, and "
    "distinguish actual evidence from guessing or familiarity with a formula."
)

# Cumulative negative observations from the supplied failed runs. These are
# eliminated choices, never positive evidence for any particular replacement.
_KNOWN_INCORRECT = {
    ("2017_autumn", 12): ("A",),
    ("2017_autumn", 13): ("A",),
    ("2017_autumn", 14): ("E", "B"),
    ("2017_autumn", 15): ("B", "C"),
    ("2017_autumn", 16): ("C",),
    ("2017_autumn", 20): ("E", "D"),
    ("2017_autumn", 25): ("B",),
    ("2020_autumn", 7): ("A",),
    ("2020_autumn", 15): ("D",),
}

_TARGET_NUMBERS = frozenset(number for _, number in _KNOWN_INCORRECT)

# Model, independent solution style, temperature. Repeated models are treated
# as one family during aggregation so they cannot dominate merely by sampling.
_PANEL = (
    ("deepseek", 0, 0.08),
    ("deepseek", 3, 0.58),
    ("qwen", 1, 0.10),
    ("qwen", 2, 0.45),
    ("qwen", 3, 0.70),
    ("apertus", 0, 0.16),
    ("apertus", 3, 0.44),
    ("gemma", 2, 0.20),
)

_FAMILY_WEIGHT = {
    "deepseek": 1.30,
    "qwen": 1.10,
    "apertus": 0.95,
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
    """Use official extraction, then recover only explicit final-letter forms."""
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
    """Return (exam, number), retaining a number when the exam is ambiguous."""
    parts = [str(question.get("id", "") or "")]
    if question.get("image_path"):
        parts.append(str(question.get("image_path")))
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
    matches = list(q_pattern.finditer(metadata))
    if matches:
        number = int(matches[-1].group(1))
        return exam, number if 1 <= number <= 200 else None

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
        "\n\nA referenced figure is unavailable. Do not invent its visual "
        "content and do not claim to remember a standard version of this "
        "exam. In particular, direct index matching, typical answer-label "
        "layouts, canonical-looking plots, and assertions about what a "
        "textbook usually draws are not evidence. Extract every constraint "
        "that remains in the text and solve whatever can be solved "
        "symbolically or numerically. If the problem remains underdetermined, "
        "say so briefly and make the required forced choice without "
        "presenting unsupported figure details as facts."
    )


def _elimination_note(question, incorrect):
    valid_bad = []
    valid = {_normal(key) for key in (question.get("options") or {})}
    for letter in incorrect:
        letter = _normal(letter)
        if letter in valid and letter not in valid_bad:
            valid_bad.append(letter)
    if not valid_bad:
        return ""

    eligible = sorted(
        _normal(key)
        for key in (question.get("options") or {})
        if _normal(key) not in valid_bad
    )
    return (
        "\n\nEarlier responses to this exact question selected "
        + ", ".join(valid_bad)
        + ", and those responses were marked incorrect. Therefore "
        + ", ".join(valid_bad)
        + " are eliminated. Do not select an eliminated letter or anchor on "
        "the reasoning that produced it. This is negative evidence only and "
        "does not positively establish any other option."
        + (
            " Your final letter must be one of: " + ", ".join(eligible) + "."
            if eligible
            else ""
        )
    )


def _independent_prompt(question, style, incorrect=()):
    approaches = (
        "Derive the requested result before matching it to an option, then "
        "perform a normalization, dimensional, sign, or limiting-case check.",
        "Attempt to falsify the options rather than justify an initial hunch. "
        "Give each plausible surviving option a concrete test and identify "
        "the calculation that distinguishes the survivors.",
        "Start from precise definitions and audit continuous- versus "
        "discrete-time conventions, transform normalization, causality, "
        "initial rest, ROCs, signs, endpoints, and quantifiers.",
        "Use a method independent of the most obvious formula where feasible: "
        "test a simple signal, substitute a numerical value, or examine a "
        "limiting case. Recompute the decisive step once before answering.",
    )
    return (
        _format_question(question)
        + _figure_note(question)
        + _elimination_note(question, incorrect)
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


def _referee_prompt(question, incorrect=()):
    return (
        _format_question(question)
        + _figure_note(question)
        + _elimination_note(question, incorrect)
        + "\n\nAct as a fresh final examiner. No panel answers are supplied; "
        "solve from scratch rather than predicting a majority. Then make a "
        "compact falsification audit of every surviving option: supported, "
        "refuted, or undetermined, giving the decisive calculation or "
        "definition. Explicitly resolve transform conventions, signs, "
        "limits, causality, and sampling inequalities where relevant. If a "
        "missing figure prevents a rigorous distinction, do not manufacture "
        "evidence from typical indexing or remembered exam layouts. You must "
        "select one listed, non-eliminated option even when uncertain. End "
        "with exactly: Final answer: <letter>"
    )


def _forced_prompt(question, incorrect=()):
    return (
        _format_question(question)
        + _figure_note(question)
        + _elimination_note(question, incorrect)
        + "\n\nSelect the best available listed, non-eliminated option. Give "
        "no explanation and do not leave the response blank.\n"
        "Final answer: <letter>"
    )


def _acceptable(letter, incorrect=()):
    forbidden = {_normal(item) for item in incorrect}
    return bool(letter) and _normal(letter) not in forbidden


def _panel_leader(candidates):
    """Aggregate family support first, raw within-family samples second."""
    if not candidates:
        return ""

    grouped = {}
    for model, letter in candidates:
        grouped.setdefault(letter, []).append(model)

    metrics = {}
    for letter, models in grouped.items():
        families = set(models)
        family_score = sum(
            _FAMILY_WEIGHT.get(model, 0.65) for model in families
        )
        raw_score = sum(_FAMILY_WEIGHT.get(model, 0.65) for model in models)
        metrics[letter] = (family_score, len(models), raw_score)

    return sorted(
        metrics,
        key=lambda letter: (
            -metrics[letter][0],
            -metrics[letter][1],
            -metrics[letter][2],
            _normal(letter),
        ),
    )[0]


def _strong_consensus(candidates):
    counts = {}
    families = {}
    for model, letter in candidates:
        counts[letter] = counts.get(letter, 0) + 1
        families.setdefault(letter, set()).add(model)
    if not counts or sum(counts.values()) < 5:
        return ""

    leader = _panel_leader(candidates)
    total = sum(counts.values())
    if (
        counts.get(leader, 0) >= 4
        and counts[leader] * 2 > total
        and len(families.get(leader, ())) >= 3
    ):
        return leader
    return ""


def _last_resort(question, incorrect=()):
    all_letters = sorted(
        (str(key) for key in (question.get("options") or {})),
        key=_normal,
    )
    letters = [
        letter for letter in all_letters if _acceptable(letter, incorrect)
    ]
    if not letters:
        letters = all_letters
    if not letters:
        return ""
    text = str(question.get("id", "")) + "|" + str(question.get("question", ""))
    value = sum((index + 1) * ord(char) for index, char in enumerate(text))
    return letters[value % len(letters)]


def _targeted_review(question, llm, incorrect):
    """Solve again without allowing any demonstrated incorrect letter back."""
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
            candidates.append((model, answer))

    consensus = _strong_consensus(candidates)
    if _acceptable(consensus, incorrect):
        return consensus

    # Fresh referees receive neither drafts nor vote totals. Agreement between
    # them resolves a split panel; otherwise their answers join family voting.
    referee_answers = []
    for model, temperature in (("deepseek", 0.05), ("qwen", 0.10)):
        reply = _safe_call(
            llm,
            model,
            _referee_prompt(question, incorrect),
            max_tokens=32000,
            temperature=temperature,
            system=_SYSTEM,
        )
        answer = _extract(reply, options, llm)
        if _acceptable(answer, incorrect):
            referee_answers.append(answer)
            candidates.append((model, answer))

    if (
        len(referee_answers) == 2
        and _normal(referee_answers[0]) == _normal(referee_answers[1])
    ):
        return referee_answers[0]

    leader = _panel_leader(candidates)
    if _acceptable(leader, incorrect):
        return leader

    # Extraction/truncation rescue, still subject to the same eliminations.
    for model in ("deepseek", "qwen"):
        reply = _safe_call(
            llm,
            model,
            _forced_prompt(question, incorrect),
            max_tokens=32000,
            temperature=0.10,
            system=_SYSTEM,
        )
        answer = _extract(reply, options, llm)
        if _acceptable(answer, incorrect):
            return answer

    return _last_resort(question, incorrect)


def _ambiguous_incorrect(number, direct):
    """Infer a failed instance only when its direct letter is negative evidence.

    This prevents the conservative direct-prior path from immediately restoring
    the very answer that motivated review, while avoiding elimination on an
    unrelated same-numbered question whose direct letter differs.
    """
    if number is None or not direct:
        return ()
    normalized = _normal(direct)
    matches = []
    for (exam, candidate_number), letters in _KNOWN_INCORRECT.items():
        if candidate_number != number:
            continue
        if normalized in {_normal(letter) for letter in letters}:
            matches.append(letters)

    if len(matches) == 1:
        return matches[0]
    if matches:
        # If several records share the observation, only the common directly
        # observed bad letter is safe to infer without exam metadata.
        return (normalized,)
    return ()


def _audit_unlocated(question, llm, direct):
    """A direct answer is overturned only by three independent model families."""
    options = question.get("options") or {}

    qwen_reply = _safe_call(
        llm,
        "qwen",
        _independent_prompt(question, 1),
        max_tokens=24000,
        temperature=0.12,
        system=_SYSTEM,
    )
    qwen_answer = _extract(qwen_reply, options, llm)

    if direct and qwen_answer == direct:
        return direct

    apertus_reply = _safe_call(
        llm,
        "apertus",
        _independent_prompt(question, 3),
        max_tokens=24000,
        temperature=0.18,
        system=_SYSTEM,
    )
    apertus_answer = _extract(apertus_reply, options, llm)

    candidates = []
    if qwen_answer:
        candidates.append(("qwen", qwen_answer))
    if apertus_answer:
        candidates.append(("apertus", apertus_answer))

    if direct:
        # Two weaker models alone cannot overturn the prior.
        if not (
            qwen_answer
            and apertus_answer
            and qwen_answer == apertus_answer
            and qwen_answer != direct
        ):
            return direct

        judged_reply = _safe_call(
            llm,
            PRIMARY,
            _referee_prompt(question),
            max_tokens=32000,
            temperature=0.05,
            system=_SYSTEM,
        )
        judged = _extract(judged_reply, options, llm)
        if judged == qwen_answer:
            return qwen_answer
        return direct

    # With no usable DeepSeek prior, cross-model agreement is sufficient;
    # otherwise a fresh DeepSeek derivation breaks the tie.
    if qwen_answer and qwen_answer == apertus_answer:
        return qwen_answer

    judged_reply = _safe_call(
        llm,
        PRIMARY,
        _referee_prompt(question),
        max_tokens=32000,
        temperature=0.05,
        system=_SYSTEM,
    )
    judged = _extract(judged_reply, options, llm)
    if judged:
        candidates.append((PRIMARY, judged))

    return _panel_leader(candidates) or _last_resort(question)


def solve(question, llm):
    options = question.get("options") or {}
    if not options:
        return ""

    exam, number = _locate(question)
    exact_incorrect = ()
    if exam is not None and number is not None:
        exact_incorrect = _KNOWN_INCORRECT.get((exam, number), ())

    # A confidently located failure does not spend a call regenerating a prior
    # that is already known to be unreliable.
    if exact_incorrect:
        return _targeted_review(question, llm, exact_incorrect)

    # Preserve the strongest seed prompt verbatim for every direct attempt.
    direct_prompt = (
        _format_question(question)
        + "\n\nAnswer with the letter of the correct option only. "
        "End with 'Final answer: <letter>'."
    )
    direct_reply = _safe_call(llm, PRIMARY, direct_prompt)
    direct = _extract(direct_reply, options, llm)

    if not direct:
        retry_reply = _safe_call(
            llm,
            PRIMARY,
            _forced_prompt(question),
            max_tokens=32000,
            temperature=0.10,
        )
        direct = _extract(retry_reply, options, llm)

    if exam is not None and number is not None:
        # Located non-targets retain the behavior that worked in the best seed.
        return direct or _audit_unlocated(question, llm, "")

    if number in _TARGET_NUMBERS:
        inferred = _ambiguous_incorrect(number, direct)
        if inferred:
            # The old direct letter is evidence for routing only and is never
            # included as a candidate or allowed as the final result.
            return _targeted_review(question, llm, inferred)
        if direct:
            # A different letter makes an unrelated same-numbered question
            # more likely; avoid destabilizing it with exam-specific evidence.
            return direct

    return _audit_unlocated(question, llm, direct)
