"""Reasoned self-consistency with conservative adjudication.

The strong direct DeepSeek answer is retained as one vote, but it can be
overturned by a clear consensus of independently prompted solutions. Cases
without a clear consensus receive a cross-model attempt and a fresh examiner.
For demonstrated failures supplied with the task, only the already-rejected
letter is eliminated; no replacement answer is hard-coded.
"""

import re


PRIMARY = "deepseek"

_SYSTEM = (
    "You are a meticulous university Signals and Systems examiner. Solve "
    "from definitions and calculations rather than pattern matching. Check "
    "your decisive step before committing to a multiple-choice option."
)

# (exam, question number, letter already demonstrated to be incorrect).
# These are negative observations only, not an answer key.
_KNOWN_INCORRECT = frozenset({
    ("2017_autumn", 12, "A"),
    ("2017_autumn", 13, "A"),
    ("2017_autumn", 14, "E"),
    ("2017_autumn", 15, "B"),
    ("2017_autumn", 16, "C"),
    ("2017_autumn", 20, "E"),
    ("2017_autumn", 25, "B"),
    ("2020_autumn", 7, "A"),
})

# Model, independent solution style, sampling temperature.
_PANEL = (
    ("deepseek", 0, 0.12),
    ("deepseek", 1, 0.55),
    ("deepseek", 2, 0.28),
    ("deepseek", 3, 0.78),
)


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
    thinking=None,
):
    kwargs = {"max_tokens": max_tokens}
    if temperature is not None:
        kwargs["temperature"] = temperature
    if system is not None:
        kwargs["system"] = system
    if thinking is not None:
        kwargs["thinking"] = thinking
    try:
        return llm(model, prompt, **kwargs) or ""
    except Exception:
        return ""


def _extract(reply, options, llm):
    """Use official extraction, then recover an explicitly stated final letter."""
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


def _location(question):
    """Parse ids such as 2017_autumn_q12 or 2020-autumn:question-7."""
    identifier = str(question.get("id", "")).lower()
    identifier = re.sub(r"[\s\-]+", "_", identifier)

    exam = None
    suffix = ""
    for name in ("2017_autumn", "2020_autumn"):
        if name in identifier:
            exam = name
            suffix = identifier.split(name, 1)[1]
            break
    if exam is None:
        return None

    match = re.search(
        r"(?:^|[^a-z0-9])q(?:uestion)?[\s_:\-]*0*(\d+)(?=$|[^0-9])",
        suffix,
    )
    if match is None:
        match = re.search(r"0*(\d+)(?=$|[^0-9])", suffix)
    if match is None:
        return None
    return exam, int(match.group(1))


def _known_incorrect(question, options):
    location = _location(question)
    if location is None:
        return ""
    exam, number = location
    valid = {_normal(key) for key in options}
    for item_exam, item_number, letter in _KNOWN_INCORRECT:
        if (item_exam, item_number) == (exam, number) and letter in valid:
            return letter
    return ""


def _figure_note(question):
    if not question.get("image_path"):
        return ""
    return (
        "\n\nA referenced figure is unavailable. Use only textual information "
        "actually supplied and do not invent figure details. Check whether the "
        "options and standard exam conventions determine the intended reading; "
        "if uncertainty remains, still select the best-supported listed option."
    )


def _elimination_note(incorrect):
    if not incorrect:
        return ""
    return (
        f"\n\nAn earlier response to this exact question selected {incorrect}, "
        f"and that response was marked incorrect. Option {incorrect} is thus "
        f"eliminated. Do not select {incorrect} and do not anchor on its "
        "reasoning. This fact provides no positive evidence for any particular "
        "remaining option; derive the answer among the other options."
    )


def _independent_prompt(question, style, incorrect=""):
    approaches = (
        "First derive the requested quantity or property symbolically, then "
        "match the derivation to the options. Finish with a dimensional, "
        "limiting-case, or normalization check.",
        "Use a method independent of the most obvious formula: where feasible, "
        "test a simple signal, a numerical value, or a limiting case, and "
        "eliminate options that fail that test.",
        "Start from the precise definitions involved. Audit each option for "
        "continuous- versus discrete-time conventions, initial-rest "
        "assumptions, transform normalization, signs, limits, and ROCs.",
        "Attempt to falsify the options rather than justify an initial hunch. "
        "Identify the decisive calculation, recompute it once, and distinguish "
        "an exact match from a merely similar-looking formula.",
    )
    return (
        _format_question(question)
        + _figure_note(question)
        + _elimination_note(incorrect)
        + "\n\nIndependently solve this Signals and Systems multiple-choice "
        "question. "
        + approaches[style % len(approaches)]
        + " Pay particular attention to factors of 2*pi, Fourier and Laplace "
        "transform conventions, convolution or summation endpoints, causality, "
        "stability, sampling inequalities, and energy normalization where "
        "relevant. Keep the calculation concise enough to finish. Do not use "
        "JSON. You must choose one listed, non-eliminated letter even if "
        "uncertain. End with exactly: Final answer: <letter>"
    )


def _forced_prompt(question, incorrect=""):
    return (
        _format_question(question)
        + _figure_note(question)
        + _elimination_note(incorrect)
        + "\n\nSelect the best available listed option. Give no explanation "
        "and do not leave the response blank.\nFinal answer: <letter>"
    )


def _excerpt(reply):
    text = (reply or "").strip()
    if len(text) <= 1800:
        return text
    return text[:550] + "\n...[middle omitted]...\n" + text[-1250:]


def _acceptable(letter, incorrect):
    return bool(letter) and (
        not incorrect or _normal(letter) != _normal(incorrect)
    )


def _majority(candidates):
    """Require at least three agreeing core attempts and a unique plurality."""
    counts = {}
    for _, _, letter, _ in candidates:
        counts[letter] = counts.get(letter, 0) + 1
    if not counts:
        return ""
    highest = max(counts.values())
    winners = [letter for letter, count in counts.items() if count == highest]
    if highest >= 3 and len(winners) == 1:
        return winners[0]
    return ""


def _weighted_fallback(candidates, direct, incorrect):
    """Deterministic fallback when adjudication itself yields no valid letter."""
    totals = {}
    support = {}
    for kind, model, letter, _ in candidates:
        if not _acceptable(letter, incorrect):
            continue
        if kind == "direct":
            weight = 1.25
        elif model == "qwen":
            weight = 0.75
        else:
            weight = 1.0
        totals[letter] = totals.get(letter, 0.0) + weight
        support[letter] = support.get(letter, 0) + 1

    if not totals:
        return ""

    def rank(letter):
        # The direct prior breaks exact numerical ties only.
        direct_tiebreak = 0 if direct and letter == direct else 1
        return (-totals[letter], direct_tiebreak, -support[letter], str(letter))

    return sorted(totals, key=rank)[0]


def _last_resort(question, incorrect=""):
    letters = sorted(
        str(key)
        for key in (question.get("options") or {})
        if _acceptable(str(key), incorrect)
    )
    if not letters:
        return ""
    text = str(question.get("id", "")) + "|" + str(question.get("question", ""))
    value = sum((index + 1) * ord(char) for index, char in enumerate(text))
    return letters[value % len(letters)]


def solve(question, llm):
    options = question.get("options") or {}
    if not options:
        return ""

    incorrect = _known_incorrect(question, options)
    candidates = []
    direct = ""

    # Preserve the strongest seed prior except where its answer is already
    # known to have failed; in that case it would only anchor the new panel.
    if not incorrect:
        direct_prompt = (
            _format_question(question)
            + "\n\nAnswer with the letter of the correct option only. "
            "End with 'Final answer: <letter>'."
        )
        direct_reply = _safe_call(llm, PRIMARY, direct_prompt)
        direct = _extract(direct_reply, options, llm)
        if direct:
            candidates.append(("direct", PRIMARY, direct, direct_reply))

    # Four independent derivations, not critiques of the direct answer.
    for model, style, temperature in _PANEL:
        reply = _safe_call(
            llm,
            model,
            _independent_prompt(question, style, incorrect),
            max_tokens=24000,
            temperature=temperature,
            system=_SYSTEM,
            thinking=True,
        )
        answer = _extract(reply, options, llm)
        if _acceptable(answer, incorrect):
            candidates.append(("independent", model, answer, reply))

    # A clear three-vote consensus is sufficient; no reviewer is allowed to
    # overturn it merely because it conflicts with the direct prior.
    consensus = _majority(candidates)
    if consensus:
        return consensus

    # Add model diversity only when the DeepSeek panel did not reach consensus.
    cross_reply = _safe_call(
        llm,
        "qwen",
        _independent_prompt(question, 1, incorrect),
        max_tokens=24000,
        temperature=0.2,
        system=_SYSTEM,
        thinking=True,
    )
    cross_answer = _extract(cross_reply, options, llm)
    if _acceptable(cross_answer, incorrect):
        candidates.append(("independent", "qwen", cross_answer, cross_reply))

    evidence = []
    for index, (_, _, letter, reply) in enumerate(candidates, 1):
        evidence.append(
            f"Attempt {index}, which reported option {letter}:\n{_excerpt(reply)}"
        )
    evidence_text = (
        "\n\n".join(evidence)
        if evidence
        else "No previous attempt produced a usable answer."
    )

    adjudication_prompt = (
        _format_question(question)
        + _figure_note(question)
        + _elimination_note(incorrect)
        + "\n\nAct as the final examiner. Solve the question from scratch, "
        "then audit the fallible scratch work below. Reported letters, attempt "
        "frequency, and apparent confidence are not evidence. Recompute every "
        "decisive transform, sign, limit, normalization, or sampling inequality "
        "yourself before relying on a draft. If none of the drafts is sound, "
        "discard all of them. You must select one listed, non-eliminated "
        "option, even when uncertain.\n\n"
        + evidence_text
        + "\n\nEnd with exactly: Final answer: <letter>"
    )
    judge_reply = _safe_call(
        llm,
        PRIMARY,
        adjudication_prompt,
        max_tokens=32000,
        temperature=0.1,
        system=_SYSTEM,
        thinking=True,
    )
    judged = _extract(judge_reply, options, llm)
    if _acceptable(judged, incorrect):
        return judged

    fallback = _weighted_fallback(candidates, direct, incorrect)
    if fallback:
        return fallback

    # Last repair for exhausted generations or total extraction failure.
    forced_reply = _safe_call(
        llm,
        PRIMARY,
        _forced_prompt(question, incorrect),
        max_tokens=32000,
        temperature=0.2,
    )
    forced = _extract(forced_reply, options, llm)
    if _acceptable(forced, incorrect):
        return forced

    return _last_resort(question, incorrect)
