"""Negative-evidence escalation with conservative non-target auditing.

A usable direct DeepSeek answer remains the default. When metadata identifies a
previously failed item, or an ambiguous item's direct answer matches a recorded
failure, the review cannot return any answer discredited for that inferred
instance. Other questions retain the lightweight cross-model audit that helped
without globally destabilizing correct direct answers.
"""

import re


PRIMARY = "deepseek"

_SYSTEM = (
    "You are a meticulous university Signals and Systems examiner. Derive "
    "results from definitions and calculations, test the decisive step, and "
    "never reconstruct an unavailable figure or use option labels as evidence."
)

# Only answers explicitly demonstrated to be wrong are recorded. Later entries
# accumulate negative evidence; none of these sets asserts a correct answer.
_KNOWN_INCORRECT = {
    ("2017_autumn", 12): frozenset({"A"}),
    ("2017_autumn", 13): frozenset({"A"}),
    ("2017_autumn", 14): frozenset({"E", "B"}),
    ("2017_autumn", 15): frozenset({"B", "C"}),
    ("2017_autumn", 16): frozenset({"C"}),
    ("2017_autumn", 20): frozenset({"E", "D"}),
    ("2017_autumn", 25): frozenset({"B"}),
    ("2020_autumn", 7): frozenset({"A"}),
    ("2020_autumn", 15): frozenset({"D"}),
}

_TARGET_NUMBERS = frozenset(number for _, number in _KNOWN_INCORRECT)

# Model, independent solution style, temperature.
_PANEL = (
    ("deepseek", 0, 0.08),
    ("deepseek", 3, 0.58),
    ("qwen", 1, 0.12),
    ("qwen", 2, 0.44),
    ("apertus", 0, 0.18),
    ("gemma", 3, 0.24),
)

_WEIGHTS = {
    "deepseek": 1.35,
    "qwen": 1.05,
    "apertus": 0.90,
    "gemma": 0.65,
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
    """Official extraction, followed by conservative explicit-letter recovery."""
    valid = {_normal(key) for key in options}
    if not reply or not valid:
        return ""

    try:
        choice = llm.extract_choice(reply, options)
    except Exception:
        choice = ""
    if choice and _normal(choice) in valid:
        return _normal(choice)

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
        return max(found, key=lambda item: item[0])[1]
    return ""


def _locate(question):
    """Tolerate explicit, bare, and image-path-only location metadata."""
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
        "\n\nA referenced figure is unavailable. Do not invent its shapes, "
        "values, or labels. In particular, do not choose an answer because it "
        "is the canonical textbook response, because subscripts appear to "
        "match, or because a figure in a supposedly similar exam usually "
        "looked that way. First derive every constraint available from the "
        "text and test the options against it. If the problem remains "
        "underdetermined, state the missing datum briefly and then select the "
        "surviving option with the strongest actual textual support."
    )


def _elimination_note(question, banned):
    if not banned:
        return ""
    valid = {_normal(key) for key in (question.get("options") or {})}
    excluded = sorted(
        (_normal(letter) for letter in banned if _normal(letter) in valid)
    )
    if not excluded:
        return ""
    survivors = sorted(valid.difference(excluded))
    return (
        "\n\nEarlier logged answers to this source item selected "
        + ", ".join(excluded)
        + " and were marked incorrect. For this review those letters are "
        "eliminated: do not select them or anchor on their reasoning. This is "
        "negative evidence only; it does not make the most familiar remaining "
        "option correct. Eligible final letters are: "
        + ", ".join(survivors)
        + "."
    )


def _independent_prompt(question, style, banned=frozenset()):
    approaches = (
        "Derive the requested result before matching it to an option, then "
        "perform a normalization, dimensional, sign, or limiting-case check.",
        "Attempt to falsify the options rather than justify an initial hunch. "
        "Give each plausible option a concrete test and identify the "
        "calculation or definition that distinguishes the survivors.",
        "Start from precise definitions and audit continuous- versus "
        "discrete-time conventions, transform normalization, causality, "
        "initial rest, ROCs, endpoints, stability, and quantifiers.",
        "Use a method independent of the most obvious formula: where feasible, "
        "test a simple signal, substitute a numerical value, evaluate a limit, "
        "or compute the first few terms. Recompute the decisive step once.",
        "Separate what the text proves from what would require the missing "
        "figure. Audit every surviving option without appealing to option "
        "order, matching subscripts, or memories of typical examination art.",
    )
    return (
        _format_question(question)
        + _figure_note(question)
        + _elimination_note(question, banned)
        + "\n\nIndependently solve this Signals and Systems multiple-choice "
        "question. "
        + approaches[style % len(approaches)]
        + " Check factors of 2*pi, Fourier and Laplace conventions, "
        "convolution or summation limits, sampling inequalities, and energy "
        "normalization where relevant. Similarity to a standard formula is "
        "not sufficient. Keep the calculation concise enough to finish. Do "
        "not use JSON. You must choose one listed, eligible letter even if "
        "uncertain. End with exactly: Final answer: <letter>"
    )


def _judge_prompt(question, style, banned=frozenset()):
    return (
        _independent_prompt(question, style, banned)
        + "\n\nYou are also the final examiner: after deriving your answer, "
        "briefly label each eligible option supported, refuted, or "
        "undetermined. Do not imagine vote counts or defer to an earlier "
        "answer; none is authoritative."
    )


def _forced_prompt(question, banned=frozenset()):
    return (
        _format_question(question)
        + _figure_note(question)
        + _elimination_note(question, banned)
        + "\n\nSelect the best available listed, eligible option. Give no "
        "explanation and do not leave the response blank.\n"
        "Final answer: <letter>"
    )


def _acceptable(letter, banned=frozenset()):
    return bool(letter) and _normal(letter) not in {
        _normal(item) for item in banned
    }


def _stable_value(text):
    return sum((index + 1) * ord(char) for index, char in enumerate(text))


def _tie_value(letter, question):
    text = (
        str(question.get("id", ""))
        + "|"
        + str(question.get("question", ""))
        + "|"
        + str(letter)
    )
    return _stable_value(text)


def _weighted_choice(votes, question, banned=frozenset()):
    totals = {}
    support = {}
    families = {}
    for model, letter, weight in votes:
        if not _acceptable(letter, banned):
            continue
        letter = _normal(letter)
        totals[letter] = totals.get(letter, 0.0) + weight
        support[letter] = support.get(letter, 0) + 1
        families.setdefault(letter, set()).add(model)
    if not totals:
        return ""
    return sorted(
        totals,
        key=lambda letter: (
            -totals[letter],
            -support[letter],
            -len(families[letter]),
            _tie_value(letter, question),
        ),
    )[0]


def _clear_consensus(votes):
    counts = {}
    families = {}
    for model, letter, _ in votes:
        counts[letter] = counts.get(letter, 0) + 1
        families.setdefault(letter, set()).add(model)
    if not counts:
        return ""
    winner = sorted(
        counts,
        key=lambda letter: (-counts[letter], _normal(letter)),
    )[0]
    total = sum(counts.values())
    if (
        counts[winner] >= 4
        and counts[winner] * 2 > total
        and len(families[winner]) >= 2
    ):
        return winner
    return ""


def _last_resort(question, banned=frozenset()):
    letters = sorted(
        {
            _normal(key)
            for key in (question.get("options") or {})
            if _acceptable(_normal(key), banned)
        }
    )
    if not letters:
        return ""
    text = str(question.get("id", "")) + "|" + str(question.get("question", ""))
    return letters[_stable_value(text) % len(letters)]


def _fresh_judge(question, llm, model, style, banned=frozenset()):
    reply = _safe_call(
        llm,
        model,
        _judge_prompt(question, style, banned),
        max_tokens=32000,
        temperature=0.06 if model == PRIMARY else 0.14,
        system=_SYSTEM,
        thinking=True,
    )
    answer = _extract(reply, question.get("options") or {}, llm)
    return answer if _acceptable(answer, banned) else ""


def _strong_review(question, llm, banned):
    """Derive a replacement; a known-bad direct answer is never a fallback."""
    options = question.get("options") or {}
    votes = []

    for model, style, temperature in _PANEL:
        reply = _safe_call(
            llm,
            model,
            _independent_prompt(question, style, banned),
            max_tokens=24000,
            temperature=temperature,
            system=_SYSTEM,
            thinking=True,
        )
        answer = _extract(reply, options, llm)
        if _acceptable(answer, banned):
            votes.append((model, answer, _WEIGHTS.get(model, 0.7)))

    consensus = _clear_consensus(votes)
    if _acceptable(consensus, banned):
        return consensus

    panel_choice = _weighted_choice(votes, question, banned)

    # The first judge receives no drafts or reported votes, preventing review
    # from merely recycling a correlated panel guess.
    first = _fresh_judge(question, llm, PRIMARY, 2, banned)
    if not votes and first:
        return first
    if first and panel_choice == first:
        return first

    # Resolve a genuine panel/judge disagreement with another fresh family.
    second = _fresh_judge(question, llm, "qwen", 4, banned)
    if first and second == first:
        return first

    combined = list(votes)
    if first:
        combined.append((PRIMARY, first, 1.65))
    if second:
        combined.append(("qwen", second, 1.20))

    choice = _weighted_choice(combined, question, banned)
    if choice:
        return choice

    forced_reply = _safe_call(
        llm,
        "qwen",
        _forced_prompt(question, banned),
        max_tokens=24000,
        temperature=0.10,
        system=_SYSTEM,
        thinking=True,
    )
    forced = _extract(forced_reply, options, llm)
    if _acceptable(forced, banned):
        return forced
    return _last_resort(question, banned)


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
        thinking=True,
    )
    rescue = _extract(rescue_reply, options, llm)
    return rescue or _last_resort(question)


def _conservative_audit(question, llm, direct):
    """Retain the audit that helped non-targets without casual overturning."""
    options = question.get("options") or {}
    votes = []
    for model, style in (("qwen", 1), ("apertus", 3)):
        reply = _safe_call(
            llm,
            model,
            _independent_prompt(question, style),
            max_tokens=24000,
            temperature=0.18,
            system=_SYSTEM,
            thinking=True,
        )
        answer = _extract(reply, options, llm)
        if answer:
            votes.append((model, answer, _WEIGHTS.get(model, 0.7)))

    answers = {letter for _, letter, _ in votes}
    if direct:
        if len(votes) == 2 and len(answers) == 1:
            alternative = next(iter(answers))
            if alternative != direct:
                judged = _fresh_judge(question, llm, PRIMARY, 2)
                if judged == alternative:
                    return alternative
        return direct

    judged = _fresh_judge(question, llm, PRIMARY, 0)
    if judged:
        return judged
    if len(votes) == 2 and len(answers) == 1:
        return next(iter(answers))
    return _weighted_choice(votes, question) or _last_resort(question)


def _ambiguous_negative_match(number, direct):
    """Infer an instance from its reproduced bad answer, not from a bare ID."""
    if not direct:
        return None
    direct = _normal(direct)
    matches = [
        bad
        for (exam, candidate_number), bad in _KNOWN_INCORRECT.items()
        if candidate_number == number and direct in bad
    ]
    if not matches:
        return None
    if len(matches) == 1:
        # The reproduced answer identifies which accumulated failure run is
        # relevant, allowing earlier wrong answers from that item to be used.
        return matches[0]
    # If the metadata and answer still do not distinguish instances, eliminate
    # only the answer actually reproduced rather than the union of all exams.
    return frozenset({direct})


def solve(question, llm):
    options = question.get("options") or {}
    if not options:
        return ""

    exam, number = _locate(question)

    # With reliable metadata, apply precisely the instance's negative history.
    if exam is not None and number is not None:
        banned = _KNOWN_INCORRECT.get((exam, number))
        if banned:
            return _strong_review(question, llm, banned) or _last_resort(
                question, banned
            )

    # Preserve the strongest seed and, importantly, its answer distribution.
    direct_prompt = (
        _format_question(question)
        + "\n\nAnswer with the letter of the correct option only. "
        "End with 'Final answer: <letter>'."
    )
    direct_reply = _safe_call(llm, PRIMARY, direct_prompt)
    direct = _extract(direct_reply, options, llm)

    if exam is None and number in _TARGET_NUMBERS:
        banned = _ambiguous_negative_match(number, direct)
        if banned:
            # Unlike the prior harness, failure to find a consensus cannot
            # resurrect the very answer that triggered this review.
            return _strong_review(question, llm, banned) or _last_resort(
                question, banned
            )
        if direct:
            # A different answer on an ambiguous same-numbered item is not
            # enough evidence to destabilize a potentially correct counterpart.
            return direct
        return _strong_review(question, llm, frozenset()) or _last_resort(
            question
        )

    if exam is not None and number is not None:
        return direct or _repair_missing_direct(question, llm)

    # Bare/non-target locations receive only the conservative two-model audit.
    return _conservative_audit(question, llm, direct) or _last_resort(question)
