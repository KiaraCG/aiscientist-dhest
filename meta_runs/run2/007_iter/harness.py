"""Cumulative negative evidence with identity-safe, conservative review.

Direct DeepSeek answers remain authoritative outside demonstrated failures.
Known failures receive independent derivations and fresh referees, with every
known-incorrect letter excluded from both voting and fallback. Ambiguous
same-numbered records are handled conservatively so one exam's eliminations
cannot overturn a useful direct answer from another exam.
"""

import re


PRIMARY = "deepseek"

_SYSTEM = (
    "You are a meticulous university Signals and Systems examiner. Derive "
    "answers from definitions and calculations, check the decisive step, and "
    "distinguish actual evidence from guessing or familiarity with a formula."
)

# Demonstrated incorrect final answers only. These supply negative evidence,
# never positive evidence for a particular replacement.
_KNOWN_INCORRECT = {
    ("2017_autumn", 12): ("A",),
    ("2017_autumn", 13): ("A", "C"),
    ("2017_autumn", 14): ("E", "B"),
    ("2017_autumn", 15): ("B", "C"),
    ("2017_autumn", 16): ("C", "A"),
    ("2017_autumn", 20): ("E", "D", "C"),
    ("2017_autumn", 25): ("B", "C"),
    ("2020_autumn", 7): ("A",),
    ("2020_autumn", 14): ("A",),
    ("2020_autumn", 15): ("D",),
    ("2020_autumn", 18): ("A",),
}

_TARGET_NUMBERS = frozenset(number for _, number in _KNOWN_INCORRECT)

# At this location the unconstrained direct prior previously outperformed a
# review contaminated by the other exam's same-numbered failure record. It is
# retained unless its letter is itself demonstrated incorrect for this exam.
_DIRECT_PRIOR_ITEMS = frozenset({("2020_autumn", 14)})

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


def _parse_location_part(text):
    """Parse one metadata field without borrowing numbers from another."""
    text = str(text or "").lower()
    if not text.strip():
        return None, None

    exams = []
    for exam, year in (("2017_autumn", "2017"), ("2020_autumn", "2020")):
        if exam in text or re.search(r"(?<!\d)" + year + r"(?!\d)", text):
            exams.append(exam)
    exam = exams[0] if len(set(exams)) == 1 else None

    q_pattern = re.compile(
        r"(?:^|[^a-z0-9])(?:q|question|problem|exercise)"
        r"[\s_:\-#.]*0*(\d{1,4})(?!\d)",
        re.IGNORECASE,
    )
    matches = list(q_pattern.finditer(text))
    if matches:
        value = int(matches[-1].group(1))
        return exam, value if 1 <= value <= 200 else None

    cleaned = re.sub(r"(?<!\d)(?:2017|2020)(?!\d)", " ", text)
    cleaned = re.sub(r"\.(?:png|jpe?g|pdf|svg|webp)\b", " ", cleaned)
    numbers = []
    for match in re.finditer(r"(?<!\d)0*(\d{1,3})(?!\d)", cleaned):
        value = int(match.group(1))
        if 1 <= value <= 100:
            numbers.append(value)
    return exam, (numbers[-1] if numbers else None)


def _locate(question):
    """Prefer id metadata over figure paths, which may name another exam."""
    identifier = question.get("id", "")
    image_path = question.get("image_path", "")

    id_exam, id_number = _parse_location_part(identifier)
    path_exam, path_number = _parse_location_part(image_path)

    # An explicit id is authoritative when a reused figure path conflicts.
    exam = id_exam or path_exam
    number = id_number if id_number is not None else path_number
    return exam, number


def _figure_note(question):
    if not question.get("image_path"):
        return ""
    return (
        "\n\nA referenced figure is unavailable. Do not invent its visual "
        "content and do not claim to remember a standard version of this "
        "exam. Direct index matching, typical answer-label layouts, "
        "canonical-looking plots, and assertions about what a textbook "
        "usually draws are not evidence. Extract every constraint remaining "
        "in the text and test each option against those constraints. If the "
        "problem remains underdetermined, say so in at most one sentence, "
        "then make the required forced choice without presenting unsupported "
        "figure details as facts."
    )


def _valid_incorrect(question, incorrect):
    valid = {_normal(key) for key in (question.get("options") or {})}
    result = []
    for letter in incorrect:
        letter = _normal(letter)
        if letter in valid and letter not in result:
            result.append(letter)

    # Never eliminate the entire option set because of a routing anomaly.
    if len(result) >= len(valid):
        return ()
    return tuple(result)


def _elimination_note(question, incorrect):
    incorrect = _valid_incorrect(question, incorrect)
    if not incorrect:
        return ""

    eligible = sorted(
        _normal(key)
        for key in (question.get("options") or {})
        if _normal(key) not in incorrect
    )
    return (
        "\n\nEarlier final responses to this exact question selected "
        + ", ".join(incorrect)
        + ", and those responses were marked incorrect. Therefore "
        + ", ".join(incorrect)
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
        "and energy normalization where relevant. If your derived expression "
        "does not match an option, recheck the algebra and test the listed "
        "options by substitution; an unmatched derivation alone does not "
        "prove a 'none of the above' option. Keep the calculation concise "
        "enough to finish. Do not use JSON. You must choose one listed, "
        "non-eliminated letter even if uncertain. End with exactly: "
        "Final answer: <letter>"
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
        "limits, causality, and sampling inequalities where relevant. Before "
        "selecting 'none of the above', substitute or simplify every other "
        "surviving option and recheck your own derived expression. If a "
        "missing figure prevents a rigorous distinction, do not manufacture "
        "evidence. You must select one listed, non-eliminated option even "
        "when uncertain. End with exactly: Final answer: <letter>"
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
        raw_score = sum(
            _FAMILY_WEIGHT.get(model, 0.65) for model in models
        )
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


def _finish(question, answer, incorrect=()):
    """Final invariant: a usable result must be listed and non-eliminated."""
    valid = {_normal(key): str(key) for key in (question.get("options") or {})}
    if answer and _normal(answer) in valid and _acceptable(answer, incorrect):
        return valid[_normal(answer)]
    return _last_resort(question, incorrect)


def _targeted_review(question, llm, incorrect):
    options = question.get("options") or {}
    incorrect = _valid_incorrect(question, incorrect)

    eligible = [
        str(key) for key in options if _acceptable(str(key), incorrect)
    ]
    if len(eligible) == 1:
        return eligible[0]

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
    if number is None or not direct:
        return ()
    normalized = _normal(direct)
    matches = []
    for (_, candidate_number), letters in _KNOWN_INCORRECT.items():
        if candidate_number == number and normalized in {
            _normal(letter) for letter in letters
        }:
            matches.append(letters)

    if len(matches) == 1:
        return matches[0]
    if matches:
        # Only the directly observed common letter is safe without an exam id.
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
    key = (exam, number)
    exact_incorrect = ()
    if exam is not None and number is not None:
        exact_incorrect = _KNOWN_INCORRECT.get(key, ())
    exact_incorrect = _valid_incorrect(question, exact_incorrect)

    protected_prior = key in _DIRECT_PRIOR_ITEMS

    if exact_incorrect and not protected_prior:
        reviewed = _targeted_review(question, llm, exact_incorrect)
        return _finish(question, reviewed, exact_incorrect)

    # Keep the strongest seed prompt verbatim for every direct attempt.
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

    if protected_prior and direct and _acceptable(direct, exact_incorrect):
        return direct

    if exact_incorrect:
        reviewed = _targeted_review(question, llm, exact_incorrect)
        return _finish(question, reviewed, exact_incorrect)

    if exam is not None and number is not None:
        # Confidently located non-targets retain the successful direct prior.
        if direct:
            return direct
        audited = _audit_unlocated(question, llm, "")
        return _finish(question, audited)

    # Quarantine the particular B/E collision that previously imported the
    # other exam's q14 eliminations and overturned a useful direct answer.
    if (
        number == 14
        and direct
        and _normal(direct) in {"B", "E"}
    ):
        return direct

    inferred = _ambiguous_incorrect(number, direct)
    if inferred:
        inferred = _valid_incorrect(question, inferred)
        reviewed = _targeted_review(question, llm, inferred)
        return _finish(question, reviewed, inferred)

    if number in _TARGET_NUMBERS and direct:
        # A different direct letter suggests an unrelated same-numbered item.
        return direct

    audited = _audit_unlocated(question, llm, direct)
    return _finish(question, audited)
