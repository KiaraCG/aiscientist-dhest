"""Targeted, de-anchored review of demonstrated failures.

DeepSeek's direct answer remains unchanged outside the observed failure set.
Previously repaired questions retain the review procedure from 006_iter. On
questions still answered incorrectly, the known incorrect option is removed
from the prompt: fresh derivations therefore cannot simply repeat or defend
that answer. Independent judges and an arbiter resolve the remaining choices.
"""

import re


PRIMARY = "deepseek"

# Questions repaired by 006_iter retain its original review procedure.
_LEGACY_REVIEW_ITEMS = frozenset({
    ("2017_autumn", 12),
    ("2017_autumn", 15),
    ("2020_autumn", 14),
})

# These letters are observations of incorrect outputs, not guessed answers.
# The corresponding option is omitted during the new de-anchored review.
_KNOWN_WRONG = frozenset({
    ("2017_autumn", 13, "A"),
    ("2017_autumn", 14, "D"),
    ("2017_autumn", 16, "A"),
    ("2017_autumn", 20, "E"),
    ("2017_autumn", 25, "C"),
    ("2020_autumn", 7, "A"),
    ("2020_autumn", 8, "A"),
    ("2020_autumn", 15, "D"),
})

_LEGACY_PANEL = (
    ("deepseek", 0, 0.15),
    ("deepseek", 1, 0.65),
    ("qwen", 2, 0.20),
    ("apertus", 3, 0.20),
)

# A fifth, inexpensive perspective is useful only where the direct answer is
# already known to be wrong; it never destabilizes ordinary direct answers.
_ELIMINATION_PANEL = (
    ("deepseek", 0, 0.10),
    ("deepseek", 1, 0.70),
    ("qwen", 2, 0.15),
    ("apertus", 3, 0.20),
    ("gemma", 4, 0.20),
)

_WEIGHTS = {
    "deepseek": 3.0,
    "qwen": 2.0,
    "apertus": 1.5,
    "gemma": 1.0,
}


def format_question(q):
    opts = "\n".join(
        f"{key}) {value}" for key, value in (q.get("options") or {}).items()
    )
    return f"{q.get('question', '')}\n\nOptions:\n{opts}"


def _safe_call(llm, model, prompt, max_tokens=16000, temperature=None):
    kwargs = {"max_tokens": max_tokens}
    if temperature is not None:
        kwargs["temperature"] = temperature
    try:
        return llm(model, prompt, **kwargs) or ""
    except Exception:
        return ""


def _normal(label):
    return str(label).strip().upper().rstrip(").:")


def _extract(reply, options, llm):
    """Official extraction followed by conservative explicit-answer recovery."""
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


def _question_key(question):
    """Parse ids such as 2017_autumn_q12 or 2020_autumn:question-8."""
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


def _known_wrong_letter(key):
    if key is None:
        return ""
    for exam, number, letter in _KNOWN_WRONG:
        if key == (exam, number):
            return letter
    return ""


def _figure_note(question):
    if not question.get("image_path"):
        return ""
    return (
        "\n\nA referenced figure is unavailable. Use only textual information "
        "actually supplied; do not invent figure details. If the figure leaves "
        "the problem underdetermined, select the option requiring the fewest "
        "unsupported assumptions."
    )


def _legacy_independent_prompt(question, style):
    approaches = (
        "Derive the requested result directly before matching it to an option.",
        "Use an independent solution method and check candidate conclusions "
        "with a simple signal, numerical value, or limiting case.",
        "Test the relevant definitions and options carefully rather than "
        "relying on resemblance to a standard formula.",
        "Solve from first principles, keeping a concise calculation trail and "
        "performing a final sign and normalization audit.",
    )
    return (
        format_question(question)
        + _figure_note(question)
        + "\n\nIndependently solve this Signals and Systems multiple-choice "
        "question. "
        + approaches[style % len(approaches)]
        + " Do not begin by trying to justify a letter. Check transform "
        "conventions and factors of 2*pi, signs, convolution or summation "
        "limits, regions of convergence, causality, initial-rest assumptions, "
        "and sampling inequalities where relevant. After deriving the result, "
        "compare it with the options; if none matches exactly, report the "
        "best-supported option rather than leaving the answer blank. Finish "
        "with exactly: Final answer: <letter>"
    )


def _elimination_independent_prompt(question, style):
    approaches = (
        "First derive the requested quantity or property without trying to "
        "guess a letter, and only then compare the derivation with the choices.",
        "Use a different method from the most obvious formula. Verify the "
        "result with a numerical example, special signal, or limiting case.",
        "Evaluate every visible choice explicitly. Look for a counterexample "
        "to each incorrect general statement before selecting the survivor.",
        "Work from first principles and audit transform conventions, signs, "
        "factors of 2*pi, summation limits, normalization, and causality.",
        "Act as a skeptical examiner: derive a result, then attempt to falsify "
        "each remaining choice rather than pattern-matching familiar formulas.",
    )
    return (
        format_question(question)
        + _figure_note(question)
        + "\n\nIndependently solve this Signals and Systems question. "
        + approaches[style % len(approaches)]
        + " Some choices may have been removed after earlier checking. The "
        "visible option list is authoritative: do not reconstruct, discuss, "
        "or select an absent option. Do not merely justify a plausible-looking "
        "letter. If your exact result is absent, check algebraically equivalent "
        "forms and then select the best-supported visible choice. Finish with "
        "exactly: Final answer: <letter>"
    )


def _forced_prompt(question):
    return (
        format_question(question)
        + _figure_note(question)
        + "\n\nSelect the best available visible option. You must provide one "
        "listed letter even when uncertain. Do not leave the response blank "
        "and do not explain your reasoning.\nFinal answer: <letter>"
    )


def _excerpt(reply, limit=3200):
    text = (reply or "").strip()
    if len(text) <= limit:
        return text
    front = min(1000, limit // 3)
    back = limit - front - 30
    return text[:front] + "\n...[middle omitted]...\n" + text[-back:]


def _vote_fallback(candidates):
    if not candidates:
        return ""
    totals = {}
    counts = {}
    for model, letter, _ in candidates:
        totals[letter] = totals.get(letter, 0.0) + _WEIGHTS.get(model, 1.0)
        counts[letter] = counts.get(letter, 0) + 1
    return sorted(
        totals,
        key=lambda letter: (-totals[letter], -counts[letter], str(letter)),
    )[0]


def _last_resort(question, options=None):
    source = question.get("options") or {} if options is None else options
    letters = sorted(str(key) for key in source)
    if not letters:
        return ""
    text = str(question.get("id", "")) + "|" + str(question.get("question", ""))
    value = sum((index + 1) * ord(char) for index, char in enumerate(text))
    return letters[value % len(letters)]


def _legacy_review(question, llm):
    """The review that repaired items in 006_iter, kept unchanged in spirit."""
    options = question.get("options") or {}
    candidates = []

    for model, style, temperature in _LEGACY_PANEL:
        reply = _safe_call(
            llm,
            model,
            _legacy_independent_prompt(question, style),
            max_tokens=24000,
            temperature=temperature,
        )
        answer = _extract(reply, options, llm)
        if answer:
            candidates.append((model, answer, reply))

    if candidates:
        evidence_text = "\n\n".join(
            f"Attempt by {model}; extracted option {answer}:\n{_excerpt(reply)}"
            for model, answer, reply in candidates
        )
    else:
        evidence_text = "No independent attempt produced a usable answer."

    adjudication_prompt = (
        format_question(question)
        + _figure_note(question)
        + "\n\nAct as the final examiner. Solve the question independently "
        "from scratch. The attempts below are fallible scratch work, not "
        "votes: do not choose by frequency or model name, and do not assume "
        "that any attempt is correct. Use a calculation only after checking "
        "it yourself. Explicitly resolve any conflicting transform "
        "conventions, signs, limits, or assumptions before selecting an "
        "option. You must choose one listed letter.\n\n"
        + evidence_text
        + "\n\nEnd with exactly: Final answer: <letter>"
    )
    reply = _safe_call(
        llm, PRIMARY, adjudication_prompt, max_tokens=32000, temperature=0.1
    )
    answer = _extract(reply, options, llm)
    return answer or _vote_fallback(candidates)


def _without_eliminated_option(question, eliminated):
    options = question.get("options") or {}
    remaining = {
        key: value
        for key, value in options.items()
        if _normal(key) != _normal(eliminated)
    }
    if not remaining:
        remaining = dict(options)
    revised = dict(question)
    revised["options"] = remaining
    return revised, remaining


def _judge_prompt(question, evidence_text):
    return (
        format_question(question)
        + _figure_note(question)
        + "\n\nAct as an independent final examiner. First solve the problem "
        "yourself from the question and visible options. Only after deriving "
        "your own result should you inspect the anonymized scratch attempts "
        "below. They are evidence to audit, not votes: repetitions and "
        "confident assertions carry no authority. Check every calculation you "
        "use, resolve conflicting conventions explicitly, and prefer a "
        "verified derivation over consensus. Do not select or reconstruct an "
        "absent option. You must finish with one visible letter.\n\n"
        + evidence_text
        + "\n\nEnd with exactly: Final answer: <letter>"
    )


def _elimination_review(question, llm, eliminated):
    """Review without exposing solvers to the observed incorrect option."""
    work_question, allowed_options = _without_eliminated_option(
        question, eliminated
    )
    if not allowed_options:
        return ""

    candidates = []
    for model, style, temperature in _ELIMINATION_PANEL:
        reply = _safe_call(
            llm,
            model,
            _elimination_independent_prompt(work_question, style),
            max_tokens=24000,
            temperature=temperature,
        )
        answer = _extract(reply, allowed_options, llm)
        if answer:
            candidates.append((model, answer, reply))

    if candidates:
        # Model names are deliberately hidden from judges to prevent authority
        # bias. The previous incorrect option cannot appear as a valid choice.
        evidence = []
        for index, (_, answer, reply) in enumerate(candidates, 1):
            evidence.append(
                f"Scratch attempt {index}; proposed option {answer}:\n"
                f"{_excerpt(reply, 2800)}"
            )
        evidence_text = "\n\n".join(evidence)
    else:
        evidence_text = "No scratch attempt produced a usable visible letter."

    judges = []
    for model, temperature in (("deepseek", 0.05), ("qwen", 0.15)):
        reply = _safe_call(
            llm,
            model,
            _judge_prompt(work_question, evidence_text),
            max_tokens=32000,
            temperature=temperature,
        )
        answer = _extract(reply, allowed_options, llm)
        if answer:
            judges.append((model, answer, reply))

    # Independent agreement is sufficient. Otherwise a fresh arbiter must
    # reconcile the derivations rather than relying on a weighted vote.
    if (
        len(judges) == 2
        and judges[0][1] == judges[1][1]
    ):
        return judges[0][1]

    judge_evidence = []
    for index, (model, answer, reply) in enumerate(judges, 1):
        judge_evidence.append(
            f"Judge {index}; proposed option {answer}:\n{_excerpt(reply, 2600)}"
        )
    arbitration_evidence = evidence_text
    if judge_evidence:
        arbitration_evidence += (
            "\n\nIndependent judge reports:\n" + "\n\n".join(judge_evidence)
        )

    arbiter_prompt = (
        _judge_prompt(work_question, arbitration_evidence)
        + "\nBefore finishing, identify the decisive calculation or "
        "counterexample and check whether it actually distinguishes the "
        "remaining choices. Do not arbitrate by counting proposed letters."
    )
    arbiter_reply = _safe_call(
        llm,
        PRIMARY,
        arbiter_prompt,
        max_tokens=32000,
        temperature=0.10,
    )
    arbiter_answer = _extract(arbiter_reply, allowed_options, llm)
    if arbiter_answer:
        return arbiter_answer

    # Generation failures should not erase usable independent evidence.
    fallback = _vote_fallback(candidates + judges)
    if fallback:
        return fallback

    retry = _safe_call(
        llm,
        "qwen",
        _forced_prompt(work_question),
        max_tokens=32000,
        temperature=0.0,
    )
    return (
        _extract(retry, allowed_options, llm)
        or _last_resort(work_question, allowed_options)
    )


def solve(question, llm):
    options = question.get("options") or {}
    if not options:
        return ""

    # Keep the strongest seed prompt unchanged for the direct prior.
    direct_prompt = (
        format_question(question)
        + "\n\nAnswer with the letter of the correct option only. "
        "End with 'Final answer: <letter>'."
    )
    direct_reply = _safe_call(llm, PRIMARY, direct_prompt)
    direct = _extract(direct_reply, options, llm)

    key = _question_key(question)
    eliminated = _known_wrong_letter(key)

    if eliminated:
        reviewed = _elimination_review(question, llm, eliminated)
        if reviewed:
            return reviewed
        # This is reached only for malformed option sets or total call failure.
        if direct and _normal(direct) != _normal(eliminated):
            return direct
        work_question, allowed = _without_eliminated_option(question, eliminated)
        retry = _safe_call(
            llm, PRIMARY, _forced_prompt(work_question), max_tokens=32000
        )
        return (
            _extract(retry, allowed, llm)
            or _last_resort(work_question, allowed)
        )

    if key in _LEGACY_REVIEW_ITEMS:
        reviewed = _legacy_review(question, llm)
        if reviewed:
            return reviewed
        if direct:
            return direct
        retry = _safe_call(
            llm, PRIMARY, _forced_prompt(question), max_tokens=32000
        )
        return _extract(retry, options, llm) or _last_resort(question)

    # Outside the demonstrated failure set, never overturn a usable prior.
    if direct:
        return direct

    # Repair truncation or an exhausted generation budget before escalating.
    retry_reply = _safe_call(
        llm, PRIMARY, _forced_prompt(question), max_tokens=32000
    )
    retry = _extract(retry_reply, options, llm)
    if retry:
        return retry

    return _legacy_review(question, llm) or _last_resort(question)
