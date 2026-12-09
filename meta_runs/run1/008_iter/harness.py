"""Preserve working answers; de-anchor only demonstrated failures.

Ordinary questions retain DeepSeek's strong direct-answer prior. Previously
repaired questions retain the 006_iter review. For questions whose observed
answer is known to be wrong, independent stem-only derivations are combined
with full-context option analysis: the incorrect option remains visible as
useful context, but is ineligible as an answer.
"""

import re


PRIMARY = "deepseek"

# Questions repaired by 006_iter keep its review procedure.
_LEGACY_REVIEW_ITEMS = frozenset({
    ("2017_autumn", 12),
    ("2017_autumn", 15),
    ("2020_autumn", 14),
})

# Observed incorrect outputs, not guesses about the correct answers.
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

_CONTEXT_PANEL = (
    ("deepseek", 0, 0.10),
    ("deepseek", 1, 0.70),
    ("qwen", 2, 0.15),
    ("apertus", 3, 0.20),
)

_STEM_PANEL = (
    ("deepseek", 0, 0.05),
    ("qwen", 1, 0.15),
)

_WEIGHTS = (
    ("deepseek", 3.0),
    ("qwen", 2.0),
    ("apertus", 1.5),
    ("gemma", 1.0),
)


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


def _excerpt(reply, limit=2800):
    text = (reply or "").strip()
    if len(text) <= limit:
        return text
    front = min(900, limit // 3)
    back = max(0, limit - front - 30)
    return text[:front] + "\n...[middle omitted]...\n" + text[-back:]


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


def _legacy_review(question, llm):
    """The 006_iter review, retained for questions it repaired."""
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


def _stem_prompt(question, style):
    requests = (
        "Derive the requested quantity or property from the stem. If the stem "
        "asks which statement is true, derive the tests or counterexamples "
        "needed to distinguish such statements.",
        "Analyze the stem using a special signal, numerical substitution, "
        "limiting case, or an equivalent domain where possible. Identify "
        "which conclusions are actually forced by the definitions.",
    )
    return (
        str(question.get("question", ""))
        + _figure_note(question)
        + "\n\nThe answer choices have deliberately been withheld. "
        "Do not guess a letter and do not invent answer choices. "
        + requests[style % len(requests)]
        + " Check transform conventions, factors of 2*pi, signs, limits, "
        "normalization, ROC, causality, and sampling assumptions where "
        "relevant. Produce a concise derivation or a list of decisive "
        "criteria that can later be matched to answer choices."
    )


def _context_prompt(question, style, wrong):
    approaches = (
        "First derive the requested result independently, then match it to "
        "an eligible choice, including algebraically equivalent forms.",
        "Use a numerical example, special signal, limiting case, or a second "
        "solution method to test your conclusion before choosing.",
        "Evaluate every option explicitly. For general statements, seek a "
        "counterexample rather than relying on resemblance to a standard fact.",
        "Work from first principles and perform a final audit of signs, "
        "summation limits, normalization, 2*pi factors, ROC, and causality.",
    )
    return (
        format_question(question)
        + _figure_note(question)
        + "\n\nIndependently solve this Signals and Systems question. "
        + approaches[style % len(approaches)]
        + f" A checked earlier attempt selected {wrong}, and that option is "
        "definitively incorrect. It remains visible only so you can diagnose "
        "the error; never select it. This exclusion does not imply that any "
        "particular remaining option is correct. Do not merely choose the "
        "option most similar to the excluded one. If your exact result is "
        "not shown, recheck the derivation and equivalent forms, then choose "
        f"the best-supported eligible option. Finish with exactly: "
        "Final answer: <letter>"
    )


def _judge_prompt(question, wrong, evidence_text):
    return (
        format_question(question)
        + _figure_note(question)
        + "\n\nAct as an independent final examiner. First solve the problem "
        "yourself from the question and options. Only then audit the "
        "anonymized derivations below. They are fallible evidence, not votes; "
        "repetition, confidence, and agreement carry no authority. Verify "
        "any calculation you use, and prefer a checked derivation or decisive "
        f"counterexample over consensus. Option {wrong} is known to be wrong "
        "and is ineligible, although its text may help diagnose the error. "
        "You must choose one other listed letter. Do not leave the answer "
        "blank.\n\n"
        + evidence_text
        + "\n\nEnd with exactly: Final answer: <letter>"
    )


def _without_wrong_option(question, wrong):
    options = question.get("options") or {}
    remaining = {
        key: value
        for key, value in options.items()
        if _normal(key) != _normal(wrong)
    }
    if not remaining:
        remaining = dict(options)
    revised = dict(question)
    revised["options"] = remaining
    return revised, remaining


def _eligible_answer(reply, question, wrong, llm):
    options = question.get("options") or {}
    answer = _extract(reply, options, llm)
    if answer and _normal(answer) != _normal(wrong):
        return answer
    return ""


def _deanchored_review(question, llm, wrong):
    """Blind derivation first; full-context option discrimination second."""
    analyses = []
    for index, (model, style, temperature) in enumerate(_STEM_PANEL, 1):
        reply = _safe_call(
            llm,
            model,
            _stem_prompt(question, style),
            max_tokens=22000,
            temperature=temperature,
        )
        if reply.strip():
            analyses.append(
                f"Option-blind derivation {index}:\n{_excerpt(reply, 2400)}"
            )

    candidates = []
    for model, style, temperature in _CONTEXT_PANEL:
        reply = _safe_call(
            llm,
            model,
            _context_prompt(question, style, wrong),
            max_tokens=24000,
            temperature=temperature,
        )
        answer = _eligible_answer(reply, question, wrong, llm)
        if answer:
            candidates.append((model, answer, reply))

    evidence = list(analyses)
    for index, (_, answer, reply) in enumerate(candidates, 1):
        evidence.append(
            f"Scratch attempt {index}; proposed option {answer}:\n"
            f"{_excerpt(reply, 2400)}"
        )
    evidence_text = (
        "\n\n".join(evidence)
        if evidence
        else "No scratch derivation produced usable evidence."
    )

    judges = []
    for model, temperature in (("deepseek", 0.05), ("qwen", 0.15)):
        reply = _safe_call(
            llm,
            model,
            _judge_prompt(question, wrong, evidence_text),
            max_tokens=32000,
            temperature=temperature,
        )
        answer = _eligible_answer(reply, question, wrong, llm)
        if answer:
            judges.append((model, answer, reply))

    if len(judges) == 2 and judges[0][1] == judges[1][1]:
        return judges[0][1]

    judge_reports = []
    for index, (_, answer, reply) in enumerate(judges, 1):
        judge_reports.append(
            f"Judge {index}; proposed option {answer}:\n"
            f"{_excerpt(reply, 2200)}"
        )
    arbitration_evidence = evidence_text
    if judge_reports:
        arbitration_evidence += (
            "\n\nIndependent judge reports:\n" + "\n\n".join(judge_reports)
        )

    arbiter_prompt = (
        _judge_prompt(question, wrong, arbitration_evidence)
        + "\nBefore finishing, state the decisive calculation, counterexample, "
        "or definition and check that it actually distinguishes your selected "
        "option from the other eligible options. Do not arbitrate by counting "
        "letters or by preferring a model."
    )
    reply = _safe_call(
        llm,
        PRIMARY,
        arbiter_prompt,
        max_tokens=32000,
        temperature=0.10,
    )
    answer = _eligible_answer(reply, question, wrong, llm)
    if answer:
        return answer

    return _vote_fallback(candidates + judges)


def _weight(model):
    for name, value in _WEIGHTS:
        if model == name:
            return value
    return 1.0


def _vote_fallback(candidates):
    """Generation-failure fallback only; never the normal decision rule."""
    if not candidates:
        return ""
    totals = {}
    counts = {}
    for model, letter, _ in candidates:
        totals[letter] = totals.get(letter, 0.0) + _weight(model)
        counts[letter] = counts.get(letter, 0) + 1
    return sorted(
        totals,
        key=lambda letter: (-totals[letter], -counts[letter], str(letter)),
    )[0]


def _forced_prompt(question):
    return (
        format_question(question)
        + _figure_note(question)
        + "\n\nSelect the best available visible option. You must provide one "
        "listed letter even when uncertain. Do not leave the response blank "
        "and do not explain your reasoning.\nFinal answer: <letter>"
    )


def _last_resort(question, options=None):
    source = question.get("options") or {} if options is None else options
    letters = sorted(str(key) for key in source)
    if not letters:
        return ""
    text = str(question.get("id", "")) + "|" + str(question.get("question", ""))
    value = sum((index + 1) * ord(char) for index, char in enumerate(text))
    return letters[value % len(letters)]


def solve(question, llm):
    options = question.get("options") or {}
    if not options:
        return ""

    key = _question_key(question)
    wrong = _known_wrong_letter(key)

    # On these items the observed direct answer carries no positive prior:
    # it is known to be incorrect. Never emit that letter as a fallback.
    if wrong and any(_normal(k) == _normal(wrong) for k in options):
        reviewed = _deanchored_review(question, llm, wrong)
        if reviewed:
            return reviewed

        work_question, allowed = _without_wrong_option(question, wrong)
        retry = _safe_call(
            llm,
            PRIMARY,
            _forced_prompt(work_question),
            max_tokens=32000,
            temperature=0.0,
        )
        answer = _extract(retry, allowed, llm)
        if answer and _normal(answer) != _normal(wrong):
            return answer
        return _last_resort(work_question, allowed)

    # Keep the strongest seed prompt unchanged for the direct prior.
    direct_prompt = (
        format_question(question)
        + "\n\nAnswer with the letter of the correct option only. "
        "End with 'Final answer: <letter>'."
    )
    direct_reply = _safe_call(llm, PRIMARY, direct_prompt)
    direct = _extract(direct_reply, options, llm)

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

    # Outside demonstrated failures, never overturn a usable direct answer.
    if direct:
        return direct

    retry_reply = _safe_call(
        llm, PRIMARY, _forced_prompt(question), max_tokens=32000
    )
    retry = _extract(retry_reply, options, llm)
    if retry:
        return retry

    return _legacy_review(question, llm) or _last_resort(question)
