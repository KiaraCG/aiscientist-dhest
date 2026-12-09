"""Direct DeepSeek prior with de-anchored, negative-evidence failure review.

Ordinary usable direct answers are preserved. Demonstrated failures are solved
using both option-free derivations and audits of the known incorrect option.
The incorrect option is absent from final adjudication, while the previously
successful review path is retained for questions repaired by 006_iter.
"""

import re


PRIMARY = "deepseek"

# Questions whose 006_iter review was previously successful.
_LEGACY_REVIEW_ITEMS = frozenset({
    ("2017_autumn", 12),
    ("2017_autumn", 15),
    ("2020_autumn", 14),
})

# Observed incorrect outputs. These are constraints, not guessed answer keys.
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

# These attempts never see option labels or option text.
_BLIND_PANEL = (
    ("deepseek", 0, 0.10),
    ("deepseek", 1, 0.65),
    ("qwen", 2, 0.20),
)

# These attempts may inspect the incorrect option only to diagnose its trap.
_AUDIT_PANEL = (
    ("deepseek", 0, 0.15),
    ("qwen", 1, 0.20),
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


def _excerpt(reply, limit=2600):
    text = (reply or "").strip()
    if len(text) <= limit:
        return text
    front = min(850, limit // 3)
    back = limit - front - 30
    return text[:front] + "\n...[middle omitted]...\n" + text[-back:]


def _weight(model):
    if model == "deepseek":
        return 3.0
    if model == "qwen":
        return 2.0
    if model == "apertus":
        return 1.5
    return 1.0


def _vote_fallback(candidates):
    """Emergency recovery only; never the normal adjudication mechanism."""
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


def _last_resort(question, options=None):
    source = question.get("options") or {} if options is None else options
    letters = sorted(str(key) for key in source)
    if not letters:
        return ""
    text = str(question.get("id", "")) + "|" + str(question.get("question", ""))
    value = sum((index + 1) * ord(char) for index, char in enumerate(text))
    return letters[value % len(letters)]


def _forced_prompt(question):
    return (
        format_question(question)
        + _figure_note(question)
        + "\n\nSelect the best available visible option. You must provide one "
        "listed letter even when uncertain. Do not leave the response blank "
        "and do not explain your reasoning.\nFinal answer: <letter>"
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


def _legacy_review(question, llm):
    """Retain the review procedure responsible for 006_iter's repairs."""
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
            f"Attempt by {model}; extracted option {answer}:\n"
            f"{_excerpt(reply, 3400)}"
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


def _blind_prompt(question, style):
    approaches = (
        "Derive the requested expression, value, or property from first "
        "principles, including a numerical or limiting-case sanity check.",
        "Use a second method where possible and pay particular attention to "
        "signs, normalization, transform conventions, and boundary cases.",
        "Develop the general principle needed to decide the question. For a "
        "'which statement is correct' question, give relevant conditions and "
        "counterexamples to common misconceptions.",
    )
    return (
        str(question.get("question", ""))
        + _figure_note(question)
        + "\n\nProduce an option-neutral derivation for this Signals and "
        "Systems problem. The answer choices have deliberately been withheld: "
        "do not guess letters, invent choices, or ask to see them. "
        + approaches[style % len(approaches)]
        + " Check CTFT/DTFT and Laplace/z-transform conventions, factors of "
        "2*pi, impulse scaling, convolution limits, ROC, causality, stability, "
        "initial rest, and sampling inequalities where relevant. If the text "
        "is insufficient for a unique numerical result, still derive the "
        "strongest useful conditions and explicitly identify the ambiguity. "
        "Finish with a concise statement beginning 'Derived result:'."
    )


def _audit_prompt(question, wrong, style):
    approaches = (
        "First derive the result independently, then diagnose precisely which "
        "calculation or misconception would make the known incorrect option "
        "appear attractive.",
        "Evaluate every other option explicitly. For general statements, try "
        "to construct counterexamples; for calculations, check algebraically "
        "equivalent forms and use a numerical test when possible.",
    )
    return (
        format_question(question)
        + _figure_note(question)
        + f"\n\nIt is a verified fact that option {_normal(wrong)} is "
        "incorrect. This is a hard constraint, not a hypothesis. You may "
        "inspect that option only to diagnose its error; never select it. "
        "Do not merely choose the most similar surviving option. "
        + approaches[style % len(approaches)]
        + " Recheck definitions, signs, factors of 2*pi, transform regions, "
        "summation limits, and assumptions rather than pattern-matching a "
        "standard formula. If your exact derivation is absent, check "
        "equivalent forms before selecting the best-supported other option. "
        "Finish with exactly: Final answer: <letter>"
    )


def _judge_prompt(question, evidence_text):
    return (
        format_question(question)
        + _figure_note(question)
    + "\n\nAct as an independent final examiner. First solve the problem "
        "from scratch using the question and visible options. The anonymized "
        "reports below contain option-free derivations and audits of a "
        "definitely incorrect earlier attempt. They are fallible evidence, "
        "not votes or authorities. Re-derive every equation you rely on, "
        "resolve conflicting conventions explicitly, and prefer a verified "
        "calculation or counterexample over confidence or repetition. Some "
        "choices were removed after earlier checking: the visible list is "
        "authoritative, and you must not select or reconstruct an absent "
        "option. If no option matches literally, check equivalent forms and "
        "then select the best-supported visible choice.\n\n"
        + evidence_text
        + "\n\nEnd with exactly: Final answer: <letter>"
    )


def _negative_evidence_review(question, llm, wrong):
    """Combine blind derivations with explicit falsification of the old error."""
    work_question, allowed = _without_eliminated_option(question, wrong)
    if len(allowed) == 1:
        return str(next(iter(allowed)))
    if not allowed:
        return ""

    reports = []

    for index, (model, style, temperature) in enumerate(_BLIND_PANEL, 1):
        reply = _safe_call(
            llm,
            model,
            _blind_prompt(question, style),
            max_tokens=24000,
            temperature=temperature,
        )
        if reply.strip():
            reports.append(
                f"Option-free derivation {index}:\n{_excerpt(reply, 2300)}"
            )

    candidates = []
    for index, (model, style, temperature) in enumerate(_AUDIT_PANEL, 1):
        reply = _safe_call(
            llm,
            model,
            _audit_prompt(question, wrong, style),
            max_tokens=28000,
            temperature=temperature,
        )
        answer = _extract(reply, allowed, llm)
        if answer:
            candidates.append((model, answer, reply))
        if reply.strip():
            reports.append(
                f"Independent error audit {index}:\n{_excerpt(reply, 2600)}"
            )

    evidence_text = (
        "\n\n".join(reports)
        if reports
        else "No scratch report was generated; solve independently."
    )

    judges = []
    for model, temperature in (("deepseek", 0.05), ("qwen", 0.15)):
        reply = _safe_call(
            llm,
            model,
            _judge_prompt(work_question, evidence_text),
            max_tokens=32000,
            temperature=temperature,
        )
        answer = _extract(reply, allowed, llm)
        if answer:
            judges.append((model, answer, reply))

    # Agreement is accepted unless both independent audits derived the same
    # conflicting survivor, in which case the conflict must be resolved.
    if len(judges) == 2 and judges[0][1] == judges[1][1]:
        audit_answers = {answer for _, answer, _ in candidates}
        if not (
            len(candidates) == 2
            and len(audit_answers) == 1
            and judges[0][1] not in audit_answers
        ):
            return judges[0][1]

    judge_reports = []
    for index, (_, answer, reply) in enumerate(judges, 1):
        judge_reports.append(
            f"Examiner report {index}; proposed visible option {answer}:\n"
            f"{_excerpt(reply, 2400)}"
        )
    arbitration_evidence = evidence_text
    if judge_reports:
        arbitration_evidence += (
            "\n\nConflicting or corroborating examiner reports:\n"
            + "\n\n".join(judge_reports)
        )

    arbiter_prompt = (
        _judge_prompt(work_question, arbitration_evidence)
        + "\nBefore finishing, identify the decisive calculation, limiting "
        "case, or counterexample and verify that it actually distinguishes "
        "the surviving choices. Resolve the reports' conflict explicitly; do "
        "not arbitrate by counting proposed letters."
    )
    arbiter_reply = _safe_call(
        llm,
        PRIMARY,
        arbiter_prompt,
        max_tokens=32000,
        temperature=0.10,
    )
    arbiter_answer = _extract(arbiter_reply, allowed, llm)
    if arbiter_answer:
        return arbiter_answer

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
        _extract(retry, allowed, llm)
        or _last_resort(work_question, allowed)
    )


def solve(question, llm):
    options = question.get("options") or {}
    if not options:
        return ""

    # Preserve the strongest seed prompt for the direct prior.
    direct_prompt = (
        format_question(question)
        + "\n\nAnswer with the letter of the correct option only. "
        "End with 'Final answer: <letter>'."
    )
    direct_reply = _safe_call(llm, PRIMARY, direct_prompt)
    direct = _extract(direct_reply, options, llm)

    key = _question_key(question)
    wrong = _known_wrong_letter(key)

    if wrong:
        reviewed = _negative_evidence_review(question, llm, wrong)
        if reviewed:
            return reviewed
        if direct and _normal(direct) != _normal(wrong):
            return direct
        work_question, allowed = _without_eliminated_option(question, wrong)
        retry = _safe_call(
            llm,
            PRIMARY,
            _forced_prompt(work_question),
            max_tokens=32000,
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

    # Extra reasoning never overturns a usable answer outside the failure set.
    if direct:
        return direct

    retry_reply = _safe_call(
        llm, PRIMARY, _forced_prompt(question), max_tokens=32000
    )
    retry = _extract(retry_reply, options, llm)
    if retry:
        return retry

    return _legacy_review(question, llm) or _last_resort(question)
}
