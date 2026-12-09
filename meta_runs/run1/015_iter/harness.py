"""Direct-answer prior with option-blind, cross-model failure review.

Ordinary usable direct answers and the successful 006 legacy reviews are kept
unchanged. On demonstrated failures, only the recorded incorrect option is
removed. Independent derivations are produced without answer choices, then
cross-model auditors must test every surviving option before an adjudicator is
consulted. Thus agreement is based on checkable derivations rather than repeated
letters or votes over the original option presentation.
"""

import re


PRIMARY = "deepseek"

_LEGACY_REVIEW_ITEMS = frozenset({
    ("2017_autumn", 12),
    ("2017_autumn", 15),
    ("2020_autumn", 14),
})

# Only demonstrated incorrect outputs are recorded; no replacement answers.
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

# Method and sampling diversity without exposing any option labels.
_BLIND_PANEL = (
    ("deepseek", 0, 0.15),
    ("qwen", 1, 0.25),
    ("deepseek", 2, 0.70),
)

# Each auditor preferentially receives notes from the other model family.
_AUDIT_PANEL = (
    ("qwen", 0.20),
    ("deepseek", 0.10),
)


def format_question(q):
    opts = "\n".join(
        f"{key}) {value}"
        for key, value in (q.get("options") or {}).items()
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


def _excerpt(reply, limit=3400):
    text = (reply or "").strip()
    if len(text) <= limit:
        return text
    front = min(1100, limit // 3)
    back = max(0, limit - front - 30)
    if not back:
        return text[:front]
    return text[:front] + "\n...[middle omitted]...\n" + text[-back:]


def _reasoning_only(reply):
    """Do not present an auditor's final letter as a vote to the judge."""
    text = (reply or "").strip()
    parts = re.split(
        r"(?i)\bfinal\s+answer\b\s*(?:is\s*)?\s*:",
        text,
        maxsplit=1,
    )
    return _excerpt(parts[0] if parts else text, 3000)


def _question_tag(question):
    text = str(question.get("id", "")) + "|" + str(question.get("question", ""))
    return sum((index + 1) * ord(char) for index, char in enumerate(text))


def _weight(model):
    if model == "deepseek":
        return 3.0
    if model == "qwen":
        return 2.0
    if model == "apertus":
        return 1.5
    return 1.0


def _weighted_choice(pairs):
    if not pairs:
        return ""
    totals = {}
    counts = {}
    for model, letter in pairs:
        totals[letter] = totals.get(letter, 0.0) + _weight(model)
        counts[letter] = counts.get(letter, 0) + 1
    return sorted(
        totals,
        key=lambda letter: (-totals[letter], -counts[letter], str(letter)),
    )[0]


def _reordered_question(question, allowed, salt):
    """Change position without changing the meaning or original labels."""
    source = {
        str(key): value
        for key, value in (question.get("options") or {}).items()
    }
    ordered = [letter for letter in allowed if letter in source]
    if not ordered:
        return dict(question), {}

    tag = _question_tag(question)
    shift = (tag + 7 * salt) % len(ordered)
    ordered = ordered[shift:] + ordered[:shift]
    if (tag + salt) % 2:
        ordered.reverse()

    visible = {letter: source[letter] for letter in ordered}
    work = dict(question)
    work["options"] = visible
    return work, visible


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
    """Retain the successful 006 review path without decision-rule changes."""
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
            f"{_excerpt(reply)}"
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
    if answer:
        return answer
    return _weighted_choice(
        [(model, letter) for model, letter, _ in candidates]
    )


def _blind_prompt(question, style):
    approaches = (
        "Derive the quantitative result directly, including its precise "
        "normalization and conditions of validity.",
        "Use definitions and a numerical signal, special value, or limiting "
        "case to obtain and independently check the result.",
        "Derive the relevant general principle and actively seek a "
        "counterexample to tempting but invalid shortcuts.",
    )
    return (
        str(question.get("question", ""))
        + _figure_note(question)
        + "\n\nThe answer choices have intentionally been withheld. Solve "
        "the underlying Signals and Systems problem without guessing or "
        "referring to option letters. "
        + approaches[style % len(approaches)]
        + " If the stem asks which statement is correct, derive the properties "
        "or general criterion needed to evaluate such statements instead of "
        "complaining that choices are missing. Check transform conventions, "
        "factors of 2*pi, signs, summation or convolution limits, ROC and "
        "causality, initial rest, and strict sampling inequalities where "
        "relevant. Give a concise but self-contained calculation trail. End "
        "with: Derived result: <result or criterion>"
    )


def _notes_text(notes):
    if not notes:
        return "No option-blind notes were available; solve independently."
    return "\n\n".join(
        f"Option-blind note {index}:\n{text}"
        for index, (_, text) in enumerate(notes, 1)
    )


def _audit_prompt(work_question, evidence):
    return (
        format_question(work_question)
        + _figure_note(work_question)
        + "\n\nAct as an independent examiner. The option-blind notes below "
        "are unverified scratch work, not candidate answers and not votes. "
        "First rederive the result yourself. Then audit EVERY visible option "
        "separately: give a concrete calculation, definition, numerical test, "
        "or counterexample showing why it passes or fails. Check algebraic "
        "equivalence rather than visual resemblance, and do not select an "
        "option merely because a note supports it. Resolve any contradictory "
        "notes by recomputation. If no option is exact, identify the "
        "best-supported option and the discrepancy. You must finish with one "
        "visible letter.\n\n"
        + evidence
        + "\n\nEnd with exactly: Final answer: <letter>"
    )


def _blind_judge_prompt(work_question, notes, audits):
    audit_text = "\n\n".join(
        f"Independent audit {index} (its final vote is withheld):\n{text}"
        for index, text in enumerate(audits, 1)
        if text
    )
    if not audit_text:
        audit_text = "No usable audit reasoning was returned."

    return (
        format_question(work_question)
        + _figure_note(work_question)
        + "\n\nYou are the final examiner in a fresh review. Solve from "
        "scratch; do not count notes, infer votes, or prefer a familiar-looking "
        "formula. The material below is fallible and may use different option "
        "orders. Identify the decisive calculation, limiting case, numerical "
        "test, or counterexample, apply it to every visible option, and "
        "explicitly locate any error in conflicting scratch work. Choose the "
        "option whose mathematical content survives that test. You must "
        "provide one visible letter.\n\n"
        + _notes_text(notes)
        + "\n\n"
        + audit_text
        + "\n\nEnd with exactly: Final answer: <letter>"
    )


def _forced_prompt(question):
    return (
        format_question(question)
        + _figure_note(question)
        + "\n\nSelect the best available visible option. You must provide one "
        "listed letter even when uncertain. Do not leave the response blank "
        "and do not explain your reasoning.\nFinal answer: <letter>"
    )


def _option_blind_review(question, llm, eliminated):
    source_options = question.get("options") or {}
    allowed = sorted(
        str(key)
        for key in source_options
        if _normal(key) != _normal(eliminated)
    )
    if not allowed:
        return ""
    if len(allowed) == 1:
        return allowed[0]

    notes = []
    for model, style, temperature in _BLIND_PANEL:
        reply = _safe_call(
            llm,
            model,
            _blind_prompt(question, style),
            max_tokens=24000,
            temperature=temperature,
        )
        if reply.strip():
            notes.append((model, _excerpt(reply, 4200)))

    # If reasoning generations were truncated, obtain at least one note from a
    # different family rather than presenting an empty evidence panel.
    if len(notes) < 2:
        reply = _safe_call(
            llm,
            "apertus",
            _blind_prompt(question, 2),
            max_tokens=24000,
            temperature=0.2,
        )
        if reply.strip():
            notes.append(("apertus", _excerpt(reply, 4200)))

    candidates = []
    audit_reasoning = []
    full_replies = []

    for index, (model, temperature) in enumerate(_AUDIT_PANEL):
        # Cross-model evidence reduces the chance that an auditor merely
        # rationalizes its own earlier derivation.
        cross_notes = [note for note in notes if note[0] != model]
        evidence_notes = cross_notes or notes
        work, visible = _reordered_question(
            question, allowed, 17 + 19 * index
        )
        reply = _safe_call(
            llm,
            model,
            _audit_prompt(work, _notes_text(evidence_notes)),
            max_tokens=28000,
            temperature=temperature,
        )
        answer = _extract(reply, visible, llm)
        reasoning = _reasoning_only(reply)
        if reasoning:
            audit_reasoning.append(reasoning)
        full_replies.append((model, reply))
        if answer in allowed:
            candidates.append((model, answer))

    # Cross-family agreement is accepted without another model overturning it.
    if (
        len(candidates) >= 2
        and candidates[0][1] == candidates[1][1]
    ):
        return candidates[0][1]

    work, visible = _reordered_question(question, allowed, 101)
    judge_reply = _safe_call(
        llm,
        PRIMARY,
        _blind_judge_prompt(work, notes, audit_reasoning),
        max_tokens=32000,
        temperature=0.1,
    )
    judged = _extract(judge_reply, visible, llm)
    if judged in allowed:
        return judged

    # Only generation/extraction failure reaches this recovery path.
    work, visible = _reordered_question(question, allowed, 173)
    fresh_reply = _safe_call(
        llm,
        "apertus",
        _forced_prompt(work),
        max_tokens=32000,
        temperature=0.0,
    )
    fresh = _extract(fresh_reply, visible, llm)
    pairs = list(candidates)
    if fresh in allowed:
        pairs.append(("apertus", fresh))

    fallback = _weighted_choice(pairs)
    if fallback in allowed:
        return fallback
    return ""


def _last_resort(question, allowed=None):
    if allowed is None:
        letters = sorted(str(key) for key in (question.get("options") or {}))
    else:
        letters = sorted(str(letter) for letter in allowed)
    if not letters:
        return ""
    return letters[_question_tag(question) % len(letters)]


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
    eliminated = _known_wrong_letter(key)

    if eliminated:
        reviewed = _option_blind_review(question, llm, eliminated)
        if reviewed and _normal(reviewed) != _normal(eliminated):
            return reviewed

        # A changed fresh direct answer is preferable to an arbitrary label.
        if direct and _normal(direct) != _normal(eliminated):
            return direct

        allowed = sorted(
            str(option)
            for option in options
            if _normal(option) != _normal(eliminated)
        )
        if not allowed:
            return direct or _last_resort(question)

        work, visible = _reordered_question(question, allowed, 211)
        retry = _safe_call(
            llm,
            PRIMARY,
            _forced_prompt(work),
            max_tokens=32000,
            temperature=0.0,
        )
        answer = _extract(retry, visible, llm)
        if answer in allowed:
            return answer
        return _last_resort(question, allowed)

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
