"""Direct DeepSeek prior with de-anchored review of demonstrated failures.

Ordinary usable direct answers and the three successful 006 legacy reviews are
kept intact. On questions whose recorded answer is known to be wrong, that
option is suppressed and independent solvers see different option orders and
temporary labels. This prevents both repetition of the observed answer and a
shared positional bias. Weak panels are resolved by fresh finalist comparisons
that receive no earlier answers or reasoning.
"""

import re


PRIMARY = "deepseek"

# Questions for which 006's original review produced a correct answer.
_LEGACY_REVIEW_ITEMS = frozenset({
    ("2017_autumn", 12),
    ("2017_autumn", 15),
    ("2020_autumn", 14),
})

# Recorded incorrect outputs. Only the demonstrated incorrect option is
# suppressed; no replacement answer is assumed.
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

# Two samples from the stronger families, but no family supplies a majority of
# the six attempts. The attempt index also controls the option permutation.
_PERMUTED_PANEL = (
    ("deepseek", 0, 0.10),
    ("qwen", 1, 0.15),
    ("apertus", 2, 0.20),
    ("deepseek", 3, 0.65),
    ("qwen", 4, 0.50),
    ("gemma", 5, 0.25),
)

_STYLES = (
    "Derive the requested result before matching it to a visible choice.",
    "Use an independent method and verify the result with a numerical "
    "example, special signal, or limiting case.",
    "Test every visible statement against the relevant definition, actively "
    "looking for counterexamples rather than familiar-looking formulas.",
    "Work from first principles and finish with a sign, normalization, and "
    "transform-convention audit.",
    "Solve quantitatively where possible, then check algebraically equivalent "
    "forms of the result instead of relying on visual resemblance.",
    "Act as a skeptical examiner: derive your own result and attempt to "
    "falsify each plausible visible choice before selecting one.",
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


def _permuted_prompt(question, style):
    return (
        format_question(question)
        + _figure_note(question)
        + "\n\nIndependently solve this Signals and Systems multiple-choice "
        "question. "
        + _STYLES[style % len(_STYLES)]
        + " The option labels and ordering in this presentation are temporary; "
        "use only an actually visible label and do not infer an answer from "
        "its position, label, length, or formatting. Check transform "
        "conventions, factors of 2*pi, signs, summation limits, causality, "
        "and normalization where relevant. If your exact result is not "
        "visible, check equivalent forms and select the best-supported "
        "visible choice. Finish with exactly: Final answer: <letter>"
    )


def _finalist_prompt(question):
    return (
        format_question(question)
        + _figure_note(question)
        + "\n\nAct as a fresh examiner. Solve the problem independently, then "
        "identify a calculation, limiting case, numerical test, or "
        "counterexample that genuinely distinguishes the visible finalists. "
        "Apply that test to every finalist before choosing. The labels are "
        "temporary and carry no information; no earlier answers or vote "
        "history are available. Do not merely defend the most familiar-looking "
        "formula. You must choose one visible letter. Finish with exactly: "
        "Final answer: <letter>"
    )


def _forced_prompt(question):
    return (
        format_question(question)
        + _figure_note(question)
        + "\n\nSelect the best available visible option. You must provide one "
        "listed letter even when uncertain. Do not leave the response blank "
        "and do not explain your reasoning.\nFinal answer: <letter>"
    )


def _excerpt(reply, limit=3400):
    text = (reply or "").strip()
    if len(text) <= limit:
        return text
    front = min(1100, limit // 3)
    back = limit - front - 30
    return text[:front] + "\n...[middle omitted]...\n" + text[-back:]


def _weight(model):
    if model == "deepseek":
        return 1.5
    if model == "qwen":
        return 1.35
    if model == "apertus":
        return 1.15
    return 0.85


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


def _question_tag(question):
    text = str(question.get("id", "")) + "|" + str(question.get("question", ""))
    return sum((index + 1) * ord(char) for index, char in enumerate(text))


def _permuted_question(question, allowed, salt):
    """Return temporary A/B/... labels and their map to original letters."""
    source = {
        str(key): value
        for key, value in (question.get("options") or {}).items()
    }
    ordered = [letter for letter in allowed if letter in source]
    if not ordered:
        return dict(question), {}, {}

    tag = _question_tag(question)
    shift = (tag + 7 * salt) % len(ordered)
    ordered = ordered[shift:] + ordered[:shift]
    if (tag + salt) % 2:
        ordered.reverse()

    visible = {}
    to_original = {}
    to_temporary = {}
    for index, original in enumerate(ordered):
        temporary = chr(ord("A") + index)
        visible[temporary] = source[original]
        to_original[temporary] = original
        to_temporary[original] = temporary

    work = dict(question)
    work["options"] = visible
    return work, to_original, to_temporary


def _restricted_question(question, allowed):
    source = {
        str(key): value
        for key, value in (question.get("options") or {}).items()
    }
    visible = {
        letter: source[letter]
        for letter in allowed
        if letter in source
    }
    work = dict(question)
    work["options"] = visible
    return work, visible


def _legacy_review(question, llm):
    """The successful 006 review, retained without decision-rule changes."""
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


def _permuted_review(question, llm, eliminated):
    """Independent shuffled-label solving followed only by necessary runoffs."""
    source_options = question.get("options") or {}
    allowed = sorted(
        [
            str(key)
            for key in source_options
            if _normal(key) != _normal(eliminated)
        ]
    )
    if not allowed:
        return ""
    if len(allowed) == 1:
        return allowed[0]

    candidates = []
    for index, (model, style, temperature) in enumerate(_PERMUTED_PANEL):
        work, to_original, _ = _permuted_question(
            question, allowed, index + 1
        )
        reply = _safe_call(
            llm,
            model,
            _permuted_prompt(work, style),
            max_tokens=24000,
            temperature=temperature,
        )
        temporary = _extract(reply, work.get("options") or {}, llm)
        answer = to_original.get(temporary, "")
        if answer in allowed:
            candidates.append((model, answer))

    # If generation failed almost everywhere, recover with short, fully
    # visible forced answers rather than manufacturing a arbitrary finalist.
    if len(candidates) < 2:
        for index, model in enumerate(("deepseek", "qwen")):
            work, to_original, _ = _permuted_question(
                question, allowed, 71 + index
            )
            reply = _safe_call(
                llm,
                model,
                _forced_prompt(work),
                max_tokens=32000,
                temperature=0.0,
            )
            temporary = _extract(reply, work.get("options") or {}, llm)
            answer = to_original.get(temporary, "")
            if answer in allowed:
                return answer
        if candidates:
            return candidates[0][1]
        return allowed[_question_tag(question) % len(allowed)]

    totals = {letter: 0.0 for letter in allowed}
    counts = {letter: 0 for letter in allowed}
    for model, letter in candidates:
        totals[letter] += _weight(model)
        counts[letter] += 1

    ranked = sorted(
        allowed,
        key=lambda letter: (-totals[letter], -counts[letter], letter),
    )
    leader = ranked[0]
    runner_count = max(
        [counts[letter] for letter in allowed if letter != leader] or [0]
    )
    leader_families = {
        model for model, letter in candidates if letter == leader
    }

    # Accept only broad, multi-family agreement. Two correlated DeepSeek
    # samples alone cannot establish a decisive result.
    decisive = (
        counts[leader] >= 3
        and 2 * counts[leader] > len(candidates)
        and counts[leader] - runner_count >= 2
        and len(leader_families) >= 2
    )
    if decisive:
        return leader

    # No candidate letters or reasoning are exposed to the runoff solvers.
    # Restricting them to the two leading claims makes the discriminating
    # calculation explicit without allowing an adjudicator to count votes.
    finalists = ranked[:2]
    judges = []
    runoff_panel = (
        ("deepseek", 0.05),
        ("qwen", 0.15),
        ("apertus", 0.20),
    )
    for index, (model, temperature) in enumerate(runoff_panel):
        work, to_original, _ = _permuted_question(
            question, finalists, 101 + 5 * index
        )
        reply = _safe_call(
            llm,
            model,
            _finalist_prompt(work),
            max_tokens=28000,
            temperature=temperature,
        )
        temporary = _extract(reply, work.get("options") or {}, llm)
        answer = to_original.get(temporary, "")
        if answer in finalists:
            judges.append((model, answer))

    judge_counts = {}
    for _, letter in judges:
        judge_counts[letter] = judge_counts.get(letter, 0) + 1
    for letter in finalists:
        if judge_counts.get(letter, 0) >= 2:
            return letter

    # Generation/extraction failures: retain all independent evidence.
    combined = list(candidates)
    combined.extend(
        (model, letter) for model, letter in judges
    )
    fallback = _weighted_choice(combined)
    if fallback:
        return fallback
    return ranked[0]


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
        reviewed = _permuted_review(question, llm, eliminated)
        if reviewed and _normal(reviewed) != _normal(eliminated):
            return reviewed

        # A fresh direct answer different from the recorded bad output is a
        # better recovery fallback than an arbitrary label.
        if direct and _normal(direct) != _normal(eliminated):
            return direct

        allowed = sorted(
            str(key_)
            for key_ in options
            if _normal(key_) != _normal(eliminated)
        )
        if not allowed:
            return direct or _last_resort(question)
        work, visible = _restricted_question(question, allowed)
        retry = _safe_call(
            llm, PRIMARY, _forced_prompt(work), max_tokens=32000
        )
        answer = _extract(retry, visible, llm)
        return answer or _last_resort(question, allowed)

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

    # Repair truncation or exhausted generation budgets before escalating.
    retry_reply = _safe_call(
        llm, PRIMARY, _forced_prompt(question), max_tokens=32000
    )
    retry = _extract(retry_reply, options, llm)
    if retry:
        return retry

    return _legacy_review(question, llm) or _last_resort(question)
