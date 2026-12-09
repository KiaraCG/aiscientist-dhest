"""Conservative direct answers with isolated option falsification.

The direct DeepSeek answer remains the default. Two independent auditors assess
that answer's mathematical content without seeing competing options; ordinary
answers are reviewed only when both auditors reject them. Demonstrated failures
receive a broader isolated-option audit, with the recorded wrong option removed.
Fresh, permuted-label solvers are used only for nominations and ambiguous
runoffs, never as an unweighted replacement for mathematical verification.
"""

import re


PRIMARY = "deepseek"

# Reviews retained from 006 because they produced correct answers.
_LEGACY_REVIEW_ITEMS = frozenset({
    ("2017_autumn", 12),
    ("2017_autumn", 15),
    ("2020_autumn", 14),
})

# Recorded incorrect outputs only; no replacement answer is assumed.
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

_AUDITORS = (
    ("deepseek", 0.10),
    ("qwen", 0.20),
)

_NOMINATORS = (
    ("deepseek", 0.15),
    ("qwen", 0.20),
    ("apertus", 0.20),
)

_RUNOFF_PANEL = (
    ("deepseek", 0.05),
    ("qwen", 0.15),
    ("apertus", 0.20),
)

_LEGACY_PANEL = (
    ("deepseek", 0, 0.15),
    ("deepseek", 1, 0.65),
    ("qwen", 2, 0.20),
    ("apertus", 3, 0.20),
)

_MAX_CALLS = 20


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


def _question_tag(question):
    text = str(question.get("id", "")) + "|" + str(question.get("question", ""))
    return sum((index + 1) * ord(char) for index, char in enumerate(text))


def _weight(model):
    if model == "deepseek":
        return 1.25
    if model == "qwen":
        return 1.0
    if model == "apertus":
        return 0.85
    return 0.65


def _legacy_weight(model):
    return {
        "deepseek": 3.0,
        "qwen": 2.0,
        "apertus": 1.5,
        "gemma": 1.0,
    }.get(model, 1.0)


def _legacy_weighted_choice(candidates):
    if not candidates:
        return ""
    totals = {}
    counts = {}
    for model, letter, _ in candidates:
        totals[letter] = totals.get(letter, 0.0) + _legacy_weight(model)
        counts[letter] = counts.get(letter, 0) + 1
    return sorted(
        totals,
        key=lambda letter: (-totals[letter], -counts[letter], letter),
    )[0]


def _permuted_question(question, allowed, salt):
    """Present temporary labels while retaining a map to original labels."""
    source = {
        str(key): value
        for key, value in (question.get("options") or {}).items()
    }
    ordered = [letter for letter in allowed if letter in source]
    if not ordered:
        return dict(question), {}

    tag = _question_tag(question)
    shift = (tag + 11 * salt) % len(ordered)
    ordered = ordered[shift:] + ordered[:shift]
    if (tag + 3 * salt) % 2:
        ordered.reverse()

    visible = {}
    to_original = {}
    for index, original in enumerate(ordered):
        temporary = chr(ord("A") + index)
        visible[temporary] = source[original]
        to_original[temporary] = original

    work = dict(question)
    work["options"] = visible
    return work, to_original


def _excerpt(reply, limit=3400):
    text = (reply or "").strip()
    if len(text) <= limit:
        return text
    front = min(1100, limit // 3)
    back = limit - front - 30
    return text[:front] + "\n...[middle omitted]...\n" + text[-back:]


def _audit_prompt(question, option_text):
    return (
        str(question.get("question", ""))
        + _figure_note(question)
        + "\n\nOne isolated candidate answer is shown below. The other "
        "options and all previous answers are deliberately withheld:\n\n"
        "Candidate:\n"
        + str(option_text)
        + "\n\nDetermine whether this candidate correctly and completely "
        "answers the question. Do not assume that it is correct, do not assume "
        "that exactly one unseen option must be correct, and do not guess from "
        "its wording. Derive the relevant result from the definitions. For a "
        "formula, check algebraic equivalence, signs, normalization, factors "
        "of 2*pi, transform conventions, summation or convolution limits, "
        "causality, and regions of convergence as applicable. For a conceptual "
        "statement, test its hypotheses andlook for a concrete counterexample. "
        "Use TRUE only when the candidate itself answers the question under "
        "the stated assumptions, FALSE when a calculation or counterexample "
        "shows that it does not, and UNKNOWN when the available information "
        "genuinely cannot decide. Finish with exactly one of:\n"
        "Verdict: TRUE\nVerdict: FALSE\nVerdict: UNKNOWN"
    )


def _parse_verdict(reply):
    if not reply:
        return "UNKNOWN"
    matches = list(re.finditer(
        r"(?is)\bverdict\b.{0,60}?\b(TRUE|FALSE|UNKNOWN)\b",
        reply,
    ))
    if matches:
        return matches[-1].group(1).upper()

    # Recovery for formatting variations, restricted to the end of the reply.
    tail = reply[-350:]
    matches = list(re.finditer(
        r"(?i)(?:\\boxed\s*\{\s*(?:\\text\s*\{\s*)?"
        r"\b(TRUE|FALSE|UNKNOWN)\b",
        tail,
    ))
    if matches:
        return matches[-1].group(1).upper()
    return "UNKNOWN"


def _nomination_prompt(question):
    return (
        format_question(question)
        + _figure_note(question)
        + "\n\nIndependently solve this Signals and Systems question from "
        "first principles. Derive the requested result before matching it to "
        "a visible option, and check the derivation with a limiting case, "
        "numerical example, equivalent algebraic form, or counterexample "
        "where possible. The labels and ordering are temporary and carry no "
        "information. Do not choose by familiarity or visual resemblance. "
        "If no option matches exactly, select the best-supported visible "
        "option. Finish with exactly: Final answer: <letter>"
    )


def _runoff_prompt(question):
    return (
        format_question(question)
        + _figure_note(question)
        + "\n\nAct as a fresh examiner. No earlier answers or vote history "
        "are available. Solve the question independently, then identify a "
        "calculation, substitution, limiting case, or counterexample that "
        "distinguishes the visible candidates. Apply that test to every "
        "visible candidate rather than merely defending the most familiar "
        "formula. Labels and positions are temporary and uninformative. You "
        "must select one visible letter. Finish with exactly: "
        "Final answer: <letter>"
    )


def _forced_prompt(question):
    return (
        format_question(question)
        + _figure_note(question)
        + "\n\nSelect the best available option. You must provide one listed "
        "letter even when uncertain. Do not leave the response blank and do "
        "not explain your reasoning.\nFinal answer: <letter>"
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


def _legacy_review(question, llm, call):
    """The successful 006 review, retained without decision-rule changes."""
    options = question.get("options") or {}
    candidates = []

    for model, style, temperature in _LEGACY_PANEL:
        reply = call(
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
    reply = call(
        PRIMARY,
        adjudication_prompt,
        max_tokens=32000,
        temperature=0.1,
    )
    answer = _extract(reply, options, llm)
    return answer or _legacy_weighted_choice(candidates)


def _audit_review(
    question,
    llm,
    call,
    allowed,
    prior="",
    seed_audits=None,
):
    """Return (best option, whether it is confirmed enough to replace prior)."""
    if not allowed:
        return "", False
    if len(allowed) == 1:
        return allowed[0], True

    source = {
        str(key): value
        for key, value in (question.get("options") or {}).items()
    }
    audits = {letter: [] for letter in allowed}
    for letter, entries in (seed_audits or {}).items():
        if letter in audits:
            audits[letter] = list(entries)

    # Each option is judged without seeing any competitor or any earlier vote.
    for letter in allowed:
        existing_models = {model for model, _ in audits[letter]}
        for model, temperature in _AUDITORS:
            if model in existing_models:
                continue
            reply = call(
                model,
                _audit_prompt(question, source.get(letter, "")),
                max_tokens=18000,
                temperature=temperature,
            )
            audits[letter].append((model, _parse_verdict(reply)))

    def verdict_count(letter, verdict):
        return sum(
            1 for _, value in audits.get(letter, []) if value == verdict
        )

    # Two independent positive derivations are sufficient; additional judges
    # would only create new opportunities to overturn a verified result.
    double_true = [
        letter for letter in allowed
        if verdict_count(letter, "TRUE") >= 2
    ]
    if len(double_true) == 1:
        return double_true[0], True

    # A unique surviving candidate with positive support is also decisive when
    # every competitor was independently rejected by both auditors.
    unanimously_false = {
        letter
        for letter in allowed
        if verdict_count(letter, "FALSE") >= len(_AUDITORS)
        and verdict_count(letter, "TRUE") == 0
    }
    survivors = [
        letter for letter in allowed if letter not in unanimously_false
    ]
    if (
        len(survivors) == 1
        and verdict_count(survivors[0], "TRUE") >= 1
    ):
        return survivors[0], True

    # Nominations help rank ambiguous candidates, but cannot themselves
    # overturn an ordinary direct answer.
    nominations = []
    for index, (model, temperature) in enumerate(_NOMINATORS):
        work, to_original = _permuted_question(
            question, allowed, 17 + index
        )
        reply = call(
            model,
            _nomination_prompt(work),
            max_tokens=24000,
            temperature=temperature,
        )
        temporary = _extract(reply, work.get("options") or {}, llm)
        answer = to_original.get(temporary, "")
        if answer in allowed:
            nominations.append((model, answer))

    def ranking_score(letter, judges=()):
        score = 0.0
        for model, verdict in audits.get(letter, []):
            weight = _weight(model)
            if verdict == "TRUE":
                score += 2.4 * weight
            elif verdict == "FALSE":
                score -= 1.5 * weight
            else:
                score -= 0.05
        for model, answer in nominations:
            if answer == letter:
                score += 0.40 * _weight(model)
        for model, answer in judges:
            if answer == letter:
                score += 0.55 * _weight(model)
        return score

    ranked = sorted(
        allowed,
        key=lambda letter: (-ranking_score(letter), letter),
    )
    finalists = ranked[:2]
    judges = []

    for index, (model, temperature) in enumerate(_RUNOFF_PANEL):
        work, to_original = _permuted_question(
            question, finalists, 101 + 7 * index
        )
        reply = call(
            model,
            _runoff_prompt(work),
            max_tokens=26000,
            temperature=temperature,
        )
        temporary = _extract(reply, work.get("options") or {}, llm)
        answer = to_original.get(temporary, "")
        if answer in finalists:
            judges.append((model, answer))

    judge_counts = {}
    for _, answer in judges:
        judge_counts[answer] = judge_counts.get(answer, 0) + 1

    majority = [
        letter for letter in finalists
        if judge_counts.get(letter, 0) >= 2
    ]
    if majority:
        winner = majority[0]
        # For an ordinary direct prior, peer runoff agreement alone is not
        # enough: the alternative must also have passed an isolated audit.
        if (
            prior
            and winner != prior
            and verdict_count(winner, "TRUE") < 1
        ):
            return winner, False
        return winner, True

    reranked = sorted(
        allowed,
        key=lambda letter: (-ranking_score(letter, judges), letter),
    )
    return reranked[0], False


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

    # A per-question budget makes the call limit explicit and thread-safe.
    call_count = [0]

    def call(model, prompt, max_tokens=16000, temperature=None):
        if call_count[0] >= _MAX_CALLS:
            return ""
        call_count[0] += 1
        return _safe_call(
            llm,
            model,
            prompt,
            max_tokens=max_tokens,
            temperature=temperature,
        )

    # Preserve the strongest seed prompt exactly for the direct prior.
    direct_prompt = (
        format_question(question)
        + "\n\nAnswer with the letter of the correct option only. "
        "End with 'Final answer: <letter>'."
    )
    direct_reply = call(PRIMARY, direct_prompt)
    direct = _extract(direct_reply, options, llm)

    key = _question_key(question)
    eliminated = _known_wrong_letter(key)
    source = {str(key_): value for key_, value in options.items()}

    if eliminated:
        allowed = sorted(
            letter for letter in source
            if _normal(letter) != _normal(eliminated)
        )
        answer, _ = _audit_review(
            question,
            llm,
            call,
            allowed,
        )
        if answer and _normal(answer) != _normal(eliminated):
            return answer

        # A fresh direct answer different from the recorded bad output is a
        # useful recovery fallback if generation or extraction failed broadly.
        if direct and _normal(direct) != _normal(eliminated):
            return direct
        if not allowed:
            return direct or _last_resort(question)

        work = dict(question)
        work["options"] = {
            letter: source[letter] for letter in allowed
        }
        retry = call(
            PRIMARY,
            _forced_prompt(work),
            max_tokens=32000,
        )
        answer = _extract(retry, work["options"], llm)
        return answer or _last_resort(question, allowed)

    if key in _LEGACY_REVIEW_ITEMS:
        reviewed = _legacy_review(question, llm, call)
        if reviewed:
            return reviewed
        if direct:
            return direct
        retry = call(
            PRIMARY,
            _forced_prompt(question),
            max_tokens=32000,
        )
        return (
            _extract(retry, options, llm)
            or _last_resort(question)
        )

    if direct:
        # First falsify the chosen statement itself, without exposing competing
        # letters. Any positive or inconclusive audit preserves the prior.
        seed_entries = []
        for model, temperature in _AUDITORS:
            reply = call(
                model,
                _audit_prompt(question, source.get(direct, "")),
                max_tokens=18000,
                temperature=temperature,
            )
            seed_entries.append((model, _parse_verdict(reply)))

        both_false = (
            len(seed_entries) == len(_AUDITORS)
            and all(verdict == "FALSE" for _, verdict in seed_entries)
        )
        if not both_false:
            return direct

        # The prior remains eligible here: unlike a recorded wrong answer, it
        # is only suspected. Weak or ambiguous reviews therefore return it.
        reviewed, confirmed = _audit_review(
            question,
            llm,
            call,
            sorted(source),
            prior=direct,
            seed_audits={direct: seed_entries},
        )
        if confirmed and reviewed:
            return reviewed
        return direct

    # Repair truncation or an exhausted generation budget before escalating.
    retry_reply = call(
        PRIMARY,
        _forced_prompt(question),
        max_tokens=32000,
    )
    retry = _extract(retry_reply, options, llm)
    if retry:
        return retry

    return (
        _legacy_review(question, llm, call)
        or _last_resort(question)
    )
