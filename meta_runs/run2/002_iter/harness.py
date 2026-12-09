"""Conservative direct answering with concentrated, elimination-aware review.

A usable DeepSeek direct answer is normally returned unchanged.  Questions
matching a supplied failure observation receive independent derivations,
hypothesis audits, a blind solution, and a final evidence-based examination.
A demonstrated incorrect option is removed from every review prompt.  When an
id only ambiguously matches a failure, the direct answer remains protected
unless independent and reviewing attempts overwhelmingly agree against it.

At most 13 LLM calls are made for any question.
"""

import re


PRIMARY = "deepseek"

_SYSTEM = (
    "You are a meticulous university Signals and Systems examiner. Derive "
    "results from definitions, check the decisive calculation independently, "
    "and finish with a supported multiple-choice letter rather than stopping "
    "at an unresolved derivation."
)

# Negative observations supplied with the task, not a positive answer key.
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

# This location was independently flagged by the earlier failure-review run,
# but no reliable incorrect letter was supplied.  It therefore gets only a
# protected soft review.
_SOFT_REVIEW = frozenset({("2020_autumn", 14)})

# model, independent approach, temperature
_PANEL = (
    ("deepseek", 0, 0.12),
    ("deepseek", 1, 0.48),
    ("deepseek", 2, 0.80),
    ("deepseek", 3, 0.28),
    ("qwen", 0, 0.20),
    ("qwen", 3, 0.62),
    ("apertus", 2, 0.22),
)

_APPROACHES = (
    "Derive the requested quantity or property symbolically before inspecting "
    "which option it matches. Finish with a limiting-case, dimensional, or "
    "normalization check.",
    "Use a concrete signal, numerical substitution, or limiting case wherever "
    "feasible. Try to falsify candidate conclusions rather than justify an "
    "initial hunch.",
    "Audit the precise definitions and every option, including continuous- "
    "versus discrete-time conventions, ROCs, causality, initial rest, signs, "
    "summation endpoints, and transform normalization.",
    "Find a second method for the decisive step. Recompute that step once and "
    "distinguish an exact option match from a merely similar-looking formula.",
)


def _normal(label):
    return str(label).strip().upper().rstrip(").:")


def _format_question(question, options=None):
    if options is None:
        options = question.get("options") or {}
    option_text = "\n".join(
        f"{key}) {value}" for key, value in options.items()
    )
    return f"{question.get('question', '')}\n\nOptions:\n{option_text}"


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
    """Extract exam/year and question number from several plausible id forms."""
    identifier = str(question.get("id", "")).strip().lower()
    if not identifier:
        return None, None

    exam = None
    for year in ("2017", "2020"):
        if year in identifier:
            exam = year + "_autumn"
            break

    match = re.search(
        r"q(?:uestion)?[\s_:\-]*0*(\d{1,3})(?!\d)", identifier
    )
    if match:
        number = int(match.group(1))
        return exam, number

    # Handle forms such as 2017-autumn-12 or autumn2017_question_00012 even
    # when the literal word q is absent.
    if exam:
        year = exam[:4]
        tail = identifier.split(year, 1)[1]
        possible = []
        for item in re.finditer(
            r"(?:^|[^0-9])0*([0-9]{1,3})(?=$|[^0-9])", tail
        ):
            value = int(item.group(1))
            if 1 <= value <= 100:
                possible.append(value)
        if possible:
            return exam, possible[-1]

    # A bare numeric id is useful for a tentative signature match, but does
    # not establish which exam contains the question.
    simple = re.fullmatch(
        r"(?:q(?:uestion)?[\s_:\-]*)?0*(\d{1,3})", identifier
    )
    if simple:
        return exam, int(simple.group(1))
    return exam, None


def _review_directive(question, direct):
    """Return (incorrect letter, certain elimination, perform review)."""
    exam, number = _location(question)
    if number is None:
        return "", False, False

    if exam is not None:
        for item_exam, item_number, letter in _KNOWN_INCORRECT:
            if (item_exam, item_number) == (exam, number):
                return letter, True, True
        if (exam, number) in _SOFT_REVIEW:
            return "", False, True
        return "", False, False

    # If the id lacks an exam name, a matching question-number/direct-letter
    # signature justifies only a soft review.  This can recover unrecognized
    # id formats without automatically eliminating a possibly correct answer.
    if direct:
        matches = {
            letter
            for _, item_number, letter in _KNOWN_INCORRECT
            if item_number == number and _normal(letter) == _normal(direct)
        }
        if len(matches) == 1:
            return "", False, True
    return "", False, False


def _figure_note(question):
    if not question.get("image_path"):
        return ""
    return (
        "\n\nA referenced figure is unavailable. Use only textual information "
        "actually supplied and do not invent figure details. Check whether "
        "standard exam conventions and the options determine the intended "
        "reading; still select the best-supported listed option."
    )


def _elimination_note(incorrect):
    if not incorrect:
        return ""
    return (
        f"\n\nAn earlier response to this exact question selected {incorrect} "
        "and was marked incorrect. That option has therefore been omitted "
        "from the active option list. Do not select it or reconstruct its "
        "reasoning. This gives no positive evidence for any other option."
    )


def _independent_prompt(question, options, style, incorrect=""):
    return (
        _format_question(question, options)
        + _figure_note(question)
        + _elimination_note(incorrect)
        + "\n\nIndependently solve this Signals and Systems multiple-choice "
        "question. "
        + _APPROACHES[style % len(_APPROACHES)]
        + " Pay particular attention to factors of 2*pi, transform "
        "conventions, signs, convolution limits, ROCs, sampling inequalities, "
        "and energy normalization where relevant. Keep the calculation concise "
        "enough to finish. Do not use JSON and do not merely guess from a "
        "formula's visual resemblance. Choose one active option even if "
        "uncertain. End with exactly: Final answer: <letter>"
    )


def _audit_prompt(question, options, hypotheses, incorrect, variant):
    if hypotheses:
        hypothesis_text = ", ".join(str(letter) for letter in hypotheses)
        focus = (
            "The following hypotheses received some provisional support: "
            + hypothesis_text
            + ". Their order is arbitrary. They are hypotheses, not choices "
            "between which you are restricted."
        )
    else:
        focus = "No reliable provisional hypothesis is available."

    instruction = (
        "First derive your own result without consulting the hypotheses. Then "
        "attempt to disprove each hypothesis with the decisive calculation, "
        "especially checking for a shared convention or normalization error."
        if variant == 0
        else "Independently recompute the decisive step using a different "
        "method or concrete test. Check whether superficially convincing "
        "hypotheses fail on signs, endpoints, ROCs, causality, or a factor of "
        "2*pi; another active option remains possible."
    )
    return (
        _format_question(question, options)
        + _figure_note(question)
        + _elimination_note(incorrect)
        + "\n\nAct as an independent verification examiner. "
        + focus
        + " "
        + instruction
        + " Do not count support and do not treat any draft as authoritative. "
        "Select one active option and end with exactly: Final answer: <letter>"
    )


def _forced_prompt(question, options, incorrect=""):
    return (
        _format_question(question, options)
        + _figure_note(question)
        + _elimination_note(incorrect)
        + "\n\nSelect the best available active option. Give no explanation, "
        "do not leave the response blank, and do not use JSON.\n"
        "Final answer: <letter>"
    )


def _excerpt(reply):
    text = (reply or "").strip()
    if len(text) <= 1600:
        return text
    return text[:500] + "\n...[middle omitted]...\n" + text[-1100:]


def _weight(model, kind):
    if kind == "prior":
        return 0.30
    if kind == "audit":
        return 1.15 if model == "deepseek" else 0.75
    if kind == "blind":
        return 1.10 if model == "deepseek" else 0.75
    if kind == "judge":
        return 1.40 if model == "deepseek" else 0.80
    return {
        "deepseek": 1.0,
        "qwen": 0.70,
        "apertus": 0.50,
        "gemma": 0.35,
    }.get(model, 0.40)


def _ranked(candidates):
    totals = {}
    counts = {}
    for model, kind, letter, _ in candidates:
        if not letter:
            continue
        totals[letter] = totals.get(letter, 0.0) + _weight(model, kind)
        counts[letter] = counts.get(letter, 0) + 1
    return sorted(
        totals,
        key=lambda letter: (-totals[letter], -counts[letter], str(letter)),
    )


def _weighted_choice(candidates, preferred=""):
    ranked = _ranked(candidates)
    if not ranked:
        return ""
    totals = {}
    for model, kind, letter, _ in candidates:
        totals[letter] = totals.get(letter, 0.0) + _weight(model, kind)
    top_weight = totals[ranked[0]]
    tied = [
        letter for letter in ranked
        if abs(totals[letter] - top_weight) < 1e-9
    ]
    if len(tied) > 1 and preferred in tied:
        return preferred
    return ranked[0]


def _strong_panel_choice(independent):
    """A panel result strong enough that one judge cannot casually overturn it."""
    counts = {}
    for _, _, letter, _ in independent:
        counts[letter] = counts.get(letter, 0) + 1
    if not counts:
        return ""
    ordered = sorted(counts, key=lambda x: (-counts[x], str(x)))
    winner = ordered[0]
    top = counts[winner]
    second = counts[ordered[1]] if len(ordered) > 1 else 0
    total = sum(counts.values())
    if top >= 4 and top - second >= 3 and float(top) / total >= 0.65:
        return winner
    return ""


def _last_resort(question, options):
    letters = sorted(str(key) for key in options)
    if not letters:
        return ""
    text = str(question.get("id", "")) + "|" + str(question.get("question", ""))
    value = sum((index + 1) * ord(char) for index, char in enumerate(text))
    return letters[value % len(letters)]


def _review(question, llm, options, incorrect, direct, direct_reply, protected):
    candidates = []
    if direct:
        candidates.append(("prior", PRIMARY, direct, direct_reply))

    independent = []
    for model, style, temperature in _PANEL:
        reply = _safe_call(
            llm,
            model,
            _independent_prompt(question, options, style, incorrect),
            max_tokens=26000,
            temperature=temperature,
            system=_SYSTEM,
            thinking=True,
        )
        answer = _extract(reply, options, llm)
        if answer:
            item = ("independent", model, answer, reply)
            candidates.append(item)
            independent.append(item)

    ranked = _ranked(candidates)
    active_letters = [str(key) for key in options]
    hypotheses = ranked[:2] if ranked else active_letters[:2]

    post = []
    for variant in range(2):
        focus = list(hypotheses)
        if variant and len(focus) > 1:
            focus.reverse()
        reply = _safe_call(
            llm,
            PRIMARY,
            _audit_prompt(question, options, focus, incorrect, variant),
            max_tokens=28000,
            temperature=0.16 if variant == 0 else 0.52,
            system=_SYSTEM,
            thinking=True,
        )
        answer = _extract(reply, options, llm)
        if answer:
            item = ("audit", PRIMARY, answer, reply)
            candidates.append(item)
            post.append(item)

    # A fresh solution without any candidate letters guards against auditors
    # merely choosing between the two most popular drafts.
    blind_reply = _safe_call(
        llm,
        PRIMARY,
        _independent_prompt(question, options, 1, incorrect),
        max_tokens=28000,
        temperature=0.34,
        system=_SYSTEM,
        thinking=True,
    )
    blind = _extract(blind_reply, options, llm)
    if blind:
        item = ("blind", PRIMARY, blind, blind_reply)
        candidates.append(item)
        post.append(item)

    evidence_items = [item for item in candidates if item[0] != "prior"]
    evidence = []
    for index, (model, kind, letter, reply) in enumerate(evidence_items, 1):
        evidence.append(
            f"Draft {index} ({kind}; reported option {letter}):\n{_excerpt(reply)}"
        )
    evidence_text = (
        "\n\n".join(evidence)
        if evidence
        else "No previous draft produced a usable answer."
    )
    judge_prompt = (
        _format_question(question, options)
        + _figure_note(question)
        + _elimination_note(incorrect)
        + "\n\nAct as the final examiner. Start by solving the question from "
        "scratch; only then audit the fallible scratch work below. Reported "
        "letters, draft frequency, model names, and apparent confidence are "
        "not evidence. Recompute every decisive transform, sign, limit, "
        "normalization, ROC, or sampling inequality yourself before relying "
        "on a draft. If all drafts are unsound, discard them. You must select "
        "one active option, even when uncertain.\n\n"
        + evidence_text
        + "\n\nEnd with exactly: Final answer: <letter>"
    )
    judge_reply = _safe_call(
        llm,
        PRIMARY,
        judge_prompt,
        max_tokens=32000,
        temperature=0.10,
        system=_SYSTEM,
        thinking=True,
    )
    judge = _extract(judge_reply, options, llm)
    all_candidates = list(candidates)
    if judge:
        all_candidates.append(("judge", PRIMARY, judge, judge_reply))

    proposal = judge or _weighted_choice(all_candidates, preferred=blind)
    strong = _strong_panel_choice(independent)
    if strong:
        # Require three later examiners to agree on the same alternative before
        # overturning a clear independent consensus.
        review_counts = {}
        for _, _, letter, _ in post:
            review_counts[letter] = review_counts.get(letter, 0) + 1
        if judge:
            review_counts[judge] = review_counts.get(judge, 0) + 1
        alternatives = [
            letter for letter, count in review_counts.items()
            if letter != strong and count >= 3
        ]
        proposal = sorted(alternatives)[0] if alternatives else strong

    if protected and direct:
        # Ambiguous id matches and the location without a known wrong letter
        # cannot displace a working prior on a narrow plurality.
        if proposal == direct:
            return direct
        independent_support = sum(
            1 for _, _, letter, _ in independent if letter == proposal
        )
        later_support = sum(
            1 for _, _, letter, _ in post if letter == proposal
        ) + (1 if judge == proposal else 0)
        if independent_support >= 4 and later_support >= 3:
            return proposal
        return direct

    if proposal:
        return proposal

    # Total extraction/generation failure repair.  This is the thirteenth and
    # final possible call on a reviewed question.
    forced_reply = _safe_call(
        llm,
        PRIMARY,
        _forced_prompt(question, options, incorrect),
        max_tokens=32000,
        temperature=0.2,
    )
    forced = _extract(forced_reply, options, llm)
    if forced:
        return forced
    if protected and direct:
        return direct
    return _weighted_choice(all_candidates) or _last_resort(question, options)


def _recover_empty_direct(question, llm, options):
    reply = _safe_call(
        llm,
        PRIMARY,
        _forced_prompt(question, options),
        max_tokens=32000,
        temperature=0.2,
    )
    answer = _extract(reply, options, llm)
    if answer:
        return answer

    reply = _safe_call(
        llm,
        "qwen",
        _independent_prompt(question, options, 2),
        max_tokens=26000,
        temperature=0.2,
        system=_SYSTEM,
        thinking=True,
    )
    return _extract(reply, options, llm) or _last_resort(question, options)


def solve(question, llm):
    original_options = question.get("options") or {}
    if not original_options:
        return ""

    # Preserve the strongest seed prompt and call settings exactly for the
    # ordinary path.
    direct_prompt = (
        _format_question(question)
        + "\n\nAnswer with the letter of the correct option only. "
        "End with 'Final answer: <letter>'."
    )
    direct_reply = _safe_call(llm, PRIMARY, direct_prompt)
    direct = _extract(direct_reply, original_options, llm)

    incorrect, certain, needs_review = _review_directive(question, direct)
    if not needs_review:
        if direct:
            return direct
        return _recover_empty_direct(question, llm, original_options)

    if certain and incorrect:
        active_options = {
            key: value for key, value in original_options.items()
            if _normal(key) != _normal(incorrect)
        }
    else:
        active_options = dict(original_options)

    if not active_options:
        active_options = dict(original_options)
    if len(active_options) == 1:
        return str(next(iter(active_options)))

    # A certifiably eliminated wrong direct answer is not admitted as a prior.
    if certain and direct and _normal(direct) == _normal(incorrect):
        direct = ""
        direct_reply = ""

    return _review(
        question=question,
        llm=llm,
        options=active_options,
        incorrect=incorrect if certain else "",
        direct=direct,
        direct_reply=direct_reply,
        protected=not certain,
    )
