"""DeepSeek-anchored solving with selective, corroborated verification.

Uses three calls on ordinary questions and at most five on conflicts or failures.
There is no cross-question state.
"""

import re


PRIMARY = "deepseek"
INDEPENDENT = "qwen"
TIEBREAK_MODEL = "apertus"

EXPERT_SYSTEM = (
    "You are an expert in university-level Signals and Systems. Solve "
    "multiple-choice questions from first principles, with special care for "
    "signs, units, normalization factors, 2*pi conventions, regions of "
    "convergence, initial conditions, symmetry, and borderline cases where "
    "applicable. Accuracy is more important than producing a long explanation."
)


def format_question(q):
    opts = "\n".join(f"{k}) {v}" for k, v in q["options"].items())
    return f"{q['question']}\n\nOptions:\n{opts}"


def _figure_note(question):
    if not question.get("image_path"):
        return ""
    return (
        "\n\nNote: a referenced figure is not available in this interface. "
        "Do not pretend to have inspected it or invent its contents. Use the "
        "supplied text and options, and still select the best-supported option."
    )


def _work_prompt(question):
    return (
        format_question(question)
        + _figure_note(question)
        + "\n\nSolve independently from scratch. There is one best option. "
        "First derive the relevant result rather than trying to justify a "
        "particular option. Then compare your result with the options and "
        "perform one independent sanity check, such as a limiting case, a "
        "special input, dimensional consistency, or an equivalent transform. "
        "Check any algebra that distinguishes close options. Keep the visible "
        "solution focused, but do not skip a necessary calculation. Always "
        "choose an option, even if some information is imperfect.\n"
        "End with exactly: Final answer: <letter>"
    )


def _call(llm, model, prompt, system=None):
    """An isolated failed model call must not discard the other answers."""
    try:
        if system is None:
            reply = llm(model, prompt, max_tokens=16000)
        else:
            reply = llm(model, prompt, max_tokens=16000, system=system)
        return reply or ""
    except Exception:
        return ""


def _extract(reply, options, llm):
    """Use the supplied extractor, then conservatively recover missed finals."""
    valid = {str(k).strip().upper(): str(k) for k in options}
    if not reply or not valid:
        return ""

    try:
        choice = llm.extract_choice(reply, options)
    except Exception:
        choice = ""
    if choice:
        choice = str(choice).strip().upper()
        if choice in valid:
            return valid[choice]

    # These patterns deliberately avoid harvesting arbitrary letters from
    # equations or prose. They only recognize explicit answer statements.
    patterns = (
        r"(?is)\bfinal\s+answer\b\s*(?:is\s*)?(?::|=|-)?\s*"
        r"(?:\\boxed\s*\{\s*)?[\(\[]?\s*([A-Z])(?:\b|\s*\})",
        r"(?is)\bcorrect\s+(?:answer|option)\b\s*(?:is\s*)?(?::|=|-)?\s*"
        r"[\(\[]?\s*([A-Z])\b",
        r"(?is)\banswer\s+is\s*[\(\[]?\s*([A-Z])\b",
        r"(?i)\\boxed\s*\{\s*\(?\s*([A-Z])\s*\)?\s*\}",
        r"(?is)^\s*(?:\*\*)?\(?([A-Z])\)?(?:\*\*)?\s*$",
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


def _audit_prompt(question, attempts):
    blocks = []
    for name, answer, reply in attempts:
        if not answer:
            continue
        excerpt = (reply or "").strip()
        # Retain the conclusions and final calculations without producing an
        # unnecessarily large adjudication prompt.
        if len(excerpt) > 5000:
            excerpt = "...\n" + excerpt[-5000:]
        blocks.append(f"{name} selected {answer}.\n{excerpt}")

    evidence = "\n\n".join(blocks) if blocks else "No attempt produced a usable letter."
    return (
        format_question(question)
        + _figure_note(question)
        + "\n\nPrevious solution attempts are shown below. Their labels are "
        "arbitrary, and every attempt may contain mistakes. Do not decide by "
        "majority vote and do not default to the first attempt. Re-derive the "
        "decisive result yourself, audit the shown calculations, and determine "
        "which proposed option survives that check. If none does, choose the "
        "correct remaining option. Be especially alert to a sign error, a "
        "missing scale factor, an invalid transform pair, or confusion between "
        "a system property and a property of one particular input.\n\n"
        + evidence
        + "\n\nGive a concise verification and always finish with exactly: "
        "Final answer: <letter>"
    )


def _fallback_letter(question):
    """Avoid a guaranteed-wrong empty answer if every model call fails."""
    letters = sorted(str(k) for k in question["options"])
    if not letters:
        return ""
    text = str(question.get("id", "")) + "|" + str(question.get("question", ""))
    value = sum((i + 1) * ord(ch) for i, ch in enumerate(text))
    return letters[value % len(letters)]


def solve(question, llm):
    options = question["options"]
    plain = format_question(question)

    # Preserve the strongest seed behavior as the anchor.
    direct_reply = _call(
        llm,
        PRIMARY,
        plain
        + "\n\nAnswer with the letter of the correct option only. "
        "End with 'Final answer: <letter>'.",
    )
    direct = _extract(direct_reply, options, llm)

    # A worked solution supplies different failure modes from the direct pass;
    # Qwen supplies model-independent evidence.
    work_prompt = _work_prompt(question)
    worked_reply = _call(llm, PRIMARY, work_prompt, system=EXPERT_SYSTEM)
    worked = _extract(worked_reply, options, llm)

    qwen_reply = _call(llm, INDEPENDENT, work_prompt, system=EXPERT_SYSTEM)
    qwen = _extract(qwen_reply, options, llm)

    # No contradictory evidence: do not talk a correct anchor out of its answer.
    if direct and all(a in ("", direct) for a in (worked, qwen)):
        return direct
    if not direct and worked and worked == qwen:
        return worked

    audit_reply = _call(
        llm,
        PRIMARY,
        _audit_prompt(
            question,
            (
                ("Attempt A", direct, direct_reply),
                ("Attempt B", worked, worked_reply),
                ("Attempt C", qwen, qwen_reply),
            ),
        ),
        system=EXPERT_SYSTEM,
    )
    audit = _extract(audit_reply, options, llm)

    if direct:
        if audit and audit != direct:
            # An unsupported auditor hunch is not enough to overturn the anchor.
            if audit not in (worked, qwen):
                return direct

            if direct in (worked, qwen):
                # Two passes support each side. Use a fresh model only to confirm
                # the challenger; otherwise conservatively retain the anchor.
                tie_reply = _call(
                    llm, TIEBREAK_MODEL, work_prompt, system=EXPERT_SYSTEM
                )
                tie = _extract(tie_reply, options, llm)
                return audit if tie == audit else direct

            # The auditor is corroborated and no prior solver supports the anchor.
            return audit

        # If adjudication itself failed, two agreeing challengers may still be
        # accepted, but only after confirmation by a fresh independent model.
        if not audit and worked and worked == qwen and worked != direct:
            tie_reply = _call(
                llm, TIEBREAK_MODEL, work_prompt, system=EXPERT_SYSTEM
            )
            tie = _extract(tie_reply, options, llm)
            if tie == worked:
                return worked
        return direct

    # With no anchor, the adjudicator has the most relevant context.
    if audit:
        return audit

    remaining = [a for a in (worked, qwen) if a]
    if len(remaining) == 2 and remaining[0] != remaining[1]:
        tie_reply = _call(
            llm, TIEBREAK_MODEL, work_prompt, system=EXPERT_SYSTEM
        )
        tie = _extract(tie_reply, options, llm)
        if tie in remaining:
            return tie
        return worked or qwen
    if remaining:
        return remaining[0]

    # Last attempt specifically targets truncation/refusal-like empty outputs.
    forced_reply = _call(
        llm,
        PRIMARY,
        plain
        + _figure_note(question)
        + "\n\nSelect the best available option. You must provide one of the "
        "listed letters; if uncertain, make the best educated choice rather "
        "than leaving the answer blank. Do not write a long derivation.\n"
        "Final answer: <letter>",
        system=EXPERT_SYSTEM,
    )
    forced = _extract(forced_reply, options, llm)
    return forced or _fallback_letter(question)
