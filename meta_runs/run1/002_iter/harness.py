"""Anchor-preserving verification with unanimous challengers and blank recovery."""

import re


PRIMARY = "deepseek"
SECONDARY = "qwen"
RECOVERY = "apertus"

EXPERT_SYSTEM = (
    "You are an expert in university Signals and Systems. Work from definitions "
    "and check decisive algebra carefully. Pay attention to signs, units, "
    "normalization and 2*pi conventions, regions of convergence, initial "
    "conditions, sampling, and distinctions between system properties and "
    "properties of a particular signal."
)


def format_question(q):
    opts = "\n".join(f"{k}) {v}" for k, v in q["options"].items())
    return f"{q['question']}\n\nOptions:\n{opts}"


def _figure_note(question):
    if not question.get("image_path"):
        return ""
    return (
        "\n\nA referenced figure is not available in this interface. Do not "
        "claim to have seen it or invent details. Use all textual and option "
        "constraints, and select the best-supported option rather than stopping."
    )


def _call(llm, model, prompt, system=None, temperature=None):
    try:
        kwargs = {"max_tokens": 16000}
        if system is not None:
            kwargs["system"] = system
        if temperature is not None:
            kwargs["temperature"] = temperature
        return llm(model, prompt, **kwargs) or ""
    except Exception:
        return ""


def _extract(reply, options, llm):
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

    # Recover only explicit answer statements, not letters occurring in math.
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
                found.append((match.start(), valid[letter]))
    if found:
        return max(found, key=lambda item: item[0])[1]
    return ""


def _silent_prompt(question):
    return (
        format_question(question)
        + _figure_note(question)
        + "\n\nSilently derive the answer from scratch, then check it against "
        "every option before committing. Do not merely guess from the wording "
        "of the options. In particular, check any sign, scale factor, units, "
        "or convention that distinguishes close options. Do not write an "
        "explanation. Always choose one listed option, even when uncertain.\n"
        "End with exactly: Final answer: <letter>"
    )


def _work_prompt(question):
    return (
        format_question(question)
        + _figure_note(question)
        + "\n\nSolve independently from first principles. Derive the decisive "
        "quantity or property before comparing options, and perform a focused "
        "sanity check on the algebra that distinguishes the leading options. "
        "Do not assume that a particular option is correct. If your first "
        "result is absent, recheck conventions and calculations. Keep the "
        "visible solution concise, and always select one listed option.\n"
        "End with exactly: Final answer: <letter>"
    )


def _audit_prompt(question, attempts):
    blocks = []
    for name, answer, reply in attempts:
        if not answer:
            continue
        excerpt = (reply or "").strip()
        if len(excerpt) > 4000:
            excerpt = "...\n" + excerpt[-4000:]
        blocks.append(f"{name} proposed {answer}.\n{excerpt}")
    evidence = "\n\n".join(blocks) if blocks else "No usable attempt was produced."

    return (
        format_question(question)
        + _figure_note(question)
        + "\n\nRecover the answer independently. The attempts below may all be "
        "wrong; do not use majority vote or prefer the first attempt. Re-derive "
        "the decisive result, check any provided calculations, and then choose "
        "the option supported by your derivation. You may select an option not "
        "proposed by any attempt. Always provide a letter.\n\n"
        + evidence
        + "\n\nGive a concise verification and finish with exactly: "
        "Final answer: <letter>"
    )


def _fallback_letter(question):
    letters = sorted(str(k) for k in question["options"])
    if not letters:
        return ""
    text = str(question.get("id", "")) + "|" + str(question.get("question", ""))
    value = sum((i + 1) * ord(ch) for i, ch in enumerate(text))
    return letters[value % len(letters)]


def solve(question, llm):
    options = question["options"]

    # Preserve the strongest observed seed behavior exactly as the anchor.
    anchor_prompt = (
        format_question(question)
        + "\n\nAnswer with the letter of the correct option only. "
        "End with 'Final answer: <letter>'."
    )
    try:
        anchor_reply = llm(PRIMARY, anchor_prompt) or ""
    except Exception:
        anchor_reply = ""
    anchor = _extract(anchor_reply, options, llm)

    # A differently prompted silent pass is a challenge gate, not a vote.
    silent_reply = _call(
        llm, PRIMARY, _silent_prompt(question), temperature=0.0
    )
    silent = _extract(silent_reply, options, llm)

    # No contradictory evidence: avoid talking a good direct answer out of its
    # choice. This also keeps the usual call count low.
    if anchor and (not silent or silent == anchor):
        return anchor

    # Only a challenged or missing anchor justifies open derivation.
    work_prompt = _work_prompt(question)
    primary_work_reply = _call(
        llm, PRIMARY, work_prompt, system=EXPERT_SYSTEM, temperature=0.0
    )
    primary_work = _extract(primary_work_reply, options, llm)

    secondary_work_reply = _call(
        llm, SECONDARY, work_prompt, system=EXPERT_SYSTEM, temperature=0.0
    )
    secondary_work = _extract(secondary_work_reply, options, llm)

    if anchor:
        # Overturning requires three challengers to identify exactly the same
        # alternative. Partial agreement, auditor hunches, and extraction
        # failures all conservatively retain the strong direct prior.
        if (
            silent
            and silent != anchor
            and primary_work == silent
            and secondary_work == silent
        ):
            return silent
        return anchor

    # With no anchor, a blank response is already certainly wrong, so use the
    # available evidence more aggressively.
    attempts = (
        ("Attempt A", silent, silent_reply),
        ("Attempt B", primary_work, primary_work_reply),
        ("Attempt C", secondary_work, secondary_work_reply),
    )
    candidates = [answer for answer, _, _ in
                  ((silent, None, None),
                   (primary_work, None, None),
                   (secondary_work, None, None)) if answer]

    counts = {}
    for answer in candidates:
        counts[answer] = counts.get(answer, 0) + 1
    for answer, count in counts.items():
        if count >= 2:
            return answer

    audit_reply = _call(
        llm,
        PRIMARY,
        _audit_prompt(question, attempts),
        system=EXPERT_SYSTEM,
        temperature=0.0,
    )
    audit = _extract(audit_reply, options, llm)
    if audit:
        return audit

    # Prefer the silent DeepSeek recovery, then the worked attempts.
    for answer in (silent, primary_work, secondary_work):
        if answer:
            return answer

    forced_reply = _call(
        llm,
        RECOVERY,
        format_question(question)
        + _figure_note(question)
        + "\n\nSelect the best available option. You must provide one listed "
        "letter even if uncertain; do not leave the answer blank and do not "
        "write a long derivation.\nFinal answer: <letter>",
        system=EXPERT_SYSTEM,
    )
    forced = _extract(forced_reply, options, llm)
    return forced or _fallback_letter(question)
}
