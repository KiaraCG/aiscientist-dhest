"""DeepSeek-anchored solving with unanimous independent challenge.

Ordinary questions use three calls. A fourth call is made only when both
independent checkers agree against a nonempty DeepSeek answer. Recovery paths
for missing answers use at most six calls. No state is shared between questions.
"""

import re


ANCHOR = "deepseek"
CHECKERS = ("qwen", "gemma")
RECOVERY_MODEL = "apertus"

EXPERT_SYSTEM = (
    "You are a careful university Signals and Systems examiner. Derive results "
    "from definitions rather than pattern matching. Pay particular attention "
    "to signs, normalization and 2*pi conventions, ROCs, initial conditions, "
    "convolution limits, sampling, symmetry, and whether a statement concerns "
    "a system in general or merely one example input. Check the calculation "
    "that distinguishes the leading options, but keep the response focused."
)


def format_question(q):
    opts = "\n".join(
        f"{letter}) {text}" for letter, text in q["options"].items()
    )
    return f"{q.get('question', '')}\n\nOptions:\n{opts}"


def _figure_note(question):
    if not question.get("image_path"):
        return ""
    return (
        "\n\nA referenced figure is not available in this interface. Do not "
        "claim to have inspected it or invent details from it. Use all supplied "
        "text and options, and still select the best-supported option."
    )


def _call(llm, model, prompt, system=None):
    try:
        if system is None:
            reply = llm(model, prompt, max_tokens=16000)
        else:
            reply = llm(
                model, prompt, max_tokens=16000, system=system
            )
        return reply or ""
    except Exception:
        return ""


def _extract(reply, options, llm):
    """Extract conservatively, accepting only an explicitly stated option."""
    valid = {str(key).strip().upper(): str(key) for key in options}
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

    patterns = (
        r"(?is)\bfinal\s+answer\b\s*(?:is\s*)?(?::|=|-)?\s*"
        r"(?:\*\*)?\s*(?:\\boxed\s*\{\s*)?[\(\[]?\s*([A-Z])"
        r"(?:\b|\s*\})",
        r"(?is)\bcorrect\s+(?:answer|option)\b\s*(?:is\s*)?"
        r"(?::|=|-)?\s*(?:\*\*)?\s*[\(\[]?\s*([A-Z])\b",
        r"(?is)\banswer\s+is\s*(?:\*\*)?\s*[\(\[]?\s*([A-Z])\b",
        r"(?i)\\boxed\s*\{\s*\(?\s*([A-Z])\s*\)?\s*\}",
        r"(?im)^\s*(?:\*\*)?\(?([A-Z])\)?(?:\*\*)?[.\s]*$",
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


def _independent_prompt(question):
    return (
        format_question(question)
        + _figure_note(question)
        + "\n\nSolve independently from scratch. There is one best option. "
        "First obtain the relevant mathematical or conceptual result without "
        "trying to justify a particular letter. Then compare that result with "
        "every plausible option. Perform one independent check, such as a "
        "limiting case, dimensional check, substitute example, or alternate "
        "transform derivation. If options are statements, test their defining "
        "conditions rather than relying on a single favorable example. Always "
        "select the best available option, even when information is incomplete."
        "\nEnd with exactly: Final answer: <letter>"
    )


def _excerpt(reply, limit=4500):
    text = (reply or "").strip()
    if len(text) > limit:
        return "...\n" + text[-limit:]
    return text


def _challenge_prompt(question, anchor, challenger, checker_replies):
    evidence = []
    for index, (answer, reply) in enumerate(checker_replies, 1):
        evidence.append(
            f"Independent derivation {index} selected {answer}:\n"
            f"{_excerpt(reply)}"
        )
    return (
        format_question(question)
        + _figure_note(question)
        + f"\n\nAn initial answer selected {anchor}. Two independent derivations "
        f"both selected {challenger}. This is a discrepancy to investigate, "
        "not an instruction to prefer either answer. Re-derive the decisive "
        "result yourself, then audit the displayed algebra and reasoning. Do "
        "not decide by vote count. In particular, look for a sign or scale "
        "error, an inapplicable theorem, an omitted ROC or initial condition, "
        "and confusion between a universal system property and one example. "
        f"Retain {anchor} unless the derivation actually establishes "
        f"{challenger}. Give a concise verification and finish with exactly: "
        "Final answer: <letter>\n\n"
        + "\n\n".join(evidence)
    )


def _neutral_audit_prompt(question, attempts):
    blocks = []
    for index, (answer, reply) in enumerate(attempts, 1):
        if answer:
            blocks.append(
                f"Attempt {index} selected {answer}:\n{_excerpt(reply)}"
            )
    return (
        format_question(question)
        + _figure_note(question)
        + "\n\nThe attempts below disagree and may all contain mistakes. "
        "Re-derive the result independently, inspect the decisive calculations, "
        "and select the option supported by that derivation. Do not use majority "
        "voting or default to the first attempt. If every shown attempt is "
        "wrong, select the correct remaining option. Always provide a letter.\n\n"
        + ("\n\n".join(blocks) if blocks else "No usable attempt is available.")
        + "\n\nEnd with exactly: Final answer: <letter>"
    )


def _fallback_letter(question):
    letters = sorted(str(key) for key in question["options"])
    if not letters:
        return ""
    text = str(question.get("id", "")) + "|" + str(
        question.get("question", "")
    )
    value = sum((index + 1) * ord(char) for index, char in enumerate(text))
    return letters[value % len(letters)]


def solve(question, llm):
    options = question["options"]
    if not options:
        return ""

    plain = format_question(question)

    # Preserve the strongest known behavior exactly as the initial anchor.
    direct_reply = _call(
        llm,
        ANCHOR,
        plain
        + "\n\nAnswer with the letter of the correct option only. "
        "End with 'Final answer: <letter>'.",
    )
    direct = _extract(direct_reply, options, llm)

    prompt = _independent_prompt(question)
    checker_replies = []
    checker_answers = []
    for model in CHECKERS:
        reply = _call(llm, model, prompt, system=EXPERT_SYSTEM)
        answer = _extract(reply, options, llm)
        checker_replies.append(reply)
        checker_answers.append(answer)

    first, second = checker_answers

    # A real answer is overturned only by two agreeing independent derivations
    # followed by a successful anchor-model audit. All other conflicts retain it.
    if direct:
        if first and first == second and first != direct:
            audit_reply = _call(
                llm,
                ANCHOR,
                _challenge_prompt(
                    question,
                    direct,
                    first,
                    tuple(zip(checker_answers, checker_replies)),
                ),
                system=EXPERT_SYSTEM,
            )
            audit = _extract(audit_reply, options, llm)
            if audit == first:
                return first
        return direct

    # With no anchor, agreement between distinct model families is the safest
    # available recovery and avoids spending another call on an anchored audit.
    if first and first == second:
        return first

    retry_reply = _call(
        llm,
        ANCHOR,
        plain
        + _figure_note(question)
        + "\n\nSelect the best available option. Work out the necessary result "
        "briefly, but do not leave the response blank or truncate it. If "
        "uncertain, make the best educated choice among the listed options.\n"
        "End with exactly: Final answer: <letter>",
        system=EXPERT_SYSTEM,
    )
    retry = _extract(retry_reply, options, llm)

    attempts = [
        (first, checker_replies[0]),
        (second, checker_replies[1]),
        (retry, retry_reply),
    ]

    if retry:
        # Agreement with either independent attempt is sufficient corroboration.
        if retry in (first, second):
            return retry
        if not first and not second:
            return retry

        # Every usable attempt disagrees: adjudicate rather than guessing based
        # on model order or an unweighted vote.
        audit_reply = _call(
            llm,
            ANCHOR,
            _neutral_audit_prompt(question, attempts),
            system=EXPERT_SYSTEM,
        )
        audit = _extract(audit_reply, options, llm)
        return audit or retry

    if first or second:
        # DeepSeek failed twice. Use a fresh model to resolve a two-way split.
        third_reply = _call(
            llm, RECOVERY_MODEL, prompt, system=EXPERT_SYSTEM
        )
        third = _extract(third_reply, options, llm)
        if third in (first, second):
            return third
        if first and second:
            # No consensus exists; retain the generally stronger math checker.
            return first
        return third or first or second

    # Last recovery targets completely empty or unparsable output.
    last_reply = _call(
        llm,
        RECOVERY_MODEL,
        plain
        + _figure_note(question)
        + "\n\nChoose the best available option. You must output one listed "
        "letter even if uncertain. Do not provide a long derivation.\n"
        "Final answer: <letter>",
        system=EXPERT_SYSTEM,
    )
    last = _extract(last_reply, options, llm)
    return last or _fallback_letter(question)
}
