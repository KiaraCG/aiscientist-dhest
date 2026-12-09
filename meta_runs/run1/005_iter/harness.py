"""DeepSeek-direct harness with escalation only for missing answers.

The direct DeepSeek response is authoritative whenever it yields an option.
Additional models are used solely to repair empty or unextractable responses.
"""

import re


PRIMARY = "deepseek"
FALLBACK_MODELS = ("qwen", "apertus", "gemma")


def format_question(q):
    opts = "\n".join(f"{k}) {v}" for k, v in q["options"].items())
    return f"{q['question']}\n\nOptions:\n{opts}"


def _safe_call(llm, model, prompt, max_tokens=16000):
    try:
        return llm(model, prompt, max_tokens=max_tokens) or ""
    except Exception:
        return ""


def _normal(label):
    return str(label).strip().upper().rstrip(").:")


def _extract(reply, options, llm):
    """Use the official extractor, then recover only explicit answer statements."""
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


def _forced_prompt(question):
    return (
        format_question(question)
        + "\n\nSelect the best available option. You must provide one of the "
        "listed letters, even if uncertain. Do not leave the answer blank and "
        "do not explain your reasoning.\n"
        "Final answer: <letter>"
    )


def _independent_prompt(question):
    figure_note = ""
    if question.get("image_path"):
        figure_note = (
            "\n\nA referenced figure is unavailable. Do not invent its contents; "
            "use the supplied text and options and select the best-supported choice."
        )
    return (
        format_question(question)
        + figure_note
        + "\n\nIndependently solve this Signals and Systems question. Be careful "
        "about signs, normalization, transform conventions, and initial conditions. "
        "You must choose the best option even when uncertain. Keep the response "
        "brief and finish with exactly: Final answer: <letter>"
    )


def _last_resort(question):
    letters = sorted(str(key) for key in question["options"])
    if not letters:
        return ""
    text = str(question.get("id", "")) + "|" + str(question.get("question", ""))
    value = sum((index + 1) * ord(char) for index, char in enumerate(text))
    return letters[value % len(letters)]


def solve(question, llm):
    options = question.get("options") or {}
    if not options:
        return ""

    # Exactly preserve the strongest seed behavior whenever it produces a letter.
    direct_prompt = (
        format_question(question)
        + "\n\nAnswer with the letter of the correct option only. "
        "End with 'Final answer: <letter>'."
    )
    direct_reply = _safe_call(llm, PRIMARY, direct_prompt)
    direct = _extract(direct_reply, options, llm)
    if direct:
        return direct

    # Empty replies can result from an exhausted generation budget. Retry with
    # more room and an instruction that explicitly prohibits another blank.
    retry_reply = _safe_call(
        llm, PRIMARY, _forced_prompt(question), max_tokens=32000
    )
    retry = _extract(retry_reply, options, llm)
    if retry:
        return retry

    # With no DeepSeek prior, inexpensive independent answers are useful.
    candidates = []
    for model in FALLBACK_MODELS:
        reply = _safe_call(
            llm, model, _independent_prompt(question), max_tokens=24000
        )
        answer = _extract(reply, options, llm)
        if answer:
            candidates.append((model, answer, reply))
            # Corroboration is sufficient when there is no anchor to overturn.
            if sum(1 for _, letter, _ in candidates if letter == answer) >= 2:
                return answer

    if candidates:
        evidence = []
        for model, answer, reply in candidates:
            excerpt = reply.strip()
            if len(excerpt) > 2500:
                excerpt = excerpt[-2500:]
            evidence.append(f"{model} selected {answer}.\n{excerpt}")

        adjudication_prompt = (
            format_question(question)
            + "\n\nThe following fallback attempts are the only available answers. "
            "Independently determine the correct option rather than voting by "
            "labels or model names. If their reasoning is unhelpful, solve from "
            "scratch. You must select one listed option.\n\n"
            + "\n\n".join(evidence)
            + "\n\nEnd with exactly: Final answer: <letter>"
        )
        adjudicated_reply = _safe_call(
            llm, PRIMARY, adjudication_prompt, max_tokens=32000
        )
        adjudicated = _extract(adjudicated_reply, options, llm)
        if adjudicated:
            return adjudicated
        return candidates[0][1]

    # One final high-budget attempt before deterministic guessing.
    final_reply = _safe_call(
        llm, PRIMARY, _forced_prompt(question), max_tokens=32000
    )
    final_answer = _extract(final_reply, options, llm)
    return final_answer or _last_resort(question)
