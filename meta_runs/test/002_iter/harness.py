"""DeepSeek first; spend a bounded recovery/adjudication budget only on blank answers."""

from collections import Counter
import re


def format_question(q):
    opts = "\n".join(f"{k}) {v}" for k, v in q["options"].items())
    return f"{q['question']}\n\nOptions:\n{opts}"


def solve(question, llm):
    options = question["options"]
    if not options:
        return ""

    # Normally these are simply A, B, C, ... . The map also tolerates lowercase keys.
    canonical = {str(k).strip().upper(): k for k in options}

    def normalize(value):
        if value is None:
            return ""
        return canonical.get(str(value).strip().upper(), "")

    def extract(text):
        """Use the supplied extractor, then conservative patterns near the end."""
        text = text or ""
        try:
            choice = normalize(llm.extract_choice(text, options))
            if choice:
                return choice
        except Exception:
            pass

        tail = text[-2500:]
        patterns = (
            r"\\boxed\{\s*([A-Za-z])\s*\}",
            r"final\s+answer\s*(?:is\s*)?[:=\-]?\s*"
            r"[^A-Za-z0-9]{0,10}([A-Za-z])\b",
        )
        for pattern in patterns:
            matches = re.findall(pattern, tail, flags=re.IGNORECASE)
            for match in reversed(matches):
                choice = normalize(match)
                if choice:
                    return choice

        # Also accept a reply consisting solely of something like "C)".
        match = re.fullmatch(
            r"\s*[\(\[]?\s*([A-Za-z])\s*[\)\]]?\s*[.)]?\s*", text
        )
        return normalize(match.group(1)) if match else ""

    def call(model, prompt, max_tokens, temperature=None):
        """A failed auxiliary model should not prevent the remaining fallbacks."""
        try:
            if temperature is None:
                return llm(model, prompt, max_tokens=max_tokens) or ""
            return llm(
                model,
                prompt,
                max_tokens=max_tokens,
                temperature=temperature,
            ) or ""
        except Exception:
            return ""

    qtext = format_question(question)

    # Keep the best seed's prompt unchanged on its successful path.
    primary_prompt = (
        qtext
        + "\n\nThink step by step, check your result, then end with "
          "'Final answer: <letter>'."
    )
    primary_text = call("deepseek", primary_prompt, 4000)
    primary_choice = extract(primary_text)
    if primary_choice:
        return primary_choice

    solver_suffix = (
        "\n\nSolve this signals-and-systems multiple-choice problem independently. "
        "Derive the result before matching it to an option. Check decisive details "
        "such as signs, factors of 2*pi, transform regions of convergence, causality, "
        "stability, sampling aliases, time shifts, and initial conditions where relevant. "
        "Keep the derivation under 600 words so that you always reach the conclusion. "
        "If a referenced figure is unavailable, do not stop: use the text and options "
        "and make the best possible choice. Even when uncertain, select one option. "
        "End with the exact line 'Final answer: X', where X is an option letter."
    )

    # First try to salvage any substantive work in the truncated primary reply.
    # Limit the embedded draft so that recovery cannot itself be crowded out.
    draft = primary_text[-10000:] if primary_text else "(The draft was empty.)"
    recovery_prompt = (
        qtext
        + "\n\nAn earlier solution failed to provide a usable option letter. "
          "Finish its sound reasoning, but correct any mathematical error you find. "
          "If it is unusable, solve the question afresh. Use at most 250 words and "
          "always finish with 'Final answer: X'.\n\nEarlier draft:\n"
        + draft
    )
    recovery_text = call("deepseek", recovery_prompt, 1600, temperature=0.0)
    candidates = [(extract(recovery_text), recovery_text)]

    # Independent bounded solutions reduce the chance that recovery merely repeats
    # the same truncation or follows an error in the original draft.
    for model in ("qwen", "gemma"):
        text = call(model, qtext + solver_suffix, 3200, temperature=0.2)
        candidates.append((extract(text), text))

    # A fresh DeepSeek attempt has a different prompt and sampling path from both
    # the primary solution and the draft-recovery attempt.
    fresh_prompt = (
        qtext
        + solver_suffix
        + "\nStart from the fundamental definitions rather than trying to guess "
          "from superficial similarities between the options."
    )
    fresh_text = call("deepseek", fresh_prompt, 3200, temperature=0.7)
    candidates.append((extract(fresh_text), fresh_text))

    nonempty = [choice for choice, _ in candidates if choice]
    if len(nonempty) == len(candidates) and len(set(nonempty)) == 1:
        return nonempty[0]

    votes = Counter(nonempty)

    # For a split or partly blank panel, use a reasoned adjudicator rather than
    # letting an accidental plurality decide. Do not disclose vote counts.
    blocks = []
    for i, (choice, text) in enumerate(candidates, 1):
        snippet = text[-2200:] if text else "(empty or unavailable reply)"
        blocks.append(
            f"Candidate {i}\nReported choice: {choice or 'none'}\n"
            f"Solution excerpt:\n{snippet}"
        )
    judge_prompt = (
        qtext
        + "\n\nYou are the final mathematical verifier. Solve the problem yourself "
          "and audit the candidates' decisive calculations. Candidate solutions may "
          "be incomplete, and their reported choices may all be wrong. Do not choose "
          "by popularity or by model label. Check the result against the option "
          "wording, including ROCs, intervals, and equivalent expressions. Keep the "
          "audit under 500 words and finish with 'Final answer: X'.\n\n"
        + "\n\n".join(blocks)
    )
    judge_text = call("deepseek", judge_prompt, 2800, temperature=0.1)
    verdict = extract(judge_text)
    if verdict:
        return verdict

    # If adjudication itself failed to terminate, an existing agreement is safer
    # than another answer-only guess.
    if votes:
        best_count = max(votes.values())
        if best_count >= 2:
            for choice, _ in candidates:
                if choice and votes[choice] == best_count:
                    return choice

    # Last attempt: conclude from the verifier's work, or solve very concisely if
    # that work is empty. This specifically targets missing final-answer lines.
    judge_draft = judge_text[-6000:] if judge_text else "(no verifier draft)"
    rescue_prompt = (
        qtext
        + "\n\nPrevious attempts did not reliably terminate. You must select the "
          "best option even if uncertain. Use at most 120 words, then output the "
          "required letter; never leave it blank. End with 'Final answer: X'.\n\n"
          "Potentially useful verifier draft:\n"
        + judge_draft
    )
    rescue_text = call("deepseek", rescue_prompt, 600, temperature=0.0)
    rescued = extract(rescue_text)
    if rescued:
        return rescued

    if votes:
        # Deterministic tie-breaking by candidate priority: recovery, Qwen, Gemma,
        # then the fresh DeepSeek solution.
        best_count = max(votes.values())
        for choice, _ in candidates:
            if choice and votes[choice] == best_count:
                return choice

    # A valid guess is strictly preferable to returning an empty answer after all
    # models have failed to produce a parseable choice.
    return next(iter(options))
