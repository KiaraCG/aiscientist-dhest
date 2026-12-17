import json
from pathlib import Path
from typing import Any

import pandas as pd
from transformers import AutoTokenizer

MODEL_ID = {
    "CSCS-Inference/swiss-ai/Apertus-v1.5-70B": "Apertus-v1.5-70B",
    "RCP-AIaaS/deepseek-ai/DeepSeek-V4.1-Flash-1017": "DeepSeek",
    "CSCS-Inference/google/gemma-4-31B-it": "Gemma-4",
    "SwissAI-Research/Qwen/Qwen3.8-27B": "Qwen3.8-27B",
}

# 1. Configure your models:
#    - hf_repo: Hugging Face tokenizer repo ID (update if your cluster uses local paths)
#    - output_cost_per_1m: Imputed rate per 1M output tokens (e.g., CHF or USD)
MODEL_CONFIG: dict[str, dict[str, Any]] = {
    "CSCS-Inference/google/gemma-4-31B-it": {
        "hf_repo": "google/gemma-4-31b-it",
        "output_cost_per_1m": 0.068000,
    },
    "CSCS-Inference/swiss-ai/Apertus-v1.5-70B": {
        "hf_repo": "swiss-ai/Apertus-v1.5-70B",
        "output_cost_per_1m": 0.194600,
    },
    "RCP-AIaaS/deepseek-ai/DeepSeek-V4.1-Flash-1017": {
        "hf_repo": "deepseek-ai/DeepSeek-V4.1-Flash-1017",
        "output_cost_per_1m": 0.057000,
    },
    "SwissAI-Research/Qwen/Qwen3.8-27B": {
        "hf_repo": "Qwen/Qwen3.8-27B",
        "output_cost_per_1m": 0.504900,
    },
}

MAD_COMBINATIONS = {
    "deepseek-gemma-qwen",
    "deepseek-apertus-qwen",
    "deepseek-gemma-apertus",
    "gemma-apertus-qwen",
}

# Directory containing the MAD ensemble subdirectories
OUTPUT_DIR = Path("./processed-data/multi-agent-debate")


def infer_mad_combination(file_path: Path, root_dir: Path) -> str:
    """Extract the MAD combination subdirectory name (e.g., 'deepseek-gemma-qwen')."""
    try:
        rel_parts = file_path.relative_to(root_dir).parts
    except ValueError:
        rel_parts = file_path.parts

    for part in rel_parts:
        part_lower = part.lower()
        if part_lower in MAD_COMBINATIONS:
            return part_lower

    # Fallback to parent directory name if nested differently
    parent_lower = file_path.parent.name.lower()
    return parent_lower if parent_lower else "unknown"


def resolve_model_key(raw_model: str | None, file_path: Path) -> str | None:
    """Match an agent's model string (or file/folder path) to a configured model key."""
    # The agent's own model string wins; the path is only used if it is missing.
    # (Folder names such as 'deepseek-gemma-qwen' contain several model aliases.)
    text = (raw_model or str(file_path)).lower()
    for model_key in MODEL_CONFIG:
        if model_key.lower() == text:
            return model_key
    for model_key in MODEL_CONFIG:
        aliases = [model_key.split("/")[-1].lower(), MODEL_ID.get(model_key, model_key).lower()]
        if any(alias in text for alias in aliases):
            return model_key
    return None


def extract_agent_turn_text(agent_payload: dict[str, Any]) -> str:
    """Concatenate generated text ('work', 'final', or reasoning/content) across all parts in a turn."""
    chunks: list[str] = []

    for part in agent_payload.get("parts", []):
        if not isinstance(part, dict):
            continue
        for key in ("reasoning_content", "work", "final", "content", "response", "text"):
            val = part.get(key)
            if isinstance(val, str) and val.strip():
                chunks.append(val)

    # Fallback if a turn stores text directly on the agent dict instead of `parts`
    if not chunks:
        for key in ("reasoning_content", "work", "final", "content", "response", "text"):
            val = agent_payload.get(key)
            if isinstance(val, str) and val.strip():
                chunks.append(val)

    return "\n".join(chunks)


def load_tokenizers(config: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Load each model's Hugging Face tokenizer once."""
    tokenizers = {}
    for model_key, info in config.items():
        repo = info["hf_repo"]
        print(f"Loading tokenizer for {model_key} ({repo})...")
        tokenizers[model_key] = AutoTokenizer.from_pretrained(repo, trust_remote_code=True)
    return tokenizers


def analyze_mad_outputs(
    output_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    tokenizers = load_tokenizers(MODEL_CONFIG)
    turn_records: list[dict[str, Any]] = []

    json_files = sorted(output_dir.rglob("*.json"))
    if not json_files:
        raise FileNotFoundError(f"No .json files found under {output_dir.resolve()}")

    for file_path in json_files:
        mad_combo = infer_mad_combination(file_path, output_dir)

        try:
            raw_content = file_path.read_text(encoding="utf-8")
            payload = json.loads(raw_content)
            is_valid_json = True
        except json.JSONDecodeError:
            print(f"Warning: malformed JSON in {file_path}; skipping partial file.")
            continue

        records = payload if isinstance(payload, list) else [payload]

        for rec_idx, rec in enumerate(records):
            if not isinstance(rec, dict):
                continue

            exam_id = rec.get("examId", file_path.stem)
            fallback_model = rec.get("model")

            for ans_idx, answer in enumerate(rec.get("answers", [])):
                if not isinstance(answer, dict):
                    continue
                question_id = answer.get("id", f"q_{ans_idx}")
                transcript = answer.get("debate_transcript", {})
                if not isinstance(transcript, dict):
                    continue

                for round_name, round_agents in transcript.items():
                    if not isinstance(round_agents, dict):
                        continue

                    for agent_name, agent_payload in round_agents.items():
                        if not isinstance(agent_payload, dict):
                            continue

                        raw_model = agent_payload.get("model") or fallback_model
                        model_key = resolve_model_key(raw_model, file_path)
                        if model_key is None:
                            print(
                                f"Skipping {file_path} [{mad_combo} / {question_id} / {round_name} / {agent_name}]: "
                                f"unconfigured model '{raw_model}'."
                            )
                            continue

                        text = extract_agent_turn_text(agent_payload)
                        tokenizer = tokenizers[model_key]
                        output_tokens = len(tokenizer.encode(text, add_special_tokens=False))
                        rate_per_1m = MODEL_CONFIG[model_key]["output_cost_per_1m"]
                        cost = (output_tokens / 1_000_000) * rate_per_1m

                        turn_records.append(
                            {
                                "mad_combination": mad_combo,
                                "model": model_key,
                                "model_short": MODEL_ID.get(model_key, model_key),
                                "agent": agent_name,
                                "round": round_name,
                                "question_id": question_id,
                                "exam_id": exam_id,
                                "file": str(file_path),
                                "record_index": rec_idx,
                                "is_valid_json": is_valid_json,
                                "char_count": len(text),
                                "output_tokens": output_tokens,
                                "rate_per_1m": rate_per_1m,
                                "output_cost": cost,
                            }
                        )

    turns_df = pd.DataFrame(turn_records)
    if turns_df.empty:
        raise ValueError("No MAD agent turns matched MODEL_CONFIG. Check model names and JSON schema.")

    combo_summary = (
        turns_df.groupby("mad_combination", as_index=False)
        .agg(
            num_turns=("output_tokens", "count"),
            num_questions=("question_id", "nunique"),
            total_output_tokens=("output_tokens", "sum"),
            mean_tokens_per_turn=("output_tokens", "mean"),
            total_output_cost=("output_cost", "sum"),
        )
        .sort_values("total_output_cost", ascending=False)
    )

    model_summary = (
        turns_df.groupby(["model", "model_short"], as_index=False)
        .agg(
            num_turns=("output_tokens", "count"),
            total_output_tokens=("output_tokens", "sum"),
            mean_tokens_per_turn=("output_tokens", "mean"),
            p95_tokens_per_turn=("output_tokens", lambda s: s.quantile(0.95)),
            total_output_cost=("output_cost", "sum"),
            mean_cost_per_turn=("output_cost", "mean"),
        )
        .sort_values("total_output_cost", ascending=False)
    )

    round_agent_summary = (
        turns_df.groupby(["mad_combination", "round", "agent", "model_short"], as_index=False)
        .agg(
            num_turns=("output_tokens", "count"),
            total_output_tokens=("output_tokens", "sum"),
            mean_tokens_per_turn=("output_tokens", "mean"),
            total_output_cost=("output_cost", "sum"),
        )
        .sort_values(["mad_combination", "round", "agent"])
    )

    return turns_df, combo_summary, model_summary, round_agent_summary


def latex_table(turns_df: pd.DataFrame) -> str:
    """Full LaTeX table: your existing columns plus a MAD column."""
    # Sum over all exam files within a combination, then average over the
    # combinations the model takes part in, so it is comparable to ONE run.
    per_run = turns_df.groupby(["model", "mad_combination"])[["output_tokens", "output_cost"]].sum()
    per_model = per_run.groupby("model").mean()

    files = turns_df.groupby("mad_combination")["file"].nunique()
    for combo, n in files.items():
        if n != 8:
            print(f"WARNING: {combo} has {n} exam files, expected 8.")

    def chf(x: float) -> str:
        return f"{x:.4f}" if x < 0.001 else f"{x:.3f}"

    # Existing values (Baseline, Reason-then-answer, Python tool), copied from your table
    existing = {
        "Apertus": "7 & 0.001 & 138 & 0.027 & 210 & 0.041",
        "DeepSeek": "8 & 0.0004 & 124 & 0.007 & 202 & 0.012",
        "Gemma": "11 & 0.0007 & 161 & 0.011 & 387 & 0.026",
        "Qwen": "8 & 0.004 & 293 & 0.148 & 592 & 0.299",
    }

    rows = []
    for name, old in existing.items():
        match = [k for k in per_model.index if name.lower() in k.lower()]
        if match:
            r = per_model.loc[match[0]]
            new = f"{r['output_tokens'] / 1000:.0f} & {chf(r['output_cost'])}"
        else:
            new = "-- & --"
        rows.append(f"    {name} & {old} & {new} \\\\")

    return "\n".join(
        [
            r"\begin{table}",
            r"  \caption{Output tokens (thousands) and output cost (CHF) per model and harness, summed over all 8 exam files (S\&S and BME). For multi-agent debate (MAD), values are each model's own output, averaged over the three ensembles it takes part in.}",
            r"  \label{tab:cost}",
            r"  \small",
            r"  \setlength{\tabcolsep}{4pt}",
            r"  \begin{tabular}{lrrrrrrrr}",
            r"    \toprule",
            r"    & \multicolumn{2}{c}{Baseline} & \multicolumn{2}{c}{Reason-then-answer} & \multicolumn{2}{c}{Python tool} & \multicolumn{2}{c}{MAD} \\",
            r"    Model & tokens & CHF & tokens & CHF & tokens & CHF & tokens & CHF \\",
            r"    \midrule",
            *rows,
            r"    \bottomrule",
            r"  \end{tabular}",
            r"\end{table}",
        ]
    )


if __name__ == "__main__":
    per_turn_df, combo_df, model_df, round_df = analyze_mad_outputs(OUTPUT_DIR)

    print("\n=== MAD Token & Output Cost Summary (By 3-Model Combination) ===")
    print(combo_df.to_string(index=False))

    print("\n=== MAD Token & Output Cost Summary (By Model) ===")
    print(model_df.to_string(index=False))

    print("\n=== MAD Token & Output Cost Summary (By Combination, Round & Agent) ===")
    print(round_df.to_string(index=False))

    # Comparable to the baseline's per-output number: all turns of one exam file summed
    exam_df = per_turn_df.groupby(["mad_combination", "file"], as_index=False)[
        ["output_tokens", "output_cost"]
    ].sum()
    print("\n=== MAD Mean per Exam File (compare with baseline mean per output) ===")
    print(exam_df.groupby("mad_combination")[["output_tokens", "output_cost"]].mean().to_string())
    exam_df.to_csv("mad_token_cost_per_exam.csv", index=False)

    per_turn_df.to_csv("mad_token_cost_per_turn.csv", index=False)
    combo_df.to_csv("mad_token_cost_by_combination.csv", index=False)
    model_df.to_csv("mad_token_cost_summary.csv", index=False)
    round_df.to_csv("mad_token_cost_by_round_agent.csv", index=False)

    print("\n=== LaTeX table ===")
    print(latex_table(per_turn_df))