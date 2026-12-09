import json
import re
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

# Directory containing meta runs (e.g., run1, run1_test, run2, run2_test, test)
OUTPUT_DIR = Path("./meta_runs")


def resolve_model_key(raw_model: str | None, context_hint: str) -> str | None:
    """Match a model string or path/code hint to a configured model key."""
    combined = f"{raw_model or ''} {context_hint}".lower()
    for model_key in MODEL_CONFIG:
        if raw_model and model_key.lower() == raw_model.lower():
            return model_key
        aliases = [model_key.split("/")[-1].lower()]
        if model_key in MODEL_ID:
            aliases.append(MODEL_ID[model_key].lower())
        if any(alias in combined for alias in aliases):
            return model_key
    return None


def _extract_from_obj(obj: Any) -> list[str]:
    """Recursively collect model-generated text fields from a JSONL record."""
    chunks: list[str] = []

    if isinstance(obj, str):
        if obj.strip():
            chunks.append(obj)
        return chunks

    if isinstance(obj, list):
        for item in obj:
            chunks.extend(_extract_from_obj(item))
        return chunks

    if isinstance(obj, dict):
        # OpenAI / vLLM choices
        if isinstance(obj.get("choices"), list) and obj["choices"]:
            for choice in obj["choices"]:
                if isinstance(choice, dict):
                    msg = choice.get("message")
                    if isinstance(msg, dict):
                        for k in ("reasoning_content", "content"):
                            if isinstance(msg.get(k), str) and msg[k].strip():
                                chunks.append(msg[k])
                    if isinstance(choice.get("text"), str) and choice["text"].strip():
                        chunks.append(choice["text"])

        # Common output / debate / harness keys
        for key in (
            "reasoning_content",
            "assistant_content",
            "work",
            "final",
            "output",
            "response",
            "generated_text",
            "completion",
            "answer",
            "content",
            "text",
        ):
            val = obj.get(key)
            if isinstance(val, str) and val.strip():
                chunks.append(val)
            elif isinstance(val, (dict, list)) and key in ("output", "response", "answer", "parts", "turns"):
                chunks.extend(_extract_from_obj(val))

        # Nested turns or debate transcripts if stored inside a JSONL row
        for nested_key in ("turns", "debate_transcript", "parts", "answers", "traces"):
            if nested_key in obj and isinstance(obj[nested_key], (dict, list)):
                chunks.extend(_extract_from_obj(obj[nested_key]))

    return chunks


def extract_row_generated_text(row: Any) -> str:
    chunks = _extract_from_obj(row)
    if chunks:
        return "\n".join(chunks)
    return json.dumps(row, ensure_ascii=False)


def extract_score_metric(score_data: Any) -> float | None:
    """Extract a primary numeric score from score.json if present."""
    if not isinstance(score_data, dict):
        return None
    for key in ("score", "accuracy", "pass_rate", "mean_score", "total_score", "f1"):
        val = score_data.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            return float(val)
    # Fallback to first numeric top-level value
    for val in score_data.values():
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            return float(val)
    return None


def parse_iteration_order(candidate_name: str) -> int:
    """Extract leading integer prefix (e.g., '003_iter' -> 3, '000_baseline' -> 0)."""
    match = re.match(r"^(\d+)", candidate_name)
    return int(match.group(1)) if match else 999999


def load_tokenizers(config: dict[str, dict[str, Any]]) -> dict[str, Any]:
    tokenizers = {}
    for model_key, info in config.items():
        repo = info["hf_repo"]
        print(f"Loading tokenizer for {model_key} ({repo})...")
        tokenizers[model_key] = AutoTokenizer.from_pretrained(repo, trust_remote_code=True)
    return tokenizers


def analyze_meta_harness_outputs(
    output_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    tokenizers = load_tokenizers(MODEL_CONFIG)

    if not output_dir.exists():
        raise FileNotFoundError(f"Directory does not exist: {output_dir.resolve()}")

    # Discover candidate directories containing results.jsonl
    jsonl_files = sorted(output_dir.rglob("results.jsonl"))
    if not jsonl_files:
        raise FileNotFoundError(f"No results.jsonl files found under {output_dir.resolve()}")

    row_records: list[dict[str, Any]] = []
    candidate_records: list[dict[str, Any]] = []

    for results_path in jsonl_files:
        cand_dir = results_path.parent
        run_dir = cand_dir.parent

        try:
            rel_parts = cand_dir.relative_to(output_dir).parts
            meta_run = rel_parts[0] if len(rel_parts) >= 2 else run_dir.name
            candidate = "/".join(rel_parts[1:]) if len(rel_parts) >= 2 else cand_dir.name
        except ValueError:
            meta_run = run_dir.name
            candidate = cand_dir.name

        score_path = cand_dir / "score.json"
        harness_path = cand_dir / "harness.py"

        score_val: float | None = None
        score_model_hint: str | None = None
        if score_path.exists():
            try:
                score_obj = json.loads(score_path.read_text(encoding="utf-8"))
                score_val = extract_score_metric(score_obj)
                if isinstance(score_obj, dict):
                    score_model_hint = score_obj.get("model")
            except json.JSONDecodeError:
                print(f"Warning: malformed score.json in {score_path}")

        harness_text = ""
        if harness_path.exists():
            harness_text = harness_path.read_text(encoding="utf-8", errors="replace")

        cand_tokens = 0
        cand_cost = 0.0
        cand_rows = 0
        cand_valid_json_rows = 0
        models_seen_in_cand: set[str] = set()
        skipped_rows = 0

        raw_lines = results_path.read_text(encoding="utf-8").splitlines()
        for line_idx, line in enumerate(raw_lines):
            line = line.strip()
            if not line:
                continue
            cand_rows += 1
            try:
                row_obj = json.loads(line)
                is_valid_json = True
                cand_valid_json_rows += 1
            except json.JSONDecodeError:
                row_obj = line
                is_valid_json = False

            row_model = row_obj.get("model") if isinstance(row_obj, dict) else None
            context_hint = f"{results_path} {score_model_hint or ''} {harness_text[:2000]}"
            model_key = resolve_model_key(row_model, context_hint)

            if model_key is None:
                skipped_rows += 1
                continue

            models_seen_in_cand.add(model_key)
            text = extract_row_generated_text(row_obj)
            tokenizer = tokenizers[model_key]
            tokens = len(tokenizer.encode(text, add_special_tokens=False))
            rate_per_1m = MODEL_CONFIG[model_key]["output_cost_per_1m"]
            cost = (tokens / 1_000_000) * rate_per_1m

            cand_tokens += tokens
            cand_cost += cost

            row_records.append(
                {
                    "meta_run": meta_run,
                    "candidate": candidate,
                    "iter_order": parse_iteration_order(cand_dir.name),
                    "model": model_key,
                    "model_short": MODEL_ID.get(model_key, model_key),
                    "line_index": line_idx,
                    "is_valid_json": is_valid_json,
                    "output_tokens": tokens,
                    "rate_per_1m": rate_per_1m,
                    "output_cost": cost,
                }
            )

        if skipped_rows > 0:
            print(f"Warning: {skipped_rows} rows in {results_path} could not be mapped to MODEL_CONFIG.")

        candidate_records.append(
            {
                "meta_run": meta_run,
                "candidate": candidate,
                "iter_order": parse_iteration_order(cand_dir.name),
                "score": score_val,
                "num_rows": cand_rows,
                "valid_json_rate_pct": round((cand_valid_json_rows / cand_rows) * 100, 1) if cand_rows else 0.0,
                "models_used": ", ".join(sorted(MODEL_ID.get(m, m) for m in models_seen_in_cand)),
                "total_output_tokens": cand_tokens,
                "total_output_cost": cand_cost,
                "results_file": str(results_path),
            }
        )

    rows_df = pd.DataFrame(row_records)
    cand_df = pd.DataFrame(candidate_records).sort_values(["meta_run", "iter_order", "candidate"]).reset_index(drop=True)

    if cand_df.empty:
        raise ValueError("No meta-harness candidates found.")

    # Cumulative cost within each meta_run across candidate iterations
    cand_df["cumulative_tokens"] = cand_df.groupby("meta_run")["total_output_tokens"].cumsum()
    cand_df["cumulative_cost"] = cand_df.groupby("meta_run")["total_output_cost"].cumsum()

    run_summary = (
        cand_df.groupby("meta_run", as_index=False)
        .agg(
            num_candidates=("candidate", "count"),
            total_rows=("num_rows", "sum"),
            total_output_tokens=("total_output_tokens", "sum"),
            mean_tokens_per_candidate=("total_output_tokens", "mean"),
            total_output_cost=("total_output_cost", "sum"),
            mean_cost_per_candidate=("total_output_cost", "mean"),
            p95_cost_per_candidate=("total_output_cost", lambda s: s.quantile(0.95)),
            best_score=("score", "max"),
            final_score=("score", "last"),
        )
        .sort_values("total_output_cost", ascending=False)
    )

    if not rows_df.empty:
        run_model_summary = (
            rows_df.groupby(["meta_run", "model", "model_short"], as_index=False)
            .agg(
                num_rows=("output_tokens", "count"),
                total_output_tokens=("output_tokens", "sum"),
                total_output_cost=("output_cost", "sum"),
            )
            .sort_values(["meta_run", "total_output_cost"], ascending=[True, False])
        )
    else:
        run_model_summary = pd.DataFrame(columns=["meta_run", "model", "model_short", "num_rows", "total_output_tokens", "total_output_cost"])

    return rows_df, cand_df, run_summary, run_model_summary


if __name__ == "__main__":
    per_row_df, cand_summary_df, run_summary_df, run_model_df = analyze_meta_harness_outputs(OUTPUT_DIR)

    print("\n=== Meta-Harness Cost Summary (By Run) ===")
    print(run_summary_df.to_string(index=False))

    print("\n=== Meta-Harness Cost Summary (By Run & Candidate) ===")
    print(cand_summary_df[["meta_run", "candidate", "score", "models_used", "total_output_tokens", "total_output_cost", "cumulative_cost"]].to_string(index=False))

    if not run_model_df.empty:
        print("\n=== Meta-Harness Spend Breakdown (By Run & Model) ===")
        print(run_model_df.to_string(index=False))

    print(f"\nTotal Meta-Harness Output Tokens: {int(cand_summary_df['total_output_tokens'].sum()):,}")
    print(f"Total Meta-Harness Output Cost:   {float(cand_summary_df['total_output_cost'].sum()):.6f}")

    per_row_df.to_csv("meta_harness_token_cost_per_row.csv", index=False)
    cand_summary_df.to_csv("meta_harness_cost_per_candidate.csv", index=False)
    run_summary_df.to_csv("meta_harness_cost_by_run.csv", index=False)
    run_model_df.to_csv("meta_harness_cost_by_run_model.csv", index=False)