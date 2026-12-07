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

# Directory containing solutions_tools_<examid>.json and traces_tools_<examid>.json
OUTPUT_DIR = Path("./processed-data/tool-harness")

SOLUTIONS_PREFIX = "solutions_tools_"
TRACES_PREFIX = "traces_tools_"


def resolve_model_key(raw_model: str | None, file_path: Path) -> str | None:
    """Match a model string or file/folder path to a configured model key."""
    candidates_text = f"{raw_model or ''} {file_path}".lower()
    for model_key in MODEL_CONFIG:
        if model_key.lower() == (raw_model or "").lower():
            return model_key
        aliases = [model_key.split("/")[-1].lower()]
        if model_key in MODEL_ID:
            aliases.append(MODEL_ID[model_key].lower())
        if any(alias in candidates_text for alias in aliases):
            return model_key
    return None


def extract_exam_id(file_path: Path, payload: Any) -> str:
    """Extract examId from JSON payload or filename prefix."""
    if isinstance(payload, dict) and payload.get("examId"):
        return str(payload["examId"])
    stem = file_path.stem
    for prefix in (TRACES_PREFIX, SOLUTIONS_PREFIX):
        if stem.startswith(prefix):
            return stem[len(prefix) :]
    return stem


def extract_trace_turn_texts(turn: dict[str, Any]) -> tuple[str, str]:
    """
    Return (prose_and_reasoning_text, serialized_tool_calls_text) for a single trace turn.
    """
    prose_chunks: list[str] = []
    for key in ("reasoning_content", "assistant_content", "content", "response", "text"):
        val = turn.get(key)
        if isinstance(val, str) and val.strip():
            prose_chunks.append(val)

    tool_calls = turn.get("tool_calls")
    tool_text = ""
    if isinstance(tool_calls, list) and tool_calls:
        tool_text = json.dumps(tool_calls, ensure_ascii=False)

    return "\n".join(prose_chunks), tool_text


def extract_solution_question_text(answer_obj: dict[str, Any]) -> str:
    """Fallback text extractor from solutions_tools_<examid>.json if trace file is absent."""
    chunks: list[str] = []
    for part in answer_obj.get("parts", []):
        if not isinstance(part, dict):
            continue
        for key in ("work", "final", "answer"):
            val = part.get(key)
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


def _safe_load_json(file_path: Path) -> tuple[Any, bool]:
    try:
        raw = file_path.read_text(encoding="utf-8")
        return json.loads(raw), True
    except json.JSONDecodeError:
        return None, False


def analyze_tool_harness_outputs(
    output_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    tokenizers = load_tokenizers(MODEL_CONFIG)

    trace_files = sorted(output_dir.rglob(f"{TRACES_PREFIX}*.json"))
    solution_files = sorted(output_dir.rglob(f"{SOLUTIONS_PREFIX}*.json"))

    if not trace_files and not solution_files:
        raise FileNotFoundError(
            f"No {TRACES_PREFIX}*.json or {SOLUTIONS_PREFIX}*.json files found under {output_dir.resolve()}"
        )

    # Index solutions by (parent_dir, exam_id) for pairing or fallback
    solutions_by_key: dict[tuple[Path, str], tuple[Path, dict[str, Any], bool]] = {}
    for sol_path in solution_files:
        sol_payload, sol_valid = _safe_load_json(sol_path)
        if isinstance(sol_payload, dict):
            eid = extract_exam_id(sol_path, sol_payload)
            solutions_by_key[(sol_path.parent, eid)] = (sol_path, sol_payload, sol_valid)

    seen_solution_paths: set[Path] = set()
    records: list[dict[str, Any]] = []

    # 1. Primary path: measure actual generated tokens and tool usage across traces_tools_<examid>.json
    for trace_path in trace_files:
        trace_payload, trace_valid = _safe_load_json(trace_path)
        if not isinstance(trace_payload, dict):
            print(f"Warning: malformed or non-dict JSON in {trace_path}; skipping.")
            continue

        exam_id = extract_exam_id(trace_path, trace_payload)
        raw_model = trace_payload.get("model")
        model_key = resolve_model_key(raw_model, trace_path)
        if model_key is None:
            print(f"Skipping {trace_path}: could not identify model '{raw_model}'.")
            continue

        sol_entry = solutions_by_key.get((trace_path.parent, exam_id))
        if sol_entry is not None:
            seen_solution_paths.add(sol_entry[0])
            sol_valid = sol_entry[2]
        else:
            sol_valid = True

        tokenizer = tokenizers[model_key]
        rate_per_1m = MODEL_CONFIG[model_key]["output_cost_per_1m"]
        traces_dict = trace_payload.get("traces", {})
        if not isinstance(traces_dict, dict):
            continue

        for question_id, q_trace in traces_dict.items():
            if not isinstance(q_trace, dict):
                continue
            turns = q_trace.get("turns", [])
            if not isinstance(turns, list):
                continue

            counted_calls = sum(
                len(t.get("tool_calls") or []) for t in turns if isinstance(t, dict)
            )
            raw_tool_calls_used = q_trace.get("tool_calls_used")
            tool_calls_used = int(raw_tool_calls_used) if raw_tool_calls_used is not None else counted_calls
            turns_with_tools = sum(
                1 for t in turns if isinstance(t, dict) and len(t.get("tool_calls") or []) > 0
            )

            prose_tokens = 0
            tool_call_tokens = 0
            total_chars = 0

            for turn in turns:
                if not isinstance(turn, dict):
                    continue
                prose_text, tool_text = extract_trace_turn_texts(turn)
                total_chars += len(prose_text) + len(tool_text)
                if prose_text:
                    prose_tokens += len(tokenizer.encode(prose_text, add_special_tokens=False))
                if tool_text:
                    tool_call_tokens += len(tokenizer.encode(tool_text, add_special_tokens=False))

            q_tokens = prose_tokens + tool_call_tokens
            cost = (q_tokens / 1_000_000) * rate_per_1m
            tool_call_cost = (tool_call_tokens / 1_000_000) * rate_per_1m

            records.append(
                {
                    "model": model_key,
                    "model_short": MODEL_ID.get(model_key, model_key),
                    "exam_id": exam_id,
                    "question_id": question_id,
                    "source": "trace",
                    "trace_file": str(trace_path),
                    "solution_file": str(sol_entry[0]) if sol_entry else None,
                    "is_valid_json": trace_valid and sol_valid,
                    "num_turns": len(turns),
                    "turns_with_tools": turns_with_tools,
                    "tool_calls_used": tool_calls_used,
                    "used_tool": tool_calls_used > 0,
                    "char_count": total_chars,
                    "prose_tokens": prose_tokens,
                    "tool_call_tokens": tool_call_tokens,
                    "output_tokens": q_tokens,
                    "rate_per_1m": rate_per_1m,
                    "tool_call_cost": tool_call_cost,
                    "output_cost": cost,
                }
            )

    # 2. Fallback path: any solutions_tools_<examid>.json without a matching traces_tools_<examid>.json
    for sol_path in solution_files:
        if sol_path in seen_solution_paths:
            continue
        sol_payload, sol_valid = _safe_load_json(sol_path)
        if not isinstance(sol_payload, dict):
            print(f"Warning: malformed or non-dict JSON in {sol_path}; skipping.")
            continue

        exam_id = extract_exam_id(sol_path, sol_payload)
        raw_model = sol_payload.get("model")
        model_key = resolve_model_key(raw_model, sol_path)
        if model_key is None:
            print(f"Skipping {sol_path}: could not identify model '{raw_model}'.")
            continue

        tokenizer = tokenizers[model_key]
        rate_per_1m = MODEL_CONFIG[model_key]["output_cost_per_1m"]

        for ans_idx, answer in enumerate(sol_payload.get("answers", [])):
            if not isinstance(answer, dict):
                continue
            question_id = answer.get("id", f"q_{ans_idx}")
            text = extract_solution_question_text(answer)
            q_tokens = len(tokenizer.encode(text, add_special_tokens=False))
            cost = (q_tokens / 1_000_000) * rate_per_1m

            records.append(
                {
                    "model": model_key,
                    "model_short": MODEL_ID.get(model_key, model_key),
                    "exam_id": exam_id,
                    "question_id": question_id,
                    "source": "solution_fallback",
                    "trace_file": None,
                    "solution_file": str(sol_path),
                    "is_valid_json": sol_valid,
                    "num_turns": 1,
                    "turns_with_tools": 0,
                    "tool_calls_used": 0,
                    "used_tool": False,
                    "char_count": len(text),
                    "prose_tokens": q_tokens,
                    "tool_call_tokens": 0,
                    "output_tokens": q_tokens,
                    "rate_per_1m": rate_per_1m,
                    "tool_call_cost": 0.0,
                    "output_cost": cost,
                }
            )

    df = pd.DataFrame(records)
    if df.empty:
        raise ValueError("No tool-harness question records matched MODEL_CONFIG.")

    model_summary = (
        df.groupby(["model", "model_short"], as_index=False)
        .agg(
            num_questions=("output_tokens", "count"),
            total_turns=("num_turns", "sum"),
            valid_json_rate=("is_valid_json", "mean"),
            total_output_tokens=("output_tokens", "sum"),
            mean_tokens_per_question=("output_tokens", "mean"),
            p95_tokens_per_question=("output_tokens", lambda s: s.quantile(0.95)),
            total_output_cost=("output_cost", "sum"),
            mean_cost_per_question=("output_cost", "mean"),
        )
        .sort_values("total_output_cost", ascending=False)
    )
    model_summary["valid_json_rate"] = (model_summary["valid_json_rate"] * 100).round(1)

    tool_usage_summary = (
        df.groupby(["model", "model_short"], as_index=False)
        .agg(
            num_questions=("question_id", "count"),
            questions_with_tools=("used_tool", "sum"),
            tool_usage_rate_pct=("used_tool", lambda s: s.mean() * 100),
            total_tool_calls=("tool_calls_used", "sum"),
            mean_tool_calls_per_q=("tool_calls_used", "mean"),
            mean_tool_calls_when_used=(
                "tool_calls_used",
                lambda s: s[s > 0].mean() if (s > 0).any() else 0.0,
            ),
            max_tool_calls_per_q=("tool_calls_used", "max"),
            mean_turns_per_q=("num_turns", "mean"),
            tool_call_tokens=("tool_call_tokens", "sum"),
            tool_call_cost=("tool_call_cost", "sum"),
        )
        .sort_values("total_tool_calls", ascending=False)
    )
    tool_usage_summary["tool_usage_rate_pct"] = tool_usage_summary["tool_usage_rate_pct"].round(1)

    exam_summary = (
        df.groupby(["exam_id", "model", "model_short"], as_index=False)
        .agg(
            num_questions=("output_tokens", "count"),
            questions_with_tools=("used_tool", "sum"),
            tool_usage_rate_pct=("used_tool", lambda s: s.mean() * 100),
            total_tool_calls=("tool_calls_used", "sum"),
            total_turns=("num_turns", "sum"),
            total_output_tokens=("output_tokens", "sum"),
            total_output_cost=("output_cost", "sum"),
        )
        .sort_values(["exam_id", "model_short"])
    )
    exam_summary["tool_usage_rate_pct"] = exam_summary["tool_usage_rate_pct"].round(1)

    return df, model_summary, tool_usage_summary, exam_summary


if __name__ == "__main__":
    per_q_df, summary_df, tool_df, exam_df = analyze_tool_harness_outputs(OUTPUT_DIR)

    print("\n=== Tool Harness Token & Output Cost Summary (By Model) ===")
    print(summary_df.to_string(index=False))

    print("\n=== Tool Usage Frequency Analysis (By Model) ===")
    print(tool_df.to_string(index=False))

    print("\n=== Tool Harness Summary (By Exam & Model) ===")
    print(exam_df.to_string(index=False))

    print(f"\nTotal Tool Harness Output Tokens: {int(per_q_df['output_tokens'].sum()):,}")
    print(f"Total Tool Calls Across All Models: {int(per_q_df['tool_calls_used'].sum()):,}")
    print(f"Total Tool Harness Output Cost:   {float(per_q_df['output_cost'].sum()):.6f}")

    per_q_df.to_csv("tool_harness_token_cost_per_question.csv", index=False)
    summary_df.to_csv("tool_harness_token_cost_summary.csv", index=False)
    tool_df.to_csv("tool_harness_usage_by_model.csv", index=False)
    exam_df.to_csv("tool_harness_token_cost_by_exam.csv", index=False)