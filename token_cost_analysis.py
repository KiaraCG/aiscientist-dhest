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

# 1. Configure your 4 models:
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

# Directory containing your JSON output files
OUTPUT_DIR = Path("./processed-data/reason-then-answer")


def infer_model_name(file_path: Path, payload: Any) -> str | None:
    """Match a JSON file to a configured model via payload fields or file/folder path."""
    path_str = str(file_path).lower()
    payload_str = ""
    if isinstance(payload, dict):
        payload_str = str(payload.get("model", "")).lower()

    for model_key in MODEL_CONFIG:
        candidates = [model_key.split("/")[-1].lower()]
        if model_key in MODEL_ID:
            candidates.append(MODEL_ID[model_key].lower())

        if any(c in payload_str or c in path_str for c in candidates):
            return model_key
    return None


def extract_generated_text(payload: Any) -> str:
    """
    Extract the generated text string from common JSON output formats.
    Falls back to serializing the JSON payload if it IS the raw structured output.
    """
    if isinstance(payload, str):
        return payload

    if isinstance(payload, dict):
        # OpenAI / vLLM chat completion format
        if "choices" in payload and isinstance(payload["choices"], list) and payload["choices"]:
            choice = payload["choices"][0]
            if isinstance(choice, dict):
                msg = choice.get("message", {})
                if isinstance(msg, dict) and "content" in msg:
                    # Include reasoning_content if present (e.g., DeepSeek / Qwen thinking models)
                    reasoning = msg.get("reasoning_content") or ""
                    content = msg.get("content") or ""
                    return f"{reasoning}\n{content}".strip() if reasoning else content
                if "text" in choice:
                    return str(choice["text"])

        # Common custom wrapper keys
        for key in ("output", "response", "generated_text", "completion", "answer", "text"):
            if key in payload and isinstance(payload[key], (str, dict, list)):
                val = payload[key]
                return val if isinstance(val, str) else json.dumps(val, ensure_ascii=False)

    # Otherwise, treat the entire JSON file as the model's structured output
    return json.dumps(payload, ensure_ascii=False)


def load_tokenizers(config: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Load each model's Hugging Face tokenizer once."""
    tokenizers = {}
    for model_key, info in config.items():
        repo = info["hf_repo"]
        print(f"Loading tokenizer for {model_key} ({repo})...")
        tokenizers[model_key] = AutoTokenizer.from_pretrained(repo, trust_remote_code=True)
    return tokenizers


def analyze_outputs(output_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    tokenizers = load_tokenizers(MODEL_CONFIG)
    records = []

    json_files = sorted(output_dir.rglob("*.json"))
    if not json_files:
        raise FileNotFoundError(f"No .json files found under {output_dir.resolve()}")

    for file_path in json_files:
        try:
            raw_content = file_path.read_text(encoding="utf-8")
            payload = json.loads(raw_content)
            is_valid_json = True
        except json.JSONDecodeError:
            # Keep malformed outputs in the cost tally since those tokens were still generated
            payload = file_path.read_text(encoding="utf-8", errors="replace")
            is_valid_json = False

        # Handle files that contain a list of outputs vs. a single output object
        items = payload if isinstance(payload, list) else [payload]

        for idx, item in enumerate(items):
            model_key = infer_model_name(file_path, item)
            if model_key is None:
                print(f"Skipping {file_path} (item {idx}): could not identify model.")
                continue

            text = extract_generated_text(item)
            tokenizer = tokenizers[model_key]

            # Count exact output tokens without adding synthetic BOS/EOS special tokens
            output_tokens = len(tokenizer.encode(text, add_special_tokens=False))
            rate_per_1m = MODEL_CONFIG[model_key]["output_cost_per_1m"]
            cost = (output_tokens / 1_000_000) * rate_per_1m

            records.append(
                {
                    "model": model_key,
                    "file": str(file_path),
                    "item_index": idx,
                    "is_valid_json": is_valid_json,
                    "char_count": len(text),
                    "output_tokens": output_tokens,
                    "rate_per_1m": rate_per_1m,
                    "output_cost": cost,
                }
            )

    df = pd.DataFrame(records)
    if df.empty:
        raise ValueError("No records matched the configured models. Check folder/file naming.")

    summary = (
        df.groupby("model", as_index=False)
        .agg(
            num_outputs=("output_tokens", "count"),
            valid_json_rate=("is_valid_json", "mean"),
            total_output_tokens=("output_tokens", "sum"),
            mean_output_tokens=("output_tokens", "mean"),
            p95_output_tokens=("output_tokens", lambda s: s.quantile(0.95)),
            total_output_cost=("output_cost", "sum"),
            mean_cost_per_output=("output_cost", "mean"),
        )
        .sort_values("total_output_cost", ascending=False)
    )
    summary["valid_json_rate"] = (summary["valid_json_rate"] * 100).round(1)

    return df, summary


if __name__ == "__main__":
    per_item_df, summary_df = analyze_outputs(OUTPUT_DIR)

    print("\n=== Token & Output Cost Summary ===")
    print(summary_df.to_string(index=False))

    per_item_df.to_csv("token_cost_per_item.csv", index=False)
    summary_df.to_csv("token_cost_summary.csv", index=False)