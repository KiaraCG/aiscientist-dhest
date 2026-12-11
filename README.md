# aiscientist-dhest

LLM exam-taking experiments for ETH D-HEST courses. Models are queried through the [SwissAI](https://api.swissai.svc.cscs.ch) chat-completions API (`SWISSAI_RESEARCH_API_KEY`). Each harness writes answers to JSON; gold answers live in the exam files under `data/`.

## Harnesses

Each lettered solver has a multiple-choice script and (except majority vote) a free-text counterpart.

| Harness | MC | Free-text | What it does |
|---|---|---|---|
| **Baseline** | `solve_exam_a.py` | `solve_exam_a_freetext.py` | Direct answer only (letter, or `<final>` per part). |
| **Reason-then-answer** | `solve_exam_b.py` | `solve_exam_b_freetext.py` | Step-by-step reasoning, then the answer. |
| **Multi-model sampling** | `solve_exam_c.py` | — | Majority vote over precomputed outputs from Gemma, Qwen, DeepSeek, and Apertus. |
| **Multi-agent debate** | `solve_exam_d.py` | `solve_exam_d_freetext.py` | Three debaters (independent, then critique), then a separate judge. |
| **Tool harness** | `solve_exam_e.py` | `solve_exam_e_freetext.py` | Native `run_python` tool (numpy / scipy / sympy) in a sandboxed subprocess. |
| **Meta-harness** | `meta_runs/` | — | Iterative proposer loop: each iteration writes a `harness.py`, scores it on a 50-question MC subset, and keeps traces under `NNN_iter/`. |

Shared API helpers for the free-text solvers are in `swissai_client.py`. `prompt.txt` is a snapshot of the original baseline MC prompt.

## Data

Exams are JSON under `data/<course>/`. Figures (when used) sit next to them as `images_merged/` or `images_task_only/`.

**Signals and Systems** (`data/signals-and-systems/`)

- MC: `2017_autumn`, `2019_autumn_mc_only`, `2020_autumn`, `2021_autumn` (plus `dummy_exam`)
- Free-text: `2018_autumn_freetext`, `2019_autumn_freetext`

**Biological Methods for Engineers** (`data/biological-methods-for-engineers/`)

- Free-text mock: `bme_2025_mock_theory`, `bme_2025_mock_protocols`

MC items use `options` + `answer`. Free-text items use `parts` with `final_answer`, `solution`, and a `rubric`.

## Models

| Short name | API `model_name` |
|---|---|
| Apertus-v1.5-70B | `CSCS-Inference/swiss-ai/Apertus-v1.5-70B` |
| DeepSeek | `RCP-AIaaS/deepseek-ai/DeepSeek-V4.1-Flash-1017` |
| Gemma-4 | `CSCS-Inference/google/gemma-4-31B-it` |
| Qwen3.8-27B | `SwissAI-Research/Qwen/Qwen3.8-27B` |

`probe_tool_support.py` checks native tool calling and writes `model_capabilities.json`. All four models above currently report `supports_native_tools: true`.

## Run

```bash
export SWISSAI_RESEARCH_API_KEY=...

python solve_exam_a.py --exam_dir signals-and-systems --exam_id 2020_autumn \
  --model_name CSCS-Inference/swiss-ai/Apertus-v1.5-70B

python solve_exam_b_freetext.py --exam_dir signals-and-systems --exam_id 2019_autumn_freetext \
  --model_name CSCS-Inference/google/gemma-4-31B-it

python solve_exam_c.py --output_dir processed-data/reason-then-answer --exam_id 2020_autumn

python solve_exam_d.py --exam_dir signals-and-systems --exam_id 2017_autumn \
  --debater_models CSCS-Inference/google/gemma-4-31B-it,CSCS-Inference/swiss-ai/Apertus-v1.5-70B,SwissAI-Research/Qwen/Qwen3.8-27B \
  --judge_model RCP-AIaaS/deepseek-ai/DeepSeek-V4.1-Flash-1017

python solve_exam_e.py --exam_dir signals-and-systems --exam_id 2020_autumn \
  --model_name RCP-AIaaS/deepseek-ai/DeepSeek-V4.1-Flash-1017
```

Useful flags (where supported): `--question_id`, `--enable_thinking`, `--debug`, `--max_tool_rounds`. Calls are rate-limited to about 14/min. On a Slurm cluster:

```bash
sbatch run_exam_taker.sh solve_exam_a.py --exam_dir signals-and-systems --exam_id 2020_autumn \
  --model_name CSCS-Inference/swiss-ai/Apertus-v1.5-70B
```

## Outputs

Canonical results are under `processed-data/`:

```
processed-data/
  baseline/{model}/
  reason-then-answer/{model}/
  majority-vote-baseline/
  majority-vote-reason-then-answer/
  multi-agent-debate/{debater-combo}/
  tool-harness/{model}/          # solutions_tools_*.json + traces_tools_*.json
```

Older MC solvers (`solve_exam_a.py`, `solve_exam_b.py`, `solve_exam_d.py`) still default to `llm_output/`. Override `--output_json` on the tool harness if you need a custom path.

`meta_runs/` holds proposer iterations (`harness.py`, `rationale.md`, `results.jsonl`, `score.json`). `run1` and `run2` are the main loops; `*_test` and `test` are smaller checks. On the 50-question MC subset used there, `run2/006_iter` is the strongest scored candidate (76%).

## Cost analysis

Offline token/cost scripts (Hugging Face tokenizers + imputed CHF per 1M output tokens):

- `token_cost_analysis.py` — baseline
- `token_cost_analysis_mad.py` — multi-agent debate
- `token_cost_analysis_tool.py` — tool harness
- `token_cost_analysis_meta_harness.py` — `meta_runs/`

They write CSVs such as `token_cost_summary.csv`, `mad_token_cost_summary.csv`, and `tool_harness_token_cost_summary.csv`.
