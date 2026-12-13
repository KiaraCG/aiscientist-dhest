# Grading and Meta-Harness (Marta Llull)

Code only: exams, solutions, rubrics, model answers and grades are NOT included (kept private to avoid benchmark contamination).
API key: export `SWISSAI_RESEARCH_API_KEY` in your shell; it is never stored in a file.

## Grading
- `grade_json.py`: multiple choice by exact match with the official key (no LLM); majority-vote ties scored strict or split.
- `grade_freetext.py`: free text, one LLM call per question part, scored per rubric criterion (open models only, Swiss AI API).
- `summarize_grades.py`: table of scores per model, harness and exam.
- `consensus_breakdown.py`: majority-vote accuracy by number of agreeing models.
- `grade_bme.sh`: Slurm job grading all BME configurations.

## Meta-Harness (`meta_harness/`)
Automatic harness search following Lee et al. (2026): an open proposer model (Kimi K3.1 Pro) writes new harness code from earlier candidates' code, scores and failed questions (never the answer key).
- `run_meta.py`: outer search loop; `evaluate.py`: scores a harness; `llm.py`: model wrapper with call limits and traces.
- `seeds/`: starting harnesses. See `meta_harness/README.md` for usage.
