#!/bin/bash
A=../aiscientist-dhest; P=$A/processed-data; R=$A/data/biological-methods-for-engineers
G=RCP-AIaaS/moonshotai/Kimi-K3.1-Pro
OPTS="--model $G --max-tokens 16000 --attempts 5"
for e in bme_2025_mock_protocols bme_2025_mock_theory; do
  for m in Gemma-4 Qwen3.8-27B DeepSeek Apertus-v1.5-70B; do
    for h in baseline reason-then-answer; do
      echo "=== $h $e $m"
      .venv/bin/python grade_freetext.py $OPTS --rubric $R/$e.json --answers $P/$h/$m/solutions_$e.json \
        --out grades/grader_kimi/$h/$e/$m.jsonl
    done
    echo "=== tool-harness $e $m"
    .venv/bin/python grade_freetext.py $OPTS --rubric $R/$e.json --answers $P/tool-harness/$m/solutions_tools_$e.json \
      --out grades/grader_kimi/tool-harness/$e/$m.jsonl
  done
  for t in deepseek-apertus-qwen deepseek-gemma-apertus deepseek-gemma-qwen gemma-apertus-qwen; do
    echo "=== multi-agent-debate $e $t"
    .venv/bin/python grade_freetext.py $OPTS --debate-work best --rubric $R/$e.json \
      --answers $P/multi-agent-debate/$t/solutions_$e.json --out grades/grader_kimi/multi-agent-debate/$e/$t.jsonl
  done
done
