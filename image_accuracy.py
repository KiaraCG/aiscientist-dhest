#!/usr/bin/env python3
"""Accuracy on image vs. non-image questions, per harness and model/debate setup.

Expected layout:
    data/signals-and-systems/<exam_id>.json        ground truth
    processed-data/<harness>/<setup>/**/*.json     model answers

A question counts as an image question if its image_path is not null.
"""

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

MODEL_ID = {
    "CSCS-Inference/swiss-ai/Apertus-v1.5-70B": "Apertus-v1.5-70B",
    "RCP-AIaaS/deepseek-ai/DeepSeek-V4.1-Flash-1017": "DeepSeek",
    "CSCS-Inference/google/gemma-4-31B-it": "Gemma-4",
    "SwissAI-Research/Qwen/Qwen3.8-27B": "Qwen3.8-27B",
}

GROUPS = ("image", "no_image", "all")


def warn(message):
    print(f"WARNING: {message}", file=sys.stderr)


def load_json(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        warn(f"cannot read {path}: {error}")
        return None


def normalize(answer):
    """'b', ' B ' and 'B' are the same choice. Missing answers become ''."""
    return str(answer).strip().upper() if answer is not None else ""


def load_truth(truth_dir):
    """Return {exam_id: {question_id: (correct_answer, has_image)}}."""
    truth = {}
    for path in sorted(truth_dir.glob("*.json")):
        data = load_json(path)
        if not isinstance(data, dict) or "questions" not in data:
            continue
        truth[path.stem] = {
            q["id"]: (normalize(q["answer"]), q.get("image_path") is not None)
            for q in data["questions"]
            if "answer" in q  # free-text questions have no choice to compare
        }
    return truth


def evaluate(results_dir, truth):
    """Return {(harness, setup): {"counts": Counter, "files": Counter}}."""
    stats = defaultdict(lambda: {"counts": Counter(), "files": Counter()})
    skipped = Counter()

    for path in sorted(results_dir.glob("*/*/**/*.json")):
        harness, setup = path.relative_to(results_dir).parts[:2]
        data = load_json(path)
        if not isinstance(data, dict) or "answers" not in data:
            skipped[(harness, setup, "no 'answers' list")] += 1
            continue

        exam_id = data.get("examId")
        if not truth.get(exam_id):
            skipped[(harness, setup, f"no multiple-choice ground truth for {exam_id}")] += 1
            continue
        questions = truth[exam_id]

        answers = data["answers"]
        if not any("answer" in a for a in answers):
            skipped[(harness, setup, f"free-text format ({exam_id})")] += 1
            continue

        predicted = {a["id"]: normalize(a.get("answer")) for a in answers}
        unknown = predicted.keys() - questions.keys()
        if unknown:
            warn(f"{path}: ignoring unknown question ids {sorted(unknown)}")

        entry = stats[(harness, setup)]
        entry["files"][exam_id] += 1

        # Loop over the ground truth, so unanswered questions count as wrong.
        for question_id, (correct, has_image) in questions.items():
            group = "image" if has_image else "no_image"
            answer = predicted.get(question_id, "")
            for name in (group, "all"):
                entry["counts"][name, "total"] += 1
                entry["counts"][name, "correct"] += answer == correct
                entry["counts"][name, "missing"] += answer == ""

    for (harness, setup, reason), n in sorted(skipped.items()):
        warn(f"skipped {n} file(s) in {harness}/{setup}: {reason}")
    return stats


def build_rows(stats):
    names = {**MODEL_ID, **{short: short for short in MODEL_ID.values()}}
    rows = []
    for (harness, setup), entry in sorted(stats.items()):
        counts = entry["counts"]
        row = {"harness": harness, "setup": names.get(setup, setup)}
        for group in GROUPS:
            total = counts[group, "total"]
            row[f"{group}_correct"] = counts[group, "correct"]
            row[f"{group}_total"] = total
            row[f"{group}_acc"] = 100 * counts[group, "correct"] / total if total else None
        both = row["image_total"] and row["no_image_total"]
        row["delta"] = row["image_acc"] - row["no_image_acc"] if both else None
        row["missing"] = counts["all", "missing"]
        row["files"] = sum(entry["files"].values())
        row["exams"] = len(entry["files"])
        rows.append(row)

        repeated = {exam: n for exam, n in entry["files"].items() if n > 1}
        if repeated:
            warn(f"{harness}/{setup}: several files per exam, all pooled: {repeated}")
    return rows


def format_table(rows):
    def accuracy(row, group):
        if row[f"{group}_acc"] is None:
            return "-"
        return f"{row[f'{group}_acc']:.1f}% ({row[f'{group}_correct']}/{row[f'{group}_total']})"

    header = ["Harness", "Model / setup", "Image", "No image",
              "Delta (pp)", "Overall", "Missing", "Files"]
    table = [
        [
            row["harness"],
            row["setup"],
            accuracy(row, "image"),
            accuracy(row, "no_image"),
            "-" if row["delta"] is None else f"{row['delta']:+.1f}",
            accuracy(row, "all"),
            str(row["missing"]),
            str(row["files"]),
        ]
        for row in rows
    ]
    widths = [max(len(line[i]) for line in [header, *table]) for i in range(len(header))]

    def render(line):
        cells = (c.ljust(w) if i < 2 else c.rjust(w)
                 for i, (c, w) in enumerate(zip(line, widths)))
        return "| " + " | ".join(cells) + " |"

    separator = "|" + "|".join("-" * (w + 2) for w in widths) + "|"
    lines = [render(header), separator]
    for i, line in enumerate(table):
        if i and line[0] != table[i - 1][0]:
            lines.append(separator.replace("-", "="))
        lines.append(render(line))
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", type=Path, default=Path("processed-data"))
    parser.add_argument("--truth", type=Path, default=Path("data/signals-and-systems"))
    parser.add_argument("--csv", type=Path, help="also write the table to this CSV file")
    args = parser.parse_args()

    truth = load_truth(args.truth)
    if not truth:
        sys.exit(f"No ground-truth exams found in {args.truth}")

    rows = build_rows(evaluate(args.results, truth))
    if not rows:
        sys.exit(f"No gradable result files found under {args.results}")

    print(format_table(rows))

    if len({row["all_total"] for row in rows}) > 1:
        warn("rows cover different numbers of questions, so compare them with care")

    if args.csv:
        with open(args.csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()