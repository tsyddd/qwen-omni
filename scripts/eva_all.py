#!/usr/bin/env python
"""Evaluate baseline, AVCD, and deep-attention AVHBench outputs together."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-file", required=True)
    parser.add_argument("--avcd-file", required=True)
    parser.add_argument("--deep-attention-file", required=True)
    parser.add_argument("--output-file")
    args = parser.parse_args()

    files = {
        "base": args.base_file,
        "avcd": args.avcd_file,
        "deep-attention": args.deep_attention_file,
    }
    metrics = {method: evaluate(path) for method, path in files.items()}
    for method, result in metrics.items():
        print(
            f"{method}: accuracy={result['accuracy']:.4f} "
            f"({result['correct']}/{result['total']}), "
            f"yes_acc={result['yes_acc']:.4f}, no_acc={result['no_acc']:.4f}, "
            f"invalid={result['invalid_pred']}"
        )
    if args.output_file:
        output = Path(args.output_file)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(metrics, indent=2), encoding="utf-8")


def evaluate(path):
    total = correct = invalid = 0
    yes_total = yes_correct = no_total = no_correct = 0
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            answer = normalize(row["answer"])
            prediction = normalize(row["pred"])
            total += 1
            correct += prediction == answer
            invalid += prediction == "other"
            if answer == "yes":
                yes_total += 1
                yes_correct += prediction == answer
            elif answer == "no":
                no_total += 1
                no_correct += prediction == answer
    return {
        "total": total,
        "correct": correct,
        "accuracy": correct / total if total else 0.0,
        "invalid_pred": invalid,
        "yes_total": yes_total,
        "yes_correct": yes_correct,
        "yes_acc": yes_correct / yes_total if yes_total else 0.0,
        "no_total": no_total,
        "no_correct": no_correct,
        "no_acc": no_correct / no_total if no_total else 0.0,
    }


def normalize(value):
    text = str(value).strip().lower()
    if text.startswith("yes"):
        return "yes"
    if text.startswith("no"):
        return "no"
    return "other"


if __name__ == "__main__":
    main()
