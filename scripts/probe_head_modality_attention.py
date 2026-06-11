#!/usr/bin/env python
"""Plot per-generated-token audio/video attention rates for every layer and head."""

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qwen_omni_avh.cli_utils import DEFAULT_MODEL_PATH, DEFAULT_VIDEO_FOLDER, token_text, video_path  # noqa: E402
from qwen_omni_avh.plotting import matrix_from_layer_rows, plot_layer_head_heatmap  # noqa: E402
from qwen_omni_avh.runtime import decode_greedy_with_attention, layer_modality_rates, load_model_and_processor  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("video_id")
    parser.add_argument("--prompt", default="Describe the audio and video.")
    parser.add_argument("--model-path", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--video-folder", default=DEFAULT_VIDEO_FOLDER)
    parser.add_argument("--output-dir", default="outputs/head_modality_attention")
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--nframes", type=int, default=2)
    args = parser.parse_args()

    model, processor = load_model_and_processor(args.model_path)
    generated, steps = decode_greedy_with_attention(
        model,
        processor,
        video_path(args.video_folder, args.video_id),
        args.prompt,
        max_new_tokens=args.max_new_tokens,
        nframes=args.nframes,
    )
    output_dir = Path(args.output_dir)
    figure_dir = output_dir / f"{args.video_id}_figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    records = []
    for step in steps:
        rates = layer_modality_rates(step["record"])
        text = token_text(processor.tokenizer, step["token_id"])
        records.append({"step": step["step"], "token_id": step["token_id"], "token_text": text, "layers": rates})
        for layer, head_rows in rates.items():
            for row in head_rows:
                rows.append({"step": step["step"], "token_id": step["token_id"], "token_text": text, "layer": layer, **row})
        safe = _safe_name(text)
        plot_layer_head_heatmap(
            matrix_from_layer_rows(rates, "audio_attention_rate"),
            str(figure_dir / f"step_{step['step']:03d}_{safe}_audio.png"),
            f"step={step['step']} token={text!r} audio",
            "attention rate",
        )
        plot_layer_head_heatmap(
            matrix_from_layer_rows(rates, "vision_attention_rate"),
            str(figure_dir / f"step_{step['step']:03d}_{safe}_vision.png"),
            f"step={step['step']} token={text!r} vision",
            "attention rate",
        )

    (output_dir / f"{args.video_id}.json").write_text(
        json.dumps({"prompt": args.prompt, "generated_ids": generated, "records": records}, indent=2),
        encoding="utf-8",
    )
    with (output_dir / f"{args.video_id}.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys() if rows else [])
        if rows:
            writer.writeheader()
            writer.writerows(rows)


def _safe_name(text):
    value = "".join(character if character.isalnum() else "_" for character in text.strip())
    return value[:32] or "token"


if __name__ == "__main__":
    main()
