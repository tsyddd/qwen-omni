#!/usr/bin/env python
"""Compare aggregate audio/video attention under a specific and a generic prompt."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qwen_omni_avh.cli_utils import DEFAULT_MODEL_PATH, DEFAULT_VIDEO_FOLDER, video_path  # noqa: E402
from qwen_omni_avh.plotting import plot_layer_head_heatmap  # noqa: E402
from qwen_omni_avh.runtime import decode_greedy_with_attention, layer_modality_rates, load_model_and_processor  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("video_id")
    parser.add_argument("--specific-prompt", default="Is the blue car making sound in the audio?")
    parser.add_argument("--generic-prompt", default="Describe the audio and video.")
    parser.add_argument("--model-path", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--video-folder", default=DEFAULT_VIDEO_FOLDER)
    parser.add_argument("--output-dir", default="outputs/question_relevance_attention")
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--eps", type=float, default=1e-6)
    parser.add_argument("--nframes", type=int, default=2)
    args = parser.parse_args()

    model, processor = load_model_and_processor(args.model_path)
    path = video_path(args.video_folder, args.video_id)
    _, specific_steps = decode_greedy_with_attention(
        model, processor, path, args.specific_prompt, args.max_new_tokens, nframes=args.nframes
    )
    _, generic_steps = decode_greedy_with_attention(
        model, processor, path, args.generic_prompt, args.max_new_tokens, nframes=args.nframes
    )
    specific = _aggregate(specific_steps)
    generic = _aggregate(generic_steps)
    audio_ratio = specific["audio"] / (generic["audio"] + args.eps)
    vision_ratio = specific["vision"] / (generic["vision"] + args.eps)

    output_dir = Path(args.output_dir)
    figure_dir = output_dir / f"{args.video_id}_figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "specific_prompt": args.specific_prompt,
        "generic_prompt": args.generic_prompt,
        "eps": args.eps,
        "specific_token_count": len(specific_steps),
        "generic_token_count": len(generic_steps),
        "audio_ratio": audio_ratio.tolist(),
        "vision_ratio": vision_ratio.tolist(),
    }
    (output_dir / f"{args.video_id}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    plot_layer_head_heatmap(audio_ratio, str(figure_dir / "aggregate_audio_ratio.png"), "audio ratio: specific / generic", "ratio")
    plot_layer_head_heatmap(
        vision_ratio, str(figure_dir / "aggregate_vision_ratio.png"), "vision ratio: specific / generic", "ratio"
    )


def _aggregate(steps):
    matrices = {"audio": [], "vision": []}
    for step in steps:
        rates = layer_modality_rates(step["record"])
        layers = sorted(rates)
        heads = max(len(rates[layer]) for layer in layers)
        audio = np.zeros((heads, max(layers) + 1))
        vision = np.zeros_like(audio)
        for layer in layers:
            for row in rates[layer]:
                audio[row["head"], layer] = row["audio_attention_rate"]
                vision[row["head"], layer] = row["vision_attention_rate"]
        matrices["audio"].append(audio)
        matrices["vision"].append(vision)
    if not matrices["audio"]:
        raise RuntimeError("No generated-token attention records were produced.")
    return {key: np.mean(values, axis=0) for key, values in matrices.items()}


if __name__ == "__main__":
    main()
