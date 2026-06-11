#!/usr/bin/env python
"""Plot per-layer, per-head audio/video semantic resonance."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qwen_omni_avh.cli_utils import DEFAULT_MODEL_PATH, DEFAULT_VIDEO_FOLDER, video_path  # noqa: E402
from qwen_omni_avh.plotting import plot_layer_head_heatmap  # noqa: E402
from qwen_omni_avh.runtime import (  # noqa: E402
    OmniAttentionTracer,
    build_inputs,
    cross_modal_resonance_for_layer,
    load_model_and_processor,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("video_id")
    parser.add_argument("--prompt", default="Describe the audio and video.")
    parser.add_argument("--model-path", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--video-folder", default=DEFAULT_VIDEO_FOLDER)
    parser.add_argument("--output-dir", default="outputs/cross_modal_resonance")
    parser.add_argument("--nframes", type=int, default=2)
    args = parser.parse_args()

    model, processor = load_model_and_processor(args.model_path)
    thinker = model.thinker
    inputs = build_inputs(
        processor,
        video_path(args.video_folder, args.video_id),
        args.prompt,
        device=next(thinker.parameters()).device,
        dtype=next(thinker.parameters()).dtype,
        nframes=args.nframes,
    )
    with OmniAttentionTracer(thinker) as tracer:
        _, record = tracer.forward(thinker, inputs)
    layers = sorted(record["layers"])
    heads = record["layers"][layers[0]]["attention"].shape[1]
    matrix = np.zeros((heads, max(layers) + 1), dtype=float)
    rows = []
    for layer in layers:
        scores = cross_modal_resonance_for_layer(record, layer)
        for head, score in enumerate(scores.tolist()):
            matrix[head, layer] = score
            rows.append({"layer": layer, "head": head, "resonance": score})

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / f"{args.video_id}.json").write_text(
        json.dumps({"prompt": args.prompt, "rows": rows}, indent=2),
        encoding="utf-8",
    )
    plot_layer_head_heatmap(
        matrix,
        str(output_dir / f"{args.video_id}_resonance.png"),
        "Audio/video semantic resonance",
        "cosine similarity",
        vmin=-1,
        vmax=1,
    )


if __name__ == "__main__":
    main()
