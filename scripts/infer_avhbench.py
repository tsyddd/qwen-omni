#!/usr/bin/env python
"""Batch AVHBench inference for Qwen2.5-Omni."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qwen_omni_avh.cli_utils import (  # noqa: E402
    DEFAULT_MODEL_PATH,
    DEFAULT_QUESTION_FILE,
    DEFAULT_VIDEO_FOLDER,
    load_questions,
    video_path,
)
from qwen_omni_avh.runtime import DeepAttentionConfig, infer_yes_no, load_model_and_processor  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--video-folder", default=DEFAULT_VIDEO_FOLDER)
    parser.add_argument("--question-file", default=DEFAULT_QUESTION_FILE)
    parser.add_argument("--output-file", required=True)
    parser.add_argument("--trace-path")
    parser.add_argument("--method", choices=("base", "avcd", "deep-attention"), default="base")
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--num-chunks", type=int, default=1)
    parser.add_argument("--chunk-idx", type=int, default=0)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--nframes", type=int, default=2)
    parser.add_argument("--max-pixels", type=int, default=360 * 420)
    parser.add_argument("--video-start", type=float, default=0.0)
    parser.add_argument("--video-end", type=float, default=10.0)
    parser.add_argument("--avcd-alpha", type=float, default=1.0)
    parser.add_argument("--mid-layer-start", type=int, default=20)
    parser.add_argument("--mid-layer-end", type=int, default=32)
    parser.add_argument("--gamma-0", type=float, default=0.15)
    args = parser.parse_args()

    model, processor = load_model_and_processor(args.model_path, args.device_map, args.dtype)
    deep_config = DeepAttentionConfig(
        mid_layer_start=args.mid_layer_start,
        mid_layer_end=args.mid_layer_end,
        gamma_0=args.gamma_0,
    )
    rows = load_questions(args.question_file, args.num_chunks, args.chunk_idx)
    if args.limit is not None:
        rows = rows[: args.limit]
    output = Path(args.output_file)
    output.parent.mkdir(parents=True, exist_ok=True)
    trace = Path(args.trace_path) if args.trace_path else None
    if trace:
        trace.parent.mkdir(parents=True, exist_ok=True)

    with output.open("w", encoding="utf-8") as answer_handle:
        trace_handle = trace.open("w", encoding="utf-8") if trace else None
        try:
            for index, sample in enumerate(rows):
                prediction, metadata = infer_yes_no(
                    model=model,
                    processor=processor,
                    video_path=video_path(args.video_folder, sample["video_id"]),
                    question=sample["text"],
                    method=args.method,
                    avcd_alpha=args.avcd_alpha,
                    deep_config=deep_config,
                    nframes=args.nframes,
                    max_pixels=args.max_pixels,
                    video_start=args.video_start,
                    video_end=args.video_end,
                )
                result = {
                    "id": sample["video_id"],
                    "question": sample["text"],
                    "answer": sample.get("label"),
                    "pred": prediction,
                    "method": args.method,
                }
                answer_handle.write(json.dumps(result, ensure_ascii=False) + "\n")
                answer_handle.flush()
                if trace_handle:
                    trace_handle.write(json.dumps({"index": index, **result, **metadata}, ensure_ascii=False) + "\n")
                    trace_handle.flush()
        finally:
            if trace_handle:
                trace_handle.close()


if __name__ == "__main__":
    main()
