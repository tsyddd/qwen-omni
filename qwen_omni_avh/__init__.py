"""Qwen2.5-Omni utilities for AVHBench inference and attention probes."""

from .runtime import (
    DeepAttentionConfig,
    OmniAttentionTracer,
    build_inputs,
    decode_greedy_with_attention,
    infer_yes_no,
    load_model_and_processor,
)

__all__ = [
    "DeepAttentionConfig",
    "OmniAttentionTracer",
    "build_inputs",
    "decode_greedy_with_attention",
    "infer_yes_no",
    "load_model_and_processor",
]
