"""Shared Qwen2.5-Omni runtime for AVH inference and attention analysis."""

from __future__ import annotations

import contextlib
import logging
import math
import warnings
from dataclasses import dataclass
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F


@dataclass
class ModalitySpans:
    audio_mask: torch.Tensor
    video_mask: torch.Tensor

    @property
    def av_mask(self) -> torch.Tensor:
        return self.audio_mask | self.video_mask


@dataclass
class DeepAttentionConfig:
    mid_layer_start: int = 20
    mid_layer_end: int = 32
    gamma_0: float = 0.15
    generic_prompt: str = "Describe the audio and video."
    eps: float = 1e-6


def load_model_and_processor(model_path: str, device_map: str = "auto", dtype: str = "bfloat16"):
    _configure_quiet_runtime()
    try:
        from qwen_omni_avh.modeling_qwen2_5_omni_avh import Qwen2_5OmniForConditionalGeneration
        from transformers import Qwen2_5OmniProcessor
    except ImportError as exc:
        raise RuntimeError(
            "Qwen2.5-Omni is unavailable in this Python environment. "
            "Activate the environment containing transformers.models.qwen2_5_omni."
        ) from exc

    torch_dtype = getattr(torch, dtype)
    model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
        model_path,
        torch_dtype=torch_dtype,
        device_map=device_map,
        attn_implementation="sdpa",
    )
    model.disable_talker()
    model.eval()
    processor = Qwen2_5OmniProcessor.from_pretrained(model_path)
    return model, processor


def _configure_quiet_runtime():
    warnings.filterwarnings("ignore", message=r".*librosa\.core\.audio\.__audioread_load.*", category=FutureWarning)
    warnings.filterwarnings("ignore", message=r".*Deprecated as of librosa version.*", category=FutureWarning)
    warning_filter = _MessageFilter(
        (
            "Unused or unrecognized kwargs:",
            "System prompt modified, audio output may not work as expected.",
        )
    )
    logging.getLogger().addFilter(warning_filter)
    logging.getLogger("transformers.image_utils").addFilter(warning_filter)


class _MessageFilter(logging.Filter):
    def __init__(self, prefixes):
        super().__init__()
        self.prefixes = tuple(prefixes)

    def filter(self, record):
        message = record.getMessage()
        return not any(prefix in message for prefix in self.prefixes)


def build_inputs(
    processor,
    video_path: str,
    question: str,
    device,
    dtype: torch.dtype = torch.bfloat16,
    use_audio_in_video: bool = True,
    nframes: int = 2,
    max_pixels: int = 360 * 420,
    video_start: float = 0.0,
    video_end: float = 10.0,
) -> Dict[str, torch.Tensor]:
    try:
        from qwen_omni_utils import process_mm_info
    except ImportError as exc:
        raise RuntimeError("Install qwen-omni-utils before running Qwen2.5-Omni inference.") from exc

    conversation = _conversation(
        video_path=video_path,
        question=question,
        nframes=nframes,
        max_pixels=max_pixels,
        video_start=video_start,
        video_end=video_end,
    )
    text = processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)
    audios, images, videos = process_mm_info(conversation, use_audio_in_video=use_audio_in_video)
    inputs = processor(
        text=text,
        audio=audios,
        images=images,
        videos=videos,
        return_tensors="pt",
        padding=True,
        use_audio_in_video=use_audio_in_video,
    )
    for key, value in list(inputs.items()):
        if not torch.is_tensor(value):
            continue
        if value.is_floating_point():
            inputs[key] = value.to(device=device, dtype=dtype)
        else:
            inputs[key] = value.to(device=device)
    inputs["use_audio_in_video"] = use_audio_in_video
    return dict(inputs)


def infer_yes_no(
    model,
    processor,
    video_path: str,
    question: str,
    method: str = "base",
    avcd_alpha: float = 1.0,
    deep_config: Optional[DeepAttentionConfig] = None,
    **input_kwargs,
) -> Tuple[str, Dict[str, object]]:
    thinker = model.thinker
    tokenizer = processor.tokenizer
    device = next(thinker.parameters()).device
    dtype = next(thinker.parameters()).dtype
    prompt = question + " Answer yes or no."
    inputs = build_inputs(processor, video_path, prompt, device=device, dtype=dtype, **input_kwargs)

    if method == "base":
        logits = _forward_logits(thinker, inputs)
        return _select_yes_no(logits, tokenizer), {"method": "base"}

    if method == "avcd":
        no_audio_inputs = build_inputs(
            processor,
            video_path,
            prompt,
            device=device,
            dtype=dtype,
            use_audio_in_video=False,
            **_without(input_kwargs, "use_audio_in_video"),
        )
        logits = _forward_logits(thinker, inputs)
        no_audio_logits = _forward_logits(thinker, no_audio_inputs)
        fused_logits = logits + float(avcd_alpha) * (logits - no_audio_logits)
        return _select_yes_no(fused_logits, tokenizer), {
            "method": "avcd",
            "avcd_alpha": float(avcd_alpha),
        }

    if method != "deep-attention":
        raise ValueError(f"Unsupported method: {method}")

    config = deep_config or DeepAttentionConfig()
    generic_inputs = build_inputs(
        processor,
        video_path,
        config.generic_prompt,
        device=device,
        dtype=dtype,
        **input_kwargs,
    )
    with OmniAttentionTracer(thinker) as tracer:
        specific_logits, specific = tracer.forward(thinker, inputs)
        _, generic = tracer.forward(thinker, generic_inputs)
        layer_scores = score_layers(specific, generic, config)
        selected = _select_layer(layer_scores, specific)
        gamma = float(config.gamma_0) * math.exp(-(float(selected) - float(config.mid_layer_start)))
        tracer.configure_fusion(selected_layer=selected, gamma=gamma)
        fused_logits, fused = tracer.forward(thinker, inputs)
    return _select_yes_no(fused_logits, tokenizer), {
        "method": "deep-attention",
        "selected_deep_layer": int(selected),
        "gamma": float(gamma),
        "layer_scores": {str(k): float(v) for k, v in layer_scores.items()},
        "fused_nonfinite": bool(fused.get("nonfinite", False)),
        "fusion": fused.get("fusion", {}),
        "baseline_top": _topk(specific_logits, tokenizer),
        "fused_top": _topk(fused_logits, tokenizer),
    }


class OmniAttentionTracer(contextlib.AbstractContextManager):
    """Control AVH instrumentation implemented inside the local Omni attention class."""

    def __init__(self, thinker):
        self.thinker = thinker
        self.text_config = thinker.model.config
        self.spans: Optional[ModalitySpans] = None
        self.selected_layer: Optional[int] = None
        self.gamma = 0.0
        self._previous_state = None

    def __enter__(self):
        self._previous_state = getattr(self.text_config, "_avh_state", None)
        return self

    def __exit__(self, exc_type, exc, tb):
        if self._previous_state is None and hasattr(self.text_config, "_avh_state"):
            delattr(self.text_config, "_avh_state")
        else:
            self.text_config._avh_state = self._previous_state
        return False

    def configure_fusion(self, selected_layer: Optional[int], gamma: float):
        self.selected_layer = selected_layer
        self.gamma = float(gamma)

    def forward(self, thinker, inputs: Mapping[str, object], output_hidden_states: bool = True):
        self.spans = resolve_modality_spans(thinker, inputs["input_ids"])
        self.text_config._avh_state = {
            "enabled": True,
            "records": {},
            "selected_layer": self.selected_layer,
            "gamma": self.gamma,
            "av_mask": self.spans.av_mask,
        }
        kwargs = dict(inputs)
        kwargs.update(
            return_dict=True,
            use_cache=False,
            output_attentions=False,
            output_hidden_states=output_hidden_states,
        )
        with torch.inference_mode():
            outputs = thinker(**kwargs)
        state = getattr(self.text_config, "_avh_state", {})
        record = {
            "layers": state.get("records", {}),
            "spans": self.spans,
            "hidden_states": outputs.hidden_states,
            "nonfinite": not bool(torch.isfinite(outputs.logits).all().item()),
            "fusion": state.get("last_fusion", {}),
        }
        return outputs.logits[:, -1, :].float(), record


def decode_greedy_with_attention(
    model,
    processor,
    video_path: str,
    prompt: str,
    max_new_tokens: int = 16,
    **input_kwargs,
):
    thinker = model.thinker
    tokenizer = processor.tokenizer
    device = next(thinker.parameters()).device
    dtype = next(thinker.parameters()).dtype
    inputs = build_inputs(processor, video_path, prompt, device=device, dtype=dtype, **input_kwargs)
    generated = []
    steps = []
    with OmniAttentionTracer(thinker) as tracer:
        for step in range(max_new_tokens):
            logits, record = tracer.forward(thinker, inputs)
            token_id = int(torch.argmax(logits[0]).item())
            steps.append({"step": step, "token_id": token_id, "record": record})
            generated.append(token_id)
            if token_id == tokenizer.eos_token_id:
                break
            inputs = _append_token(inputs, token_id)
    return generated, steps


def score_layers(specific, generic, config: DeepAttentionConfig) -> Dict[int, float]:
    spans = specific["spans"]
    generic_spans = generic["spans"]
    scores = {}
    common = sorted(set(specific["layers"]) & set(generic["layers"]))
    for layer_idx in common:
        if layer_idx < config.mid_layer_start or layer_idx > config.mid_layer_end:
            continue
        attn = specific["layers"][layer_idx]["attention"][0, :, 0, :]
        generic_attn = generic["layers"][layer_idx]["attention"][0, :, 0, :]
        audio = attn[:, spans.audio_mask].sum(dim=-1)
        generic_audio = generic_attn[:, generic_spans.audio_mask].sum(dim=-1)
        relevance = audio / (generic_audio + float(config.eps))
        resonance = cross_modal_resonance_for_layer(specific, layer_idx)
        scores[layer_idx] = float((relevance * resonance.clamp(min=0)).mean().item())
    return scores


def cross_modal_resonance_for_layer(record, layer_idx: int) -> torch.Tensor:
    spans = record["spans"]
    attn = record["layers"][layer_idx]["attention"][0, :, 0, :]
    hidden_states = record["hidden_states"]
    hidden = hidden_states[min(layer_idx + 1, len(hidden_states) - 1)][0].detach().float().cpu()
    audio_weights = _normalized_rows(attn[:, spans.audio_mask])
    video_weights = _normalized_rows(attn[:, spans.video_mask])
    audio_features = audio_weights @ hidden[spans.audio_mask]
    video_features = video_weights @ hidden[spans.video_mask]
    return F.cosine_similarity(audio_features, video_features, dim=-1)


def resolve_modality_spans(thinker, input_ids: torch.Tensor) -> ModalitySpans:
    config = thinker.config
    audio_id = _config_id(config, "audio_token_index", "audio_token_id")
    video_id = _config_id(config, "video_token_index", "video_token_id")
    ids = input_ids[0]
    audio_mask = ids == int(audio_id)
    video_mask = ids == int(video_id)
    if not bool(audio_mask.any().item()):
        raise RuntimeError("No audio placeholder tokens found. Ensure use_audio_in_video=True.")
    if not bool(video_mask.any().item()):
        raise RuntimeError("No video placeholder tokens found.")
    return ModalitySpans(audio_mask=audio_mask.detach().cpu(), video_mask=video_mask.detach().cpu())


def layer_modality_rates(record) -> Dict[int, List[Dict[str, float]]]:
    spans = record["spans"]
    result = {}
    for layer_idx, values in record["layers"].items():
        attn = values["attention"][0, :, 0, :]
        rows = []
        for head_idx in range(attn.shape[0]):
            rows.append(
                {
                    "head": head_idx,
                    "audio_attention_rate": float(attn[head_idx, spans.audio_mask].sum().item()),
                    "vision_attention_rate": float(attn[head_idx, spans.video_mask].sum().item()),
                }
            )
        result[layer_idx] = rows
    return result


def _last_query_scores(module, hidden_states, position_embeddings, attention_mask):
    from transformers.models.qwen2_5_omni.modeling_qwen2_5_omni import (
        apply_multimodal_rotary_pos_emb,
        repeat_kv,
    )

    bsz, q_len, _ = hidden_states.shape
    query = module.q_proj(hidden_states).view(bsz, q_len, -1, module.head_dim).transpose(1, 2)
    key = module.k_proj(hidden_states).view(bsz, q_len, -1, module.head_dim).transpose(1, 2)
    value = module.v_proj(hidden_states).view(bsz, q_len, -1, module.head_dim).transpose(1, 2)
    cos, sin = position_embeddings
    query, key = apply_multimodal_rotary_pos_emb(query, key, cos, sin, module.rope_scaling["mrope_section"])
    key = repeat_kv(key, module.num_key_value_groups)
    value = repeat_kv(value, module.num_key_value_groups)
    scaling = getattr(module, "scaling", module.head_dim**-0.5)
    scores = torch.matmul(query[:, :, -1:, :], key.transpose(2, 3)) * scaling
    if attention_mask is not None:
        scores = scores + attention_mask[:, :, -1:, : key.shape[-2]]
    return scores, value


def _conversation(video_path, question, nframes, max_pixels, video_start, video_end):
    return [
        {"role": "system", "content": [{"type": "text", "text": "You are a helpful assistant."}]},
        {
            "role": "user",
            "content": [
                {
                    "type": "video",
                    "video": video_path,
                    "video_start": float(video_start),
                    "video_end": float(video_end),
                    "nframes": int(nframes),
                    "max_pixels": int(max_pixels),
                },
                {"type": "text", "text": question},
            ],
        },
    ]


def _forward_logits(thinker, inputs):
    kwargs = dict(inputs)
    kwargs.update(return_dict=True, use_cache=False)
    with torch.inference_mode():
        outputs = thinker(**kwargs)
    return outputs.logits[:, -1, :].float()


def _select_yes_no(logits, tokenizer):
    yes = _candidate_ids(tokenizer, ("Yes", " yes", " yes.", "Yes."))
    no = _candidate_ids(tokenizer, ("No", " no", " no.", "No."))
    yes_score = torch.stack([logits[0, token_id] for token_id in yes]).max()
    no_score = torch.stack([logits[0, token_id] for token_id in no]).max()
    return "Yes" if yes_score >= no_score else "No"


def _candidate_ids(tokenizer, texts: Sequence[str]) -> List[int]:
    result = []
    for text in texts:
        ids = tokenizer.encode(text, add_special_tokens=False)
        if ids:
            token_id = int(ids[0])
            if token_id not in result:
                result.append(token_id)
    if not result:
        raise RuntimeError(f"Could not resolve token ids for {texts}")
    return result


def _topk(logits, tokenizer, k: int = 5):
    values, ids = torch.topk(logits[0], k=k)
    return [
        {"token_id": int(token_id), "token": tokenizer.decode([int(token_id)]), "score": float(score)}
        for score, token_id in zip(values.tolist(), ids.tolist())
    ]


def _select_layer(layer_scores, specific):
    if layer_scores:
        return max(layer_scores.items(), key=lambda item: item[1])[0]
    else:
        raise   RuntimeError(f"layer_scores error")
    return max(specific["layers"])


def _normalized_rows(values):
    return values / values.sum(dim=-1, keepdim=True).clamp(min=1e-6)


def _append_token(inputs, token_id):
    updated = dict(inputs)
    token = torch.tensor([[token_id]], device=inputs["input_ids"].device, dtype=inputs["input_ids"].dtype)
    updated["input_ids"] = torch.cat([inputs["input_ids"], token], dim=1)
    if "attention_mask" in inputs:
        one = torch.ones_like(token)
        updated["attention_mask"] = torch.cat([inputs["attention_mask"], one], dim=1)
    return updated


def _config_id(config, *names):
    for name in names:
        value = getattr(config, name, None)
        if value is not None:
            return value
    raise RuntimeError(f"Missing config token id: {names}")


def _without(mapping, *keys):
    return {key: value for key, value in mapping.items() if key not in keys}
