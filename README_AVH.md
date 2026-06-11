# Qwen2.5-Omni AVHBench Tools

Use the environment that contains Qwen2.5-Omni support:

```bash
conda run -n qwen_omni python scripts/infer_avhbench.py --help
```

## Batch Inference

Baseline:

```bash
conda run -n qwen_omni python scripts/infer_avhbench.py \
  --method base \
  --output-file outputs/avh_base_v2.jsonl
```

Audio-contrastive decoding:

```bash
conda run -n qwen_omni python scripts/infer_avhbench.py \
  --method avcd \
  --avcd-alpha 1.0 \
  --output-file outputs/avh_avcd_v2.jsonl
```

Deep attention fusion:

```bash
conda run -n qwen_omni python scripts/infer_avhbench.py \
  --method deep-attention \
  --trace-path outputs/avh_deep_attention_trace_v2.jsonl \
  --output-file outputs/avh_deep_attention_v2.jsonl
```

Use `--num-chunks N --chunk-idx K` to split evaluation across GPUs.

## Probes

Per-generated-token audio/video attention:

```bash
conda run -n qwen_omni python scripts/probe_head_modality_attention.py 02060
```

Question relevance ratios:

```bash
conda run -n qwen_omni python scripts/probe_question_relevance_attention.py 02060
```

Cross-modal resonance:

```bash
conda run -n qwen_omni python scripts/probe_cross_modal_resonance.py 02060
```
