#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/media/ssd_1t/anaconda3/envs/qwen_omni/bin/python}"
QUESTION_FILE="${QUESTION_FILE:-/media/4t_1/shhliu/hanhp/hallucination_mitigation_new/json/QA_Hallucination.json}"
OUTPUT_DIR="${OUTPUT_DIR:-${REPO_ROOT}/outputs/avhbench_chunk0_v2}"
PROBE_SAMPLE_COUNT="${PROBE_SAMPLE_COUNT:-10}"

mkdir -p "${OUTPUT_DIR}"
cd "${REPO_ROOT}"

COMMON_INFER_ARGS=(
  --question-file "${QUESTION_FILE}"
  --num-chunks 10
  --chunk-idx 0
  --nframes 2
)

echo "[1/7] Running baseline on the full chunk 0/10"
"${PYTHON_BIN}" scripts/infer_avhbench.py \
  "${COMMON_INFER_ARGS[@]}" \
  --method base \
  --output-file "${OUTPUT_DIR}/avh_base_chunk0_v2.jsonl"

echo "[2/7] Running AVCD on the full chunk 0/10"
"${PYTHON_BIN}" scripts/infer_avhbench.py \
  "${COMMON_INFER_ARGS[@]}" \
  --method avcd \
  --avcd-alpha 1.0 \
  --output-file "${OUTPUT_DIR}/avh_avcd_chunk0_v2.jsonl"

echo "[3/7] Running deep attention on the full chunk 0/10"
"${PYTHON_BIN}" scripts/infer_avhbench.py \
  "${COMMON_INFER_ARGS[@]}" \
  --method deep-attention \
  --trace-path "${OUTPUT_DIR}/avh_deep_attention_chunk0_trace_v2.jsonl" \
  --output-file "${OUTPUT_DIR}/avh_deep_attention_chunk0_v2.jsonl"

mapfile -t PROBE_VIDEO_IDS < <(
  "${PYTHON_BIN}" - "${QUESTION_FILE}" "${PROBE_SAMPLE_COUNT}" <<'PY'
import json
import sys

question_file = sys.argv[1]
limit = int(sys.argv[2])
rows = json.load(open(question_file, encoding="utf-8"))[0::10]
seen = set()
for row in rows:
    video_id = str(row["video_id"])
    if video_id in seen:
        continue
    seen.add(video_id)
    print(video_id)
    if len(seen) >= limit:
        break
PY
)

echo "[4/7] Running head modality probes for ${#PROBE_VIDEO_IDS[@]} videos"
for video_id in "${PROBE_VIDEO_IDS[@]}"; do
  "${PYTHON_BIN}" scripts/probe_head_modality_attention.py "${video_id}" \
    --output-dir "${OUTPUT_DIR}/head_modality_attention" \
    --max-new-tokens 16 \
    --nframes 2
done

echo "[5/7] Running question relevance probes for ${#PROBE_VIDEO_IDS[@]} videos"
for video_id in "${PROBE_VIDEO_IDS[@]}"; do
  "${PYTHON_BIN}" scripts/probe_question_relevance_attention.py "${video_id}" \
    --output-dir "${OUTPUT_DIR}/question_relevance_attention" \
    --max-new-tokens 16 \
    --nframes 2
done

echo "[6/7] Running cross-modal resonance probes for ${#PROBE_VIDEO_IDS[@]} videos"
for video_id in "${PROBE_VIDEO_IDS[@]}"; do
  "${PYTHON_BIN}" scripts/probe_cross_modal_resonance.py "${video_id}" \
    --output-dir "${OUTPUT_DIR}/cross_modal_resonance" \
    --nframes 2
done

echo "[7/7] Evaluating all inference methods"
"${PYTHON_BIN}" scripts/eva_all.py \
  --base-file "${OUTPUT_DIR}/avh_base_chunk0_v2.jsonl" \
  --avcd-file "${OUTPUT_DIR}/avh_avcd_chunk0_v2.jsonl" \
  --deep-attention-file "${OUTPUT_DIR}/avh_deep_attention_chunk0_v2.jsonl" \
  --output-file "${OUTPUT_DIR}/metrics_v2.json"

echo "Finished. Outputs are in ${OUTPUT_DIR}"
