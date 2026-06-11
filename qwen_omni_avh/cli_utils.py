"""Small CLI helpers shared by Qwen2.5-Omni AVH scripts."""

from __future__ import annotations

import json
from pathlib import Path

import torch


DEFAULT_MODEL_PATH = "/media/4t_1/shhliu/hanhp/llm_related/models/qwen2.5_omni_3B"
DEFAULT_VIDEO_FOLDER = "/media/4t_1/shhliu/hanhp/videos/videos"
DEFAULT_QUESTION_FILE = "/media/4t_1/shhliu/hanhp/hallucination_mitigation_new/json/QA_Hallucination.json"


def video_path(folder: str, video_id: str) -> str:
    return str(Path(folder) / f"{video_id}.mp4")


def dump_json(path: str, data):
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def write_jsonl(path: str, rows):
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_questions(path: str, num_chunks: int = 1, chunk_idx: int = 0):
    rows = json.loads(Path(path).read_text(encoding="utf-8"))
    return rows[chunk_idx::num_chunks]


def token_text(tokenizer, token_id: int) -> str:
    return tokenizer.decode([int(token_id)], skip_special_tokens=False)


def cpu_scalar(value):
    if torch.is_tensor(value):
        return float(value.detach().float().cpu().item())
    return float(value)
