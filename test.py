import torch

from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor
from qwen_omni_utils import process_mm_info


MODEL_PATH = "/media/4t_1/shhliu/hanhp/llm_related/models/qwen2.5_omni_3B"
VIDEO_PATH = "/media/4t_1/shhliu/hanhp/videos/videos/00528.mp4"

QUESTION = "请根据视频内容回答：蓝色轿车发出声音了吗"

model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
    MODEL_PATH,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    attn_implementation="sdpa",   # 先用 sdpa 跑通；后面建议换 flash_attention_2
)

# 只要文字输出时，关掉 Talker，官方说明大约可省 2GB 显存
model.disable_talker()

processor = Qwen2_5OmniProcessor.from_pretrained(MODEL_PATH)

conversation = [
    {
        "role": "system",
        "content": [
            {"type": "text", "text": "You are a helpful assistant."}
        ],
    },
    {
        "role": "user",
        "content": [
            {
                "type": "video",
                "video": VIDEO_PATH,

                # 关键：限制视频区间
                "video_start": 0.0,
                "video_end": 10.0,

                # 关键：限制抽帧。先用 8 或 16 帧跑通
                "nframes": 2,

                # 关键：限制单帧像素，越小越省显存
                "max_pixels": 360 * 420,
            },
            {"type": "text", "text": QUESTION},
        ],
    },
]

# 如果问题不需要听声音，先关掉视频音频
USE_AUDIO_IN_VIDEO = True

text = processor.apply_chat_template(
    conversation,
    add_generation_prompt=True,
    tokenize=False,
)

audios, images, videos = process_mm_info(
    conversation,
    use_audio_in_video=USE_AUDIO_IN_VIDEO,
)

inputs = processor(
    text=text,
    audio=audios,
    images=images,
    videos=videos,
    return_tensors="pt",
    padding=True,
    use_audio_in_video=USE_AUDIO_IN_VIDEO,
)

for k, v in inputs.items():
    if torch.is_tensor(v):
        if v.is_floating_point():
            inputs[k] = v.to(device=model.device, dtype=torch.bfloat16)
        else:
            inputs[k] = v.to(device=model.device)

with torch.no_grad():
    text_ids = model.generate(
        **inputs,
        use_audio_in_video=USE_AUDIO_IN_VIDEO,
        return_audio=False,
        max_new_tokens=128,
        do_sample=False,
    )

response = processor.batch_decode(
    text_ids,
    skip_special_tokens=True,
    clean_up_tokenization_spaces=False,
)

print(response[0])