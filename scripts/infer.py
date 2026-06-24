"""
단일 이미지 추론 스크립트

Usage:
    python3 scripts/infer.py \
        --model_path checkpoints/phase3/run2/e1 \
        --image_path /path/to/image.jpg \
        --question "이 간판에 뭐라고 쓰여 있나요?"
"""

import argparse
import re
import time
import unicodedata
import torch
from PIL import Image
from transformers import LogitsProcessor

import sys
sys.path.insert(0, '/path/to/cv_project/ml-fastvlm')

from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN
from llava.conversation import conv_templates
from llava.model.builder import load_pretrained_model
from llava.mm_utils import tokenizer_image_token, get_model_name_from_path, process_images
from llava.utils import disable_torch_init


class TTFTRecorder(LogitsProcessor):
    """첫 번째 토큰 생성 시점을 기록하는 LogitsProcessor"""
    def __init__(self):
        self.first_token_time = None
        self._called = False

    def __call__(self, input_ids, scores):
        if not self._called:
            torch.cuda.synchronize()
            self.first_token_time = time.perf_counter()
            self._called = True
        return scores


def clean_pred(pred: str) -> str:
    """모델 출력에서 stop token 아티팩트 제거 (eval_korean.py와 동일)"""
    for stop in ['<|im_end|>', '<|endoftext|>']:
        if stop in pred:
            pred = pred[:pred.index(stop)]
    pred = re.sub(r'<[^>]+>', '', pred)
    pred = pred.rstrip('<').strip()
    lines = pred.split('\n')
    seen, clean_lines = set(), []
    for line in lines:
        line = line.strip().strip('<').strip()
        if line and line != '번역결과' and line not in seen:
            seen.add(line)
            clean_lines.append(line)
    return '\n'.join(clean_lines).strip()


def infer(model_path, image_path, question):
    print(f"모델 로딩: {model_path}")
    disable_torch_init()
    model_name = "llava_fastvlm"
    tokenizer, model, image_processor, context_len = load_pretrained_model(
        model_path=model_path,
        model_base=None,
        model_name=model_name,
        device_map="cuda",
    )
    model.eval()
    print("모델 로딩 완료")

    # 이미지 로드 (NFD/NFC 정규화 시도)
    for norm in [image_path, unicodedata.normalize('NFC', image_path), unicodedata.normalize('NFD', image_path)]:
        try:
            image = Image.open(norm).convert("RGB")
            break
        except FileNotFoundError:
            continue
    else:
        raise FileNotFoundError(f"이미지를 찾을 수 없습니다: {image_path}")
    image_size = image.size
    image_tensor = process_images([image], image_processor, model.config)
    if isinstance(image_tensor, list):
        image_tensor = [t.to(model.device, dtype=torch.float16) for t in image_tensor]
    else:
        image_tensor = image_tensor.to(model.device, dtype=torch.float16)

    # 프롬프트 구성
    if DEFAULT_IMAGE_TOKEN not in question:
        if model.config.mm_use_im_start_end:
            question = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN + '\n' + question
        else:
            question = DEFAULT_IMAGE_TOKEN + '\n' + question

    conv = conv_templates["qwen_2"].copy()
    conv.append_message(conv.roles[0], question)
    conv.append_message(conv.roles[1], None)
    full_prompt = conv.get_prompt()

    input_ids = tokenizer_image_token(
        full_prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt"
    ).unsqueeze(0).to(model.device)

    # 추론 + TTFT 측정
    # 주의: LLaVA는 이미지가 있을 때 inputs_embeds를 사용하므로
    # generate() 출력은 새로 생성된 토큰만 포함함.
    # output_ids[0, input_ids.shape[1]:] 로 슬라이스하면 안 됨 → output_ids[0] 전체 사용.
    ttft_recorder = TTFTRecorder()
    torch.cuda.synchronize()
    t_start = time.perf_counter()

    with torch.inference_mode():
        output_ids = model.generate(
            input_ids,
            images=image_tensor,
            image_sizes=[image_size],
            do_sample=False,
            max_new_tokens=128,
            use_cache=True,
            logits_processor=[ttft_recorder],
        )

    torch.cuda.synchronize()
    t_end = time.perf_counter()

    ttft = (ttft_recorder.first_token_time - t_start) * 1000   # ms
    total = (t_end - t_start) * 1000                           # ms

    output = tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()
    output = clean_pred(output)

    print(f"\n질문: {question.replace(DEFAULT_IMAGE_TOKEN, '<image>').strip()}")
    print(f"답변: {output}")
    print(f"TTFT : {ttft:.1f} ms")
    print(f"총   : {total:.1f} ms")
    return output, ttft, total


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--image_path", required=True)
    parser.add_argument("--question", default="이 이미지에 있는 텍스트를 읽어주세요.")
    args = parser.parse_args()

    infer(args.model_path, args.image_path, args.question)
