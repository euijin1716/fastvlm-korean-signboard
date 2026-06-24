#!/usr/bin/env python3
"""
Phase 0/1/2: FastVLM TextVQA 영어 OCR ANLS 측정
- TextVQA validation set 기준 추론 후 ANLS 계산
- 영어 OCR forgetting 측정용 (파인튜닝 전후 비교)
"""

import argparse
import json
import os
import re
import sys
import torch
from tqdm import tqdm
from PIL import Image

# FastVLM (LLaVA) imports
sys.path.insert(0, '/path/to/cv_project/ml-fastvlm')
from llava.constants import (
    IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN,
    DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN
)
from llava.conversation import conv_templates, SeparatorStyle
from llava.model.builder import load_pretrained_model
from llava.mm_utils import process_images, tokenizer_image_token, get_model_name_from_path
from llava.utils import disable_torch_init


# ── 텍스트 정제 ───────────────────────────────────────────────────────────────

def clean_pred(pred: str) -> str:
    """모델 출력에서 stop token 아티팩트 제거"""
    for stop in ['<|im_end|>', '<|endoftext|>']:
        if stop in pred:
            pred = pred[:pred.index(stop)]
    pred = re.sub(r'<[^>]+>', '', pred)
    pred = pred.rstrip('<').strip()
    lines = pred.split('\n')
    seen, clean_lines = set(), []
    for line in lines:
        line = line.strip('<').strip()
        if line and line not in seen:
            seen.add(line)
            clean_lines.append(line)
    return '\n'.join(clean_lines).strip()


# ── ANLS ──────────────────────────────────────────────────────────────────────

def edit_distance(s1: str, s2: str) -> int:
    m, n = len(s1), len(s2)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, n + 1):
            temp = dp[j]
            if s1[i - 1] == s2[j - 1]:
                dp[j] = prev
            else:
                dp[j] = 1 + min(prev, dp[j], dp[j - 1])
            prev = temp
    return dp[n]


def anls_score_single(pred: str, gt: str, threshold: float = 0.5) -> float:
    pred = pred.strip().lower()
    gt = gt.strip().lower()
    if not pred and not gt:
        return 1.0
    if not pred or not gt:
        return 0.0
    nl = edit_distance(pred, gt) / max(len(pred), len(gt))
    return 1.0 - nl if nl < threshold else 0.0


def anls_score_multi(pred: str, gt_list: list, threshold: float = 0.5) -> float:
    """TextVQA: 10개 정답 중 최고 ANLS 반환"""
    return max(anls_score_single(pred, gt, threshold) for gt in gt_list)


# ── 추론 ──────────────────────────────────────────────────────────────────────

def run_inference(tokenizer, model, image_processor, image_dir, data, conv_mode="qwen_2"):
    results = []

    for item in tqdm(data, desc="추론 중"):
        image_id = item['image_id']
        image_path = os.path.join(image_dir, f"{image_id}.jpg")
        question = item['question']
        gt_list = item['answers']

        # 이미지 로드
        try:
            image = Image.open(image_path).convert('RGB')
        except Exception as e:
            print(f"\n[WARN] 이미지 로드 실패: {image_path} ({e})")
            results.append({
                'question_id': item['question_id'],
                'image_id': image_id,
                'question': question,
                'pred': '',
                'gt_list': gt_list,
                'anls': 0.0
            })
            continue

        image_size = image.size
        image_tensor = process_images([image], image_processor, model.config)
        if isinstance(image_tensor, list):
            image_tensor = [t.to(model.device, dtype=torch.float16) for t in image_tensor]
        else:
            image_tensor = image_tensor.to(model.device, dtype=torch.float16)

        # <image> 토큰 삽입
        if model.config.mm_use_im_start_end:
            q = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN + '\n' + question
        else:
            q = DEFAULT_IMAGE_TOKEN + '\n' + question

        # 대화 포맷
        conv = conv_templates[conv_mode].copy()
        conv.append_message(conv.roles[0], q)
        conv.append_message(conv.roles[1], None)
        prompt = conv.get_prompt()

        input_ids = tokenizer_image_token(
            prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt'
        ).unsqueeze(0).to(model.device)

        # 생성
        with torch.inference_mode():
            output_ids = model.generate(
                input_ids,
                images=image_tensor,
                image_sizes=[image_size],
                do_sample=False,
                max_new_tokens=64,   # TextVQA 답변은 짧음
                use_cache=True,
            )

        pred = tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()
        pred = clean_pred(pred)
        # TextVQA는 짧은 답변이 기준 → 첫 줄만 사용
        pred_first_line = pred.split('\n')[0].strip()
        score = anls_score_multi(pred_first_line, gt_list)

        results.append({
            'question_id': item['question_id'],
            'image_id': image_id,
            'question': question,
            'pred_full': pred,
            'pred': pred_first_line,
            'gt_list': gt_list,
            'anls': score,
        })

    return results


# ── 메인 ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path',  default='/path/to/cv_project/models/fastvlm-1.5b')
    parser.add_argument('--data_path',   default='/path/to/cv_project/data/TextVQA_validset/TextVQA_0.5.1_val.txt')
    parser.add_argument('--image_dir',   default='/path/to/cv_project/data/TextVQA_validset/train_images')
    parser.add_argument('--output',      default='/path/to/cv_project/results/phase0/textvqa.json')
    parser.add_argument('--max_samples', type=int, default=None, help='디버그용: 샘플 수 제한')
    parser.add_argument('--phase',       type=int, default=0)
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    # 모델 로드
    print("=" * 50)
    print(f"모델 로딩: {args.model_path}")
    disable_torch_init()
    model_name = "llava_fastvlm"  # vision tower 로드를 위해 llava 포함 필요
    tokenizer, model, image_processor, context_len = load_pretrained_model(
        model_path=args.model_path,
        model_base=None,
        model_name=model_name,
        device_map="cuda",
    )
    print("모델 로딩 완료")

    # 데이터 로드
    print(f"데이터 로딩: {args.data_path}")
    with open(args.data_path, encoding='utf-8') as f:
        raw = json.load(f)
    data = raw['data']

    if args.max_samples:
        data = data[:args.max_samples]

    print(f"총 {len(data)}개 질문")
    print("=" * 50)

    # 추론
    results = run_inference(tokenizer, model, image_processor, args.image_dir, data)
    anls = sum(r['anls'] for r in results) / len(results) if results else 0.0

    # 결과 저장
    output = {
        'phase': args.phase,
        'model': args.model_path,
        'num_samples': len(results),
        'textvqa_anls': round(anls, 4),
        'details': results,
    }

    with open(args.output, 'w', encoding='utf-8') as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 50)
    print(f"Phase {args.phase} TextVQA 결과")
    print(f"  TextVQA ANLS : {anls:.4f}")
    print(f"  결과 저장    : {args.output}")
    print("=" * 50)


if __name__ == '__main__':
    main()
