#!/usr/bin/env python3
"""
Phase 0/1/2: FastVLM 한국어 텍스트 인식 ANLS 측정
- llava_test.json 기준으로 추론 후 ANLS 계산
- 한국어 질문 / 영어 질문 각각 분리 측정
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


# ── ANLS ──────────────────────────────────────────────────────────────────────

def edit_distance(s1: str, s2: str) -> int:
    """레벤슈타인 거리 (editdistance 패키지 없이 동작)"""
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


def clean_pred(pred: str) -> str:
    """모델 출력에서 stop token 아티팩트 제거"""
    # Qwen2 종료 토큰 이후 제거
    for stop in ['<|im_end|>', '<|endoftext|>']:
        if stop in pred:
            pred = pred[:pred.index(stop)]
    # <start of description>, <end of detailed answer> 등 angle bracket 태그 제거
    pred = re.sub(r'<[^>]+>', '', pred)
    # trailing < 문자 제거
    pred = pred.rstrip('<').strip()
    # 번역결과 줄 및 중복 줄 제거
    lines = pred.split('\n')
    seen, clean_lines = set(), []
    for line in lines:
        line = line.strip()
        line = line.strip('<').strip()  # 단독 < 문자 제거
        if line and line != '번역결과' and line not in seen:
            seen.add(line)
            clean_lines.append(line)
    return '\n'.join(clean_lines).strip()


def anls_score(pred: str, gt: str, threshold: float = 0.5) -> float:
    pred = pred.strip()
    gt = gt.strip()
    if not pred and not gt:
        return 1.0
    if not pred or not gt:
        return 0.0
    nl = edit_distance(pred, gt) / max(len(pred), len(gt))
    return 1.0 - nl if nl < threshold else 0.0


# ── 추론 ──────────────────────────────────────────────────────────────────────

def run_inference(tokenizer, model, image_processor, image_folder, data, conv_mode="qwen_2"):
    results = []

    for item in tqdm(data, desc="추론 중"):
        image_path = os.path.join(image_folder, item['image'])
        question = item['conversations'][0]['value']
        gt = item['conversations'][1]['value']

        # 이미지 로드
        try:
            image = Image.open(image_path).convert('RGB')
        except Exception as e:
            print(f"\n[WARN] 이미지 로드 실패: {image_path} ({e})")
            results.append({
                'id': item['id'], 'image': item['image'],
                'pred': '', 'gt': gt, 'anls': 0.0
            })
            continue

        image_size = image.size

        # 이미지 처리
        image_tensor = process_images([image], image_processor, model.config)
        if isinstance(image_tensor, list):
            image_tensor = [t.to(model.device, dtype=torch.float16) for t in image_tensor]
        else:
            image_tensor = image_tensor.to(model.device, dtype=torch.float16)

        # <image> 토큰 삽입
        if DEFAULT_IMAGE_TOKEN not in question:
            if model.config.mm_use_im_start_end:
                question = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN + '\n' + question
            else:
                question = DEFAULT_IMAGE_TOKEN + '\n' + question

        # 대화 포맷 구성
        conv = conv_templates[conv_mode].copy()
        conv.append_message(conv.roles[0], question)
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
                max_new_tokens=128,
                use_cache=True,
            )

        pred = tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()
        pred = clean_pred(pred)
        score = anls_score(pred, gt)

        results.append({
            'id': item['id'],
            'image': item['image'],
            'pred': pred,
            'gt': gt,
            'anls': score,
        })

    return results


# ── 메인 ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path',   default='/path/to/cv_project/models/fastvlm-1.5b')
    parser.add_argument('--image_folder', default='/path/to/cv_project/data/AIHub_images')
    parser.add_argument('--json_path',    default='/path/to/cv_project/data/AIHub_labels_llava/llava_test.json')
    parser.add_argument('--output',       default='/path/to/cv_project/results/phase0/korean.json')
    parser.add_argument('--max_samples',  type=int, default=None, help='디버그용: 각 언어별 샘플 수 제한')
    parser.add_argument('--phase',        type=int, default=0, help='결과 파일에 기록할 phase 번호')
    args = parser.parse_args()

    # 출력 경로 자동 생성
    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    # 모델 로드
    print("=" * 50)
    print(f"모델 로딩: {args.model_path}")
    disable_torch_init()
    # FastVLM 모델명에 'llava'가 없으면 vision tower를 로드 안 함 → 강제 지정
    model_name = "llava_fastvlm"
    tokenizer, model, image_processor, context_len = load_pretrained_model(
        model_path=args.model_path,
        model_base=None,
        model_name=model_name,
        device_map="cuda",
    )
    print("모델 로딩 완료")

    # 데이터 로드
    print(f"데이터 로딩: {args.json_path}")
    with open(args.json_path, encoding='utf-8') as f:
        data = json.load(f)

    # 한국어 질문 / 영어 질문 분리
    ko_data = [d for d in data if '한글' in d['conversations'][0]['value']]
    en_data = [d for d in data if '한글' not in d['conversations'][0]['value']]

    if args.max_samples:
        ko_data = ko_data[:args.max_samples]
        en_data = en_data[:args.max_samples]

    print(f"한국어 질문: {len(ko_data)}개 | 영어 질문: {len(en_data)}개")
    print("=" * 50)

    # 한국어 질문 추론
    print("\n[1/2] 한국어 질문 추론")
    ko_results = run_inference(tokenizer, model, image_processor, args.image_folder, ko_data)
    ko_anls = sum(r['anls'] for r in ko_results) / len(ko_results) if ko_results else 0.0

    # 영어 질문 추론
    print("\n[2/2] 영어 질문 추론")
    en_results = run_inference(tokenizer, model, image_processor, args.image_folder, en_data)
    en_anls = sum(r['anls'] for r in en_results) / len(en_results) if en_results else 0.0

    # 결과 저장
    output = {
        'phase': args.phase,
        'model': args.model_path,
        'num_samples': len(ko_data),
        'korean_question_anls': round(ko_anls, 4),
        'english_question_anls': round(en_anls, 4),
        'ko_details': ko_results,
        'en_details': en_results,
    }

    with open(args.output, 'w', encoding='utf-8') as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 50)
    print(f"Phase {args.phase} 한국어 평가 결과")
    print(f"  한국어 질문 ANLS : {ko_anls:.4f}")
    print(f"  영어 질문 ANLS   : {en_anls:.4f}")
    print(f"  결과 저장        : {args.output}")
    print("=" * 50)


if __name__ == '__main__':
    main()
