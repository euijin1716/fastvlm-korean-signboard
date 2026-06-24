"""
Phase 2 LoRA 어댑터를 베이스 모델에 병합해서 완전한 모델로 저장.
non_lora_trainables.bin (embed_tokens, lm_head 등)도 함께 반영.

Usage:
    python3 scripts/phase2/merge_lora.py \
        --base_model  checkpoints/phase1_e2 \
        --lora_model  checkpoints/phase2 \
        --output_dir  checkpoints/phase2_merged
"""

import argparse
import os
import torch
from peft import PeftModel
from transformers import AutoTokenizer

import sys
sys.path.insert(0, '/path/to/cv_project/ml-fastvlm')

from llava.model import LlavaQwen2ForCausalLM


def merge(base_model_path, lora_model_path, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    print(f"[1/5] 베이스 모델 로딩: {base_model_path}")
    model = LlavaQwen2ForCausalLM.from_pretrained(
        base_model_path,
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
        device_map="cpu",
    )

    # non_lora_trainables: LoRA 외 학습된 파라미터 (embed_tokens, lm_head 등)
    non_lora_path = os.path.join(lora_model_path, "non_lora_trainables.bin")
    if os.path.exists(non_lora_path):
        print(f"[2/5] non_lora_trainables 적용: {non_lora_path}")
        non_lora_weights = torch.load(non_lora_path, map_location="cpu")
        # LLaVA 저장 형식: 'base_model.model.xxx' 또는 'model.xxx' prefix 제거
        non_lora_weights = {
            (k[11:] if k.startswith('base_model.') else k): v
            for k, v in non_lora_weights.items()
        }
        if any(k.startswith('model.model.') for k in non_lora_weights):
            non_lora_weights = {
                (k[6:] if k.startswith('model.') else k): v
                for k, v in non_lora_weights.items()
            }
        model.load_state_dict(non_lora_weights, strict=False)
        print(f"    적용된 파라미터 수: {len(non_lora_weights)}")
    else:
        print("[2/5] non_lora_trainables.bin 없음 — 스킵")

    print(f"[3/5] LoRA 어댑터 로딩: {lora_model_path}")
    model = PeftModel.from_pretrained(model, lora_model_path, torch_dtype=torch.float16)

    print("[4/5] LoRA 가중치 병합 (merge_and_unload)...")
    model = model.merge_and_unload()

    print(f"[5/5] 병합된 모델 저장: {output_dir}")
    model.save_pretrained(output_dir, safe_serialization=True)

    print("토크나이저 저장...")
    tokenizer = AutoTokenizer.from_pretrained(base_model_path, use_fast=False)
    tokenizer.save_pretrained(output_dir)

    print("\n완료!")
    print(f"병합된 모델: {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_model", required=True, help="베이스 모델 경로")
    parser.add_argument("--lora_model", required=True, help="LoRA 체크포인트 경로")
    parser.add_argument("--output_dir", required=True, help="병합 결과 저장 경로")
    args = parser.parse_args()

    merge(args.base_model, args.lora_model, args.output_dir)
