"""
FastVLM FastViTHD 모듈 구조 파악 스크립트
-----------------------------------------
실행법:
  cd ml-fastvlm
  conda activate fastvlm
  python ../scripts/inspect_modules.py --model-path apple/FastVLM-1.5B

출력:
  1. 전체 모듈 트리 (fastvlm_module_tree.txt)
  2. LoRA 대상 후보 Linear 레이어 목록
  3. 파라미터 수 요약
"""

import argparse
import sys
from collections import defaultdict

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", default="apple/FastVLM-1.5B",
                        help="HuggingFace 모델 경로 또는 로컬 경로")
    parser.add_argument("--output", default="fastvlm_module_tree.txt")
    return parser.parse_args()


def load_model(model_path):
    """FastVLM 모델 로드 (추론 모드, GPU 불필요)"""
    print(f"[1/3] 모델 로드 중: {model_path}")
    try:
        # FastVLM 레포 내부에서 실행 가정
        from llava.model.builder import load_pretrained_model
        tokenizer, model, image_processor, context_len = load_pretrained_model(
            model_path=model_path,
            model_base=None,
            model_name="fastvlm",
            load_4bit=False,
            load_8bit=False,
            device_map="cpu",   # Mac에서는 CPU로 로드
        )
        return model
    except ImportError:
        print("[오류] llava 패키지를 찾을 수 없습니다.")
        print("       ml-fastvlm 디렉토리 안에서 실행해주세요.")
        sys.exit(1)


def inspect_model(model, output_path):
    import torch.nn as nn

    print("[2/3] 모듈 구조 분석 중...")

    lines = []
    linear_candidates = []   # LoRA 후보
    vision_linears = []       # 비전 인코더 Linear만
    llm_linears = []          # LLM Linear만

    param_count = defaultdict(int)

    for name, module in model.named_modules():
        indent = "  " * name.count(".")
        line = f"{indent}{name}: {type(module).__name__}"

        # 파라미터 수 계산
        params = sum(p.numel() for p in module.parameters(recurse=False))
        if params > 0:
            line += f"  [{params:,} params]"

        lines.append(line)

        # Linear 레이어 분류
        if isinstance(module, nn.Linear):
            linear_candidates.append((name, module.in_features, module.out_features))

            if "vision_tower" in name or "visual" in name.lower():
                vision_linears.append(name)
                param_count["vision"] += module.weight.numel()
            elif "language_model" in name or "model.layers" in name or "lm_head" in name:
                llm_linears.append(name)
                param_count["llm"] += module.weight.numel()
            else:
                param_count["other"] += module.weight.numel()

    # 파일 저장
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("=" * 60 + "\n")
        f.write("FastVLM 전체 모듈 트리\n")
        f.write("=" * 60 + "\n\n")
        f.write("\n".join(lines))

        f.write("\n\n" + "=" * 60 + "\n")
        f.write("Vision Encoder (FastViTHD) Linear 레이어\n")
        f.write("=" * 60 + "\n")
        for name in vision_linears:
            f.write(f"  {name}\n")

        f.write("\n" + "=" * 60 + "\n")
        f.write("LLM (Qwen2) Linear 레이어\n")
        f.write("=" * 60 + "\n")
        for name in llm_linears:
            f.write(f"  {name}\n")

    print(f"[완료] 전체 트리 저장: {output_path}")

    # 터미널 요약 출력
    print("\n" + "=" * 60)
    print("📊 파라미터 요약")
    print("=" * 60)
    total = sum(param_count.values())
    for key, count in param_count.items():
        print(f"  {key:8s}: {count/1e6:.1f}M params ({count/total*100:.1f}%)")
    print(f"  {'합계':8s}: {total/1e6:.1f}M params")

    print("\n" + "=" * 60)
    print("🎯 Vision LoRA 추천 target_modules 후보")
    print("=" * 60)

    # attention 관련 이름 필터링
    attn_keywords = ["qkv", "q_proj", "k_proj", "v_proj",
                     "attn", "query", "key", "value", "proj"]
    vision_attn = [n for n in vision_linears
                   if any(kw in n.lower() for kw in attn_keywords)]

    if vision_attn:
        print("\n  Attention 레이어 (추천):")
        for name in vision_attn:
            # 마지막 부분만 추출 (중복 없는 suffix)
            suffix = name.split(".")[-1]
            print(f"    {name}")
        print("\n  LoraConfig target_modules 예시:")
        unique_suffixes = list(dict.fromkeys(n.split(".")[-1] for n in vision_attn))
        print(f"    target_modules = {unique_suffixes}")
    else:
        print("  (attention 패턴 자동 감지 실패 → fastvlm_module_tree.txt 직접 확인)")

    print("\n" + "=" * 60)
    print("🎯 LLM LoRA 추천 target_modules 후보")
    print("=" * 60)
    llm_attn = [n for n in llm_linears
                if any(kw in n.lower() for kw in attn_keywords)]
    if llm_attn:
        unique_suffixes = list(dict.fromkeys(n.split(".")[-1] for n in llm_attn))
        print(f"  target_modules = {unique_suffixes}")
        print(f"  (총 {len(llm_attn)}개 레이어)")


if __name__ == "__main__":
    args = parse_args()
    model = load_model(args.model_path)
    inspect_model(model, args.output)
    print("\n✅ 완료! 결과를 fastvlm_module_tree.txt에서 확인하세요.")
