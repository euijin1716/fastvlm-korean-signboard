# -*- coding: utf-8 -*-
# 맥(Apple Silicon)에서 baseline vs KO 모델의 TTFT를 AIHub test셋 N장(서로 다른 이미지)으로 측정.
# 실행: python ttft_bench.py [N]   (N 기본 200, 최대 3233)
import sys, os, time, json, glob, statistics as st
from mlx_vlm import load, generate, apply_chat_template
from mlx_vlm.utils import load_config

BASE = "/path/to/cv_project"
DS = "/path/to/dataset"
TESTJSON = DS + "/AIHub_labels_llava/llava_test.json"
VS1 = DS + "/030.야외 실제 촬영 한글 이미지/01.데이터/2.Validation/원천데이터_230216_add/VS1"
REG = "/path/to/ml-fastvlm/app/models_registry"
MODELS = {
    "baseline 1.5B": REG + "/fastvlm-1.5b",
    "KO 1.5B":       REG + "/fastvlm-1.5b-ko",
}
PROMPT = "다음 텍스트를 그대로 출력해주세요"
N = int(sys.argv[1]) if len(sys.argv) > 1 else 200
WARMUP = 3

# AIHub test셋 이미지 → VS1 실제 경로 매핑, 서로 다른 N장
uniq = sorted(set(d["image"] for d in json.load(open(TESTJSON))))
IMAGES = [os.path.join(VS1, p[4:] if p.startswith("val/") else p) for p in uniq]
IMAGES = [p for p in IMAGES if os.path.exists(p)][:N]
print(f"AIHub test셋 서로 다른 이미지 {len(IMAGES)}장으로 측정 (모델당 각 1회)")

results = {}
for name, path in MODELS.items():
    print(f"\n[{name}] 로딩: {path}", flush=True)
    model, processor = load(path)
    config = load_config(path)
    fp = apply_chat_template(processor, config, PROMPT, num_images=1)
    for _ in range(WARMUP):
        generate(model, processor, fp, IMAGES[0], max_tokens=1, verbose=False)
    ttfts = []
    for i, img in enumerate(IMAGES):
        t0 = time.perf_counter()
        generate(model, processor, fp, img, max_tokens=1, verbose=False)
        ttfts.append((time.perf_counter() - t0) * 1000.0)
        if (i + 1) % 40 == 0:
            print(f"  {i+1}/{len(IMAGES)}", flush=True)
    results[name] = {"N": len(ttfts), "mean": st.mean(ttfts),
                     "std": st.pstdev(ttfts), "min": min(ttfts), "max": max(ttfts)}
    print(f"  -> mean={results[name]['mean']:.1f}ms std={results[name]['std']:.1f}ms", flush=True)
    del model

print("\n=== TTFT (AIHub test셋 서로 다른 이미지, Apple Silicon M4, ms) ===")
print(f"{'model':<16}{'N':>5}{'mean':>9}{'std':>8}{'min':>8}{'max':>8}")
for k, v in results.items():
    print(f"{k:<16}{v['N']:>5}{v['mean']:>9.1f}{v['std']:>8.1f}{v['min']:>8.1f}{v['max']:>8.1f}")
json.dump(results, open(BASE + "/results/ttft_bench.json", "w"), ensure_ascii=False, indent=2)
print("\nsaved: results/ttft_bench.json")
