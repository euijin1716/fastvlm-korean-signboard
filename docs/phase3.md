# Phase 3: MM Projector 파인튜닝

> **목표**: MM Projector(MLP)를 파인튜닝해 Phase 1(Vision Tower 적응)과 Phase 2(LLM 적응) 사이의 연결을 최적화.  
> Vision Tower와 LLM은 완전 동결.  
> Phase 2 run2 e1 체크포인트 기반으로 Korean ANLS 추가 향상(RQ3) 확인용.

---

## 1. 전제 조건

- Phase 2 완료 (run2 e1이 최적 — Korean ANLS 0.5951)
- 베이스 체크포인트: `checkpoints/phase2/run2/e1_merged`
- 가상환경 활성화: `source /path/to/cv_project/fastvlm_env/bin/activate`
- 학습 데이터: `llava_train.json` (51,668개)
- 평가 데이터: `llava_test.json` (4,304개, 전 Phase와 동일)

---

## 2. 학습 전략

### 어떤 파라미터를 학습하나?

| 모듈 | 파라미터 수 | Phase 3 상태 |
|------|------------|-------------|
| Vision Tower (FastViTHD / mobileclip_l_1024) | 125.1M | **동결** (Phase 1 e2) |
| MM Projector (MLP) | ~10M | **학습** |
| LLM (Qwen2-1.5B) | 1,543M | **동결** (Phase 2 run2 e1 LoRA 반영) |

### 왜 MM Projector를 마지막에 학습하나?

Phase 1, 2를 거치면서:
- Vision Tower → 한글 시각 특징 추출 가능
- LLM → 한글 텍스트 출력 가능

그러나 MM Projector는 영어 중심 원본 상태 그대로. 한글 시각 특징을 LLM의 한글 토큰 공간으로 변환하는 연결 고리가 최적화되지 않은 상태이므로 마지막 단계에서 조율.

### LoRA를 쓰지 않는 이유

MM Projector는 파라미터가 ~10M으로 작아 전체 파인튜닝이 가능. LoRA는 대형 모듈(LLM)의 VRAM/forgetting 문제를 완화하기 위한 것이라 Projector에는 불필요.

### Phase 2와 달라진 VRAM 상황

Vision Tower gradient 계산이 없어서 Phase 1보다 VRAM 여유가 생김. batch_size=8(Phase 1 bs=4)으로 올려도 안전.

---

## 3. 스크립트 설명

### 주요 인자 설명

| 인자 | 값 | 설명 |
|------|----|------|
| `--freeze_backbone` | True | LLM 완전 동결 |
| `--freeze_mm_mlp_adapter` | False | MM Projector 학습 활성화 |
| `--unfreeze_mm_vision_tower` | False | Vision Tower 동결 유지 |
| `--lora_enable` | (미사용) | LoRA 없음 |
| `--learning_rate` | 1e-5 | run1의 1e-4가 과도한 파괴로 이어진 교훈 반영 |
| `--per_device_train_batch_size` | 8 | Vision Tower gradient 없어 여유 |
| `--gradient_accumulation_steps` | 2 | effective bs=16 |

### 스크립트 위치

- e1~e3: `scripts/phase3/train_phase3.sh`
- e4~e5 연속: `scripts/phase3/train_phase3_e4e5.sh`
- run2 전체(lr=1e-5): `scripts/phase3/train_phase3_run2.sh`
- 런처: `scripts/phase3/run_phase3.sh`

---

## 4. 실행 방법

```bash
cd /path/to/cv_project
source fastvlm_env/bin/activate

nohup bash scripts/phase3/run_phase3.sh > logs/phase3_all.log 2>&1 &
echo "PID: $!"
```

로그 확인:
```bash
tail -f logs/phase3_all.log        # run1
tail -f logs/phase3_run2_all.log   # run2
```

---

## 5. 트러블슈팅

### run1 (lr=1e-4): e1에서 Korean ANLS 급락

```
P3 e1: 0.4378  ← Phase 2(0.5951) 대비 -0.157 급락
P3 e2: 0.5057  ← 회복 중
P3 e3: 0.5202  ← 최고점 (run1)
P3 e4: 0.5018  ← 하락 시작
```

**원인**: lr=1e-4가 MM Projector 입장에서 너무 공격적. Phase 1/2를 거치며 Vision Tower-LLM 사이에 형성된 균형이 e1에서 크게 깨짐. 이후 epoch에서 서서히 회복하지만 Phase 2 수준을 넘지 못함.

**해결**: lr=1e-5 (10배 낮춤) → run2에서 처음부터 안정적 학습.

---

## 6. 평가 방법

```bash
# 한국어 평가
python3 scripts/phase0/eval_korean.py \
  --model_path /path/to/cv_project/checkpoints/phase3/run2/e1 \
  --output /path/to/cv_project/results/phase3/run2/e1/korean.json \
  --phase 1

# TextVQA 평가
python3 scripts/phase0/eval_textvqa.py \
  --model_path /path/to/cv_project/checkpoints/phase3/run2/e1 \
  --output /path/to/cv_project/results/phase3/run2/e1/textvqa.json \
  --phase 1
```

전체 Phase 비교:
```bash
python3 - <<'EOF'
import json

phases = [
    ("Phase 0",    "results/phase0/korean.json",             "results/phase0/textvqa.json"),
    ("P1 e2",      "results/phase1/run1/e2/korean.json",     "results/phase1/run1/e2/textvqa.json"),
    ("P2 r16 e1",  "results/phase2/run2/e1/korean.json",     "results/phase2/run2/e1/textvqa.json"),
    ("P3 e1",      "results/phase3/run2/e1/korean.json",     "results/phase3/run2/e1/textvqa.json"),
]

print(f"{'Phase':<12} {'Korean Q':>10} {'English Q':>10} {'TextVQA':>10}")
print("-" * 44)
for name, ko_path, tv_path in phases:
    try:
        with open(ko_path) as f: k = json.load(f)
        ko = k.get('korean_question_anls', 0)
        en = k.get('english_question_anls', 0)
    except:
        ko, en = None, None
    try:
        with open(tv_path) as f: t = json.load(f)
        tv = t.get('textvqa_anls', 0)
    except:
        tv = None

    print(f"{name:<12} {ko or 'N/A':>10} {en or 'N/A':>10} {tv or 'N/A':>10}")
EOF
```

---

## 7. Phase 3 결과

### run1 (lr=1e-4)

| Epoch | Korean Q ANLS | English Q ANLS | TextVQA ANLS |
|-------|--------------|----------------|--------------|
| e1 | 0.4378 | 0.4874 | 0.6563 |
| e2 | 0.5057 | 0.5068 | 0.6578 |
| e3 | 0.5202 | 0.5210 | 0.6571 |
| e4 | 0.5018 | 0.5371 | 0.6548 |
| e5 | 0.4027 | 0.5116 | 0.6516 |

→ e3이 최고(0.5202)지만 Phase 2(0.5951)를 넘지 못함. lr이 과도해 처음부터 균형을 파괴.

### run2 (lr=1e-5, base=P2 run2 e1)

| Epoch | Korean Q ANLS | English Q ANLS | TextVQA ANLS |
|-------|--------------|----------------|--------------|
| **e1** | **0.5990** | **0.6115** | **0.6535** |
| e2 | 0.5985 | 0.6097 | 0.6530 |
| e3 | 0.5973 | 0.6071 | 0.6546 |
| e4 | 0.5942 | 0.6071 | 0.6545 |
| e5 | 0.5915 | 0.6035 | 0.6552 |

체크포인트 위치: `checkpoints/phase3/run2/e{N}`

### run3 (lr=1e-5, wd=0.01, base=P2 run5 e2) ← **현재 최적**

> 베이스: checkpoints/phase2/run5/e2_merged (Korean 0.6040)

| Epoch | Korean Q ANLS | English Q ANLS | TextVQA ANLS |
|-------|--------------|----------------|--------------|
| e1 | 0.6150 | 0.6308 | 0.6520 |
| e2 | 0.6196 | 0.6304 | 0.6517 |
| e3 | 0.6207 | 0.6316 | 0.6513 |
| **e4** | **0.6218** | **0.6314** | **0.6510** |
| e5 | 0.6197 | 0.6302 | 0.6514 |

체크포인트 위치: `checkpoints/phase3/run3/e{N}`

### 전체 Phase 비교

| Phase | Korean Q ANLS | English Q ANLS | TextVQA ANLS |
|-------|--------------|----------------|--------------|
| Phase 0 (baseline) | 0.0000 | 0.0000 | 0.8491 |
| Phase 1 run3 e2 | 0.3936 | 0.3828 | 0.6657 |
| Phase 2 run5 e2 | 0.6040 | 0.6230 | 0.6533 |
| Phase 3 run2 e1 (구) | 0.5990 | 0.6115 | 0.6535 |
| **Phase 3 run3 e4** | **0.6218** | **0.6314** | **0.6510** |

### run4 (lr=5e-6, wd=0.01, base=P2 run5 e2) — lr 낮추기 실험

> run3(lr=1e-5) 대비 lr 절반 → peak epoch 더 뒤로 밀림 기대, e1~e8

| Epoch | Korean Q ANLS | English Q ANLS | TextVQA ANLS |
|-------|--------------|----------------|--------------|
| e1 | 0.6094 | 0.6274 | 0.6528 |
| e2 | 0.6125 | 0.6289 | 0.6530 |
| e3 | 0.6117 | 0.6285 | 0.6535 |
| e4 | 0.6130 | 0.6280 | 0.6542 |
| e5 | 0.6145 | 0.6281 | 0.6540 |
| e6 | 0.6129 | 0.6274 | 0.6532 |
| e7 | 0.6151 | 0.6292 | 0.6534 |
| e8 | 0.6161 | 0.6278 | 0.6533 |

→ e8까지 최고 0.6161로 run3 e4(0.6218)에 미치지 못함. lr=1e-5가 이미 최적.

### 전체 run 비교

| run | base | lr | wd | best Korean | best epoch |
|-----|------|----|----|-------------|------------|
| run1 | P2 run2 e1 | 1e-4 | 0.0 | 0.5202 | e3 |
| run2 | P2 run2 e1 | 1e-5 | 0.0 | 0.5990 | e1 |
| **run3** | **P2 run5 e2** | **1e-5** | **0.01** | **0.6218** | **e4** |
| run4 | P2 run5 e2 | 5e-6 | 0.01 | 0.6161 | e8 |

### 해석

- **run3 e4 (0.6218)이 전체 최적**: 전 Phase 파이프라인 통틀어 최고 성능.
- **wd=0.01 효과 확실**: run2(wd=0.0)는 e1이 즉시 peak 후 단조 감소. run3(wd=0.01)는 e1→e4 꾸준히 상승 — 오버피팅 억제.
- **새 베이스 효과**: P2 run5 e2(0.6040)가 P2 run2 e1(0.5951)보다 좋은 베이스 → Phase 3 시작점 자체가 높아짐.
- **MM Projector 효과 run3에서 더 큼**: P2→P3 향상폭이 run2는 +0.004였지만 run3는 +0.018.
- **TextVQA forgetting 없음**: 전 epoch 0.651~0.652로 안정적.
- **최종 모델**: `checkpoints/phase3/run3/e4`

---

## 8. 다음 단계

최종 파이프라인: P1 run3 e2 → P2 run5 e2 → P3 run3 e4  
Korean ANLS: 0.0000 → **0.6218** (Phase 0 대비)
