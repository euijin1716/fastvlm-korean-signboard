# Phase 2: LLM LoRA 파인튜닝

> **목표**: LLM(Qwen2-1.5B)에 LoRA를 적용해 한글 텍스트를 올바르게 출력하도록 적응.  
> Vision Tower(FastViTHD)와 MM Projector는 완전 동결.  
> Phase 1 e2 체크포인트 기반으로 Korean ANLS 추가 향상(RQ2) 확인용.

---

## 1. 전제 조건

- Phase 1 완료 (e2 체크포인트가 최적 — Korean ANLS 0.3057)
- 베이스 체크포인트: `checkpoints/phase1/run1/e2`
- 가상환경 활성화: `source /path/to/cv_project/fastvlm_env/bin/activate`
- 학습 데이터: `llava_train.json` (51,668개)
- 평가 데이터: `llava_test.json` (4,304개, Phase 0/1과 동일)

---

## 2. 학습 전략

### 어떤 파라미터를 학습하나?

FastVLM-1.5B는 세 부분으로 구성된다:

| 모듈 | 파라미터 수 | Phase 2 상태 |
|------|------------|-------------|
| Vision Tower (FastViTHD / mobileclip_l_1024) | 125.1M | **동결** (Phase 1 e2 결과 유지) |
| MM Projector (MLP) | ~10M | **동결** (Phase 3에서 학습 예정) |
| LLM (Qwen2-1.5B) | 1,543M | **LoRA 파인튜닝** |

LLM 전체를 학습하는 대신 LoRA 어댑터만 추가해 학습. 원본 가중치는 고정, 저차원 행렬(A, B)만 업데이트.

### 왜 LLM에 LoRA를 쓰나?

Phase 1 이후 Vision Tower는 한글 자모를 어느 정도 인식하게 됐으나, LLM은 영어 중심 사전학습 상태 그대로라 시각적 특징을 한글 텍스트로 변환하는 능력이 부족하다. LLM 전체 파인튜닝은 VRAM 부족 + catastrophic forgetting 위험이 크므로, LoRA로 소수의 파라미터만 적응시킨다.

### 왜 MM Projector는 Phase 3으로 미뤘나?

Phase 2(LLM LoRA)와 Phase 3(MM Projector)를 한 번에 묶어 학습할 수도 있으나, 분리하면:

1. **클린 어블레이션**: LLM LoRA 단독 효과 vs. MM Projector 효과를 각각 측정 가능
2. **최적점 탐색 용이**: 한 모듈씩 최적화하면 실패 원인 추적이 쉬움
3. **VRAM 안전**: 두 모듈 동시 학습 시 메모리 압력 증가 가능성

### LoRA 설정

| 파라미터 | 값 | 의미 |
|---------|-----|------|
| `lora_r` | 64 | 저차원 행렬 rank. 클수록 더 많은 파라미터, 더 큰 표현력 |
| `lora_alpha` | 16 | 스케일 팩터. effective scale = alpha/r = 0.25 |
| `lora_dropout` | 0.05 | 어댑터 드롭아웃 (과적합 억제) |
| `lora_bias` | none | bias 파라미터는 학습 안 함 |

LoRA는 `find_all_linear_names()`로 찾은 LLM linear 레이어 전체에 적용된다. 이 함수는 `vision_tower`와 `mm_projector`에 속한 레이어는 제외하도록 필터링되어 있어, 의도치 않게 다른 모듈에 LoRA가 붙는 일이 없다.

---

## 3. 스크립트 설명

스크립트 위치: `/path/to/cv_project/scripts/phase2/train_phase2.sh`

### 주요 인자 설명

| 인자 | 값 | 설명 |
|------|----|------|
| `--model_name_or_path` | `checkpoints/phase1/run1/e2` | Phase 1 e2가 최적 체크포인트 |
| `--freeze_backbone` | False | `freeze_backbone=False` → LLM 가중치 자체는 frozen되지 않음 (LoRA가 제어) |
| `--freeze_mm_mlp_adapter` | True | MM Projector 완전 동결 |
| `--unfreeze_mm_vision_tower` | False | Vision Tower 동결 유지 |
| `--lora_enable` | True | LoRA 어댑터 활성화 |
| `--lora_r` | 64 | LoRA rank |
| `--lora_alpha` | 16 | LoRA scale factor |
| `--learning_rate` | 2e-4 | LoRA 어댑터 학습률 (full FT보다 높아도 안전) |
| `--per_device_train_batch_size` | 4 | bs=4 |
| `--gradient_accumulation_steps` | 4 | effective batch size = 16 |
| `--num_train_epochs` | 1 | 전체 1 epoch (51,668 samples → 약 3,229 steps) |

> `--freeze_backbone False`는 LLM을 전체 학습 가능 상태로 두되, LoRA 활성화 시 원본 가중치는 자동으로 `requires_grad=False`가 되고 어댑터 파라미터만 학습된다. 즉 `freeze_backbone=False`는 "LoRA만 학습한다"는 의미.

### 스크립트 전문

```bash
#!/bin/bash
MODEL_PATH=/path/to/cv_project/checkpoints/phase1/run1/e2
DATA_PATH=/path/to/cv_project/data/AIHub_labels_llava/llava_train.json
IMAGE_FOLDER=/path/to/cv_project/data/AIHub_images
OUTPUT_DIR=/path/to/cv_project/checkpoints/phase2

mkdir -p $OUTPUT_DIR
mkdir -p /path/to/cv_project/logs
mkdir -p /path/to/cv_project/results/phase2

export PYTHONPATH=/path/to/cv_project/ml-fastvlm:$PYTHONPATH

python3 /path/to/cv_project/ml-fastvlm/llava/train/train_qwen.py \
    --model_name_or_path $MODEL_PATH \
    --version qwen_2 \
    \
    --data_path $DATA_PATH \
    --image_folder $IMAGE_FOLDER \
    \
    --vision_tower mobileclip_l_1024 \
    --mm_projector_type mlp2x_gelu \
    --image_aspect_ratio pad \
    --mm_vision_select_layer -2 \
    --mm_use_im_start_end False \
    --mm_use_im_patch_token False \
    \
    --freeze_backbone False \
    --freeze_mm_mlp_adapter True \
    --unfreeze_mm_vision_tower False \
    \
    --lora_enable True \
    --lora_r 64 \
    --lora_alpha 16 \
    --lora_dropout 0.05 \
    --lora_bias none \
    \
    --output_dir $OUTPUT_DIR \
    --num_train_epochs 1 \
    --per_device_train_batch_size 4 \
    --gradient_accumulation_steps 4 \
    --evaluation_strategy no \
    --save_strategy steps \
    --save_steps 500 \
    --save_total_limit 2 \
    --learning_rate 2e-4 \
    --weight_decay 0.0 \
    --warmup_ratio 0.03 \
    --lr_scheduler_type cosine \
    --logging_steps 10 \
    --model_max_length 2048 \
    --gradient_checkpointing True \
    --dataloader_num_workers 4 \
    --bf16 True \
    --report_to none \
    2>&1 | tee /path/to/cv_project/logs/phase2_train.log
```

---

## 4. 실행 방법

```bash
cd /path/to/cv_project
source fastvlm_env/bin/activate

nohup bash scripts/phase2/train_phase2.sh > logs/phase2_train.log 2>&1 &
echo "PID: $!"
```

진행 상황 확인:
```bash
# 실시간 로그 (Ctrl+C로 종료, 백그라운드 프로세스는 계속 실행됨)
tail -f logs/phase2_train.log

# 현재 step 수 확인
grep "loss" logs/phase2_train.log | wc -l

# 최근 loss/grad_norm 확인
grep "loss" logs/phase2_train.log | tail -5
```

학습 완료 확인:
```bash
# 마지막 줄에 train_runtime이 찍히면 완료
tail -3 logs/phase2_train.log
```

VRAM 모니터링:
```bash
watch -n 1 nvidia-smi
```

---

## 5. 트러블슈팅

### 5-sample 테스트에서 loss 들쭉날쭉

```
step 1: loss=2.45, step 2: loss=1.62, step 3: loss=2.10...
```

→ 5 step은 너무 적어 노이즈가 크다. 정상 동작. grad_norm이 0이 아니면 학습 중.

### `--vision_tower mobileclip_l_1024` 옵션의 역할

이 인자는 **어떤 vision tower 아키텍처를 로드할지** 지정한다. `model_name_or_path`(체크포인트 경로)와는 별개로, 모델 구조를 정의하는 설정값이다.

- `model_name_or_path`: 저장된 가중치(weight) 위치 — Phase 1 e2의 fine-tuned weights 로드
- `--vision_tower mobileclip_l_1024`: Vision Tower 클래스 선택 → `MobileCLIPVisionTower` 인스턴스 생성

체크포인트에 `config.json`이 있으면 자동으로 읽어오지만, 명시적으로 넘기는 게 안전하다.

### `--model_name_or_path`와 Vision Tower의 관계

`checkpoints/phase1/run1/e2`에는 다음이 저장돼 있다:

```
phase1_e2/
  config.json          # 모델 구조 설정 (vision_tower, projector 등)
  pytorch_model.bin    # 전체 모델 가중치 (LLM + Vision Tower + Projector)
  tokenizer.*          # Qwen2 토크나이저
```

즉 Vision Tower 가중치도 체크포인트 안에 들어있다. Phase 2에서 `--unfreeze_mm_vision_tower False`로 동결하므로, Vision Tower는 Phase 1 e2 상태 그대로 유지된다.

---

## 6. 평가 방법

Phase 2 체크포인트로 eval_korean.py, eval_textvqa.py 실행:

```bash
# 한국어 평가
python3 scripts/phase0/eval_korean.py \
  --model_path /path/to/cv_project/checkpoints/phase2 \
  --output /path/to/cv_project/results/phase2/korean.json \
  --phase 2

# TextVQA 평가 (forgetting 측정)
python3 scripts/phase0/eval_textvqa.py \
  --model_path /path/to/cv_project/checkpoints/phase2 \
  --output /path/to/cv_project/results/phase2/textvqa.json \
  --phase 2
```

결과 확인:
```bash
python3 -c "
import json

with open('results/phase2/korean.json') as f:
    k = json.load(f)
print('=== Phase 2 한국어 평가 ===')
print(f'한국어 질문 ANLS: {k[\"korean_question_anls\"]}')
print(f'영어 질문 ANLS  : {k[\"english_question_anls\"]}')

with open('results/phase2/textvqa.json') as f:
    t = json.load(f)
print('=== Phase 2 TextVQA 평가 ===')
print(f'TextVQA ANLS: {t[\"textvqa_anls\"]}')
"
```

전체 Phase 비교:
```bash
python3 -c "
import json

phases = [
    ('Phase 0', 'results/phase0/korean.json', 'results/phase0/textvqa.json'),
    ('Phase 1 e2', 'results/phase1/run1/e2/korean.json', 'results/phase1/run1/e2/textvqa.json'),
    ('Phase 2', 'results/phase2/korean.json', 'results/phase2/textvqa.json'),
]
for name, ko_path, tv_path in phases:
    try:
        with open(ko_path) as f: k = json.load(f)
        with open(tv_path) as f: t = json.load(f)
        print(f'[{name}] Korean: {k[\"korean_question_anls\"]:.4f} | English: {k[\"english_question_anls\"]:.4f} | TextVQA: {t[\"textvqa_anls\"]:.4f}')
    except:
        print(f'[{name}] 결과 파일 없음')
"
```

---

## 7. Phase 2 결과

### run1 (r=64, alpha=16) — 기본 실험

| Phase | Korean Q ANLS | English Q ANLS | TextVQA ANLS |
|-------|--------------|----------------|--------------|
| Phase 0 (baseline) | 0.0000 | 0.0000 | 0.8491 |
| Phase 1 e2 | 0.3057 | 0.2958 | 0.6646 |
| **Phase 2 run1 e1** | **0.5888** | **0.5925** | **0.6499** |
| Phase 2 run1 e2 | 0.5592 | 0.5438 | 0.6548 |
| Phase 2 run1 e3 | 0.5412 | 0.5134 | 0.6501 |
| Phase 2 run1 e4 | 0.5025 | 0.4687 | 0.6444 |
| Phase 2 run1 e5 | 0.4870 | 0.4439 | 0.6418 |

체크포인트 위치: `checkpoints/phase2/run1/e{N}_merged`

### run2 (r=16, alpha=16) — 오버피팅 억제 실험

| Phase | Korean Q ANLS | English Q ANLS | TextVQA ANLS |
|-------|--------------|----------------|--------------|
| Phase 1 e2 | 0.3057 | 0.2958 | 0.6646 |
| **Phase 2 run2 e1** | **0.5951** | **0.6039** | **0.6536** |
| Phase 2 run2 e2 | 0.5934 | 0.5679 | 0.6555 |
| Phase 2 run2 e3 | 0.5252 | 0.4710 | 0.6482 |
| Phase 2 run2 e4 | 0.5058 | 0.4274 | 0.6464 |
| Phase 2 run2 e5 | 0.5087 | 0.4429 | 0.6368 |

체크포인트 위치: `checkpoints/phase2/run2/e{N}_merged`

### run3 (r=16, alpha=16, lr=1e-4) — lr 낮추기 실험

| Epoch | Korean Q ANLS | English Q ANLS | TextVQA ANLS |
|-------|--------------|----------------|--------------|
| e1 | 0.5083 | 0.5249 | 0.6587 |
| e2 | 0.4708 | 0.4857 | 0.6549 |
| e3 | 0.4356 | 0.4325 | 0.6573 |
| e4 | 0.3854 | 0.3773 | 0.6567 |
| e5 | 0.3084 | 0.3192 | 0.6557 |

체크포인트 위치: `checkpoints/phase2/run3/e{N}_merged`

### run4 (r=16, alpha=16, lr=2e-4, wd=0.0) — 새 Phase 1 베이스 효과 확인

> 베이스: checkpoints/phase1/run3/e2 (Korean 0.3936 ← 구 베이스 0.3057 대비 대폭 향상)

| Epoch | Korean Q ANLS | English Q ANLS | TextVQA ANLS |
|-------|--------------|----------------|--------------|
| e1 | 0.5345 | 0.5977 | 0.6488 |
| **e2** | **0.5900** | **0.6093** | **0.6497** |
| e3 | 0.5716 | 0.5735 | 0.6483 |

체크포인트 위치: `checkpoints/phase2/run4/e{N}_merged`

### run5 (r=16, alpha=16, lr=2e-4, wd=0.01) — weight_decay 효과 확인 ← **현재 최적**

> 베이스: checkpoints/phase1/run3/e2 (Korean 0.3936)  
> Phase 1에서 효과적이었던 wd=0.01이 Phase 2 오버피팅도 억제하는지 확인

| Epoch | Korean Q ANLS | English Q ANLS | TextVQA ANLS |
|-------|--------------|----------------|--------------|
| e1 | 0.5396 | 0.6110 | 0.6545 |
| **e2** | **0.6040** | **0.6230** | **0.6533** |
| e3 | 0.5970 | 0.6120 | 0.6496 |
| e4 | 0.5800 | 0.5862 | 0.6406 |
| e5 | 0.5491 | 0.5441 | 0.6313 |

체크포인트 위치: `checkpoints/phase2/run5/e{N}_merged`

### 전체 run 비교 및 해석

### run6 (r=16, alpha=16, lr=1e-4, wd=0.01) — 사이클 반복 시도

> 베이스: checkpoints/phase3/run3/e4 (Korean 0.6218) ← P3 완료 후 LLM 재적응 시도

| Epoch | Korean Q ANLS | English Q ANLS | TextVQA ANLS |
|-------|--------------|----------------|--------------|
| e1 | 0.5887 | 0.5881 | 0.6467 |
| e2 | 0.5637 | 0.5518 | 0.6490 |
| e3 | 0.5523 | 0.5531 | 0.6434 |
| e4 | 0.5254 | 0.5228 | 0.6379 |
| e5 | 0.5105 | 0.5052 | 0.6352 |

→ **실패**: 베이스(0.6218) 대비 e1부터 -0.033 급락. 사이클 반복 방식은 효과 없음.

### run7 (r=16, alpha=16, lr=2e-4, wd=0.01) — P1 run5 e1 베이스 실험

> 베이스: checkpoints/phase1/run5/e1 (Korean 0.4236) ← P1 최고점 체크포인트가 P2에 유리한지 확인

| Epoch | Korean Q ANLS | English Q ANLS | TextVQA ANLS |
|-------|--------------|----------------|--------------|
| **e1** | **0.5975** | **0.5886** | **0.6189** |
| e2 | 0.5081 | 0.4512 | 0.6195 |
| e3 | 0.3771 | 0.3176 | 0.6131 |
| e4 | 0.3049 | 0.2541 | 0.6078 |
| e5 | 0.3190 | 0.2670 | 0.6032 |

→ **실패**: e1(0.5975)이 run5 e1(0.5396)보다 높게 시작했으나 e2부터 단조 급락. run5는 e1→e2에서 +0.064 상승했는데 run7은 -0.089 급락. Phase 1의 불안정한 Vision Tower 가중치(lr=3e-5)가 Phase 2에도 전파됨. best 0.5975 < run5 0.6040. 체크포인트 삭제됨.

### 전체 run 비교

| run | base | r | alpha | lr | wd | best Korean | best epoch |
|-----|------|---|-------|----|-----|-------------|------------|
| run1 | P1 run1 e2 | 64 | 16 | 2e-4 | 0.0 | 0.5888 | e1 |
| run2 | P1 run1 e2 | 16 | 16 | 2e-4 | 0.0 | 0.5951 | e1 |
| run3 | P1 run1 e2 | 16 | 16 | 1e-4 | 0.0 | 0.5083 | e1 |
| run4 | P1 run3 e2 | 16 | 16 | 2e-4 | 0.0 | 0.5900 | e2 |
| **run5** | **P1 run3 e2** | **16** | **16** | **2e-4** | **0.01** | **0.6040** | **e2** |
| run6 | P3 run3 e4 | 16 | 16 | 1e-4 | 0.01 | 0.5887 | e1 |
| run7 | P1 run5 e1 | 16 | 16 | 2e-4 | 0.01 | 0.5975 | e1 |

**핵심 발견:**
- **run5 e2 (0.6040)이 Phase 2 최적** — 변동 없음
- **wd=0.01이 Phase 2에서도 유효**: run4(wd=0.0) e2=0.5900 vs run5(wd=0.01) e2=0.6040
- **Phase 1 베이스의 안정성이 Korean 수치보다 중요**: run7(P1 0.4236 불안정) < run5(P1 0.3936 안정)
- **사이클 반복(run6) 실패**: P3 이후 LLM LoRA 재적응은 alignment 파괴
- **Phase 2 최종 채택**: `checkpoints/phase2/run5/e2_merged`

---

## 8. 다음 단계

Phase 2 완료 → **Phase 3: MM Projector 학습** (`phase3.md` 참고)  
최종 파이프라인: P1 run3 e2 → **P2 run5 e2** → P3 run3 e4 (Korean 0.6218)
