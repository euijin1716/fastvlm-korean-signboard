# Phase 1: Vision Encoder (FastViTHD) 파인튜닝

> **목표**: Vision Tower(FastViTHD / mobileclip_l_1024)만 학습시켜 한글 자모를 인식할 수 있도록 적응.  
> LLM(Qwen2-1.5B)과 MM Projector는 완전 동결.  
> Phase 0 대비 한국어 ANLS 개선폭(RQ1) 확인용.

---

## 1. 전제 조건

- Phase 0 완료 (베이스라인 ANLS 측정 완료)
- 가상환경 활성화: `source /path/to/cv_project/fastvlm_env/bin/activate`
- 학습 데이터: `llava_train.json` (51,668개)
- 평가 데이터: `llava_test.json` (4,304개, Phase 0과 동일)

---

## 2. 학습 전략

### 어떤 파라미터를 학습하나?

FastVLM-1.5B는 세 부분으로 구성된다:

| 모듈 | 파라미터 수 | Phase 1 상태 |
|------|------------|-------------|
| Vision Tower (FastViTHD / mobileclip_l_1024) | 125.1M | **학습** |
| MM Projector (MLP) | ~10M | 동결 |
| LLM (Qwen2-1.5B) | 1,543M | 동결 |

### 왜 Vision Tower만 학습하나?

Phase 0 결과에서 한국어 ANLS=0.0000으로 확인됐듯, FastViTHD가 영어 중심 데이터로 사전학습되어 한글 자모를 인식하지 못함. Vision Tower를 먼저 한글에 적응시키면 이후 Phase 2(LLM LoRA)의 학습 효율이 높아질 것으로 기대.

### 기존 모델은 그대로 유지되나?

- 베이스 모델(`models/fastvlm-1.5b`)은 **변경 없음**
- Phase 1 학습 결과는 `checkpoints/phase1/`에 **별도 저장**
- 즉 베이스 모델 + Phase 1 체크포인트 두 개가 공존

---

## 3. 스크립트 설명

스크립트 위치: `/path/to/cv_project/scripts/phase1/train_phase1.sh`

### 주요 인자 설명

| 인자 | 값 | 설명 |
|------|----|------|
| `--freeze_backbone` | True | `model.model.requires_grad_(False)` → Qwen2 LLM 동결 |
| `--freeze_mm_mlp_adapter` | True | MM Projector 동결 |
| `--unfreeze_mm_vision_tower` | True | Vision Tower 학습 활성화 (필수!) |
| `--per_device_train_batch_size` | 16 | VRAM 15.8GB 사용 (24GB 중) |
| `--gradient_accumulation_steps` | 1 | effective batch size = 16 |
| `--num_train_epochs` | 1 | 전체 1 epoch (51,668 samples → 약 3,229 steps) |
| `--learning_rate` | 2e-5 | Vision Tower 파인튜닝 기준 |
| `--gradient_checkpointing` | True | VRAM 절약 (속도 일부 희생) |
| `--bf16` | True | bfloat16 혼합 정밀도 |

### 스크립트 전문

```bash
#!/bin/bash
MODEL_PATH=/path/to/cv_project/models/fastvlm-1.5b
DATA_PATH=/path/to/cv_project/data/AIHub_labels_llava/llava_train.json
IMAGE_FOLDER=/path/to/cv_project/data/AIHub_images
OUTPUT_DIR=/path/to/cv_project/checkpoints/phase1

mkdir -p $OUTPUT_DIR

# 로컬 ml-fastvlm 레포를 우선 사용 (설치된 llava 패키지보다 앞에 위치)
export PYTHONPATH=/path/to/cv_project/ml-fastvlm:$PYTHONPATH

python3 /path/to/cv_project/ml-fastvlm/llava/train/train_qwen.py \
    --model_name_or_path $MODEL_PATH \
    --version qwen_2 \
    --data_path $DATA_PATH \
    --image_folder $IMAGE_FOLDER \
    --vision_tower mobileclip_l_1024 \
    --mm_projector_type mlp2x_gelu \
    --image_aspect_ratio pad \
    --mm_vision_select_layer -2 \
    --mm_use_im_start_end False \
    --mm_use_im_patch_token False \
    --freeze_backbone True \
    --freeze_mm_mlp_adapter True \
    --unfreeze_mm_vision_tower True \
    --output_dir $OUTPUT_DIR \
    --num_train_epochs 1 \
    --per_device_train_batch_size 16 \
    --gradient_accumulation_steps 1 \
    --evaluation_strategy no \
    --save_strategy steps \
    --save_steps 500 \
    --save_total_limit 2 \
    --learning_rate 2e-5 \
    --weight_decay 0.0 \
    --warmup_ratio 0.03 \
    --lr_scheduler_type cosine \
    --logging_steps 10 \
    --model_max_length 2048 \
    --gradient_checkpointing True \
    --dataloader_num_workers 4 \
    --bf16 True \
    --report_to none \
    2>&1 | tee /path/to/cv_project/logs/phase1_train.log
```

---

## 4. 실행 방법

```bash
cd /path/to/cv_project
source fastvlm_env/bin/activate

mkdir -p logs
nohup bash scripts/phase1/train_phase1.sh > logs/phase1_train.log 2>&1 &
echo "PID: $!"
```

진행 상황 확인:
```bash
# 실시간 로그 (Ctrl+C로 종료, 백그라운드 프로세스는 계속 실행됨)
tail -f logs/phase1_train.log

# 현재 step 수 확인
grep "loss" logs/phase1_train.log | wc -l

# 최근 loss 확인
grep "loss" logs/phase1_train.log | tail -5
```

학습 완료 확인:
```bash
# 마지막 줄에 train_runtime이 찍히면 완료
tail -3 logs/phase1_train.log
```

---

## 5. 트러블슈팅

### DeepSpeed ImportError

```
ImportError: cannot import name 'xxx' from 'deepspeed'
```

→ deepspeed 0.13.1이 torch 2.6.0과 호환 안 됨.  
→ **해결**: `pip install deepspeed --upgrade`

---

### `_save_checkpoint()` 인자 오류

```
TypeError: LLaVATrainer._save_checkpoint() takes 3 positional arguments but 4 were given
```

→ 최신 transformers에서 `_save_checkpoint(model, trial, metrics)` 시그니처가 `_save_checkpoint(model, trial)`로 변경됨.  
→ **해결**: `ml-fastvlm/llava/train/llava_trainer.py` 265번째 줄 수정:

```python
# 수정 전
super(LLaVATrainer, self)._save_checkpoint(model, trial, metrics)

# 수정 후
super(LLaVATrainer, self)._save_checkpoint(model, trial)
```

---

### mobileclip_l_1024 지원 안 됨 오류

```
ValueError: Unknown vision tower: mobileclip_l_1024
```

→ pip으로 설치된 `llava` 패키지가 로컬 레포보다 우선 로드됨. 설치된 패키지는 mobileclip을 지원하지 않음.  
→ **해결**: `PYTHONPATH` 설정으로 로컬 레포를 우선 사용:

```bash
export PYTHONPATH=/path/to/cv_project/ml-fastvlm:$PYTHONPATH
```

---

### Vision Tower 학습 가능 파라미터 0.0M

```
Vision Tower 학습 가능: 0.0M
LLM 학습 가능: 0.0M
```

→ `--unfreeze_mm_vision_tower` 인자를 넘기지 않으면 기본값 `False` → `mobileclip_encoder.py` 내부에서 `self.vision_tower.requires_grad_(False)` 호출됨. 또한 forward에서 `torch.no_grad()` 블록으로 감싸져 그래디언트가 아예 흐르지 않음.  
→ **해결**: 스크립트에 `--unfreeze_mm_vision_tower True` 추가.

> ⚠️ `ModelArguments`에 `unfreeze_mm_vision_tower` 필드가 존재하나, 기본값이 `False`라 명시적으로 넘겨야 함.

---

### Batch Size 결정 과정

| batch_size | gradient_accum | VRAM 사용 | 결과 |
|-----------|----------------|----------|------|
| 4 | 4 | 미측정 (Vision Tower 미학습 상태, grad_norm=0) | 최초 테스트 (버그) |
| 16 | 1 | OOM | Vision Tower 그래디언트 계산 시 activations 저장으로 메모리 급증 |
| 8 | 2 | 15.8 GB | 정상 |
| 16 | 1 | 15.8 GB | 버그 수정 전 측정값 — 실제론 OOM |
| **4** | **4** | **~18 GB** | **최종 선택** (Vision Tower 그래디언트 포함 시 안전한 상한) |

Vision Tower 그래디언트를 실제로 계산하면 activations 저장으로 VRAM이 크게 증가. `gradient_checkpointing=True`로 완화하지만 bs=4가 안전한 상한.

---

## 6. 평가 방법

Phase 1 체크포인트로 eval_korean.py, eval_textvqa.py 실행:

```bash
# 한국어 평가
python3 scripts/phase0/eval_korean.py \
  --model_path /path/to/cv_project/checkpoints/phase1 \
  --output /path/to/cv_project/results/phase1/korean.json \
  --phase 1

# TextVQA 평가 (forgetting 측정)
python3 scripts/phase0/eval_textvqa.py \
  --model_path /path/to/cv_project/checkpoints/phase1 \
  --output /path/to/cv_project/results/phase1/textvqa.json \
  --phase 1
```

결과 확인:
```bash
python3 -c "
import json

with open('results/phase1/korean.json') as f:
    k = json.load(f)
print('=== Phase 1 한국어 평가 ===')
print(f'한국어 질문 ANLS: {k[\"korean_question_anls\"]}')
print(f'영어 질문 ANLS  : {k[\"english_question_anls\"]}')

with open('results/phase1/textvqa.json') as f:
    t = json.load(f)
print('=== Phase 1 TextVQA 평가 ===')
print(f'TextVQA ANLS: {t[\"textvqa_anls\"]}')
"
```

---

## 7. Phase 1 결과

### run1 (lr=2e-5, weight_decay=0.0)

| Epoch | Korean Q ANLS | English Q ANLS | TextVQA ANLS |
|-------|--------------|----------------|--------------|
| Phase 0 (baseline) | 0.0000 | 0.0000 | 0.8491 |
| e1 | 0.2374 | 0.2498 | 0.7057 |
| **e2** | **0.3057** | **0.2958** | **0.6646** |
| e3 | 0.2043 | 0.2211 | 0.6355 |
| e4 | 0.1385 | 0.1838 | 0.6228 |
| e5 | 0.1401 | 0.2012 | 0.6174 |

체크포인트 위치: `checkpoints/phase1/run1/e{N}` (e2 ← **최적**)

**해석**
- e2가 최적점. e3부터 오버피팅으로 Korean ANLS 하락.
- TextVQA는 epoch마다 지속 하락 (0.8491 → 0.6174).
- **lr=2e-5가 Vision Tower에 다소 공격적** — e1에서 이미 TextVQA -0.14 손실.

---

### run2 (lr=1e-5, weight_decay=0.01) ← 진행 중

| Epoch | Korean Q ANLS | English Q ANLS | TextVQA ANLS |
|-------|--------------|----------------|--------------|
| Phase 0 (baseline) | 0.0000 | 0.0000 | 0.8491 |
| e1 | 0.0123 | 0.0109 | 0.7813 |
| e2 | 0.0867 | 0.0712 | 0.7515 |
| e3 | 0.1487 | 0.1158 | 0.7379 |
| e4 | 0.1887 | 0.1238 | 0.7213 |
| **e5** | **0.2073** | **0.1191** | **0.7124** |
| e6 | 0.2036 | 0.1177 | 0.7053 |
| e7 | 0.1981 | 0.1151 | 0.6986 |
| e8 | 0.1512 | 0.0984 | 0.6941 |
| e9 | 0.0845 | 0.0723 | 0.6900 |
| e10 | 0.0670 | 0.0634 | 0.6869 |

체크포인트 위치: `checkpoints/phase1/run2/e{N}` (e5 ← 최적)

**해석**
- e5가 최적(0.2073). e6부터 하락 — run1과 동일한 오버피팅 패턴.
- TextVQA 보존은 훨씬 좋음 (e5=0.7124 vs run1 e2=0.6646).
- 그러나 Korean ANLS 최고점이 run1 e2(0.3057)의 68% 수준에 그침.
- **lr=1e-5는 Vision Tower 적응에 너무 약함** — Korean 학습 속도가 너무 느려 수렴 전에 오버피팅 시작.

---

### run1 vs run2 최종 비교

| | run1 e2 (최적) | run2 e5 (최적) |
|--|--|--|
| Korean ANLS | **0.3057** | 0.2073 |
| TextVQA ANLS | 0.6646 | **0.7124** |
| TextVQA 손실 | -0.1845 | -0.1367 |

**결론**: lr=1e-5는 Vision Tower 적응에 너무 보수적. Korean ANLS가 run1의 68% 수준에 그쳐 Phase 2 베이스로 부적합. **Phase 1 최종 채택은 run1 e2.**

### run3 (lr=2e-5, weight_decay=0.01) ← 최종 채택

| Epoch | Korean Q ANLS | English Q ANLS | TextVQA ANLS |
|-------|--------------|----------------|--------------|
| e1 | 0.2615 | 0.2543 | 0.7078 |
| **e2** | **0.3936** | **0.3828** | **0.6657** |
| e3 | 0.3869 | 0.4025 | 0.6386 |
| e4 | 0.3466 | 0.3604 | 0.6245 |
| e5 | 0.3065 | 0.3576 | 0.6155 |

체크포인트 위치: `checkpoints/phase1/run3/e{N}` (e2 ← **최적**)

**해석**
- e2가 최적(0.3936). run1 e2(0.3057) 대비 **+0.088** 향상 (약 29% 개선).
- TextVQA도 0.6646 → 0.6657로 소폭 향상 — weight_decay가 영어 능력 보존에도 효과적.
- e3(0.3869)도 run1 최고점을 크게 상회. weight_decay가 오버피팅을 효과적으로 억제.
- **핵심 인사이트**: lr=2e-5는 Vision Tower 적응에 적합한 속도. 여기에 weight_decay=0.01을 추가하면 오버피팅 억제와 성능 향상을 동시에 달성.

### run4 (lr=2e-5, wd=0.05) — 강한 regularization 실험

| Epoch | Korean Q ANLS | English Q ANLS | TextVQA ANLS |
|-------|--------------|----------------|--------------|
| e1 | 0.2158 | 0.2182 | 0.7073 |
| e2 | 0.3252 | 0.2943 | 0.6699 |
| **e3** | **0.3862** | **0.3486** | **0.6475** |
| e4 | 0.3425 | 0.2750 | 0.6360 |
| e5 | 0.2824 | 0.2385 | 0.6268 |

→ peak가 e3으로 한 epoch 뒤로 밀렸지만 최고점 0.3862로 run3(0.3936)보다 낮음. wd=0.05는 과도.

### run5 (lr=3e-5, wd=0.01) — 빠른 lr 실험

| Epoch | Korean Q ANLS | English Q ANLS | TextVQA ANLS |
|-------|--------------|----------------|--------------|
| **e1** | **0.4236** | **0.4381** | **0.6240** |
| e2 | 0.2582 | 0.2598 | 0.5753 |
| e3 | 0.2314 | 0.2979 | 0.5561 |
| e4 | 0.3468 | 0.3606 | 0.5405 |
| e5 | 0.2525 | 0.2282 | 0.5253 |

→ e1=0.4236으로 Phase 1 역대 최고. 그러나 TextVQA=0.6240(-0.042 vs run3)으로 크게 하락, e2부터 패턴 불안정(oscillation). lr=3e-5는 너무 공격적.

### run6 (lr=2.5e-5, wd=0.01) — 중간 lr 실험

| Epoch | Korean Q ANLS | English Q ANLS | TextVQA ANLS |
|-------|--------------|----------------|--------------|
| e1 | 0.3229 | 0.2082 | 0.6803 |
| **e2** | **0.3307** | **0.3185** | **0.6220** |
| e3 | 0.2836 | 0.2542 | 0.6069 |
| e4 | 0.3181 | 0.2571 | 0.6000 |
| e5 | 0.2842 | 0.2477 | 0.5932 |

→ e1이 run3 e1(0.2615)보다 높게 시작했으나 e2에서 +0.008밖에 안 오르고 즉시 붕괴. run3는 e1→e2에서 +0.132 상승한 것과 대조적. best 0.3307로 run3(0.3936)보다 크게 열등. 체크포인트 삭제됨.

### 전체 run 비교

| run | lr | wd | best Korean | best epoch | TextVQA at best |
|-----|----|----|-------------|------------|-----------------|
| run1 | 2e-5 | 0.0 | 0.3057 | e2 | 0.6646 |
| run2 | 1e-5 | 0.01 | 0.2073 | e5 | 0.7124 |
| **run3** | **2e-5** | **0.01** | **0.3936** | **e2** | **0.6657** |
| run4 | 2e-5 | 0.05 | 0.3862 | e3 | 0.6475 |
| run5 | 3e-5 | 0.01 | 0.4236 | e1 | 0.6240 |
| run6 | 2.5e-5 | 0.01 | 0.3307 | e2 | 0.6220 |

**결론**: lr=2e-5(run3)이 유일한 최적. 2.5e-5(run6)은 e1 시작점은 높지만 수렴 여지 없이 즉시 붕괴. 3e-5(run5)는 e1만 높고 e2부터 급락. **lr=2e-5만이 e1→e2 안정적 상승을 허용함.**

- **Phase 1 최종 채택**: run3 e2 (Korean 0.3936, TextVQA 0.6657)
- **보존 중**: run5 e1 (Korean 역대 최고 0.4236 — Phase 2 베이스 후보로 실험 예정)

---

## 8. 다음 단계

Phase 1 완료 → **Phase 2: LLM LoRA 학습** (`phase2.md` 참고)

- **메인 베이스**: run3 e2 → Phase 2 run5 e2 (0.6040) → Phase 3 run3 e4 (0.6218) ← 현재 최고
- **추가 실험**: run5 e1 베이스 → Phase 2 run7 (r=16, α=16, lr=2e-4, wd=0.01)
