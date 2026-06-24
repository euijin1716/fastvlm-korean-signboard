# Phase 4: Joint LLM LoRA + MM Projector 동시 학습

> **목표**: Phase 2(LLM LoRA)와 Phase 3(MM Projector)를 순차가 아닌 동시에 학습.  
> 두 모듈이 서로를 보며 조율되어 순차 학습보다 더 나은 정렬 기대.  
> Vision Tower는 완전 동결.  
> Phase 1 run1 e2 체크포인트 기반.

---

## 1. 전제 조건

- Phase 1 완료 (run1 e2가 최적 — Korean ANLS 0.3057)
- 베이스 체크포인트: `checkpoints/phase1/run1/e2`
- 가상환경 활성화: `source /path/to/cv_project/fastvlm_env/bin/activate`
- 학습 데이터: `llava_train.json` (51,668개)
- 평가 데이터: `llava_test.json` (4,304개, 전 Phase와 동일)

---

## 2. 학습 전략

### 어떤 파라미터를 학습하나?

| 모듈 | 파라미터 수 | Phase 4 상태 |
|------|------------|-------------|
| Vision Tower (FastViTHD / mobileclip_l_1024) | 125.1M | **동결** |
| MM Projector (MLP) | ~10M | **학습** (Full FT) |
| LLM (Qwen2-1.5B) | 1,543M | **LoRA 학습** (r=16, alpha=16) |

### 순차 학습(P2→P3) 대비 장점

Phase 2와 3을 순차적으로 학습하면 MM Projector가 Phase 2 LLM에 맞게 재적응하는 과정이 비효율적. 동시에 학습하면 LLM과 MM Projector가 서로를 보며 공동 최적화되어 더 나은 정렬 기대.

### 파라미터 그룹별 lr 분리

LLM LoRA와 MM Projector는 필요한 학습률이 크게 다름:
- LLM LoRA: lr=2e-4 (Phase 2 run2 최적)
- MM Projector: lr=1e-5 (Phase 3 run2 최적)

`--mm_projector_lr` 인자로 별도 적용 가능 (`llava_trainer.py`의 파라미터 그룹 분리 지원).

---

## 3. 스크립트 설명

### 스크립트 위치

- run1 (단일 lr=2e-4): `scripts/phase4/train_phase4_run1.sh`
- run2 (LLM lr=2e-4, MM Proj lr=1e-5): `scripts/phase4/train_phase4_run2.sh`
- 런처: `scripts/phase4/run_phase4_run{N}.sh`

### 주요 인자

| 인자 | run1 | run2 | 설명 |
|------|------|------|------|
| `--freeze_backbone` | False | False | LLM LoRA 활성화 |
| `--freeze_mm_mlp_adapter` | False | False | MM Projector 학습 |
| `--lora_enable` | True | True | LoRA on |
| `--learning_rate` | 2e-4 | 2e-4 | LLM LoRA lr |
| `--mm_projector_lr` | (미사용) | 1e-5 | MM Projector 별도 lr |

---

## 4. 실행 방법

```bash
cd /path/to/cv_project
source fastvlm_env/bin/activate

nohup bash scripts/phase4/run_phase4_run2.sh > logs/phase4_run2_all.log 2>&1 &
echo "PID: $!"

tail -f logs/phase4_run2_all.log
```

---

## 5. 트러블슈팅

### run1에서 TextVQA 급락

```
P3 r2 e1: TextVQA 0.6535  (순차 학습)
P4 r1 e1: TextVQA 0.5901  (-0.063 급락)
```

**원인**: MM Projector가 lr=2e-4로 너무 빠르게 학습. LLM(lr=2e-4 적합)과 MM Projector(lr=1e-5 적합)의 20배 lr 차이를 단일 lr로 해결 불가.  
**해결**: `--mm_projector_lr 1e-5` 별도 인자 사용 → run2.

---

## 6. 평가 방법

```bash
python3 scripts/phase0/eval_korean.py \
  --model_path checkpoints/phase4/run2/e1_merged \
  --output results/phase4/run2/e1/korean.json \
  --phase 1

python3 scripts/phase0/eval_textvqa.py \
  --model_path checkpoints/phase4/run2/e1_merged \
  --output results/phase4/run2/e1/textvqa.json \
  --phase 1
```

---

## 7. Phase 4 결과

### run1 (LLM lr=2e-4, MM Projector lr=2e-4) — 단일 lr 실험

| Epoch | Korean Q ANLS | English Q ANLS | TextVQA ANLS |
|-------|--------------|----------------|--------------|
| e1 | 0.5888 | 0.6171 | 0.5901 |
| e2 | 0.5473 | 0.5798 | 0.5604 |
| e3 | 0.5078 | 0.5262 | 0.5335 |
| e4 | 0.4842 | 0.5214 | 0.5100 |
| e5 | 0.5095 | 0.5046 | 0.4894 |

→ Korean ANLS는 순차 학습(0.5990)보다 낮고, TextVQA 급락(-0.063). MM Projector lr이 너무 높아 영어 능력 파괴.

### run2 (LLM lr=2e-4, MM Projector lr=1e-5) — 파라미터 그룹별 lr

| Epoch | Korean Q ANLS | English Q ANLS | TextVQA ANLS |
|-------|--------------|----------------|--------------|
| **e1** | **0.5911** | **0.6052** | **0.6480** |
| e2 | 0.5769 | 0.5610 | 0.6573 |
| e3 | 0.5139 | 0.4883 | 0.6529 |
| e4 | 0.4544 | 0.4470 | 0.6460 |
| e5 | 0.4524 | 0.4486 | 0.6416 |

체크포인트 위치: `checkpoints/phase4/run2/e{N}_merged`

### run3 (LLM lr=2e-4, MM Projector lr=1e-5, wd=0.01, 새 P1 베이스)

> 베이스: checkpoints/phase1/run3/e2 (Korean 0.3936)  
> run1/2(wd=0.0, 구 베이스)에 wd=0.01 + 새 P1 베이스 적용

| Epoch | Korean Q ANLS | English Q ANLS | TextVQA ANLS |
|-------|--------------|----------------|--------------|
| e1 | 0.5750 | 0.6183 | 0.6538 |
| **e2** | **0.5931** | **0.6144** | **0.6475** |
| e3 | 0.5284 | 0.5532 | 0.6457 |
| e4 | 0.5383 | 0.5588 | 0.6400 |
| e5 | 0.4710 | 0.5088 | 0.6361 |

### 전체 run 비교 및 최종 결론

| run | base | LLM lr | MM Proj lr | wd | best Korean | best epoch |
|-----|------|--------|------------|----|-------------|------------|
| run1 | P1 run1 e2 | 2e-4 | 2e-4 | 0.0 | 0.5888 | e1 |
| run2 | P1 run1 e2 | 2e-4 | 1e-5 | 0.0 | 0.5911 | e1 |
| run3 | P1 run3 e2 | 2e-4 | 1e-5 | 0.01 | 0.5931 | e2 |

| 방식 | best Korean |
|------|-------------|
| Joint (run3 최적) | 0.5931 |
| **순차 P1→P2→P3** | **0.6218** |

**최종 결론: Joint 학습은 어떤 설정에서도 순차 학습(0.6218)을 이기지 못함 (-0.029).**
- wd=0.01 + 새 베이스로 run2(0.5911) 대비 +0.002 소폭 개선됐으나 의미 없는 수준
- 순차 학습이 각 모듈을 독립적으로 최적화하는 데 구조적으로 더 효과적
- 두 모듈의 최적 lr이 20배 차이나는 이상, 동시 학습은 항상 한 쪽이 희생됨

---

## 8. 최종 정리

모든 Joint 실험 완료. 순차 학습 우위 최종 확인.  
**최종 파이프라인: P1 run3 e2 → P2 run5 e2 → P3 run3 e4 = Korean 0.6218**
