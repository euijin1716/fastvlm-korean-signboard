# Phase 4 run3 하이퍼파라미터 — Joint (wd=0.01, 새 P1 베이스)

## 학습 설정

| 항목 | 값 |
|------|-----|
| base | checkpoints/phase1/run3/e2 (Korean 0.3936) |
| learning_rate (LLM LoRA) | 2e-4 |
| mm_projector_lr (MM Projector) | 1e-5 |
| weight_decay | 0.01 |
| lora_r | 16 |
| lora_alpha | 16 |
| batch_size | 4 |
| gradient_accumulation | 4 (effective bs=16) |
| 학습 모듈 | LLM LoRA + MM Projector (Joint) |
| freeze_backbone | False |
| freeze_mm_mlp_adapter | False |
| unfreeze_mm_vision_tower | False |

## 결과

| Epoch | Korean Q ANLS | English Q ANLS | TextVQA ANLS |
|-------|--------------|----------------|--------------|
| e1 | 0.5750 | 0.6183 | 0.6538 |
| **e2** | **0.5931** | **0.6144** | **0.6475** |
| e3 | 0.5284 | 0.5532 | 0.6457 |
| e4 | 0.5383 | 0.5588 | 0.6400 |
| e5 | 0.4710 | 0.5088 | 0.6361 |

## run2 대비

| | run2 e1 (wd=0.0) | run3 e2 (wd=0.01) | 향상 |
|--|--|--|--|
| Korean ANLS | 0.5911 | 0.5931 | +0.002 |
| TextVQA | 0.6480 | 0.6475 | -0.001 |

## 비고

- wd=0.01 효과 미미 (+0.002) — Joint에서는 한계 명확
- 순차 학습(0.6218) 대비 -0.029 → Joint는 어떤 설정도 순차를 이기지 못함
- **최종 결론: 순차 P1→P2→P3가 Joint보다 구조적으로 우월**
- 체크포인트 삭제됨
