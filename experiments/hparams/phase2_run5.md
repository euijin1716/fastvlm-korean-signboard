# Phase 2 run5 하이퍼파라미터 ← Phase 2 최종 채택

## 학습 설정

| 항목 | 값 |
|------|-----|
| base | checkpoints/phase1/run3/e2 (Korean 0.3936) |
| lr | 2e-4 |
| weight_decay | 0.01 |
| lora_r | 16 |
| lora_alpha | 16 |
| lora_dropout | 0.05 |
| batch_size | 4 |
| gradient_accumulation | 4 (effective bs=16) |
| warmup_ratio | 0.03 |
| lr_scheduler | cosine |
| 학습 모듈 | LLM LoRA only |
| freeze_mm_mlp_adapter | True |
| unfreeze_mm_vision_tower | False |

## 결과

| Epoch | Korean Q ANLS | English Q ANLS | TextVQA ANLS |
|-------|--------------|----------------|--------------|
| e1 | 0.5396 | 0.6110 | 0.6545 |
| **e2** | **0.6040** | **0.6230** | **0.6533** |
| e3 | 0.5970 | 0.6120 | 0.6496 |
| e4 | 0.5800 | 0.5862 | 0.6406 |
| e5 | 0.5491 | 0.5441 | 0.6313 |

## run4 대비

| | run4 e2 (wd=0.0) | run5 e2 (wd=0.01) | 향상 |
|--|--|--|--|
| Korean ANLS | 0.5900 | **0.6040** | **+0.014 (+2.4%)** |
| TextVQA | 0.6497 | 0.6533 | +0.004 |

## 비고

- wd=0.01이 Phase 2 오버피팅 억제에도 효과적 (Phase 1과 동일한 패턴)
- **Phase 3 베이스: checkpoints/phase2/run5/e2_merged**
- 이미 기존 전체 최고(P3 run2 e1 = 0.5990)를 Phase 2 단계에서 초과
