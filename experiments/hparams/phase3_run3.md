# Phase 3 run3 하이퍼파라미터 ← Phase 3 최종 채택

## 학습 설정

| 항목 | 값 |
|------|-----|
| base | checkpoints/phase2/run5/e2_merged (Korean 0.6040) |
| lr | 1e-5 |
| weight_decay | 0.01 |
| batch_size | 8 |
| gradient_accumulation | 2 (effective bs=16) |
| warmup_ratio | 0.03 |
| lr_scheduler | cosine |
| 학습 모듈 | MM Projector only |
| freeze_backbone | True (LLM 동결) |
| freeze_mm_mlp_adapter | False (MM Projector 학습) |
| unfreeze_mm_vision_tower | False (Vision Tower 동결) |

## 결과

| Epoch | Korean Q ANLS | English Q ANLS | TextVQA ANLS |
|-------|--------------|----------------|--------------|
| e1 | 0.6150 | 0.6308 | 0.6520 |
| e2 | 0.6196 | 0.6304 | 0.6517 |
| e3 | 0.6207 | 0.6316 | 0.6513 |
| **e4** | **0.6218** | **0.6314** | **0.6510** |
| e5 | 0.6197 | 0.6302 | 0.6514 |

## run2 대비

| | run2 e1 (wd=0.0, 구 베이스) | run3 e4 (wd=0.01, 신 베이스) | 향상 |
|--|--|--|--|
| Korean ANLS | 0.5990 | **0.6218** | **+0.023 (+3.8%)** |
| TextVQA | 0.6535 | 0.6510 | -0.003 |

## 비고

- wd=0.01로 e4까지 꾸준히 상승 (run2는 e1 peak 후 단조 감소)
- **최종 모델: checkpoints/phase3/run3/e4**
- 전체 파이프라인: P1 run3 e2 → P2 run5 e2 → P3 run3 e4 = Korean 0.6218
