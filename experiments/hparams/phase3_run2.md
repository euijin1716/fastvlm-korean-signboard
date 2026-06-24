# Phase 3 run2 하이퍼파라미터 ← 최종 채택

## 학습 설정

| 항목 | 값 |
|------|-----|
| base | checkpoints/phase2/run2/e1_merged |
| lr | 1e-5 |
| weight_decay | 0.0 |
| batch_size | 8 |
| gradient_accumulation | 2 (effective bs=16) |
| warmup_ratio | 0.03 |
| lr_scheduler | cosine |
| 학습 모듈 | MM Projector only |

## 결과

| Epoch | Korean Q ANLS | English Q ANLS | TextVQA ANLS |
|-------|--------------|----------------|--------------|
| **e1** | **0.5990** | **0.6115** | **0.6535** |
| e2 | 0.5985 | 0.6097 | 0.6530 |
| e3 | 0.5973 | 0.6071 | 0.6546 |
| e4 | 0.5942 | 0.6071 | 0.6545 |
| e5 | 0.5915 | 0.6035 | 0.6552 |

## 비고

- e1이 최적. 이후 Korean/English ANLS 소폭 하락, TextVQA 유지
- Phase 2 run2 e1(0.5951) 대비 +0.004 향상
- 최종 모델: checkpoints/phase3/run2/e1
