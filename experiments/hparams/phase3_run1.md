# Phase 3 run1 하이퍼파라미터

## 학습 설정

| 항목 | 값 |
|------|-----|
| base | checkpoints/phase2/run2/e1_merged |
| lr | 1e-4 |
| weight_decay | 0.0 |
| batch_size | 8 |
| gradient_accumulation | 2 (effective bs=16) |
| warmup_ratio | 0.03 |
| lr_scheduler | cosine |
| 학습 모듈 | MM Projector only |

## 결과

| Epoch | Korean Q ANLS | English Q ANLS | TextVQA ANLS |
|-------|--------------|----------------|--------------|
| e1 | 0.4378 | 0.4874 | 0.6563 |
| e2 | 0.5057 | 0.5068 | 0.6578 |
| e3 | 0.5202 | 0.5210 | 0.6571 |
| e4 | 0.5018 | 0.5371 | 0.6548 |
| e5 | 0.4027 | 0.5116 | 0.6516 |

## 비고

- lr=1e-4가 너무 공격적 → e1에서 Korean 0.4378로 급락 (Phase 2 0.5951 대비 -0.157)
- e3에서 부분 회복(0.5202)하지만 Phase 2 수준 미도달
- → run2(lr=1e-5)로 재실험
