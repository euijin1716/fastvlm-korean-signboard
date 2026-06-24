# Phase 1 run1 하이퍼파라미터

## 학습 설정

| 항목 | 값 |
|------|-----|
| base | models/fastvlm-1.5b |
| lr | 2e-5 |
| weight_decay | 0.0 |
| batch_size | 4 |
| gradient_accumulation | 4 (effective bs=16) |
| warmup_ratio | 0.03 |
| lr_scheduler | cosine |
| 학습 모듈 | Vision Tower only |

## 결과

| Epoch | Korean Q ANLS | English Q ANLS | TextVQA ANLS |
|-------|--------------|----------------|--------------|
| e1 | 0.2374 | 0.2498 | 0.7057 |
| **e2** | **0.3057** | **0.2958** | **0.6646** |
| e3 | 0.2043 | 0.2211 | 0.6355 |
| e4 | 0.1385 | 0.1838 | 0.6228 |
| e5 | 0.1401 | 0.2012 | 0.6174 |

## 비고

- e2가 최적. e3부터 오버피팅으로 Korean ANLS 하락.
- lr=2e-5가 다소 공격적 → TextVQA e1에서 -0.14 손실
- → run2(lr=1e-5, wd=0.01)로 재실험
