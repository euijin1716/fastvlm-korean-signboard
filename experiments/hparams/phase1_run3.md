# Phase 1 run3 하이퍼파라미터 ← 최종 채택

## 학습 설정

| 항목 | 값 |
|------|-----|
| base | models/fastvlm-1.5b |
| lr | 2e-5 |
| weight_decay | 0.01 |
| batch_size | 4 |
| gradient_accumulation | 4 (effective bs=16) |
| warmup_ratio | 0.03 |
| lr_scheduler | cosine |
| 학습 모듈 | Vision Tower only |

## 결과

| Epoch | Korean Q ANLS | English Q ANLS | TextVQA ANLS |
|-------|--------------|----------------|--------------|
| e1 | 0.2615 | 0.2543 | 0.7078 |
| **e2** | **0.3936** | **0.3828** | **0.6657** |
| e3 | 0.3869 | 0.4025 | 0.6386 |
| e4 | 0.3466 | 0.3604 | 0.6245 |
| e5 | 0.3065 | 0.3576 | 0.6155 |

## run1 대비

| | run1 e2 | run3 e2 | 향상 |
|--|--|--|--|
| Korean ANLS | 0.3057 | **0.3936** | **+0.088 (+29%)** |
| TextVQA | 0.6646 | **0.6657** | +0.001 |

## 비고

- weight_decay=0.01이 오버피팅을 효과적으로 억제
- lr=2e-5는 유지 (run2의 lr=1e-5는 너무 느렸음)
- **Phase 2 베이스: checkpoints/phase1/run3/e2**
