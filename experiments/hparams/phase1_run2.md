# Phase 1 run2 하이퍼파라미터

## 학습 설정

| 항목 | 값 |
|------|-----|
| base | models/fastvlm-1.5b |
| lr | 1e-5 |
| weight_decay | 0.01 |
| batch_size | 4 |
| gradient_accumulation | 4 (effective bs=16) |
| warmup_ratio | 0.03 |
| lr_scheduler | cosine |
| 학습 모듈 | Vision Tower only |

## 결과

| Epoch | Korean Q ANLS | English Q ANLS | TextVQA ANLS |
|-------|--------------|----------------|--------------|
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

## run1 대비

- run1(lr=2e-5, wd=0.0): e2=0.3057 Korean, 0.6646 TextVQA
- run2(lr=1e-5, wd=0.01): Korean 학습 느리지만 TextVQA 보존 좋음 (e5 기준 -0.137 vs run1 -0.185)
