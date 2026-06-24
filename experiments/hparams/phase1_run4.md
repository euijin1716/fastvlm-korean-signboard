# Phase 1 run4 하이퍼파라미터 — wd 강화 실험

## 학습 설정

| 항목 | 값 |
|------|-----|
| base | models/fastvlm-1.5b (원본) |
| lr | 2e-5 |
| weight_decay | 0.05 |
| batch_size | 4 |
| gradient_accumulation | 4 (effective bs=16) |
| warmup_ratio | 0.03 |
| lr_scheduler | cosine |
| 학습 모듈 | Vision Tower only (freeze_backbone True, unfreeze_mm_vision_tower True) |
| epochs | e1~e5 |

## 결과

| Epoch | Korean Q ANLS | English Q ANLS | TextVQA ANLS |
|-------|--------------|----------------|--------------|
| e1 | 0.2158 | 0.2182 | 0.7073 |
| e2 | 0.3252 | 0.2943 | 0.6699 |
| **e3** | **0.3862** | **0.3486** | **0.6475** |
| e4 | 0.3425 | 0.2750 | 0.6360 |
| e5 | 0.2824 | 0.2385 | 0.6268 |

## run3 대비

| | run3 e2 (wd=0.01) | run4 e3 (wd=0.05) |
|--|--|--|
| Korean ANLS | **0.3936** | 0.3862 |
| TextVQA | **0.6657** | 0.6475 |

## 비고

- wd=0.05는 과도한 regularization — peak가 e3으로 한 epoch 뒤로 밀리고 최고점도 낮아짐
- run3(wd=0.01)이 여전히 더 우수
- 체크포인트 삭제됨 (run3보다 열등)
