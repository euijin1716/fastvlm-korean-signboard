# Phase 3 run4 하이퍼파라미터 — lr 낮추기 실험

## 학습 설정

| 항목 | 값 |
|------|-----|
| base | checkpoints/phase2/run5/e2_merged (Korean 0.6040) |
| lr | 5e-6 |
| weight_decay | 0.01 |
| batch_size | 8 |
| gradient_accumulation | 2 (effective bs=16) |
| warmup_ratio | 0.03 |
| lr_scheduler | cosine |
| 학습 모듈 | MM Projector only |
| epochs | e1~e8 |

## 결과

| Epoch | Korean Q ANLS | English Q ANLS | TextVQA ANLS |
|-------|--------------|----------------|--------------|
| e1 | 0.6094 | 0.6274 | 0.6528 |
| e2 | 0.6125 | 0.6289 | 0.6530 |
| e3 | 0.6117 | 0.6285 | 0.6535 |
| e4 | 0.6130 | 0.6280 | 0.6542 |
| e5 | 0.6145 | 0.6281 | 0.6540 |
| e6 | 0.6129 | 0.6274 | 0.6532 |
| e7 | 0.6151 | 0.6292 | 0.6534 |
| **e8** | **0.6161** | **0.6278** | **0.6533** |

## run3 대비

| | run3 e4 (lr=1e-5) | run4 e8 (lr=5e-6) |
|--|--|--|
| Korean ANLS | **0.6218** | 0.6161 |
| TextVQA | 0.6510 | 0.6533 |

## 비고

- lr=5e-6은 너무 느림 — e8까지도 run3 수준 도달 불가
- lr=1e-5(run3)가 Phase 3 최적 lr로 확인
- 체크포인트 삭제됨
