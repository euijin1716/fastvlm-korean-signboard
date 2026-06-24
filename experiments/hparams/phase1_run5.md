# Phase 1 run5 하이퍼파라미터 — lr 상향 실험

## 학습 설정

| 항목 | 값 |
|------|-----|
| base | models/fastvlm-1.5b (원본) |
| lr | 3e-5 |
| weight_decay | 0.01 |
| batch_size | 4 |
| gradient_accumulation | 4 (effective bs=16) |
| warmup_ratio | 0.03 |
| lr_scheduler | cosine |
| 학습 모듈 | Vision Tower only (freeze_backbone True, unfreeze_mm_vision_tower True) |
| epochs | e1~e5 |

## 결과

| Epoch | Korean Q ANLS | English Q ANLS | TextVQA ANLS |
|-------|--------------|----------------|--------------|
| **e1** | **0.4236** | **0.4381** | **0.6240** |
| e2 | 0.2582 | 0.2598 | 0.5753 |
| e3 | 0.2314 | 0.2979 | 0.5561 |
| e4 | 0.3468 | 0.3606 | 0.5405 |
| e5 | 0.2525 | 0.2282 | 0.5253 |

## run3 대비

| | run3 e2 (lr=2e-5) | run5 e1 (lr=3e-5) |
|--|--|--|
| Korean ANLS | 0.3936 | **0.4236** (+0.030) |
| TextVQA | **0.6657** | 0.6240 (-0.042) |

## 비고

- e1=0.4236은 Phase 1 역대 최고 Korean ANLS
- 그러나 TextVQA 손실이 -0.042로 크고, e2부터 급격한 oscillation 발생
- lr=3e-5는 너무 공격적 — e1 이후 완전히 불안정
- 안정성 측면에서 run3(lr=2e-5, wd=0.01)이 여전히 Phase 1 최적
- **최종 채택**: run3 e2 → Phase 2 베이스
- 체크포인트 삭제됨
