# Phase 1 run6 하이퍼파라미터 — 중간 lr 실험

## 학습 설정

| 항목 | 값 |
|------|-----|
| base | models/fastvlm-1.5b (원본) |
| lr | 2.5e-5 |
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
| e1 | 0.3229 | 0.2082 | 0.6803 |
| **e2** | **0.3307** | **0.3185** | **0.6220** |
| e3 | 0.2836 | 0.2542 | 0.6069 |
| e4 | 0.3181 | 0.2571 | 0.6000 |
| e5 | 0.2842 | 0.2477 | 0.5932 |

## run3 대비

| | run3 e2 (lr=2e-5) | run6 e2 (lr=2.5e-5) |
|--|--|--|
| Korean ANLS | **0.3936** | 0.3307 (-0.063) |
| TextVQA | **0.6657** | 0.6220 (-0.044) |

## 비고

- e1 시작점(0.3229)은 run3 e1(0.2615)보다 높지만 e2에서 +0.008밖에 못 오름
- run3는 e1→e2에서 +0.132 대폭 상승 — lr=2e-5만이 이 패턴 허용
- 2.5e-5는 "중간"이 아닌 실패 — run3보다도 나쁜 결과
- lr 패턴 정리: 높을수록 e1 시작점 높아지나 수렴 여지 없어짐
  - 2e-5: e1=0.2615 → e2=0.3936 (+0.132) ← 최적
  - 2.5e-5: e1=0.3229 → e2=0.3307 (+0.008) ← 실패
  - 3e-5: e1=0.4236 → e2=0.2582 (-0.165) ← 급락
- 체크포인트 삭제됨
