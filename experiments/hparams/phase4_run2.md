# Phase 4 run2 하이퍼파라미터 — Joint (분리 lr)

## 학습 설정

| 항목 | 값 |
|------|-----|
| base | checkpoints/phase1/run1/e2 |
| learning_rate (LLM LoRA) | 2e-4 |
| mm_projector_lr (MM Projector) | 1e-5 |
| weight_decay | 0.0 |
| batch_size | 4 |
| gradient_accumulation | 4 (effective bs=16) |
| warmup_ratio | 0.03 |
| lr_scheduler | cosine |
| LLM | LoRA (r=16, alpha=16) |
| MM Projector | Full FT |
| Vision Tower | 동결 |

## 결과

| Epoch | Korean Q ANLS | English Q ANLS | TextVQA ANLS |
|-------|--------------|----------------|--------------|
| **e1** | **0.5911** | **0.6052** | **0.6480** |
| e2 | 0.5769 | 0.5610 | 0.6573 |
| e3 | 0.5139 | 0.4883 | 0.6529 |
| e4 | 0.4544 | 0.4470 | 0.6460 |
| e5 | 0.4524 | 0.4486 | 0.6416 |

## 비고

- run1(단일 lr=2e-4) 대비 TextVQA 크게 개선 (0.5901 → 0.6480)
- 그러나 Korean ANLS는 순차 학습 P3 r2 e1(0.5990) 대비 여전히 낮음 (0.5911)
- Joint 학습은 순차 학습을 이기지 못한다는 결론
- → Phase 1 run3 (lr=2e-5 + weight_decay=0.01) 으로 방향 전환
