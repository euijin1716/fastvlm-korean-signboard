# Phase 5 run1 하이퍼파라미터 — Joint from P3 base (실패)

## 학습 설정

| 항목 | 값 |
|------|-----|
| base | checkpoints/phase3/run3/e4 (Korean 0.6218) |
| learning_rate (LLM LoRA) | 1e-5 |
| mm_projector_lr (MM Projector) | 1e-6 |
| weight_decay | 0.01 |
| lora_r | 16 |
| lora_alpha | 16 |
| batch_size | 4 |
| gradient_accumulation | 4 (effective bs=16) |
| 학습 모듈 | LLM LoRA + MM Projector (Joint) |

## 결과

| Epoch | Korean Q ANLS | English Q ANLS | TextVQA ANLS |
|-------|--------------|----------------|--------------|
| e1 | 0.6024 | 0.6026 | 0.6479 |
| e2 | 0.5952 | 0.5871 | 0.6483 |
| e3 | 0.5898 | 0.5807 | 0.6481 |
| e4 | 0.5848 | 0.5709 | 0.6491 |
| e5 | 0.5744 | 0.5584 | 0.6496 |

## 비고

- lr을 극단적으로 낮춰도(LLM 1e-5, MM Proj 1e-6) 베이스(0.6218) 대비 e1부터 -0.019 하락
- Phase 2 run6(lr=1e-4)과 동일한 regression 패턴
- P3 이후 모델은 어떤 방식의 추가 학습도 성능 저하 → 수렴 확인
- **P3 run3 e4 = 0.6218이 이 파이프라인의 최종 최적**
- 체크포인트 삭제됨
