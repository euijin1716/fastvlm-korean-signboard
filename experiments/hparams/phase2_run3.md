# Phase 2 run3 하이퍼파라미터

## 학습 설정

| 항목 | 값 |
|------|-----|
| base | checkpoints/phase1/run1/e2 |
| lr | 1e-4 |
| weight_decay | 0.0 |
| batch_size | 4 |
| gradient_accumulation | 4 (effective bs=16) |
| warmup_ratio | 0.03 |
| lr_scheduler | cosine |
| 학습 모듈 | LLM LoRA |
| lora_r | 16 |
| lora_alpha | 16 (scale=1.0) |
| lora_dropout | 0.05 |

## 결과

| Epoch | Korean Q ANLS | English Q ANLS | TextVQA ANLS |
|-------|--------------|----------------|--------------|
| e1 | 0.5083 | 0.5249 | 0.6587 |
| e2 | 0.4708 | 0.4857 | 0.6549 |
| e3 | 0.4356 | 0.4325 | 0.6573 |
| e4 | 0.3854 | 0.3773 | 0.6567 |
| e5 | 0.3084 | 0.3192 | 0.6557 |

## 비고

- run2(lr=2e-4) e1=0.5951 대비 e1=0.5083으로 하락 — lr을 낮추면 시작점 자체가 낮아짐
- 전 epoch 단조 감소, 오버피팅 패턴은 run2와 동일
- lr 낮추기로는 Phase 2 오버피팅 해결 불가 확인
- → Joint Phase 2+3 실험으로 방향 전환
