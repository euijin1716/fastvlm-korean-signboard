# Phase 2 run2 하이퍼파라미터 ← 최종 채택

## 학습 설정

| 항목 | 값 |
|------|-----|
| base | checkpoints/phase1/run1/e2 |
| lr | 2e-4 |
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
| **e1** | **0.5951** | **0.6039** | **0.6536** |
| e2 | 0.5934 | 0.5679 | 0.6555 |
| e3 | 0.5252 | 0.4710 | 0.6482 |
| e4 | 0.5058 | 0.4274 | 0.6464 |
| e5 | 0.5087 | 0.4429 | 0.6368 |

## 비고

- e1이 최적. run1 e1(0.5888) 대비 +0.006 향상.
- r=16, scale=1.0이 오버피팅 억제에 효과적 (e2까지 안정적 유지)
- 최종 체크포인트: checkpoints/phase2/run2/e1_merged (Phase 3 베이스)
