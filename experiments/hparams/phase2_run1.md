# Phase 2 run1 하이퍼파라미터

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
| lora_r | 64 |
| lora_alpha | 16 (scale=0.25) |
| lora_dropout | 0.05 |

## 결과

| Epoch | Korean Q ANLS | English Q ANLS | TextVQA ANLS |
|-------|--------------|----------------|--------------|
| **e1** | **0.5888** | **0.5925** | **0.6499** |
| e2 | 0.5592 | 0.5438 | 0.6548 |
| e3 | 0.5412 | 0.5134 | 0.6501 |
| e4 | 0.5025 | 0.4687 | 0.6444 |
| e5 | 0.4870 | 0.4439 | 0.6418 |

## 비고

- e1이 최적. e2부터 Korean ANLS 급락 (오버피팅).
- r=64, scale=0.25로 표현력은 높지만 오버피팅 취약
- → run2(r=16, alpha=16, scale=1.0)으로 재실험
