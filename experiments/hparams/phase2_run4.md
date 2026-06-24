# Phase 2 run4 하이퍼파라미터

## 학습 설정

| 항목 | 값 |
|------|-----|
| base | checkpoints/phase1/run3/e2 (Korean 0.3936) |
| lr | 2e-4 |
| weight_decay | 0.0 |
| lora_r | 16 |
| lora_alpha | 16 |
| lora_dropout | 0.05 |
| batch_size | 4 |
| gradient_accumulation | 4 (effective bs=16) |
| warmup_ratio | 0.03 |
| lr_scheduler | cosine |
| 학습 모듈 | LLM LoRA only |
| freeze_mm_mlp_adapter | True |
| unfreeze_mm_vision_tower | False |

## 결과

| Epoch | Korean Q ANLS | English Q ANLS | TextVQA ANLS |
|-------|--------------|----------------|--------------|
| e1 | 0.5345 | 0.5977 | 0.6488 |
| **e2** | **0.5900** | **0.6093** | **0.6497** |
| e3 | 0.5716 | 0.5735 | 0.6483 |

## 비고

- run2(구 베이스, wd=0.0) e1=0.5951 대비 run4(신 베이스, wd=0.0) e2=0.5900 — 거의 동등
- wd=0.01 없이는 새 베이스 효과가 제한적
- run5(wd=0.01)가 더 우수 → Phase 3 베이스로 run5 e2 채택
