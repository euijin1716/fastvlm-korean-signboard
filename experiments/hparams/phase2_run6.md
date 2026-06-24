# Phase 2 run6 하이퍼파라미터 — 사이클 반복 시도 (실패)

## 학습 설정

| 항목 | 값 |
|------|-----|
| base | checkpoints/phase3/run3/e4 (Korean 0.6218) |
| lr | 1e-4 |
| weight_decay | 0.01 |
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
| e1 | 0.5887 | 0.5881 | 0.6467 |
| e2 | 0.5637 | 0.5518 | 0.6490 |
| e3 | 0.5523 | 0.5531 | 0.6434 |
| e4 | 0.5254 | 0.5228 | 0.6379 |
| e5 | 0.5105 | 0.5052 | 0.6352 |

## 비고

- 베이스(0.6218) 대비 e1부터 -0.033 급락 → 실험 실패
- 원인: P3에서 MM Projector가 현재 LLM에 최적화된 상태인데, LLM LoRA를 다시 건드리면 alignment 파괴
- lr=1e-4가 P3 베이스 기준으로 여전히 너무 높음
- 체크포인트 삭제됨 (보존 가치 없음)
