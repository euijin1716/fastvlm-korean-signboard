# Phase 2 run7 하이퍼파라미터 — P1 run5 e1 베이스 실험

## 학습 설정

| 항목 | 값 |
|------|-----|
| base | checkpoints/phase1/run5/e1 (Korean 0.4236, TextVQA 0.6240) |
| r | 16 |
| alpha | 16 |
| lora_dropout | 0.05 |
| lr | 2e-4 |
| weight_decay | 0.01 |
| batch_size | 4 |
| gradient_accumulation | 4 (effective bs=16) |
| warmup_ratio | 0.03 |
| lr_scheduler | cosine |
| 학습 모듈 | LLM LoRA (freeze_backbone False, lora_enable True) |
| epochs | e1~e5 |

## 결과

| Epoch | Korean Q ANLS | English Q ANLS | TextVQA ANLS |
|-------|--------------|----------------|--------------|
| **e1** | **0.5975** | **0.5886** | **0.6189** |
| e2 | 0.5081 | 0.4512 | 0.6195 |
| e3 | 0.3771 | 0.3176 | 0.6131 |
| e4 | 0.3049 | 0.2541 | 0.6078 |
| e5 | 0.3190 | 0.2670 | 0.6032 |

## run5 대비

| | run5 e2 (base=P1 run3 e2) | run7 e1 (base=P1 run5 e1) |
|--|--|--|
| Phase 1 base Korean | 0.3936 (안정) | 0.4236 (불안정) |
| best Korean | **0.6040** | 0.5975 (-0.007) |
| best epoch | e2 (상승 후 peak) | e1 (즉시 하락) |
| TextVQA at best | **0.6533** | 0.6189 (-0.034) |

## 비고

- e1이 run5 e1(0.5396)보다 높게 시작(+0.058)했으나 e2부터 단조 급락
- run5: e1→e2 +0.064 상승 / run7: e1→e2 -0.089 급락 — 정반대 패턴
- Phase 1 lr=3e-5(불안정)로 학습된 Vision Tower 가중치의 불안정성이 Phase 2에도 전파됨
- **결론**: Phase 1 베이스는 Korean ANLS 수치보다 안정성이 더 중요한 요소
- 체크포인트 삭제됨
