# Phase 4 run1 하이퍼파라미터 — Joint LLM LoRA + MM Projector

## 학습 설정

| 항목 | 값 |
|------|-----|
| base | checkpoints/phase1/run1/e2 |
| lr | 2e-4 (LLM LoRA, MM Projector 동일) |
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
| e1 | 0.5888 | 0.6171 | 0.5901 |
| e2 | 0.5473 | 0.5798 | 0.5604 |
| e3 | 0.5078 | 0.5262 | 0.5335 |
| e4 | 0.4842 | 0.5214 | 0.5100 |
| e5 | 0.5095 | 0.5046 | 0.4894 |

## 비고

- Korean ANLS: P3 run2 e1(0.5990) 대비 e1=0.5888로 소폭 하락
- TextVQA: 0.6535 → 0.5901로 -0.063 급락 — MM Projector가 lr=2e-4로 너무 빠르게 학습
- LLM(최적 lr=2e-4)과 MM Projector(최적 lr=1e-5)의 20배 lr 차이가 단일 lr에서 충돌
- → run2에서 lr 조정 또는 파라미터 그룹별 별도 lr 필요
