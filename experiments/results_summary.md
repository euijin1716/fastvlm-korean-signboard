# Experiment Results Summary

All numbers are **ANLS** (Average Normalized Levenshtein Similarity) on the
held-out evaluation split. This file is the aggregate of every run; per-run
hyperparameters are in [`hparams/`](hparams/).

- **Korean Q ANLS** — Korean questions → Korean answers (primary metric)
- **TextVQA ANLS** — English text recognition (forgetting indicator)
- Evaluation set: AIHub outdoor-signboard test split (4,304 samples);
  TextVQA validation subset for the forgetting check.

---

## Phase 0 — Baseline (original FastVLM-1.5B)

| Metric | ANLS |
|---|---|
| Korean Q | **0.0000** (Korean text not recognized) |
| TextVQA  | **0.8491** |

---

## Phase 1 — Vision Tower fine-tuning

LLM and MM Projector frozen; only the vision tower is trained so it can
perceive Korean glyphs.

| run | lr | wd | best Korean | best epoch | TextVQA @ best |
|-----|------|------|-------------|------------|----------------|
| run1 | 2e-5 | 0.0  | 0.3057 | e2 | 0.6646 |
| run2 | 1e-5 | 0.01 | 0.2073 | e5 | 0.7124 |
| **run3** ✅ | **2e-5** | **0.01** | **0.3936** | **e2** | **0.6657** |
| run4 | 2e-5 | 0.05 | 0.3862 | e3 | 0.6475 |
| run5 | 3e-5 | 0.01 | 0.4236 | e1 | 0.6240 |
| run6 | 2.5e-5 | 0.01 | 0.3307 | e2 | 0.6220 |

- **Adopted: run3 / e2** — best Korean/TextVQA balance.
- run5/e1 reached a higher peak (0.4236) but was unstable (collapses after e1)
  and was **not adopted**.

## Phase 2 — LLM LoRA fine-tuning

Vision tower and MM Projector frozen; LoRA on the LLM so it produces correct
Korean text. After each epoch the LoRA is merged (`merge_and_unload()`) and
used as the base for the next epoch.

| run | base | r | α | lr | wd | best Korean | best epoch | TextVQA @ best |
|-----|------|---|---|------|------|-------------|------------|----------------|
| run1 | P1 run1/e2 | 64 | 16 | 2e-4 | 0.0  | 0.5888 | e1 | 0.6499 |
| run2 | P1 run1/e2 | 16 | 16 | 2e-4 | 0.0  | 0.5951 | e1 | 0.6536 |
| run3 | P1 run1/e2 | 16 | 16 | 1e-4 | 0.0  | 0.5083 | e1 | 0.6587 |
| run4 | P1 run3/e2 | 16 | 16 | 2e-4 | 0.0  | 0.5900 | e2 | 0.6497 |
| **run5** ✅ | **P1 run3/e2** | **16** | **16** | **2e-4** | **0.01** | **0.6040** | **e2** | **0.6533** |
| run6 | P3 run3/e4 | 16 | 16 | 1e-4 | 0.01 | 0.5887 | e1 | 0.6467 |

- **Adopted: run5 / e2** — `wd=0.01` on the new base gives the best result.
- run6 (re-training the LLM on top of a Phase-3 base) destroys alignment → fails.

## Phase 3 — MM Projector fine-tuning

LLM and vision tower frozen; only the MM Projector is trained to optimize
vision↔LLM alignment.

| run | base | lr | wd | best Korean | best epoch | TextVQA @ best |
|-----|------|------|------|-------------|------------|----------------|
| run1 | P2 run2/e1 | 1e-4 | 0.0  | 0.5202 | e3 | 0.6571 |
| run2 | P2 run2/e1 | 1e-5 | 0.0  | 0.5990 | e1 | 0.6535 |
| **run3** ✅ | **P2 run5/e2** | **1e-5** | **0.01** | **0.6218** | **e4** | **0.6510** |
| run4 | P2 run5/e2 | 5e-6 | 0.01 | 0.6161 | e8 | 0.6533 |

- **Adopted: run3 / e4 — overall best (Korean 0.6218).**

## Phase 4 / 5 — Joint fine-tuning (reference, not adopted)

| experiment | result | vs. sequential |
|---|---|---|
| Phase 4 (joint LLM + MM Proj) run3/e2 | Korean 0.5931 | **−0.029** |
| Phase 5 (joint from P3 base) | all attempts failed | alignment destroyed |

---

## Adopted pipeline

| stage | checkpoint | Korean | TextVQA |
|---|---|--------|---------|
| Phase 0 | baseline FastVLM-1.5B | 0.0000 | 0.8491 |
| Phase 1 | run3 / e2 (vision tower) | 0.3936 | 0.6657 |
| Phase 2 | run5 / e2 (LLM LoRA, merged) | 0.6040 | 0.6533 |
| **Phase 3** | **run3 / e4 (MM projector)** | **0.6218** | **0.6510** |

## Key findings

1. **Sequential > Joint** — P1→P2→P3 always beats joint training (−0.029).
2. **`wd=0.01`** consistently helps in every phase vs. `wd=0.0`.
3. **Phase 1 lr = 2e-5** is optimal; 3e-5 spikes at e1 then becomes unstable.
4. **Phase 2 LoRA r=16, α=16** is optimal; larger r hurts.
5. **Phase 3 lr = 1e-5** is optimal; 5e-6 is too slow to catch up even by e8.
6. **Cyclic re-training fails** — going P3→P2 destroys alignment.
7. **`freeze_backbone True` is required** — with it `False` (and no LoRA), the
   LLaVA save path silently fails and writes empty checkpoint folders.
