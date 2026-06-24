# Methodology

## Goal

Adapt **FastVLM-1.5B** to **Korean text recognition** on outdoor signboards
(AIHub dataset) while **minimizing catastrophic forgetting** of its original
English text-recognition ability. The primary metric is **Korean Q ANLS**; the
guardrail metric is **TextVQA ANLS**.

## Model

| Module | Type | Parameters |
|--------|------|-----------|
| Vision Tower | `mobileclip_l_1024` (FastViTHD) | 125.1M |
| MM Projector | MLP (`mlp2x_gelu`) | ~10M |
| LLM | Qwen2-1.5B | 1,543M |

- Training framework: LLaVA (`ml-fastvlm/llava/train/train_qwen.py`)
- Conversation template: `qwen_2`

## Data

- **AIHub outdoor Korean-signboard dataset**, converted to LLaVA conversation
  format (see [`../preprocessing/convert_to_llava.py`](../preprocessing/convert_to_llava.py)).
- Train: 51,668 samples · Test: 4,304 samples.
- TextVQA validation subset is used to measure forgetting.
- Image filenames use NFD Unicode normalization — handle with care on macOS
  (see [`data_preparation.md`](data_preparation.md)).

## Staged adaptation (the core idea)

Instead of jointly fine-tuning everything, each module is adapted in its own
phase. This **sequential** strategy consistently beat joint training in our
experiments (see [`../experiments/results_summary.md`](../experiments/results_summary.md)).

### Phase 1 — Vision Tower
- **Trains:** vision tower only (LLM + MM Proj frozen).
- **Flags:** `--freeze_backbone True --freeze_mm_mlp_adapter True --unfreeze_mm_vision_tower True`
- **Purpose:** make the vision tower perceive Korean glyphs/jamo.
- Required a bug fix so the unfreeze flag actually takes effect — see
  [`../MODIFICATIONS.md`](../MODIFICATIONS.md).

### Phase 2 — LLM (LoRA)
- **Trains:** LLM via LoRA (vision tower + MM Proj frozen).
- **LoRA:** `r=16, alpha=16, scale=1.0, dropout=0.05`.
- **Loop:** after each epoch, `merge_and_unload()` the LoRA and use the merged
  model as the base for the next epoch (see
  [`../scripts/phase2/merge_lora.py`](../scripts/phase2/merge_lora.py)).
- **Purpose:** make the LLM emit correct Korean text.

### Phase 3 — MM Projector
- **Trains:** MM Projector only (LLM + vision tower frozen).
- **Flags:** `--freeze_backbone True --freeze_mm_mlp_adapter False`
- **Purpose:** optimize the vision↔LLM alignment after both ends have adapted.

## Comparison baseline

Following the report convention, the **original FastVLM (Phase 0)** is the
"existing method" and the **staged adaptation** is the "proposed method." This
isolates the contribution of each phase and the forgetting trade-off.

## On-device latency

Time-to-first-token (TTFT) is benchmarked with
[`../scripts/ttft_bench.py`](../scripts/ttft_bench.py) on Apple Silicon via
`mlx-vlm`, comparing the baseline and Korean-adapted models. Results are in the
top-level README.
