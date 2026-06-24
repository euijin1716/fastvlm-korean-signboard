# Scripts

Training and evaluation scripts for the staged adaptation pipeline.

> **Paths are placeholders.** Every script references `/path/to/cv_project`,
> `/path/to/dataset`, and `/path/to/ml-fastvlm` instead of real machine paths.
> Replace them with your own locations (or edit the variables at the top of each
> shell script) before running. The original runs were done on a single CUDA GPU.

## Layout

| Path | Purpose |
|------|---------|
| `phase0/eval_korean.py`   | Korean Q ANLS evaluation harness |
| `phase0/eval_textvqa.py`  | TextVQA ANLS (forgetting) evaluation harness |
| `phase1/train_phase1_run3.sh` | **Adopted** Phase 1 (vision tower, lr=2e-5, wd=0.01) |
| `phase1/*`                | Phase 1 ablation runs (run1–run6) |
| `phase2/train_phase2_run5.sh` | **Adopted** Phase 2 (LLM LoRA, r=16 α=16, lr=2e-4, wd=0.01) |
| `phase2/merge_lora.py`    | Merge a trained LoRA into its base (`merge_and_unload`) |
| `phase2/*`                | Phase 2 ablation runs (run1–run7) |
| `phase3/train_phase3_run3.sh` | **Adopted** Phase 3 (MM projector, lr=1e-5, wd=0.01) |
| `phase3/*`                | Phase 3 ablation runs (run1–run4) |
| `phase4/`, `phase5/`      | Joint fine-tuning experiments (reference; not adopted) |
| `ttft_bench.py`           | On-device TTFT benchmark (Apple Silicon / `mlx-vlm`) |
| `infer.py`, `inspect_modules.py` | Single-image inference / module-trainability inspection |

## Pipeline order

```
Phase 1 (vision tower)  ->  Phase 2 (LLM LoRA, merge per epoch)  ->  Phase 3 (MM projector)
```

Each phase's adopted checkpoint is the base for the next. See
[`../experiments/results_summary.md`](../experiments/results_summary.md) for the
full ablation grid and [`../docs/methodology.md`](../docs/methodology.md) for the
rationale.

## Typical run

```bash
export CV_ROOT=/path/to/cv_project        # edit script variables to match
bash scripts/phase1/train_phase1_run3.sh  # -> trains, then evaluates each epoch
```

Evaluation alone:

```bash
python scripts/phase0/eval_korean.py \
  --model_path /path/to/checkpoint \
  --image_folder /path/to/cv_project/data/AIHub_images \
  --json_path    /path/to/cv_project/data/AIHub_labels_llava/llava_test.json \
  --output       results/korean.json
```
