# Modifications to Apple `ml-fastvlm`

The `ml-fastvlm/` directory is a vendored copy of
[apple/ml-fastvlm](https://github.com/apple/ml-fastvlm). Per the Apple
software license, this file lists every change made to the upstream source.

The iOS app (`app/`) and all model weights from upstream are **not** included
in this repository, so app-side changes are omitted here.

---

## 1. `llava/train/train_qwen.py` — Vision Tower unfreeze bug fix

**Why:** `tune_vision_tower` is fixed at `__init__` time from the model config,
so the `--unfreeze_mm_vision_tower` CLI flag had **no effect** on the already
constructed vision tower. As a result Phase 1 (vision-tower fine-tuning) silently
trained nothing. We explicitly re-apply the freeze/unfreeze state after
`initialize_vision_modules`.

```python
# BUG FIX: tune_vision_tower is set during __init__ with config (not model_args),
# so --unfreeze_mm_vision_tower flag has no effect on the existing instance.
# Explicitly apply after initialize_vision_modules regardless of direction.
if model_args.unfreeze_mm_vision_tower:
    vision_tower.tune_vision_tower = True
    vision_tower.vision_tower.requires_grad_(True)
else:
    vision_tower.tune_vision_tower = False
    vision_tower.vision_tower.requires_grad_(False)
```

## 2. `llava/train/llava_trainer.py` — `_save_checkpoint` signature fix

**Why:** Compatibility with the installed `transformers` `Trainer`
`_save_checkpoint(model, trial)` signature (the extra `metrics` argument raised a
`TypeError` on checkpoint save).

```diff
- super(LLaVATrainer, self)._save_checkpoint(model, trial, metrics)
+ super(LLaVATrainer, self)._save_checkpoint(model, trial)
```

## 3. `model_export/export_vision_encoder.py` — CoreML export fixes

**Why:** (a) force the loader to treat the model as `llava` so the vision tower
and image processor load correctly (matching the eval scripts); (b) export on
CPU to avoid an `mps` device error during tracing.

```diff
- model_name = get_model_name_from_path(model_path)
+ model_name = "llava_fastvlm"  # force 'llava' so vision tower/image_processor load (matches eval scripts)

- ... device="mps")
+ ... device="cpu")
```

## 4. `README.md` — partial-copy banner + upstream link fix

**Why:** This is a partial vendored copy, so the original README's relative link
to the (excluded) `app/` subfolder would 404. Added a top-of-file banner stating
it is a partial copy, and repointed the `app/` link to the upstream repository.

```diff
+ <!-- NOTE: This is a PARTIAL VENDORED COPY of apple/ml-fastvlm ... -->
- ... see [`app`](app/) subfolder for more details.
+ ... see the [`app`](https://github.com/apple/ml-fastvlm/tree/main/app) subfolder in the upstream repository ...
```

---

*Upstream base commit: `apple/ml-fastvlm` (vendored snapshot). All other files
under `ml-fastvlm/` are unmodified from upstream.*
