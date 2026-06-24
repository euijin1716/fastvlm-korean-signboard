# FastVLM Korean Signboard Adaptation

Adapting **[FastVLM-1.5B](https://github.com/apple/ml-fastvlm)** to **Korean
text recognition on outdoor signboards** through a staged, module-by-module
fine-tuning pipeline — taking Korean ANLS from **0.00 → 0.62** while keeping
catastrophic forgetting of English text recognition to a minimum, and staying
fast enough to run **on-device** on iPhone.

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Based on](https://img.shields.io/badge/based%20on-apple%2Fml--fastvlm-lightgrey.svg)](https://github.com/apple/ml-fastvlm)
![Task](https://img.shields.io/badge/task-Korean%20scene--text%20VQA-green.svg)

---

## TL;DR

| Metric | Baseline (Phase 0) | Adapted (Phase 3) | Δ |
|---|---|---|---|
| **Korean Q ANLS** (primary) | 0.0000 | **0.6218** | **+0.6218** |
| TextVQA ANLS (forgetting guard) | 0.8491 | 0.6510 | −0.1981 |

The original FastVLM cannot read Korean at all (ANLS 0.00). A sequential
three-phase adaptation — **Vision Tower → LLM (LoRA) → MM Projector** — teaches
it to read Korean signboards, recovering most of the gap while bounding the
forgetting of its original English ability.

<p align="center">
  <img src="docs/assets/rq1_progression.png" alt="Korean ANLS progression across phases" width="48%">
  <img src="docs/assets/forgetting.png" alt="TextVQA forgetting across phases" width="48%">
</p>

> **RQ1 (left):** Korean ANLS climbs 0.00 → 0.39 → 0.60 → 0.62 as each module is
> adapted. **RQ2 (right):** TextVQA drops sharply after Phase 1 (vision tower)
> then stabilizes — the staged design contains the forgetting.

---

## Sample signboards

The on-device demo runs Korean OCR on real outdoor signboards (photos taken by
the author; English counterparts shown for reference):

| | Pharmacy | Soongsil Univ. | Dak-galbi |
|---|---|---|---|
| **KO** | <img src="docs/demo/pharmacy_ko.jpg" width="180"> | <img src="docs/demo/soongsil_ko.jpg" width="180"> | <img src="docs/demo/dakgalbi_ko.jpg" width="180"> |

---

## Method

```mermaid
flowchart LR
    P0["Phase 0<br/>FastVLM-1.5B baseline<br/>KO 0.00 · TextVQA 0.85"]
    P1["Phase 1<br/>Vision Tower<br/>KO 0.39"]
    P2["Phase 2<br/>LLM LoRA (merged)<br/>KO 0.60"]
    P3["Phase 3<br/>MM Projector<br/>KO 0.62 · TextVQA 0.65"]
    P0 --> P1 --> P2 --> P3
```

| Module | Type | Params | Adapted in |
|--------|------|--------|------------|
| Vision Tower | `mobileclip_l_1024` (FastViTHD) | 125.1M | Phase 1 |
| MM Projector | MLP (`mlp2x_gelu`) | ~10M | Phase 3 |
| LLM | Qwen2-1.5B | 1,543M | Phase 2 (LoRA) |

Each phase fine-tunes **one** module while freezing the others, and feeds its
adopted checkpoint into the next phase. Full rationale in
[`docs/methodology.md`](docs/methodology.md).

---

## Results

### Adopted pipeline

| Stage | Module | Config | Korean ANLS | TextVQA ANLS |
|---|---|---|---|---|
| Phase 0 | — (baseline) | — | 0.0000 | 0.8491 |
| Phase 1 | Vision Tower | lr 2e-5, wd 0.01 | 0.3936 | 0.6657 |
| Phase 2 | LLM (LoRA r16 α16) | lr 2e-4, wd 0.01, merge/epoch | 0.6040 | 0.6533 |
| **Phase 3** | **MM Projector** | **lr 1e-5, wd 0.01** | **0.6218** | **0.6510** |

### What we learned (ablations)

- **Sequential beats joint.** Joint LLM+Projector training scored 0.5931 —
  **−0.029** vs. the sequential pipeline. Joint fine-tuning from a Phase-3 base
  destroys alignment entirely.
- **Weight decay 0.01 helps in every phase** over `wd=0.0`.
- **Phase-1 lr 2e-5** is the sweet spot; 3e-5 spikes early then collapses.
- **LoRA r=16, α=16** is optimal; larger rank hurts.
- A latent **vision-tower unfreeze bug** made Phase 1 silently train nothing
  until fixed — see [`MODIFICATIONS.md`](MODIFICATIONS.md).

Full ablation grid (every run × epoch): [`experiments/results_summary.md`](experiments/results_summary.md).

### On-device latency (TTFT)

Time-to-first-token, baseline vs. Korean-adapted model:

| Device | Baseline | Korean-adapted |
|---|---|---|
| MacBook M4 Pro (24 GB) | 340.2 ± 3.1 ms | 343.1 ± 2.9 ms |
| iPhone 15 Pro | 1,274 ms | 1,305 ms |

Korean adaptation adds **< 1%** latency — the model stays deployable on-device.

> MacBook numbers are from [`scripts/ttft_bench.py`](scripts/ttft_bench.py)
> (MLX, N=200, mean ± std). iPhone 15 Pro numbers were measured on-device during
> the iOS app demo (steady-state, after the initial Metal shader compile).

---

## Reproduce

> Model weights and the AIHub dataset are **not** included (license + size).
> The steps below rebuild the pipeline from the base model and your own dataset
> copy.

```bash
# 1) Environment
git clone <this-repo> && cd fastvlm-korean-signboard
pip install -e ml-fastvlm            # LLaVA / FastVLM training framework
# (Apple Silicon on-device: also `pip install mlx-vlm` for ttft_bench.py)

# 2) Base model — download FastVLM-1.5B from Apple
bash ml-fastvlm/get_models.sh        # see ml-fastvlm/README.md

# 3) Data — obtain AIHub signboard data, then convert (see data/README.md)
python preprocessing/convert_to_llava.py

# 4) Train the pipeline (edit /path/to/... placeholders in each script first)
bash scripts/phase1/train_phase1_run3.sh   # Vision Tower
bash scripts/phase2/train_phase2_run5.sh   # LLM LoRA  (merge_lora.py per epoch)
bash scripts/phase3/train_phase3_run3.sh   # MM Projector

# 5) Evaluate
python scripts/phase0/eval_korean.py  --model_path <ckpt> ...
python scripts/phase0/eval_textvqa.py --model_path <ckpt> ...

# 6) (optional) Export vision encoder to CoreML for the iOS app
python ml-fastvlm/model_export/export_vision_encoder.py
```

See [`docs/setup_guide.md`](docs/setup_guide.md) for the full environment and
iOS build walkthrough, and [`data/README.md`](data/README.md) for dataset prep.

---

## Repository layout

```
fastvlm-korean-signboard/
├── README.md                    # you are here
├── LICENSE / NOTICE.md          # Apache-2.0 (our work) + attribution
├── MODIFICATIONS.md             # changes to vendored Apple code
├── docs/                        # methodology, per-phase notes, setup guide, assets
├── scripts/                     # training + evaluation (phase0–5) + ttft_bench
├── preprocessing/               # AIHub → LLaVA conversion
├── experiments/                 # aggregate results + per-run hyperparameters
├── data/                        # how to obtain the dataset (no data shipped)
└── ml-fastvlm/                  # vendored Apple framework (code only, no weights)
```

---

## License & attribution

- **Original work** (everything except `ml-fastvlm/`): **Apache License 2.0** —
  see [`LICENSE`](LICENSE).
- **`ml-fastvlm/`**: vendored from [apple/ml-fastvlm](https://github.com/apple/ml-fastvlm),
  © 2025 Apple Inc., under its own `ml-fastvlm/LICENSE` and `ml-fastvlm/LICENSE_MODEL`.
  Our modifications are documented in [`MODIFICATIONS.md`](MODIFICATIONS.md).
  Apple does not endorse this derivative work.
- **Dataset**: AIHub outdoor Korean-signboard dataset — **not redistributed**;
  obtain it directly from AIHub (see [`data/README.md`](data/README.md)).

## Acknowledgements

Built on Apple's [FastVLM](https://github.com/apple/ml-fastvlm) (CVPR 2025) and
the [LLaVA](https://github.com/haotian-liu/LLaVA) training framework. Trained on
the AIHub outdoor Korean-signboard dataset.
