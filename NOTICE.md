# NOTICE

This repository combines original work with third-party software. The
components below are governed by their own licenses.

## 1. Original work (this project)

All files **except** those under `ml-fastvlm/` are original work for the
FastVLM Korean signboard adaptation study, released under the
**Apache License 2.0** (see [`LICENSE`](LICENSE)). This includes:

- `scripts/`, `preprocessing/`, `experiments/`, `docs/`, `data/`, and the
  top-level `README.md`.

## 2. Apple `ml-fastvlm` (vendored under `ml-fastvlm/`)

The `ml-fastvlm/` directory is a partial copy of Apple's open-source
**ml-fastvlm** project, used as the training/inference framework.

- Upstream: https://github.com/apple/ml-fastvlm
- Copyright © 2025 Apple Inc. All Rights Reserved.
- Code license: `ml-fastvlm/LICENSE` (Apple software license — permits use,
  reproduction, modification, and redistribution with the notice retained).
- Model-weights license: `ml-fastvlm/LICENSE_MODEL` (Apple Machine Learning
  Research Model license — research / non-commercial use).
- Subcomponent notices: `ml-fastvlm/ACKNOWLEDGEMENTS`.

We have **modified** a small number of files in this vendored copy. Every
change is documented in [`MODIFICATIONS.md`](MODIFICATIONS.md), as required
by the Apple license. Apple's name, trademarks, and logos are **not** used to
endorse or promote this derivative work.

The following parts of upstream ml-fastvlm are intentionally **excluded**:
the iOS app (`app/`), all pretrained/exported model weights, and the local
Python build metadata (`llava.egg-info/`).

## 3. Datasets and model weights

No dataset images/labels and no model weights are included in this repository.
The AIHub outdoor-signboard dataset is subject to AIHub's terms and **cannot be
redistributed** — see [`data/README.md`](data/README.md) for how to obtain it.
