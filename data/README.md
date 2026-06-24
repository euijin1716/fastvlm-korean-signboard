# Data

> **The dataset itself is NOT included in this repository.** The AIHub outdoor
> Korean-signboard dataset is subject to AIHub's terms of use and **may not be
> redistributed**. This page explains how to obtain it and what format the
> training code expects.

## 1. Obtain the AIHub dataset

1. Create an account at **AI Hub** (https://www.aihub.or.kr) and sign in.
2. Find the outdoor Korean-signboard dataset
   (*야외 실제 촬영 한글 이미지* / outdoor real-world Korean image dataset).
3. Request and download the images + label archives for the Training and
   Validation splits.
4. Extract. On macOS the filenames use NFD Unicode normalization — see
   [`../docs/data_preparation.md`](../docs/data_preparation.md) for the
   `7z` / `unar` extraction notes that avoid broken Korean filenames.

For the forgetting metric you will also need the **TextVQA** validation set
(images + `TextVQA_0.5.1_val.json`) from https://textvqa.org.

## 2. Convert to LLaVA format

Use the preprocessing scripts to convert the raw AIHub labels into the LLaVA
conversation JSON the trainer expects:

```bash
python preprocessing/convert_to_llava.py        # AIHub -> llava_{train,test}.json
python preprocessing/filter_textvqa_images.py   # subset TextVQA val images
```

Expected layout after preparation (paths are examples; set your own):

```
/path/to/cv_project/data/
├── AIHub_images/                     # extracted signboard images
└── AIHub_labels_llava/
    ├── llava_train.json              # 51,668 samples
    └── llava_test.json               #  4,304 samples
```

## 3. LLaVA JSON schema (illustrative example)

Each item is one image + a human/assistant turn. The example below is
**synthetic** (no AIHub content) and only shows the structure:

```json
[
  {
    "id": "sample_000001",
    "image": "AIHub_images/example_signboard.jpg",
    "conversations": [
      { "from": "human", "value": "<image>\n간판에 적힌 텍스트를 그대로 출력해주세요." },
      { "from": "gpt",   "value": "행복약국" }
    ]
  }
]
```

The evaluation scripts ([`../scripts/phase0/eval_korean.py`](../scripts/phase0/eval_korean.py),
[`eval_textvqa.py`](../scripts/phase0/eval_textvqa.py)) read the same schema and
compute ANLS against the `gpt` answer.
