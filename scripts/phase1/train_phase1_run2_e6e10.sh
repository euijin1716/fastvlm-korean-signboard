#!/bin/bash
# =============================================================================
# Phase 1 run2 연속 학습: e5에서 e6~e10 순서대로 학습
# lr=1e-5, weight_decay=0.01 유지
# =============================================================================

DATA_PATH=/path/to/cv_project/data/AIHub_labels_llava/llava_train.json
IMAGE_FOLDER=/path/to/cv_project/data/AIHub_images
BASE_DIR=/path/to/cv_project

export PYTHONPATH=/path/to/cv_project/ml-fastvlm:$PYTHONPATH

mkdir -p $BASE_DIR/logs

TRAIN_ARGS="
    --version qwen_2
    --data_path $DATA_PATH
    --image_folder $IMAGE_FOLDER
    --vision_tower mobileclip_l_1024
    --mm_projector_type mlp2x_gelu
    --image_aspect_ratio pad
    --mm_vision_select_layer -2
    --mm_use_im_start_end False
    --mm_use_im_patch_token False
    --freeze_backbone True
    --freeze_mm_mlp_adapter True
    --unfreeze_mm_vision_tower True
    --num_train_epochs 1
    --per_device_train_batch_size 4
    --gradient_accumulation_steps 4
    --evaluation_strategy no
    --save_strategy steps
    --save_steps 500
    --save_total_limit 2
    --learning_rate 1e-5
    --weight_decay 0.01
    --warmup_ratio 0.03
    --lr_scheduler_type cosine
    --logging_steps 10
    --model_max_length 2048
    --gradient_checkpointing True
    --dataloader_num_workers 4
    --bf16 True
    --report_to none
"

for EPOCH in 6 7 8 9 10; do
    PREV_EPOCH=$((EPOCH - 1))
    BASE_MODEL=$BASE_DIR/checkpoints/phase1/run2/e${PREV_EPOCH}
    OUTPUT=$BASE_DIR/checkpoints/phase1/run2/e${EPOCH}
    RESULT_DIR=$BASE_DIR/results/phase1/run2/e${EPOCH}

    mkdir -p $OUTPUT $RESULT_DIR

    echo "=============================="
    echo "Phase 1 run2 e${EPOCH} 학습 시작"
    echo "  베이스: $BASE_MODEL"
    echo "=============================="

    python3 $BASE_DIR/ml-fastvlm/llava/train/train_qwen.py \
        --model_name_or_path $BASE_MODEL \
        --output_dir $OUTPUT \
        $TRAIN_ARGS \
        2>&1 | tee $BASE_DIR/logs/phase1_run2_e${EPOCH}_train.log

    echo "=============================="
    echo "Phase 1 run2 e${EPOCH} 한국어 평가"
    echo "=============================="

    python3 $BASE_DIR/scripts/phase0/eval_korean.py \
        --model_path $OUTPUT \
        --output $RESULT_DIR/korean.json \
        --phase $EPOCH \
        2>&1 | tee $BASE_DIR/logs/phase1_run2_e${EPOCH}_eval_korean.log

    echo "=============================="
    echo "Phase 1 run2 e${EPOCH} TextVQA 평가"
    echo "=============================="

    python3 $BASE_DIR/scripts/phase0/eval_textvqa.py \
        --model_path $OUTPUT \
        --output $RESULT_DIR/textvqa.json \
        --phase $EPOCH \
        2>&1 | tee $BASE_DIR/logs/phase1_run2_e${EPOCH}_eval_textvqa.log
done

# 전체 결과 비교
echo ""
echo "=============================="
echo "Phase 1 run1 vs run2 전체 비교"
echo "=============================="
python3 - <<'EOF'
import json

phases = [
    ("P0 baseline",  "results/phase0/korean.json",              "results/phase0/textvqa.json"),
    ("P1 r1 e1",     "results/phase1/run1/e1/korean.json",      "results/phase1/run1/e1/textvqa.json"),
    ("P1 r1 e2",     "results/phase1/run1/e2/korean.json",      "results/phase1/run1/e2/textvqa.json"),
    ("P1 r1 e3",     "results/phase1/run1/e3/korean.json",      "results/phase1/run1/e3/textvqa.json"),
    ("P1 r2 e1",     "results/phase1/run2/e1/korean.json",      "results/phase1/run2/e1/textvqa.json"),
    ("P1 r2 e2",     "results/phase1/run2/e2/korean.json",      "results/phase1/run2/e2/textvqa.json"),
    ("P1 r2 e3",     "results/phase1/run2/e3/korean.json",      "results/phase1/run2/e3/textvqa.json"),
    ("P1 r2 e4",     "results/phase1/run2/e4/korean.json",      "results/phase1/run2/e4/textvqa.json"),
    ("P1 r2 e5",     "results/phase1/run2/e5/korean.json",      "results/phase1/run2/e5/textvqa.json"),
    ("P1 r2 e6",     "results/phase1/run2/e6/korean.json",      "results/phase1/run2/e6/textvqa.json"),
    ("P1 r2 e7",     "results/phase1/run2/e7/korean.json",      "results/phase1/run2/e7/textvqa.json"),
    ("P1 r2 e8",     "results/phase1/run2/e8/korean.json",      "results/phase1/run2/e8/textvqa.json"),
    ("P1 r2 e9",     "results/phase1/run2/e9/korean.json",      "results/phase1/run2/e9/textvqa.json"),
    ("P1 r2 e10",    "results/phase1/run2/e10/korean.json",     "results/phase1/run2/e10/textvqa.json"),
]

print(f"{'Phase':<14} {'Korean Q':>10} {'English Q':>10} {'TextVQA':>10}")
print("-" * 46)
for name, ko_path, tv_path in phases:
    try:
        with open(ko_path) as f: k = json.load(f)
        ko = k.get('korean_question_anls', 0)
        en = k.get('english_question_anls', 0)
    except:
        ko, en = None, None
    try:
        with open(tv_path) as f: t = json.load(f)
        tv = t.get('textvqa_anls', 0)
    except:
        tv = None

    ko_s = f"{ko:.4f}" if ko is not None else "N/A"
    en_s = f"{en:.4f}" if en is not None else "N/A"
    tv_s = f"{tv:.4f}" if tv is not None else "N/A"
    print(f"{name:<14} {ko_s:>10} {en_s:>10} {tv_s:>10}")
EOF
