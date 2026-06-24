#!/bin/bash
# =============================================================================
# Phase 3 run1: MM Projector 파인튜닝
# - Vision Tower (FastViTHD): 완전 동결 (Phase 1 e2)
# - MM Projector (~10M): 학습
# - LLM (Qwen2-1.5B): 완전 동결 (Phase 2 run2 e1 LoRA 반영)
#
# 베이스: checkpoints/phase2/run2/e1_merged
# LoRA 없음 → merge 불필요, 전체 모델 직접 저장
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
    --freeze_mm_mlp_adapter False
    --unfreeze_mm_vision_tower False
    --num_train_epochs 1
    --per_device_train_batch_size 8
    --gradient_accumulation_steps 2
    --evaluation_strategy no
    --save_strategy steps
    --save_steps 500
    --save_total_limit 2
    --learning_rate 1e-4
    --weight_decay 0.0
    --warmup_ratio 0.03
    --lr_scheduler_type cosine
    --logging_steps 10
    --model_max_length 2048
    --gradient_checkpointing True
    --dataloader_num_workers 4
    --bf16 True
    --report_to none
"

for EPOCH in 1 2 3; do
    if [ $EPOCH -eq 1 ]; then
        BASE_MODEL=$BASE_DIR/checkpoints/phase2/run2/e1_merged
    else
        PREV_EPOCH=$((EPOCH - 1))
        BASE_MODEL=$BASE_DIR/checkpoints/phase3/run1/e${PREV_EPOCH}
    fi

    OUTPUT=$BASE_DIR/checkpoints/phase3/run1/e${EPOCH}
    RESULT_DIR=$BASE_DIR/results/phase3/run1/e${EPOCH}

    mkdir -p $OUTPUT $RESULT_DIR

    echo "=============================="
    echo "Phase 3 e${EPOCH} 학습 시작"
    echo "  베이스: $BASE_MODEL"
    echo "  출력:   $OUTPUT"
    echo "=============================="

    python3 $BASE_DIR/ml-fastvlm/llava/train/train_qwen.py \
        --model_name_or_path $BASE_MODEL \
        --output_dir $OUTPUT \
        $TRAIN_ARGS \
        2>&1 | tee $BASE_DIR/logs/phase3_e${EPOCH}_train.log

    echo "=============================="
    echo "Phase 3 e${EPOCH} 한국어 평가"
    echo "=============================="

    python3 $BASE_DIR/scripts/phase0/eval_korean.py \
        --model_path $OUTPUT \
        --output $RESULT_DIR/korean.json \
        --phase $EPOCH \
        2>&1 | tee $BASE_DIR/logs/phase3_e${EPOCH}_eval_korean.log

done

# =============================================================================
# TextVQA — 전 epoch 한꺼번에
# =============================================================================
echo ""
echo "=============================="
echo "TextVQA 평가 (전체 epoch)"
echo "=============================="

for EPOCH in 1 2 3; do
    MODEL=$BASE_DIR/checkpoints/phase3/run1/e${EPOCH}
    RESULT_DIR=$BASE_DIR/results/phase3/run1/e${EPOCH}

    echo "--- e${EPOCH} TextVQA 평가 ---"
    python3 $BASE_DIR/scripts/phase0/eval_textvqa.py \
        --model_path $MODEL \
        --output $RESULT_DIR/textvqa.json \
        --phase $EPOCH \
        2>&1 | tee $BASE_DIR/logs/phase3_e${EPOCH}_eval_textvqa.log
done

# =============================================================================
# 전체 결과 요약
# =============================================================================
echo ""
echo "=============================="
echo "전체 결과 요약 (Phase 0 ~ Phase 3)"
echo "=============================="
python3 - <<'EOF'
import json

phases = [
    ("Phase 0",       "results/phase0/korean.json",                "results/phase0/textvqa.json"),
    ("P1 e2",         "results/phase1/run1/e2/korean.json",        "results/phase1/run1/e2/textvqa.json"),
    ("P2 r64 e1",     "results/phase2/run1/e1/korean.json",        "results/phase2/run1/e1/textvqa.json"),
    ("P2 r16 e1",     "results/phase2/run2/e1/korean.json",        "results/phase2/run2/e1/textvqa.json"),
    ("P3 e1",         "results/phase3/run1/e1/korean.json",        "results/phase3/run1/e1/textvqa.json"),
    ("P3 e2",         "results/phase3/run1/e2/korean.json",        "results/phase3/run1/e2/textvqa.json"),
    ("P3 e3",         "results/phase3/run1/e3/korean.json",        "results/phase3/run1/e3/textvqa.json"),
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
