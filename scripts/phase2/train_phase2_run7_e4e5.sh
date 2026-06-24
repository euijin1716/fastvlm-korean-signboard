#!/bin/bash
# =============================================================================
# Phase 2 run7 e4-e5: 데이터 수집용 연장
# - e3_merged에서 이어서 실행
# - 실행: nohup bash scripts/phase2/train_phase2_run7_e4e5.sh > logs/phase2_run7_e4e5.log 2>&1 &
# =============================================================================

DATA_PATH=/path/to/cv_project/data/AIHub_labels_llava/llava_train.json
IMAGE_FOLDER=/path/to/cv_project/data/AIHub_images
BASE_DIR=/path/to/cv_project
RUN=phase2/run7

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
    --freeze_backbone False
    --freeze_mm_mlp_adapter True
    --unfreeze_mm_vision_tower False
    --lora_enable True
    --lora_r 16
    --lora_alpha 16
    --lora_dropout 0.05
    --lora_bias none
    --num_train_epochs 1
    --per_device_train_batch_size 4
    --gradient_accumulation_steps 4
    --evaluation_strategy no
    --save_strategy steps
    --save_steps 500
    --save_total_limit 2
    --learning_rate 2e-4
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

for EPOCH in 4 5; do
    PREV_EPOCH=$((EPOCH - 1))
    BASE_MODEL=$BASE_DIR/checkpoints/$RUN/e${PREV_EPOCH}_merged

    LORA_OUTPUT=$BASE_DIR/checkpoints/$RUN/e${EPOCH}_lora
    MERGED_OUTPUT=$BASE_DIR/checkpoints/$RUN/e${EPOCH}_merged
    RESULT_DIR=$BASE_DIR/results/$RUN/e${EPOCH}

    mkdir -p $LORA_OUTPUT $MERGED_OUTPUT $RESULT_DIR

    echo "=============================="
    echo "Phase 2 run7 e${EPOCH} 학습 시작"
    echo "  베이스: $BASE_MODEL"
    echo "  r=16, alpha=16, lr=2e-4, wd=0.01"
    echo "=============================="

    python3 $BASE_DIR/ml-fastvlm/llava/train/train_qwen.py \
        --model_name_or_path $BASE_MODEL \
        --output_dir $LORA_OUTPUT \
        $TRAIN_ARGS \
        2>&1 | tee $BASE_DIR/logs/phase2_run7_e${EPOCH}_train.log

    echo "=============================="
    echo "Phase 2 run7 e${EPOCH} LoRA merge"
    echo "=============================="

    python3 $BASE_DIR/scripts/phase2/merge_lora.py \
        --base_model $BASE_MODEL \
        --lora_model $LORA_OUTPUT \
        --output_dir $MERGED_OUTPUT \
        2>&1 | tee $BASE_DIR/logs/phase2_run7_e${EPOCH}_merge.log

    echo "=============================="
    echo "Phase 2 run7 e${EPOCH} 한국어 평가"
    echo "=============================="

    python3 $BASE_DIR/scripts/phase0/eval_korean.py \
        --model_path $MERGED_OUTPUT \
        --output $RESULT_DIR/korean.json \
        --phase $EPOCH \
        2>&1 | tee $BASE_DIR/logs/phase2_run7_e${EPOCH}_eval_korean.log

    echo "=============================="
    echo "Phase 2 run7 e${EPOCH} TextVQA 평가"
    echo "=============================="

    python3 $BASE_DIR/scripts/phase0/eval_textvqa.py \
        --model_path $MERGED_OUTPUT \
        --output $RESULT_DIR/textvqa.json \
        --phase $EPOCH \
        2>&1 | tee $BASE_DIR/logs/phase2_run7_e${EPOCH}_eval_textvqa.log

done

echo ""
echo "=============================="
echo "run7 전체 비교 (e1~e5)"
echo "=============================="
python3 - <<'EOF'
import json

phases = [
    ("P1 r5 e1",  "results/phase1/run5/e1/korean.json",  "results/phase1/run5/e1/textvqa.json"),
    ("P2 r7 e1",  "results/phase2/run7/e1/korean.json",  "results/phase2/run7/e1/textvqa.json"),
    ("P2 r7 e2",  "results/phase2/run7/e2/korean.json",  "results/phase2/run7/e2/textvqa.json"),
    ("P2 r7 e3",  "results/phase2/run7/e3/korean.json",  "results/phase2/run7/e3/textvqa.json"),
    ("P2 r7 e4",  "results/phase2/run7/e4/korean.json",  "results/phase2/run7/e4/textvqa.json"),
    ("P2 r7 e5",  "results/phase2/run7/e5/korean.json",  "results/phase2/run7/e5/textvqa.json"),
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
