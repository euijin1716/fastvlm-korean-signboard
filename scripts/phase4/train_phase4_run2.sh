#!/bin/bash
# =============================================================================
# Phase 4 run2: Joint LLM LoRA + MM Projector (파라미터 그룹별 별도 lr)
# - Vision Tower: 완전 동결
# - MM Projector: Full FT (lr=1e-5 별도 적용)
# - LLM (Qwen2-1.5B): LoRA 파인튜닝 (r=16, alpha=16, lr=2e-4)
#
# 베이스: checkpoints/phase1/run1/e2
# run1(단일 lr=2e-4) 대비: MM Projector에 1e-5 적용으로 TextVQA 보존 기대
# 각 epoch: 학습 → LoRA merge → 한국어 평가
# TextVQA: 마지막에 전체 epoch 한꺼번에
# =============================================================================

DATA_PATH=/path/to/cv_project/data/AIHub_labels_llava/llava_train.json
IMAGE_FOLDER=/path/to/cv_project/data/AIHub_images
BASE_DIR=/path/to/cv_project
RUN=phase4/run2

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
    --freeze_mm_mlp_adapter False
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
    --mm_projector_lr 1e-5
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

for EPOCH in 1 2 3 4 5; do
    if [ $EPOCH -eq 1 ]; then
        BASE_MODEL=$BASE_DIR/checkpoints/phase1/run1/e2
    else
        PREV_EPOCH=$((EPOCH - 1))
        BASE_MODEL=$BASE_DIR/checkpoints/$RUN/e${PREV_EPOCH}_merged
    fi

    LORA_OUTPUT=$BASE_DIR/checkpoints/$RUN/e${EPOCH}_lora
    MERGED_OUTPUT=$BASE_DIR/checkpoints/$RUN/e${EPOCH}_merged
    RESULT_DIR=$BASE_DIR/results/$RUN/e${EPOCH}

    mkdir -p $LORA_OUTPUT $MERGED_OUTPUT $RESULT_DIR

    echo "=============================="
    echo "Phase 4 run2 e${EPOCH} 학습 시작"
    echo "  베이스: $BASE_MODEL"
    echo "  LLM LoRA lr=2e-4 / MM Projector lr=1e-5"
    echo "=============================="

    python3 $BASE_DIR/ml-fastvlm/llava/train/train_qwen.py \
        --model_name_or_path $BASE_MODEL \
        --output_dir $LORA_OUTPUT \
        $TRAIN_ARGS \
        2>&1 | tee $BASE_DIR/logs/phase4_run2_e${EPOCH}_train.log

    echo "=============================="
    echo "Phase 4 run2 e${EPOCH} LoRA merge"
    echo "=============================="

    python3 $BASE_DIR/scripts/phase2/merge_lora.py \
        --base_model $BASE_MODEL \
        --lora_model $LORA_OUTPUT \
        --output_dir $MERGED_OUTPUT \
        2>&1 | tee $BASE_DIR/logs/phase4_run2_e${EPOCH}_merge.log

    echo "=============================="
    echo "Phase 4 run2 e${EPOCH} 한국어 평가"
    echo "=============================="

    python3 $BASE_DIR/scripts/phase0/eval_korean.py \
        --model_path $MERGED_OUTPUT \
        --output $RESULT_DIR/korean.json \
        --phase $EPOCH \
        2>&1 | tee $BASE_DIR/logs/phase4_run2_e${EPOCH}_eval_korean.log

done

# TextVQA — 전 epoch 한꺼번에
echo ""
echo "=============================="
echo "TextVQA 평가 (Phase 4 run2 전체)"
echo "=============================="

for EPOCH in 1 2 3 4 5; do
    MODEL=$BASE_DIR/checkpoints/$RUN/e${EPOCH}_merged
    RESULT_DIR=$BASE_DIR/results/$RUN/e${EPOCH}
    mkdir -p $RESULT_DIR

    echo "--- Phase 4 run2 e${EPOCH} TextVQA 평가 ---"
    python3 $BASE_DIR/scripts/phase0/eval_textvqa.py \
        --model_path $MODEL \
        --output $RESULT_DIR/textvqa.json \
        --phase $EPOCH \
        2>&1 | tee $BASE_DIR/logs/phase4_run2_e${EPOCH}_eval_textvqa.log
done

# 전체 결과 비교
echo ""
echo "=============================="
echo "순차(P2→P3) vs Joint run1 vs Joint run2 비교"
echo "=============================="
python3 - <<'EOF'
import json

phases = [
    ("P0 baseline",  "results/phase0/korean.json",              "results/phase0/textvqa.json"),
    ("P1 r1 e2",     "results/phase1/run1/e2/korean.json",      "results/phase1/run1/e2/textvqa.json"),
    ("P2 r2 e1",     "results/phase2/run2/e1/korean.json",      "results/phase2/run2/e1/textvqa.json"),
    ("P3 r2 e1",     "results/phase3/run2/e1/korean.json",      "results/phase3/run2/e1/textvqa.json"),
    ("P4 r1 e1",     "results/phase4/run1/e1/korean.json",      "results/phase4/run1/e1/textvqa.json"),
    ("P4 r2 e1",     "results/phase4/run2/e1/korean.json",      "results/phase4/run2/e1/textvqa.json"),
    ("P4 r2 e2",     "results/phase4/run2/e2/korean.json",      "results/phase4/run2/e2/textvqa.json"),
    ("P4 r2 e3",     "results/phase4/run2/e3/korean.json",      "results/phase4/run2/e3/textvqa.json"),
    ("P4 r2 e4",     "results/phase4/run2/e4/korean.json",      "results/phase4/run2/e4/textvqa.json"),
    ("P4 r2 e5",     "results/phase4/run2/e5/korean.json",      "results/phase4/run2/e5/textvqa.json"),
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
