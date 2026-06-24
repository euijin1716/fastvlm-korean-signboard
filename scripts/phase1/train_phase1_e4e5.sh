#!/bin/bash
# =============================================================================
# Phase 1 연속 학습: e3 체크포인트에서 e4, e5 순서대로 학습
# =============================================================================

DATA_PATH=/path/to/cv_project/data/AIHub_labels_llava/llava_train.json
IMAGE_FOLDER=/path/to/cv_project/data/AIHub_images

export PYTHONPATH=/path/to/cv_project/ml-fastvlm:$PYTHONPATH

mkdir -p /path/to/cv_project/logs
mkdir -p /path/to/cv_project/results/phase1_e4
mkdir -p /path/to/cv_project/results/phase1_e5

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
    --learning_rate 2e-5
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

# =============================================================================
# epoch 4
# =============================================================================
echo "=============================="
echo "Phase 1 e4 학습 시작"
echo "=============================="

mkdir -p /path/to/cv_project/checkpoints/phase1_e4

python3 /path/to/cv_project/ml-fastvlm/llava/train/train_qwen.py \
    --model_name_or_path /path/to/cv_project/checkpoints/phase1_e3 \
    --output_dir /path/to/cv_project/checkpoints/phase1_e4 \
    $TRAIN_ARGS \
    2>&1 | tee /path/to/cv_project/logs/phase1_e4_train.log

echo "=============================="
echo "Phase 1 e4 평가 시작"
echo "=============================="

python3 /path/to/cv_project/scripts/phase0/eval_korean.py \
    --model_path /path/to/cv_project/checkpoints/phase1_e4 \
    --output /path/to/cv_project/results/phase1_e4/korean.json \
    --phase 4 \
    2>&1 | tee /path/to/cv_project/logs/phase1_e4_eval_korean.log

python3 /path/to/cv_project/scripts/phase0/eval_textvqa.py \
    --model_path /path/to/cv_project/checkpoints/phase1_e4 \
    --output /path/to/cv_project/results/phase1_e4/textvqa.json \
    --phase 4 \
    2>&1 | tee /path/to/cv_project/logs/phase1_e4_eval_textvqa.log

# =============================================================================
# epoch 5
# =============================================================================
echo "=============================="
echo "Phase 1 e5 학습 시작"
echo "=============================="

mkdir -p /path/to/cv_project/checkpoints/phase1_e5

python3 /path/to/cv_project/ml-fastvlm/llava/train/train_qwen.py \
    --model_name_or_path /path/to/cv_project/checkpoints/phase1_e4 \
    --output_dir /path/to/cv_project/checkpoints/phase1_e5 \
    $TRAIN_ARGS \
    2>&1 | tee /path/to/cv_project/logs/phase1_e5_train.log

echo "=============================="
echo "Phase 1 e5 평가 시작"
echo "=============================="

python3 /path/to/cv_project/scripts/phase0/eval_korean.py \
    --model_path /path/to/cv_project/checkpoints/phase1_e5 \
    --output /path/to/cv_project/results/phase1_e5/korean.json \
    --phase 5 \
    2>&1 | tee /path/to/cv_project/logs/phase1_e5_eval_korean.log

python3 /path/to/cv_project/scripts/phase0/eval_textvqa.py \
    --model_path /path/to/cv_project/checkpoints/phase1_e5 \
    --output /path/to/cv_project/results/phase1_e5/textvqa.json \
    --phase 5 \
    2>&1 | tee /path/to/cv_project/logs/phase1_e5_eval_textvqa.log

# =============================================================================
# 전체 결과 요약
# =============================================================================
echo ""
echo "=============================="
echo "전체 결과 요약 (e1~e5)"
echo "=============================="
python3 - <<'EOF'
import json

for epoch, path_ko, path_tv in [
    ("e1", "results/phase1/korean.json",    "results/phase1/textvqa.json"),
    ("e2", "results/phase1_e2/korean.json", "results/phase1_e2/textvqa.json"),
    ("e3", "results/phase1_e3/korean.json", "results/phase1_e3/textvqa.json"),
    ("e4", "results/phase1_e4/korean.json", "results/phase1_e4/textvqa.json"),
    ("e5", "results/phase1_e5/korean.json", "results/phase1_e5/textvqa.json"),
]:
    try:
        with open(path_ko) as f: k = json.load(f)
        with open(path_tv) as f: t = json.load(f)
        print(f"[{epoch}] Korean: {k['korean_question_anls']:.4f} | English: {k['english_question_anls']:.4f} | TextVQA: {t['textvqa_anls']:.4f}")
    except:
        print(f"[{epoch}] 결과 파일 없음")
EOF
