#!/bin/bash
# =============================================================================
# Phase 1 연속 학습: e1 체크포인트에서 e2, e3 순서대로 학습
# - 각 epoch 완료 후 eval_korean.py, eval_textvqa.py 자동 실행
# =============================================================================

BASE_CKPT=/path/to/cv_project/checkpoints/phase1
DATA_PATH=/path/to/cv_project/data/AIHub_labels_llava/llava_train.json
IMAGE_FOLDER=/path/to/cv_project/data/AIHub_images

export PYTHONPATH=/path/to/cv_project/ml-fastvlm:$PYTHONPATH

mkdir -p /path/to/cv_project/logs
mkdir -p /path/to/cv_project/results/phase1_e2
mkdir -p /path/to/cv_project/results/phase1_e3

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
# epoch 2
# =============================================================================
echo "=============================="
echo "Phase 1 e2 학습 시작"
echo "=============================="

mkdir -p /path/to/cv_project/checkpoints/phase1_e2

python3 /path/to/cv_project/ml-fastvlm/llava/train/train_qwen.py \
    --model_name_or_path $BASE_CKPT \
    --output_dir /path/to/cv_project/checkpoints/phase1_e2 \
    $TRAIN_ARGS \
    2>&1 | tee /path/to/cv_project/logs/phase1_e2_train.log

echo "=============================="
echo "Phase 1 e2 평가 시작"
echo "=============================="

python3 /path/to/cv_project/scripts/phase0/eval_korean.py \
    --model_path /path/to/cv_project/checkpoints/phase1_e2 \
    --output /path/to/cv_project/results/phase1_e2/korean.json \
    --phase 2 \
    2>&1 | tee /path/to/cv_project/logs/phase1_e2_eval_korean.log

python3 /path/to/cv_project/scripts/phase0/eval_textvqa.py \
    --model_path /path/to/cv_project/checkpoints/phase1_e2 \
    --output /path/to/cv_project/results/phase1_e2/textvqa.json \
    --phase 2 \
    2>&1 | tee /path/to/cv_project/logs/phase1_e2_eval_textvqa.log

# =============================================================================
# epoch 3
# =============================================================================
echo "=============================="
echo "Phase 1 e3 학습 시작"
echo "=============================="

mkdir -p /path/to/cv_project/checkpoints/phase1_e3

python3 /path/to/cv_project/ml-fastvlm/llava/train/train_qwen.py \
    --model_name_or_path /path/to/cv_project/checkpoints/phase1_e2 \
    --output_dir /path/to/cv_project/checkpoints/phase1_e3 \
    $TRAIN_ARGS \
    2>&1 | tee /path/to/cv_project/logs/phase1_e3_train.log

echo "=============================="
echo "Phase 1 e3 평가 시작"
echo "=============================="

python3 /path/to/cv_project/scripts/phase0/eval_korean.py \
    --model_path /path/to/cv_project/checkpoints/phase1_e3 \
    --output /path/to/cv_project/results/phase1_e3/korean.json \
    --phase 3 \
    2>&1 | tee /path/to/cv_project/logs/phase1_e3_eval_korean.log

python3 /path/to/cv_project/scripts/phase0/eval_textvqa.py \
    --model_path /path/to/cv_project/checkpoints/phase1_e3 \
    --output /path/to/cv_project/results/phase1_e3/textvqa.json \
    --phase 3 \
    2>&1 | tee /path/to/cv_project/logs/phase1_e3_eval_textvqa.log

# =============================================================================
# 최종 결과 요약
# =============================================================================
echo ""
echo "=============================="
echo "전체 결과 요약"
echo "=============================="
python3 - <<'EOF'
import json

for epoch, path_ko, path_tv in [
    ("e1", "results/phase1/korean.json",    "results/phase1/textvqa.json"),
    ("e2", "results/phase1_e2/korean.json", "results/phase1_e2/textvqa.json"),
    ("e3", "results/phase1_e3/korean.json", "results/phase1_e3/textvqa.json"),
]:
    try:
        with open(path_ko) as f: k = json.load(f)
        with open(path_tv) as f: t = json.load(f)
        print(f"[{epoch}] Korean: {k['korean_question_anls']:.4f} | English: {k['english_question_anls']:.4f} | TextVQA: {t['textvqa_anls']:.4f}")
    except:
        print(f"[{epoch}] 결과 파일 없음")
EOF
