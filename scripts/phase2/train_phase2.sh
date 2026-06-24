#!/bin/bash
# =============================================================================
# Phase 2 run2: LLM LoRA 파인튜닝
# - Vision Tower (FastViTHD): 완전 동결
# - MM Projector: 완전 동결
# - LLM (Qwen2-1.5B): LoRA 파인튜닝 (r=16, alpha=16)
#
# 베이스: checkpoints/phase1/run1/e2
# run1(r=64) 대비 오버피팅 억제 효과 비교
# =============================================================================

MODEL_PATH=/path/to/cv_project/checkpoints/phase1/run1/e2
DATA_PATH=/path/to/cv_project/data/AIHub_labels_llava/llava_train.json
IMAGE_FOLDER=/path/to/cv_project/data/AIHub_images
OUTPUT_DIR=/path/to/cv_project/checkpoints/phase2/run2/e1_lora

mkdir -p $OUTPUT_DIR
mkdir -p /path/to/cv_project/logs
mkdir -p /path/to/cv_project/results/phase2/run2/e1

export PYTHONPATH=/path/to/cv_project/ml-fastvlm:$PYTHONPATH

python3 /path/to/cv_project/ml-fastvlm/llava/train/train_qwen.py \
    --model_name_or_path $MODEL_PATH \
    --version qwen_2 \
    \
    --data_path $DATA_PATH \
    --image_folder $IMAGE_FOLDER \
    \
    --vision_tower mobileclip_l_1024 \
    --mm_projector_type mlp2x_gelu \
    --image_aspect_ratio pad \
    --mm_vision_select_layer -2 \
    --mm_use_im_start_end False \
    --mm_use_im_patch_token False \
    \
    --freeze_backbone False \
    --freeze_mm_mlp_adapter True \
    --unfreeze_mm_vision_tower False \
    \
    --lora_enable True \
    --lora_r 16 \
    --lora_alpha 16 \
    --lora_dropout 0.05 \
    --lora_bias none \
    \
    --output_dir $OUTPUT_DIR \
    --num_train_epochs 1 \
    --per_device_train_batch_size 4 \
    --gradient_accumulation_steps 4 \
    --evaluation_strategy no \
    --save_strategy steps \
    --save_steps 500 \
    --save_total_limit 2 \
    --learning_rate 2e-4 \
    --weight_decay 0.0 \
    --warmup_ratio 0.03 \
    --lr_scheduler_type cosine \
    --logging_steps 10 \
    --model_max_length 2048 \
    --gradient_checkpointing True \
    --dataloader_num_workers 4 \
    --bf16 True \
    --report_to none \
    2>&1 | tee /path/to/cv_project/logs/phase2_run2_e1_train.log
