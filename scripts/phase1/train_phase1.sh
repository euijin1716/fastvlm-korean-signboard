#!/bin/bash
# =============================================================================
# Phase 1: Vision Encoder (FastViTHD) 파인튜닝
# - LLM (Qwen2-1.5B): 완전 동결
# - MM Projector: 완전 동결
# - Vision Tower (FastViTHD / mobileclip_l_1024): 학습 (풀 파인튜닝)
#
# 목표: Vision Encoder가 한글 자모를 인식할 수 있도록 적응
# =============================================================================

MODEL_PATH=/path/to/cv_project/models/fastvlm-1.5b
DATA_PATH=/path/to/cv_project/data/AIHub_labels_llava/llava_train.json
IMAGE_FOLDER=/path/to/cv_project/data/AIHub_images
OUTPUT_DIR=/path/to/cv_project/checkpoints/phase1

mkdir -p $OUTPUT_DIR

# 로컬 ml-fastvlm 레포를 우선 사용 (설치된 llava 패키지보다 앞에 위치)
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
    --freeze_backbone True \
    --freeze_mm_mlp_adapter True \
    --unfreeze_mm_vision_tower True \
    \
    --output_dir $OUTPUT_DIR \
    --num_train_epochs 1 \
    --per_device_train_batch_size 4 \
    --gradient_accumulation_steps 4 \
    --evaluation_strategy no \
    --save_strategy steps \
    --save_steps 500 \
    --save_total_limit 2 \
    --learning_rate 2e-5 \
    --weight_decay 0.0 \
    --warmup_ratio 0.03 \
    --lr_scheduler_type cosine \
    --logging_steps 10 \
    --model_max_length 2048 \
    --gradient_checkpointing True \
    --dataloader_num_workers 4 \
    --bf16 True \
    --report_to none \
    2>&1 | tee /path/to/cv_project/logs/phase1_train.log
