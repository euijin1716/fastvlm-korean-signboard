#!/bin/bash
# =============================================================================
# Phase 3 run3: MM Projector 파인튜닝 (lr=1e-5, wd=0.01)
# - 베이스: checkpoints/phase2/run5/e2_merged (Korean 0.6040) ← 새 Phase 2 최적
# - run2(lr=1e-5)가 효과적이었으므로 동일 lr 유지
# - wd=0.01: Phase 1,2에서 일관되게 효과적 → Phase 3에도 적용
# - 학습 모듈: MM Projector only (Vision Tower, LLM 완전 동결)
# - 실행: nohup bash scripts/phase3/train_phase3_run3.sh > logs/phase3_run3_all.log 2>&1 &
# =============================================================================

DATA_PATH=/path/to/cv_project/data/AIHub_labels_llava/llava_train.json
IMAGE_FOLDER=/path/to/cv_project/data/AIHub_images
BASE_DIR=/path/to/cv_project
RUN=phase3/run3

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

for EPOCH in 1 2 3 4 5; do
    if [ $EPOCH -eq 1 ]; then
        BASE_MODEL=$BASE_DIR/checkpoints/phase2/run5/e2_merged
    else
        PREV_EPOCH=$((EPOCH - 1))
        BASE_MODEL=$BASE_DIR/checkpoints/$RUN/e${PREV_EPOCH}
    fi

    OUTPUT=$BASE_DIR/checkpoints/$RUN/e${EPOCH}
    RESULT_DIR=$BASE_DIR/results/$RUN/e${EPOCH}

    mkdir -p $OUTPUT $RESULT_DIR

    echo "=============================="
    echo "Phase 3 run3 e${EPOCH} 학습 시작"
    echo "  베이스: $BASE_MODEL"
    echo "  lr=1e-5, wd=0.01, MM Projector only"
    echo "=============================="

    python3 $BASE_DIR/ml-fastvlm/llava/train/train_qwen.py \
        --model_name_or_path $BASE_MODEL \
        --output_dir $OUTPUT \
        $TRAIN_ARGS \
        2>&1 | tee $BASE_DIR/logs/phase3_run3_e${EPOCH}_train.log

    echo "=============================="
    echo "Phase 3 run3 e${EPOCH} 한국어 평가"
    echo "=============================="

    python3 $BASE_DIR/scripts/phase0/eval_korean.py \
        --model_path $OUTPUT \
        --output $RESULT_DIR/korean.json \
        --phase $EPOCH \
        2>&1 | tee $BASE_DIR/logs/phase3_run3_e${EPOCH}_eval_korean.log

done

# TextVQA — 전 epoch 한꺼번에
echo ""
echo "=============================="
echo "TextVQA 평가 (run3 전체)"
echo "=============================="

for EPOCH in 1 2 3 4 5; do
    MODEL=$BASE_DIR/checkpoints/$RUN/e${EPOCH}
    RESULT_DIR=$BASE_DIR/results/$RUN/e${EPOCH}

    echo "--- run3 e${EPOCH} TextVQA ---"
    python3 $BASE_DIR/scripts/phase0/eval_textvqa.py \
        --model_path $MODEL \
        --output $RESULT_DIR/textvqa.json \
        --phase $EPOCH \
        2>&1 | tee $BASE_DIR/logs/phase3_run3_e${EPOCH}_eval_textvqa.log
done

echo ""
echo "=============================="
echo "전체 파이프라인 최종 비교"
echo "=============================="
python3 - <<'EOF'
import json

phases = [
    ("P0 baseline",    "results/phase0/korean.json",               "results/phase0/textvqa.json"),
    ("P1 r3 e2",       "results/phase1/run3/e2/korean.json",       "results/phase1/run3/e2/textvqa.json"),
    ("P2 r5 e2",       "results/phase2/run5/e2/korean.json",       "results/phase2/run5/e2/textvqa.json"),
    ("P3 r2 e1 (구)",  "results/phase3/run2/e1/korean.json",       "results/phase3/run2/e1/textvqa.json"),
    ("P3 r3 e1",       "results/phase3/run3/e1/korean.json",       "results/phase3/run3/e1/textvqa.json"),
    ("P3 r3 e2",       "results/phase3/run3/e2/korean.json",       "results/phase3/run3/e2/textvqa.json"),
    ("P3 r3 e3",       "results/phase3/run3/e3/korean.json",       "results/phase3/run3/e3/textvqa.json"),
    ("P3 r3 e4",       "results/phase3/run3/e4/korean.json",       "results/phase3/run3/e4/textvqa.json"),
    ("P3 r3 e5",       "results/phase3/run3/e5/korean.json",       "results/phase3/run3/e5/textvqa.json"),
]

print(f"{'Phase':<16} {'Korean Q':>10} {'English Q':>10} {'TextVQA':>10}")
print("-" * 48)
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
    print(f"{name:<16} {ko_s:>10} {en_s:>10} {tv_s:>10}")
EOF
