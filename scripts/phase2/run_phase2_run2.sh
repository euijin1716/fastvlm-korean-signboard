#!/bin/bash
# =============================================================================
# Phase 2 run2 전체 실행 (e1~e5)
# 실행: nohup bash scripts/phase2/run_phase2_run2.sh > logs/phase2_run2_all.log 2>&1 &
# =============================================================================

export PYTHONPATH=/path/to/cv_project/ml-fastvlm:$PYTHONPATH
cd /path/to/cv_project

# e1 학습
echo "=============================="
echo "Phase 2 run2 e1 학습 시작"
echo "=============================="
bash scripts/phase2/train_phase2.sh && \

# e1 merge
echo "=============================="
echo "Phase 2 run2 e1 LoRA merge"
echo "=============================="
python3 scripts/phase2/merge_lora.py \
    --base_model checkpoints/phase1/run1/e2 \
    --lora_model checkpoints/phase2/run2/e1_lora \
    --output_dir checkpoints/phase2/run2/e1_merged && \

# e1 한국어 평가
echo "=============================="
echo "Phase 2 run2 e1 한국어 평가"
echo "=============================="
python3 scripts/phase0/eval_korean.py \
    --model_path checkpoints/phase2/run2/e1_merged \
    --output results/phase2/run2/e1/korean.json \
    --phase 1 && \

# e2~e5 학습 + merge + 평가 + TextVQA 전체
bash scripts/phase2/train_phase2_e2e5.sh
