#!/bin/bash
# =============================================================================
# Phase 1 run4 → run5 연속 실행 런처
# 실행: nohup bash scripts/phase1/run_phase1_run4_run5.sh > logs/phase1_run4_run5_all.log 2>&1 &
# 로그: tail -f logs/phase1_run4_run5_all.log
# =============================================================================

export PYTHONPATH=/path/to/cv_project/ml-fastvlm:$PYTHONPATH
cd /path/to/cv_project

echo "============================================"
echo "Phase 1 run4 시작 (lr=2e-5, wd=0.05)"
echo "============================================"
bash scripts/phase1/train_phase1_run4.sh

echo ""
echo "============================================"
echo "Phase 1 run5 시작 (lr=3e-5, wd=0.01)"
echo "============================================"
bash scripts/phase1/train_phase1_run5.sh
