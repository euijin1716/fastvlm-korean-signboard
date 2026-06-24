#!/bin/bash
# =============================================================================
# Phase 2 run4 → run5 연속 실행 런처
# 실행: nohup bash scripts/phase2/run_phase2_run4_run5.sh > logs/phase2_run4_run5_all.log 2>&1 &
# 로그: tail -f logs/phase2_run4_run5_all.log
# =============================================================================

export PYTHONPATH=/path/to/cv_project/ml-fastvlm:$PYTHONPATH
cd /path/to/cv_project

echo "============================================"
echo "Phase 2 run4 시작 (wd=0.0, 새 P1 베이스)"
echo "============================================"
bash scripts/phase2/train_phase2_run4.sh

echo ""
echo "============================================"
echo "Phase 2 run5 시작 (wd=0.01, 새 P1 베이스)"
echo "============================================"
bash scripts/phase2/train_phase2_run5.sh
