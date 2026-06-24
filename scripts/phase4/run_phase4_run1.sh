#!/bin/bash
# =============================================================================
# Phase 4 run1 런처
# 실행: nohup bash scripts/phase4/run_phase4_run1.sh > logs/phase4_run1_all.log 2>&1 &
# 로그: tail -f logs/phase4_run1_all.log
# =============================================================================

export PYTHONPATH=/path/to/cv_project/ml-fastvlm:$PYTHONPATH
cd /path/to/cv_project

bash scripts/phase4/train_phase4_run1.sh
