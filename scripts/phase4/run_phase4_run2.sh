#!/bin/bash
# =============================================================================
# Phase 4 run2 런처
# 실행: nohup bash scripts/phase4/run_phase4_run2.sh > logs/phase4_run2_all.log 2>&1 &
# 로그: tail -f logs/phase4_run2_all.log
# =============================================================================

export PYTHONPATH=/path/to/cv_project/ml-fastvlm:$PYTHONPATH
cd /path/to/cv_project

bash scripts/phase4/train_phase4_run2.sh
