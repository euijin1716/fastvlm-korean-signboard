#!/bin/bash
# =============================================================================
# Phase 2 run3 런처
# 실행: nohup bash scripts/phase2/run_phase2_run3.sh > logs/phase2_run3_all.log 2>&1 &
# 로그: tail -f logs/phase2_run3_all.log
# =============================================================================

export PYTHONPATH=/path/to/cv_project/ml-fastvlm:$PYTHONPATH
cd /path/to/cv_project

bash scripts/phase2/train_phase2_run3.sh
