#!/bin/bash
# =============================================================================
# Phase 1 run2 런처
# 실행: nohup bash scripts/phase1/run_phase1_run2.sh > logs/phase1_run2_all.log 2>&1 &
# 로그: tail -f logs/phase1_run2_all.log
# =============================================================================

export PYTHONPATH=/path/to/cv_project/ml-fastvlm:$PYTHONPATH
cd /path/to/cv_project

bash scripts/phase1/train_phase1_run2.sh
