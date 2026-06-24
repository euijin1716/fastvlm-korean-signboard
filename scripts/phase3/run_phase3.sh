#!/bin/bash
# =============================================================================
# Phase 3 전체 실행 런처
# 실행: nohup bash scripts/phase3/run_phase3.sh > logs/phase3_all.log 2>&1 &
# =============================================================================

export PYTHONPATH=/path/to/cv_project/ml-fastvlm:$PYTHONPATH
cd /path/to/cv_project

bash scripts/phase3/train_phase3.sh
