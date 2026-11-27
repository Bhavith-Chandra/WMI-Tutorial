#!/bin/bash
# Group B ("The imagined system") end-to-end. Run from anywhere; executes from the repo root.
# Retrains (~8-13 min each on 1 CPU thread) write only to experiments/out/novel_system_models/.
set -e
cd "$(dirname "$0")/../../.."
D=experiments/novel/system
[ -f experiments/out/novel_system_models/model_white_s0.pt ]  || THREADS=1 python $D/retrain.py white 0
[ -f experiments/out/novel_system_models/model_span40_s0.pt ] || THREADS=1 python $D/retrain.py span40 0
[ -f experiments/out/novel_system_models/model_yband_s1.pt ]  || THREADS=1 python $D/retrain.py yband 1
for s in run_oracle run_realization run_frequency run_conservation run_lie merge make_figures; do python $D/$s.py; done
python -m pytest -q wmi_audit/tests/test_novel_system.py
