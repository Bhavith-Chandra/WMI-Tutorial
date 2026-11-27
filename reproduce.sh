#!/usr/bin/env bash
# One-command reproduction for "World Model Interpretability: A Practical Guide".
# Run from anywhere; everything executes from the repository root. CPU only.
#
#   ./reproduce.sh tests      # ~1 min   : 104 pytest tests (oracle checks with exact answers + smoke tests)
#   ./reproduce.sh toolkit    # ~1 h     : Part II numbers (T1-T6, B1-B5, C6, cost table) from saved models
#   ./reproduce.sh novel      # several h: Part III (ideal observer incl. SMC Bayes filter ~30 min,
#                             #            imagined system incl. 3 retrains, counterfactuals & planner)
#   ./reproduce.sh figures    # regenerate all paper figures from saved outputs
#   ./reproduce.sh paper      # build the PDF (needs TeX Live with newtx, tex-gyre)
#   ./reproduce.sh all        # everything above, in order
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONHASHSEED=0
step=${1:-tests}

tests()   { python -m pytest -q wmi_audit/tests; }
toolkit() { python wmi_audit/run_all_demos.py --results experiments/out/results.json; }
novel() {
  # Group A: the ideal observer (Bayes filter first; it is the reference for everything else)
  python experiments/code/belief_smc.py
  for s in train_aux run_pushball conflict_orthogonality extra_controls knn_ceiling make_json make_figures; do
    python experiments/novel/observer/$s.py; done
  # Group B: the imagined system
  bash experiments/novel/system/run_all.sh
  # Group C: counterfactuals and the planner
  D=experiments/novel/counterfactual
  python $D/run_lq.py; python $D/run_abduction.py; python $D/run_voe.py
  for seed in 0 1 2; do python $D/run_decision.py $seed; python $D/run_monitor.py $seed; done
  python $D/run_pve.py; python $D/aggregate.py; python $D/figures.py
}
figures() { python paper/tools/figs_v5/run_all.py; python paper/tools/tech_figs.py; python paper/tools/case_figs.py; }
paper()   { (cd paper && latexmk -pdf -interaction=nonstopmode main.tex); }

case "$step" in
  tests|toolkit|novel|figures|paper) "$step" ;;
  all) tests; toolkit; novel; figures; paper ;;
  *) echo "usage: $0 {tests|toolkit|novel|figures|paper|all}"; exit 1 ;;
esac
