# World Model Interpretability: A Practical Guide

Paper, proofs, tested code, trained models, data and one-command reproduction for the tutorial
**_World Model Interpretability: A Practical Guide_** — [PDF](World_Model_Interpretability_A_Practical_Guide.pdf).

A world model is a belief about the world that an agent acts on. Unlike a language model, it comes with
references a representation can be checked against: the Bayes-optimal observer of the same observations,
the true dynamical system, true counterfactuals, and the planner's measurable regret. The guide

* gives a five-target audit framework — **State, Law, Lever, Stake, Trust** — and a triangulation standard
  (representation, intervention and behaviour evidence must agree), with an explicit positive-control rule;
* labels honestly which tools are borrowed from language-model interpretability and what they cannot settle;
* introduces **world-referenced methods** (Part III), each admitted only after a proof, an exact check on a
  linear-Gaussian oracle, planted positive and negative controls, three-seed intervals on the PushBall testbed,
  and passing unit tests:
  * *The ideal observer* — belief sufficiency against the Bayes ceiling; innovation (excess-error) audit with a knowledge/use split;
  * *The imagined system* — imagined realization (Ho–Kalman / Hankel) audit with a free–forced conjugacy test; imagined frequency response; conservation & dissipation ("Noether") audit;
  * *Counterfactuals and the planner* — per-episode effect audit (PEHE score with a Bayes ceiling); action-explained violation of expectation with lawful twins (impulse family); planner-visible error (a diagnostic identity); Shapley regret attribution over belief and dynamics; decision Jacobian & dark sensitivity; contrastive "why A, not B" explanations;
* names the classical core of every method (noise ceilings, Bayes-predictor error decomposition, Ho–Kalman and Ljung, the performance-difference lemma, Shapley/PEHE) and states precisely what is new: using references the world supplies to audit a world model's belief and imagination;
* reports what did **not** work, and which earlier claims were withdrawn, with numbers.

All results are from small CPU-trainable testbeds (PushBall GRU/Transformer world models, 3 seeds; an exact
linear-Gaussian "spring-ball" oracle). Claims are scaled to that evidence.

## Repository layout

| Path | Contents |
|---|---|
| `World_Model_Interpretability_A_Practical_Guide.pdf` | The paper |
| `paper/` | LaTeX source (`main.tex`, `preamble.tex`, `sections/`, `sections_new/` Part III, proofs in appendix), `references.bib`, figures, figure scripts (`tools/`, `tools/figs_v5/`) |
| `wmi_audit/` | Installable Python package: every technique in the guide, 106 pytest tests (oracle tests assert exact theoretical values), saved PushBall models, `run_all_demos.py` |
| `experiments/` | Training and analysis scripts for every experiment (`code/`, `novel/{observer,system,counterfactual}/`, `new_methods_dp/`), saved outputs (`out/`: `results.json`, `novel_*.json`, CSVs, models) and a changelog (`README.md`) |
| `docs/` | Development record: reviews (newcomer, expert, practitioner), revision plans, number audit (`NUMBER_AUDIT.md`, every number in the PDF traced to file and key), figure provenance, research notes and the reading ledger |
| `reproduce.sh` | One-command reproduction |

## Reproduce

```bash
git clone https://github.com/Bhavith-Chandra/WMI-Tutorial && cd WMI-Tutorial
python -m venv .venv && . .venv/bin/activate
pip install -r wmi_audit/requirements.txt && pip install -e wmi_audit
./reproduce.sh tests     # ~1 min: 106 tests
./reproduce.sh toolkit   # ~1 h:   Part II numbers from saved models
./reproduce.sh novel     # several hours on CPU: Part III (includes an SMC Bayes filter and three small retrains)
./reproduce.sh figures   # regenerate figures from saved outputs
./reproduce.sh paper     # build the PDF (TeX Live with newtx and tex-gyre)
```

Scripts run from the repository root (`reproduce.sh` does this for you). Seeds are fixed; PushBall data
regenerate bit-identically (seed 12345). Every number printed in the paper is traced to an output file in
`docs/plans/NUMBER_AUDIT.md`.

## Citing

```bibtex
@misc{wmiguide2026,
  title  = {World Model Interpretability: A Practical Guide},
  author = {{Author list to be confirmed}},
  year   = {2026},
  note   = {https://github.com/Bhavith-Chandra/WMI-Tutorial}
}
```

Related library: [WorldModelLens](https://github.com/Bhavith-Chandra/WorldModelLens) (Challagundla et al., 2026, arXiv:2606.09936).

## License

Code: MIT (see `wmi_audit/LICENSE`). Paper text and figures: license to be chosen by the authors.
