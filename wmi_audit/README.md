# wmi_audit: tested reference code for "World Model Interpretability: A Practical Guide" (v5)

Small, dependency-light implementations of every audit technique in the guide, a pytest suite that checks them
against a linear-Gaussian "spring-ball" world with exact answers, and demos that reproduce every v5 number (T1–T6
re-run, B1–B5, C6, the cost table) from the saved PushBall models. CPU only.

## Install and run

```bash
cd code/wmi_audit
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt && pip install -e .
pytest -q                                   # 27 tests: 21 oracle tests + 6 PushBall smoke tests (about 1.5 min)
python run_all_demos.py                     # one command: every v5 number -> out/results_v5.json + out/v5_*.csv
```

`run_all_demos.py` options:
- `--tests` runs pytest first.
- `--results PATH` merges the numbers into an existing `results.json` under key `"v5"`.
- `--csv-dir DIR` writes the CSVs somewhere else.
- `--train-planted` retrains the six B1 planted models first (about 3 min each).
- `--novel` also runs scripts under `novel/` and `demos/novel/`.
- `--threads N` sets the torch thread count.

A full run took about 55 min wall-clock on 2 CPU cores shared with other jobs (load average about 7): tests 68 s, `t1_t6` 23 min, `b1_planted` 12 min, `b1_posthoc` 11 min, `v5_b` 6 min, `cost_extra` about 4 min. On an idle machine expect roughly half that.

The PushBall datasets are not shipped. They are regenerated bit-identically (seed 12345) on first use and cached in
`models/data.npz`. A test of this against the original file passed. Set `WMI_DATA=/path/data.npz` to use an existing copy.

## Layout

| Path | Contents |
|---|---|
| `wmi_audit/probes.py` | State: ridge probe with GroupKFold-over-episodes penalty selection, optional whitening (invariant to invertible reparametrisation), `probe_with_controls` (margin over strongest control, binding control, shuffled-label control, episode-bootstrap CI) |
| `wmi_audit/belief_diff.py` | Law: belief diff. Masks on velocity *pairs*, pooled 1-D fit with the action term, optional joint (friction, push-gain) fit |
| `wmi_audit/metamorphic.py` | Law: metamorphic violation, noise floor, declared 2× rule |
| `wmi_audit/gramian.py` | Lever: batched readout controllability Gramian (`vmap(jacrev)`), finite-difference Gramian for a simulator |
| `wmi_audit/edits.py` | Intervention: joint edit (Euclidean or Mahalanobis/whitened), per-sample norm-matched random control, per-sample support filter (whitened-PCA Mahalanobis + kNN), per-k agreement on informative pairs |
| `wmi_audit/das.py` | Intervention: orthogonal-rotation interchange (DAS) with one indexing convention for recipe, loss and code; restarts |
| `wmi_audit/stake.py` | Stake: XGap, Ω averaged over candidates (and the v4 single-plan estimator), regret, error percentile, exchangeable-error null |
| `wmi_audit/surprise.py` | Trust/State: surprise decomposition (absolute and squared shares, leak check) |
| `wmi_audit/disagreement.py` | Trust without a simulator: cross-seed disagreement; detector AUROC and TPR at fixed FPR |
| `wmi_audit/stats.py` | Seed t-intervals, episode-cluster bootstrap, AUROC, TPR@FPR |
| `wmi_audit/adapters.py` | The five-method model interface (`encode`, `prior_step`, `posterior_step`, `decode`, `sample_noise`) |
| `wmi_audit/oracle.py` | Spring-ball linear-Gaussian world and exact Kalman "model" in arbitrary latent coordinates |
| `wmi_audit/pushball.py` | PushBall environment, v4 RSSM, the v5 planted variants, data generation (vendored from `experiments/code`) |
| `wmi_audit/novel/` | Reserved for later contributions |
| `tests/` | `test_oracle_springball.py` (known answers), `test_pushball_smoke.py` (saved models) |
| `demos/` | `t1_t6.py`, `b1_planted.py`, `b1_posthoc.py`, `v5_b.py` (B2, B4, B5, C6), `cost_extra.py` (B7), `aggregate_v5.py`, `train_planted.py` |
| `models/` | Saved weights: v4 PushBall RSSM seeds 0–2 (trained and untrained twin) and `planted/` (B1, two variants × 3 seeds) |
| `tools_make_excerpts.py` | Regenerates `../APPENDIX_D_EXCERPTS.md` verbatim from the tested source |

## What the oracle tests check (known answers)

- **Probe R²** of the Kalman posterior equals 1 − diag(S)/diag(Σ_s), within 0.02.
- **Whitened probes** give the same predictions under a badly scaled, non-orthogonal reparametrisation.
- **GroupKFold** never splits an episode.
- **Controls:**
  - The position margin over the last-observation baseline is ≈0.
  - The velocity margin is large.
  - The shuffled-label R² is ≈0.
- **Gramian:**
  - It equals Σ AʲBBᵀAʲᵀ to 1e-10.
  - Its rank is 1 at K = 1 and 2 for K ≥ 2.
  - It is invariant to the latent coordinates.
  - The batched result equals the single-start result, and finite differences agree.
- **Joint edit:**
  - It changes the readouts by exactly δ.
  - The whitened edit is never larger in Mahalanobis norm.
  - The random control has the same norm per sample, both Euclidean and Mahalanobis.
  - The support filter flags exactly the off-support rows.
- **DAS:**
  - `interchange(z, z) == z`.
  - The rotation is orthogonal.
  - It recovers the 1-D velocity subspace (IIA > 0.9 vs null < 0.3) with 4 restarts.
  - Inconsistent target indexing raises an error.
- **Surprise:** the empirical covariance of posterior − prior matches K(CPCᵀ+R)Kᵀ, and the squared shares match.
- **Metamorphic:** the mirror violation of the linear model is 0, and an injected bias is detected.
- **Belief diff:**
  - It recovers μ exactly with and without pushes.
  - A 0.86 push gain biases the fixed-gain fit, and the joint fit removes the bias.
- **Ω:**
  - The candidate-mean estimator is unbiased and has a smaller s.d.
  - A constant model bias is not counted as selection optimism.
- **Exchangeable null:**
  - There is no excess under a pure winner's curse.
  - There is a positive excess when error grows with real return.

## Known limitation found while writing the tests

DAS can converge to a trivial rotation. The rotation ends up swapping a direction the decoder ignores. This is a local minimum of the interchange loss whenever the ignored latent directions have large variance. In the spring-ball oracle, a nuisance s.d. of 1 against a velocity s.d. of 0.22 produced it from every initialisation we tried. Use restarts (`train_das_restarts`), report the spread of final losses, and compare against the null.

## License

MIT (see `LICENSE`).
