# PushBall world-model interpretability experiments (tutorial paper)

All numbers here come from `out/results.json` (mean ± std over 3 training seeds: 0, 1, 2). Nothing was tuned to get a particular interpretability result. The only things changed after the pilot were the environment and training settings, which I changed because the first model was no better than a persistence predictor (see "Deviations"). Everything ran on CPU (2 cores).

## Layout
- `code/common.py`: environment, data generator, world model
- `code/train.py`: data generation and training. The untrained twin is the saved initial weights.
- `code/analysis.py SEED`: experiments 1–6 for one seed, saved to `out/seedS.pkl`
- `code/aggregate.py`: writes `out/results.json`, the `out/exp*.csv` files and the `out/fig_*.pdf` figures
- `out/train_log_S.csv`: training/validation curves. `out/model_{trained,untrained}_sS.pt`: weights. `out/data.npz`: datasets.

To reproduce:
```
cd code
THREADS=1 ITERS=3000 SCALE=5 LR=5e-3 python3 train.py 0   # same for seeds 1 and 2
python3 analysis.py 0                                     # same for seeds 1 and 2
python3 aggregate.py
```
(`train.py` reuses `out/data.npz` if it exists. Set `REGEN=1` to regenerate it, with fixed seed 12345.)

## Environment (PushBall)
- State s=(x,y,u,w,μ) on the table [0,1]². Dynamics: (u,w)←(1−μ·dt)(u,w)+a·dt, then (x,y)←(x,y)+(u,w)·dt, then elastic reflection at the walls (fold the position and flip that velocity component).
- **dt = 0.1 s**, episode length **T = 64**.
- μ is fixed within an episode. Training interval is U[0.5, 2.0]; held-out interval is U[2.5, 3.5].
- Actions: AR(1) smooth random forces, a_{t+1}=0.9a_t+√(1−0.81)·ξ, with stationary std 1 per component.
- Initial state: position U[0.1, 0.9]², velocity N(0, 0.5²).
- Observation: position plus N(0, **0.005²**) noise. Occluder: when x∈[0.45, 0.55] the observation is (0, 0) and the mask bit is 1.
- Statistics: mean displacement 0.045 per step, a wall collision on 11.7 % of steps, 7 % of steps occluded.
- Datasets: train 4000, val 200, test 600 (μ in the training interval), held-out 600 (μ∈[2.5, 3.5]) episodes.

## Model
Deterministic Dreamer-style recurrent world model (no stochastic latent):
- Filtering step: h_t = GRU(h_{t−1}, [enc(o_t, m_t), a_{t−1}]), with H = 64. The encoder is a 2-layer ELU MLP (3→32→32). Positions are fed in as (o−0.5)·S with S = 5, and zeroed when masked.
- Transition / imagination: F(h, a) = GRU(h, [enc(0, m=1), a]). This is the same cell with a "no observation" input. As a result, imagination and total occlusion are the same computation in this model.
- Decoder D: an MLP (64→64→2) that outputs 0.5 + out/S, i.e. a position. Next-step prediction is ô_{t+1} = D(F(h_t, a_t)).
- Loss: MSE on visible next observations (teacher forcing). For multi-step imagination, 50 % of training episodes get a random span of 4–16 extra masked steps, so predictions inside the span are 1..16-step open-loop imagination.
- Optimizer: Adam, lr 5e-3, cosine schedule, 3000 iterations, batch 64, gradient clipping at 1.0.
- Untrained twin: the identical network at its initialization (saved before training).

Model quality (test, t ≥ 8, error against the noise-free next position):
| Predictor | One-step RMSE |
|---|---|
| World model | 0.0185 ± 0.0001 |
| Persistence | 0.052 |
| Linear regression on the last 4 observations + actions (fully visible windows only) | 0.030 |
| World model, held-out μ | 0.0334 ± 0.0002 |

Final validation MSE ≈ 4.5e-4 (the observation-noise floor is 5e-5). So the model is clearly better than simple baselines but well short of optimal filtering.

## Protocol, definitions and results

### 1. Present: linear probes
- Probe: ridge regression (affine) from h_t to (x, y, u, w, μ). The L2 penalty is picked per target on a 20 % validation split.
- Data: probes are fit on 1500 training episodes, t∈[8, 63]; R² is reported on the 600 test episodes.

R² on the held-in test set (`fig_probes_r2.pdf`, `exp1_probes.csv`):

| Features | x | y | u | w | μ |
|---|---|---|---|---|---|
| trained h_t | 0.9995 | 0.998 | 0.871±0.005 | 0.856±0.007 | **0.145±0.007** |
| untrained h_t | 0.998 | 0.965 | 0.616±0.024 | 0.457±0.029 | 0.059±0.008 |
| last obs (o_t, m_t) | 0.999 | 0.935 | 0.000 | 0.000 | −0.003 |
| last two obs | 0.999 | 0.943 | 0.766 | 0.174 | −0.002 |

- On occluded steps only, trained h_t gives R²(u) = 0.95 and R²(x) = 0.67. The last-two-obs baseline gives 0.48 and 0.07.
- Velocity is clearly encoded beyond the baselines. **μ is only weakly linearly decodable (R² ≈ 0.14).**

Selectivity for μ (`exp1_selectivity.csv`), using two control tasks:
- (A) "shuffle": μ labels permuted across episodes.
- (B) Hewitt & Liang-style "cell": the label is a fixed random function (values in [0.5, 2]) of the ball's 8×8 position cell. A probe can only solve this by memorising the cell→label map.

| Probe | R²(μ) | R²(control A) | R²(control B) |
|---|---|---|---|
| Linear on trained h | 0.145 | −0.009 | 0.381±0.028 |
| MLP (128-128) on trained h | 0.340 | −0.052 | 0.828±0.013 |

- Selectivity (task minus control): linear +0.15 against A and −0.24 against B; MLP +0.39 against A and −0.49 against B. The untrained twin shows the same pattern (MLP R²(μ) = 0.22).
- Reading: the control-B labels are fit better than μ itself, so a μ probe's R² on its own is weak evidence.
- Caveat: the MLP probes were capped at 60 epochs (convergence warnings).

### 2. Used: probe-direction edits
- Edit: E_c(z) = z + (c − wᵀz − b)/‖w‖² · w at t0 = 24 on the 600 test episodes. Shifts: Δu (and Δw) = ±0.3 with random sign; Δμ = ±0.4, signed so μ stays in [0.5, 2].
- Model effect: Δp̂_k = D(F^k(h_edit)) − D(F^k(h)) for k = 1..16, using the same actions.
- True effect: Δp_k = sim(s with the variable shifted) − sim(s).
- Agreement = 1 − Σ‖Δp̂−Δp‖² / Σ‖Δp‖². This is 1 for a perfect match and 0 for the same error as doing nothing.
- Also reported: cosine and slope = ⟨Δp̂, Δp⟩/‖Δp‖². Controls are random directions with the same per-sample norm.

| Edit | Agreement (probe) | Cosine (probe) | Slope (probe) | Agreement (random) | Cosine (random) |
|---|---|---|---|---|---|
| u | 0.44±0.05 | 0.66 | 0.29±0.05 | −0.01 | 0.03 |
| w | 0.47±0.03 | 0.61 | 0.32±0.03 | −0.01 | 0.03 |
| μ | 0.07±0.03 | 0.34±0.15 | 0.04±0.01 | −0.04 | 0.01 |

- Velocity edits move predictions in the physically correct direction, but only about 30 % of the correct magnitude.
- The μ edit has almost no effect on the predictions (`fig_edits.pdf`).
- Off-target: a u edit of 0.3 also shifts the μ readout by 0.09 on average.

### 3. Causal abstraction: DAS with a learned linear rotation
- Rotation: a learned orthogonal 64×64 rotation R (PyTorch orthogonal parametrization). Subspace size: k_sub = 2 for velocity (u, w), k_sub = 1 for μ.
- Interchange: h* = Rᵀ[(R h_src)_{1:k}, (R h_base)_{k+1:}] at a shared time t∈[16, 40].
- Counterfactual target: the simulator run from the base's true state with the variable swapped in from the source, under the base's actions.
- Training: 4000 training pairs, 400 Adam steps (lr 5e-3, batch 256), MSE on decoded positions for rollout steps 0..7.
- Evaluation: 1500 new pairs from test episodes ("held-out pairs") and 1500 from held-out-μ episodes. The held-out-μ evaluation uses the rotation trained on held-in pairs.
- **IIA(k)**: the fraction of pairs with ‖D(F^{k+1}(h*)) − p^{cf}_{t+k+1}‖ < τ, with **τ = 0.02** (2 % of the table width, 4 σ of the observation noise).
  - IIA(0) is the immediate next-step output. k = 1..15 are additional open-loop imagination steps, so 8..15 were not trained on.
- Reference conditions: "no intervention" (the base state unchanged), "factual" (accuracy against the base's own true future, roughly a ceiling), and "random rotation" (an untrained R). The `iia_informative` field in `exp3_das.csv` restricts to pairs where the swap moves the true outcome by more than τ.

IIA, held-in test pairs (`fig_das_iia.pdf`, `exp3_das.csv`):

| Variable | Condition | IIA(0) | IIA(3) | IIA(6) | IIA(15) |
|---|---|---|---|---|---|
| velocity | DAS | 0.47±0.06 | 0.15 | 0.08 | 0.04 |
| velocity | no intervention | 0.12 | 0.03 | 0.03 | 0.03 |
| velocity | random rotation | 0.09 | 0.03 | 0.02 | 0.02 |
| velocity | factual ceiling | 0.87 | 0.35 | 0.16 | 0.04 |
| μ | DAS | 0.86 | 0.34 | 0.16 | 0.04 |
| μ | no intervention | 0.86 | 0.34 | 0.17 | 0.04 |
| μ | random rotation | 0.63±0.21 | 0.22 | 0.11 | 0.03 |

- **Velocity:** a 2-D linear subspace supports interchange well above the controls at short horizons. IIA decays with k mostly because the model's own factual rollouts degrade.
- **μ: DAS gives no improvement over no intervention.** The swap changes the true outcome by more than τ for only 0 % of pairs at k = 0 and 35 % at k = 3. On those informative pairs, DAS ≈ no intervention (0.29 vs 0.28 at k = 3). There is no evidence of a causally used 1-D μ subspace.
- **Held-out μ pairs:** velocity DAS IIA(0) = 0.47 vs 0.27 with no intervention. μ DAS is again ≈ no intervention.
- **Untrained twin: IIA ≈ 0 in every condition, including factual.** Its decoder is untrained, so this control is degenerate: it shows the method does not produce spurious IIA, but nothing stronger.

### 4. Propagated: probes on imagined states
- Setup: imagine from t0 = 24 for K = 32 steps with the true actions. Apply the probes fit on filtered states (exp 1) to the imagined states. Persistence baseline = the probe readout at t0 held constant.
- Results are in `fig_imagination_r2.pdf` and `exp4_imagination.csv`.
- **Held-in, R² at k = 1 / 4 / 8 / 16:**
  - x: 0.98 / 0.93 / 0.89 / 0.81 (persistence 0.99 / 0.86 / 0.60 / 0.09)
  - u: 0.45 / 0.13 / 0.26 / −0.07, against 0.87 on filtered states at the same times
  - μ: < 0 from k = 1 on
- The velocity drop at k = 1 is a **distribution shift between filtered and imagined states**: the probe fit on filtered states does not transfer to imagined ones.
- **Start inside the occluder** (n = 296 episodes per seed, held-in): u R² is 0.97 at k = 1 and 0.63 at k = 4, i.e. the probe transfers. This is consistent with the shift explanation, because occluded filtered states already use the "no observation" input.
- **Held-out μ:** the u probe on imagined states is below 0 from k = 1 on, while position stays good (x 0.97 → 0.77 at k = 16).

### 5. Dynamics
- **Lipschitz constant.** L = 1 + dt = 1.1, as in the proposition. The numerically measured maximum operator 2-norm of the true linear step over μ∈[0.5, 2] is 1.030, so L = 1.1 is a valid, conservative constant.
- **Definitions.**
  - φ is the affine probe onto (x, y, u, w).
  - e_k = ‖φ(F^k h_{t0}) − s_{t0+k}‖.
  - One-step defect δ_k = ‖φ(F(h_k, a_k)) − f(φ(h_k), a_k)‖, where f is the true step without reflection and with the true μ.
  - The mean-form bound L^k ē_0 + δ̄ Σ_{j<k} L^j, with δ̄ = max_k E[δ_k], is a valid bound on E[e_k] by linearity of expectation.
- **Collision-free windows** (no collision in the 16-step window) are only 14.3 % of test episodes (≈ 86 per seed).
  - e_0 = 0.104, e_1 = 0.197, e_8 = 0.268, e_16 = 0.429.
  - δ̄ = 0.18±0.05 (the largest defect is at the first imagination step).
  - Bound: 0.30 at k = 1, 1.92 at k = 8, 6.97 at k = 16. Tightness e_k/bound falls from 0.66 at k = 1 to 0.064 at k = 16.
- **Per-trajectory check.** The per-trajectory version (using the running maximum of δ along the trajectory) holds on 100 % of collision-free steps, as it must by the triangle inequality. It holds on 99.5 % of steps in windows with collisions, where it is not guaranteed.
- **Decoded position error** (collision-free): 0.011 at k = 1, 0.052 at k = 8, 0.109 at k = 16. See `fig_bound.pdf`.
- **Lyapunov exponents.**
  - Method: Benettin/QR on autograd Jacobians of F, along 64 imagined trajectories of 300 steps (50 burn-in steps), leading 5 exponents, per second.

  | System | Leading exponents (1/s) |
  |---|---|
  | Trained model | −0.51±0.03, −0.67, −0.74, −0.81, −0.88 |
  | Untrained twin | −4.37±0.17, … |
  | True system (piecewise Jacobians including reflections) | 0.000, 0.001, −1.337, −1.337 |

  - Check on the true system: the analytic value is ln(1 − μ̄dt)/dt = −1.32 for mean μ = 1.24, which matches.
  - Reading: the learned transition is contracting where the true system is neutral in position.
- **Jacobian commutation residual.** ‖W J_F − A W‖_F / ‖A W‖_F at 300 filtered states, where W is the probe weight matrix (4×64). Trained: 0.37±0.03. Untrained twin: 0.50±0.01.
- Files: `exp5_dynamics.csv`, `exp5_lyapunov_commutation.csv`, `fig_lyapunov.pdf`.

### 6. Generalized: held-out μ∈[2.5, 3.5]
- **Probes fit on held-in data, applied to held-out states:** x 0.9985, y 0.997, u 0.78, w 0.74, μ −34.6.
  - The very negative μ R² comes from the range shift: the probe predicts a mean μ of 1.35 when the true μ is about 3, and the target variance is small.
- **Probes refit on half of the held-out episodes:** u 0.84, w 0.81, μ ≈ 0.00.
- Exp 3 and exp 4 on held-out μ are reported above. The model's one-step RMSE rises from 0.0185 to 0.0334.
- **Adversarial test** (`fig_adversarial.pdf`, `exp6_adversarial.csv`):
  - Setup: PGD with 20 steps and step size ε/4, L∞ budget on the visible observations in the 16 steps up to t = 32 (400 test episodes). It maximises the position-probe error at t. Compared against random ±ε sign noise.

  | Condition | Probe position error | Model one-step prediction error |
  |---|---|---|
  | Clean | 0.0099 | 0.0121 |
  | PGD, ε = 0.005 | 0.018 | 0.019 |
  | PGD, ε = 0.01 | 0.027 | 0.028 |
  | PGD, ε = 0.02 | 0.044 | 0.047 |
  | PGD, ε = 0.04 | 0.077 | 0.084 |
  | Random, ε = 0.01 | 0.015 | 0.021 |

  - Reading: the attack on the probe raises the model's own prediction error by about the same amount. These perturbations change what the model believes, not just the probe readout.

## Deviations, failures, caveats (read before citing)
1. **PyTorch install.** The CPU wheel index (download.pytorch.org) was blocked by the proxy. I installed the standard PyPI torch 2.15.0 wheel with its CUDA dependencies and ran it on CPU only. No numerical impact.
2. **Changes after the first pilot.**
   - The pilot used dt = 0.05, noise σ = 0.01, unscaled inputs and lr 2e-3. Its one-step error was ≈ 0.026, the same as persistence (0.027). That model was not a usable world model, so I discarded it.
   - I changed to dt = 0.1, σ = 0.005, input/output scaling S = 5 and lr 5e-3. A short sweep showed the scaling and lr changes helped only slightly; the environment change mattered most.
   - These choices were made only on one-step prediction error, never on interpretability metrics.
   - Consequence: with dt = 0.1 the proposition's L = 1.1 compounds quickly (1.1^16 ≈ 4.6).
3. **The model is still far from an optimal filter** (RMSE 0.0185; I estimate an ideal Kalman-style filter with known actions would reach roughly 0.005–0.01, but I did not compute this). μ is weakly represented. Several "negative" results for μ (exps 1–3) may reflect the model rather than the methods.
4. **The untrained-twin control is degenerate for DAS, edits and rollouts** because its decoder is random. It is informative for probing (exp 1), Lyapunov exponents and the commutation residual.
5. The DAS rotation was trained on rollout steps 0..7. IIA beyond k = 7 is extrapolation in horizon.
6. Only about 14 % of 16-step windows are collision-free at dt = 0.1. The bound analysis uses about 86 trajectories per seed.
7. The defect and bound use the true μ and the unreflected step f. φ is a ridge probe fit on filtered states, so it is evaluated off-distribution on imagined states. This inflates δ at the first imagination step (δ_0 = 0.18 vs about 0.06 later).
8. Lyapunov exponents are finite-time estimates: 250 steps × 64 trajectories, top 5 of 64.
9. The MLP selectivity probes hit their 60-epoch cap.

## Runtime
- Final runs: training ≈ 165 s per seed (two seeds in parallel at 1 thread each), analysis ≈ 80 s per seed.
- Pilots, the sweep and the discarded first run took about 15 min.
- Total wall-clock including setup was about 35 min.

---

# Revision 1 (response to REVIEW_R1 items 3, 5 and the worked example)

**Scope.** I re-analysed the same trained/untrained models (seeds 0, 1, 2) on the same datasets. The world models were not retrained. The DAS rotations were retrained from new random initialisations (item 4), and new probes were fitted. *(Corrected in Revision 3.)*

**Files.**
- Code: `code/revision1.py SEED` writes `out/rev1_seedS.pkl`; `code/aggregate_rev1.py` merges results into `results.json["revision1"]`.
- Tables: `out/rev1_*.csv`.
- Figures: `out/fig_rev1_das_informative.pdf`, `out/fig_rev1_bound.pdf`, `out/fig_rev1_edit_scatter_k1.pdf`.

**Compute.** About 105 s per seed. Including a KF tuning check, the revision took under 10 min.

**Intervals (item 8).** Two kinds are reported throughout:
- `seed_ci95`: mean ± t₀.₉₇₅,₂ · sd/√3 over the three seeds;
- `boot_ci95`: an episode-cluster bootstrap within each seed (500 resamples; DAS resamples base episodes), with the bounds averaged over seeds.

The original sections above are left unchanged. Where a revision result contradicts them, the changelog below takes precedence.

## Changelog: what changed and what it does to the claims

### 1. Observation baselines refit per regime (`rev1_probes_by_regime.csv`)
- "visible" means o_t and o_{t-1} are both visible (30.7k test rows). "occluded" means o_t is masked (2.2k rows).
- Each feature set is fit either on all rows or on that regime only.
- A new, stronger baseline `lag8_obs_act` uses 8 lags of (obs, mask) plus 7 lags of actions.

| R² (fit on regime, test on regime) | u | w | μ |
|---|---|---|---|
| trained h, visible | 0.862 | 0.882 | 0.165 |
| last two obs, visible | 0.789 | 0.828 | ≈0 |
| lag8 obs+act, visible | 0.794 | 0.830 | ≈0 |
| untrained h, visible | 0.581 | 0.574 | 0.064 |
| trained h, occluded | 0.988 | 0.742 | 0.112 |
| lag8 obs+act, occluded | 0.979 | 0.244 | 0.001 |
| last two obs, occluded | 0.521 | 0.007 | 0.007 |

- **Visible-step margin** (trained h minus lag8 baseline): u +0.069 (seed CI [0.049, 0.088]), w +0.052 [0.036, 0.067].
- **Occluded-step margin:** u +0.009, w +0.50, x +0.27, y +0.20.
- **Correction to the original claim.** The original single-fit "last two obs" baseline (w R² 0.17) was distorted by high-leverage occluded rows. On visible steps the latent beats observation baselines by only about 0.05–0.07 for velocity. The clear advantage is on occluded steps, mainly for w and position.

### 2. Oracle ceilings (`rev1_oracle.csv`)
- Method: a batched Kalman filter with known dynamics, known actions and the true observation noise.
  - Walls are handled EKF-style: the mean is reflected and the covariance sign-flipped when the predicted mean crosses a wall.
  - Process noise is 1e-6. I tested covariance inflation near walls; it did not help, so it is off.
- μ estimator: the same filter run on a 31-point μ grid over the prior interval. The likelihood comes from the innovations, the prior is uniform, and the estimate is the posterior mean. Velocity is also marginalised over the grid.
- The oracle does not depend on the model seed (sd 0).

| Estimator (held-in test, t ≥ 8) | u | w | μ |
|---|---|---|---|
| KF with known μ | 0.981 | 0.970 | – |
| Grid-Bayes, μ unknown | 0.980 | 0.977 | 0.971 (boot CI [0.959, 0.979]) |
| Trained h (ridge probe) | 0.87 | 0.86 | 0.14 |

- Grid-Bayes μ R² by time step t: 0.75 at t = 8, 0.95 at t = 16, 0.99 at t ≥ 32.
- Held-out μ: KF velocity 0.971/0.965; grid μ R² 0.939.
- **This is a lower bound on the Bayes-optimal R²**, not the optimum itself. The KF is not optimal at walls: its velocity mean squared error is about 0.0105 on the collision step, against about 0.002 elsewhere.
- **Consequence.** μ is highly identifiable from the observations, yet the model encodes it at R² 0.14 (linear) or 0.34 (MLP). "Friction is barely present" is a representational failure of this model, not a limit of identifiability. Velocity in the latent is also about 0.11 below the ceiling.

### 3. Position edits, plus k = 1 reported separately (`rev1_edits.csv`, `fig_rev1_edit_scatter_k1.pdf`)
- Δx and Δy = ±0.1 (signed to stay inside the table). The readout is still the observation decoder D, not a probe.
- Agreement (seed mean, boot CI):

| Edit | Agreement at k = 1 | Agreement over k = 1–16 | Slope at k = 1 | Random direction (k = 1) |
|---|---|---|---|---|
| x | 0.94 [0.93, 0.95] | 0.55 [0.49, 0.61] | 0.83 | −0.05 |
| y | 0.79 | 0.61 | 0.56 | −0.02 |
| u | 0.69 [0.65, 0.73] | 0.42 | 0.52 | −0.05 |
| w | 0.70 | 0.46 | 0.57 | −0.08 |
| μ | −1.05 (seed CI [−4.3, 2.2]) | 0.07 [0.06, 0.08] | 0.16 | – |

- μ at k = 1 is unstable because the true one-step effect of μ is tiny (≈0.001). Use the slope instead.
- **Position is now tested and "used".** Velocity edits are about 2× more faithful at k = 1 than over 16 steps. The original "~30 % magnitude" figure (slope 0.28) is a multi-step (propagated) number; at k = 1 the slope is 0.52.

### 4. Corrected ΔIIA with informative pairs (`rev1_das_corrected.csv`, `fig_rev1_das_informative.pdf`)
- Definitions:
  - ΔIIA_corr(k) = IIA_inf(DAS) − max(IIA_inf(null), IIA_inf(random rotation));
  - "inf" means restricted to informative pairs, i.e. pairs where the simulator outcome moves by more than τ = 0.02 under the swap;
  - "null" means no swap.
- Untrained twin with a refit readout: not done. Its decoder is untrained, so it would need decoder training through imagination.
- Setup: DAS was retrained with the same recipe, then evaluated on 3000 test pairs and 1500 held-out-μ pairs.

| Variable (split) | Informative fraction by k | ΔIIA_corr (boot CI) |
|---|---|---|
| velocity (test) | 0.87 at k = 0, 0.95–0.97 after | k=0: 0.41 [0.39, 0.43]; k=1: 0.28; k=3: 0.12; k=7: 0.05 [0.04, 0.06]; k=15: 0.012 [0.004, 0.018] |
| μ (test) | 0.00 (k=0), 0.06 (k=1), 0.36 (k=3), 0.67 (k=7), 0.83 (k=15) | k=1: −0.012 [−0.058, 0.032]; k=3: 0.005 [−0.014, 0.024]; k=7: 0.006 [−0.004, 0.016]; k=15: 0.004 [−0.002, 0.009] |
| μ (held-out) | 0, 0, 0.06, 0.27, 0.46 | all CIs include 0 |

- **Velocity:** ΔIIA_corr is positive with the CI excluding 0 out to about k = 15 (and to k ≈ 7 on held-out μ).
- **μ at k = 0 is uninformative by construction:** friction acts on position only through velocity.
- **Power statement for μ:** for k ≥ 3, ΔIIA_corr > 0.03 is excluded (test).
  - The ceiling is low anyway: factual accuracy on informative pairs is only 0.24 at k = 3.
  - Over the same horizons the model already has only about 0.29 IIA under the null.
- **Correction to the original claim.** The original ΔIIA rule, applied to all pairs with only the random-rotation contrast, would have accepted μ (0.86 − 0.63). The corrected rule does not.

### 5. Measured Lipschitz constant and trajectory-wise bound (`rev1_bound.csv`, `fig_rev1_bound.pdf`)
- L measured as the maximum operator norm of the true (x, y, u, w) step with μ as a parameter: **1.0298** for μ ∈ [0.5, 2], attained at μ = 0.5. It is 1.0063 for the held-out range. Finite-difference checks along test trajectories give 1.0295.
- Mean-form bound with L = 1.0298 at k = 1 / 4 / 8 / 16: 0.288 / 0.874 / 1.74 / 3.81, against 6.98 at k = 16 with L = 1.1.
- Mean of the trajectory-wise bound (exact recursion B_{k+1} = L·B_k + δ_k): 0.288 / 0.557 / 0.867 / 1.83.
- Mean error e_k: 0.197 / 0.264 / 0.268 / 0.430.
- Tightness at k = 16: 0.118 (mean-form) and 0.236 (trajectory-wise).
- The trajectory-wise bound holds on 100 % of collision-free steps (n = 86 windows per seed), as it must.
- In the 514 windows with contact it holds on 98.5 % of steps. Violations concentrate at k = 1–2 (about 5 % of contact windows), not across the horizon. Contact windows do have larger errors (e_16 = 0.50 vs 0.43), but the bound is mostly not exceeded there.
- Also: the exact average true exponent is E[ln(1−μdt)]/dt = −1.348 s⁻¹ (Jensen), not −1.32.

### 6. Lyapunov, like with like (`rev1_lyapunov.csv`)

| Quantity | Per step | Per second |
|---|---|---|
| Latent top-4 exponents | −0.051, −0.066, −0.074, −0.081 | −0.51, −0.66, −0.74, −0.81 |
| Tangent map compressed to the probe subspace (UᵀJU, U = orthonormal basis of the 4 probe directions) | −0.20, −0.26, −0.29, −0.32 | −2.0, −2.6, −2.9, −3.2 |
| True system | 0, 0, −0.134, −0.134 | 0, 0, −1.34, −1.34 |

- **Direct test.** Edit x by +0.02 along the x-probe direction, imagine with the same actions, and measure the decoded x separation in collision-free windows.
  - The model's separation goes from 0.0167 at k = 1 to 0.0276 at k = 12, then 0.0265 at k = 16. That is +0.031 per step, or +0.31 s⁻¹, from k = 1 to 16.
  - The true separation stays at 0.020.
- **Correction to the original claim.** "The model forgets position at ~0.5 nats/s" is not supported. The decoded position perturbation is mildly amplified, not damped. The contracting latent exponents (and the even more contracting compressed-subspace numbers) do not describe the position readout.
- Caveat: the compressed map ignores leakage out of the subspace, so it is not an invariant quantity. The direct test is the decisive one.

### 7. Wall contact (`rev1_contact.csv`)

**Predicting "contact on the next step"** (logistic probe; base rate 0.127):

| Features | AUROC |
|---|---|
| Trained h | 0.912 [0.895, 0.928] |
| Untrained h | 0.857 |
| Last two obs (linear) | 0.52 |
| lag8 (linear) | 0.52 |

The observation baselines are linear-logistic and contact is a nonlinear function of position and velocity, so these baselines are weak. Treat this as presence, not as a margin.

**Velocity sign after contact.** A ridge probe fit on one-step prior states F(h_t, a_t) (R² 0.82 for u and w) predicts the post-contact sign of u correctly 0.80 of the time [0.72, 0.87]. The figure for w is 0.75. Away from contact it is 0.95, and the "no flip" baseline is 0.06.

**Decoded displacement after contact.** The sign of D(F²h) − D(Fh) matches the true direction 0.89 (x) and 0.90 (y) of the time, against 0.03/0.01 for continuing the pre-contact direction.

**Conclusion:** the model mostly predicts reflection, but less reliably than elsewhere.

### 8. Statistics
Intervals are given in all `rev1_*.csv` files and in `results.json["revision1"]`. Across-seed sds of the original curves are in the original CSVs, and the figures carry ±1 sd bands. I did not redraw the original figures with bootstrap bands.

### 9. Stealth adversarial attack (`rev1_stealth_adv.csv`)
- Objective: maximise ‖probe − x_t‖² − λ(‖D(F h_t) − o_{t+1}‖² + window residuals²), with o_{t+1} clean and unperturbed. 30 PGD steps, 400 episodes.
- Monitors: the next-step residual and the mean in-window one-step residual against the (perturbed) observations. AUROC is computed for attacked vs clean.

| Condition | Probe error | Next-step residual | Window residual | AUROC (next / window / combined) | Fraction with probe error > 2× clean |
|---|---|---|---|---|---|
| Clean | 0.0088 | 0.0129 | 0.0138 | – | – |
| ε = 0.01, λ = 0 | 0.025 | 0.026 | 0.019 | 0.87 / 0.89 / 0.92 | – |
| ε = 0.01, λ = 1 | 0.018 | 0.0093 | 0.0085 | 0.35 / 0.09 / 0.18 | 57 % |
| ε = 0.02, λ = 1 | 0.030 | 0.016 | 0.0105 | 0.65 / 0.20 / 0.51 | 88 % |
| λ ≥ 10 | ≈ clean | – | – | – | – |

At λ ≥ 10 the attack mostly denoises the input.

- **Correction to the original claim.** With a stealth term, the probe can be fooled (about 2–3.4× error) while the model's own residuals go *down*, so a one-sided "high residual" monitor does not flag it.
  - The "model's error rises too" result holds only for the unconstrained attack.
  - An AUROC far below 0.5 means the residuals are anomalously low, so a two-sided monitor calibrated on clean data could still flag some attacks. I did not evaluate this.

### Revision-1 caveats
- The KF oracle is approximate at walls, so it is a lower bound on the ceiling.
- The contact baselines are linear.
- The untrained-twin refit-readout DAS contrast was not run.
- MLP selectivity probes were not rerun.
- The DAS rotations were retrained (same recipe, new random init), so the velocity IIA values differ slightly from the original exp3 numbers. For example, the original IIA(0) was 0.47 on all pairs; it is now 0.469 on informative pairs.

---

# Revision 2 (response to REVIEW_R2 items A2, A4, A6, A7, A10; also N1, N7)

**Scope.** Same trained and untrained models (seeds 0, 1, 2), same datasets. The world models were not retrained. **The DAS rotations were retrained** with the same recipe and new random initialisations (A6, A10), and new probes and readouts were fitted. This is why the Revision 2 velocity ΔIIA differs from Revision 1 (see Revision 3, R3). *(Corrected in Revision 3; it previously said nothing was retrained.)*

**Files.**
- Code: `code/revision2.py SEED` writes `out/rev2_seedS.pkl`; `code/aggregate_rev2.py` merges results into `results.json["revision2"]`.
- Tables: `out/rev2_*.csv`.
- Figures: `out/fig_rev2_transfer_vs_refit.pdf`, `out/fig_rev2_controlled_perturbation.pdf`.

**Compute.** About 110–130 s per seed.

**Intervals.** Same conventions as Revision 1. `seed_ci95` is the t-interval over the 3 seeds. `boot` is a within-seed episode-cluster bootstrap (500 resamples), with bounds averaged over seeds.

## A2. Refit probes on imagined states: the transfer gap (`rev2_refit_imagined.csv`, `fig_rev2_transfer_vs_refit.pdf`)
- Refit: one ridge per imagination step k, fit on imagined states from 1500 *training* episodes (start times t0 = 16, 24, 32).
- Evaluation: imagined states from the 600 test episodes (t0 = 24), so refit and evaluation episodes are disjoint.
- "Transfer" applies the encoded-state probe (as in exp 4).

| R² for u (mean ± sd over seeds) | k = 1 | k = 4 | k = 8 | k = 16 |
|---|---|---|---|---|
| Encoded states at the same time | 0.87 | 0.81 | 0.91 | 0.86 |
| Refit on imagined | **0.82 ± 0.02** | 0.68 ± 0.02 | 0.70 ± 0.02 | 0.48 ± 0.02 |
| Transfer (encoded probe) | 0.45 ± 0.38 | 0.13 ± 0.30 | 0.26 ± 0.23 | −0.07 ± 0.56 |

- For w, refit gives 0.79, 0.72, 0.63, 0.47 at the same k.
- For μ, refit gives 0.17, 0.15, 0.11, 0.04. Transfer for μ is negative.
- Gap (transfer − refit) for u, bootstrap CIs:
  - k = 1: [−0.46, −0.28]
  - k = 16: [−0.70, −0.41]
- Gap for w at k = 1: [−0.21, −0.12].
- The seed t-intervals on the gap are wide because transfer varies a lot across seeds. Seed 0 transfers well (0.76 at k = 1); the other two do not.

**Verdict.** The lesson stands at k = 1: imagined states carry velocity almost as linearly as encoded states (0.82 vs 0.87), but not in the encoder's coordinates. At longer horizons the refit R² falls as well (0.48 at k = 16), so the transition also loses velocity information.

## A4. Margins as the minimum over all contrasts (`rev2_min_margins.csv`)
- Contrasts, each refit per regime:
  - last-two-obs;
  - lag-8 obs+actions;
  - the untrained twin;
  - two hashed-input controls (`hash64` and `hash512`). Each is a fixed cos(50·Wx + b) random hash of the lag-8 window, with 64 or 512 features. These are pure memorisation controls; they score R² ≈ 0 on every variable (about −0.004 to 0), so they never bind.
- Oracle-normalised R² = R²_trained / R²_oracle, with the oracle from Revision 1.

| Regime | Variable | Min margin | Boot CI | Binding contrast | R²/oracle |
|---|---|---|---|---|---|
| visible | u | 0.069 | [0.062, 0.076] | lag8 | 0.88 |
| visible | w | 0.052 | [0.046, 0.058] | lag8 | 0.90 |
| visible | μ | 0.102 | [0.085, 0.119] | untrained twin | **0.17** |
| visible | x, y | ≈0 | – | all ≈1 | – |
| occluded | x | 0.270 | [0.23, 0.32] | lag8 | (oracle −0.07: KF ignores the band constraint) |
| occluded | y | **0.145** | [0.12, 0.17] | untrained twin | 0.99 |
| occluded | u | **0.009** | [0.006, 0.013] | lag8 (twin margin 0.019) | 0.99 |
| occluded | w | **0.442** | [0.39, 0.49] | untrained twin | 0.79 |
| occluded | μ | 0.011 | [−0.046, 0.062] | untrained twin | 0.12 |

- The binding contrast is the same in all 3 seeds.
- **Correction.** The occluded margins are smaller than reported in Revision 1 for y (0.145, not 0.20) and w (0.44, not 0.50).
- For u on occluded steps, the untrained twin (0.969) and lag-8 (0.979) nearly match the trained model (0.988). The occlusion advantage for u is architectural or input-driven, not learned.
- Friction is present by margin (visible 0.10, CI excludes 0), but reaches only about 17 % of the oracle R².

## A6. Friction: informative-pair edits, a correlation-aware test, and power (`rev2_friction.csv`)

**Edits on informative pairs.** An edit pair is informative at step k when the true displacement change exceeds τ = 0.02 at that k. Agreement and slope are computed at that k only.
- For μ, 0 % of pairs are informative at k = 1 and 2, 29 % at k = 4, and 81 % at k = 8. The first step with at least 50 % informative pairs is **k = 6** in all seeds.
- At k = 6 on informative pairs (n ≈ 390 per seed):
  - agreement 0.12, boot CI [0.10, 0.14] (seed CI [−0.02, 0.26]);
  - slope 0.071, boot CI [0.061, 0.082].
- So the friction edit is right-signed and significant, but only about 7 % of the true magnitude. The k = 1 result (agreement −1.05) should be called *uninformative*, not "undefined".
- For comparison, at k = 1 (where at least 96 % of pairs are informative): x 0.94 / slope 0.83, y 0.79 / 0.56, u 0.70 / 0.52, w 0.71 / 0.57.

**Single pre-declared summary.** The informative-count-weighted mean of the corrected ΔIIA over horizons with at least 10 % informative pairs (k = 2..15 for μ; all k for velocity). Resampling base episodes keeps all horizons together, so the bootstrap respects the correlation across horizons.
- velocity: 0.081, boot CI [0.075, 0.086], seed CI [0.054, 0.107];
- **μ: 0.0036, boot CI [−0.0004, 0.0073], seed CI [−0.0004, 0.0077]**.

**Max-statistic permutation test.** DAS vs null, sign-flipped per base episode jointly across all declared horizons, 2000 permutations.
- velocity: p = 0.0005 in all three seeds;
- **μ: p = 0.007, 0.25, 0.50 (seeds 0, 1, 2)**. One seed rejects the null; the others do not. This is mixed evidence, not a clean null.

**Power (N7).** The maximum attainable gain over the null on informative pairs is bounded by Acc_inf(factual) − IIA_inf(null).
- velocity: 0.81 / 0.60 / 0.31 / 0.11 at k = 0 / 1 / 3 / 7.
- **μ: ≤ 0 at every informative horizon** (−0.21 at k = 1, −0.04 at k = 3, +0.002 at k = 7; boot CI at k = 7 [−0.02, 0.02]). The k = 0 value of 0.33 comes from one seed with a few informative pairs and is not meaningful.
- So the μ interchange test has essentially **no power** in this model: the null already matches the model's own factual accuracy.
- The normalised gain (IIA − null)/(Acc − null), computed only where Acc − null > 0.05, is 0.45, 0.43, 0.37, 0.47 for velocity at k = 0, 1, 3, 7, and undefined for μ.

**Consistent statement.** Friction is weakly present (margin 0.10; 17 % of the oracle) and weakly used by the transition (k = 6 slope 0.07, CI excludes 0). Interchange in a 1-D DAS subspace is not detectable, but that test cannot succeed here, since the attainable gain is about 0. **The Revision 1 power statement ("ΔIIA > 0.03 excluded") is withdrawn as uninformative.**

## A7. Off-target-controlled position perturbation, plus N1 (`rev2_controlled_perturbation.csv`, `fig_rev2_controlled_perturbation.pdf`)
- The plain x-probe edit (+0.02) also shifts other readouts at k = 0: u +0.0136, μ +0.016, y −0.0009, w −0.0004.
- **Joint edit.** I used the minimal-norm edit meeting all readout constraints, Δ = W_c (W_cᵀ W_c)⁻¹ c with c = (0.02, 0, 0, 0[, 0]). It removes the off-target u, w and y changes; the variant that also includes μ removes that one too. Edit norm is about 0.11, the same as the plain edit.
- Ratio of the model's decoded x separation to the true separation, collision-free windows (n = 86 per seed), boot CIs:

| Edit | k = 1 | k = 4 | k = 8 | k = 12 | k = 16 |
|---|---|---|---|---|---|
| Plain | 0.84 | 1.04 | 1.26 | 1.37 | 1.38 [1.20, 1.58] |
| Joint (x, y, u, w) | 0.82 [0.79, 0.84] | 0.97 | 1.14 [1.06, 1.20] | 1.22 [1.12, 1.32] | 1.22 [1.06, 1.40] |
| Joint (+μ) | 0.81 | 0.96 | 1.13 | 1.21 | 1.21 [1.05, 1.37] |

- About 40 % of the plain edit's excess (1.38 → 1.22) was off-target velocity.
- With off-target effects removed, the model's position separation starts at an undershoot (0.82, matching the x-edit slope of 0.83). It then grows to about 1.2× the true separation by k ≈ 12 and stays there.
- **Corrected reading.** The model overshoots a position perturbation by about 20 % at long horizons, after first undershooting it, rather than "amplifying at 0.31 s⁻¹". Revision 1's fitted exponential rate is withdrawn.
- **N1.** Readout-projected finite-time rates, defined as (1/k)·log[σᵢ(W J_k⋯J_1)/σᵢ(W)] along imagined collision-free trajectories (per step):

  | | k = 16 |
  |---|---|
  | Model | −0.016, −0.048, +0.019, −0.005 |
  | True (same formula, with W = I and the true Jacobians) | +0.010, +0.010, −0.159, −0.159 |

  The model has no readout direction that contracts at the friction rate (−0.16 per step). Caveat: the singular directions are matched only by rank. The Revision 1 "compressed map" UᵀJU is retracted as non-invariant, as the reviewer noted.

## A10. Other controls

**Untrained twin with a refit readout.**
- Readout: an MLP decoder trained on the twin's one-step prior states. Its one-step RMSE is 0.081, *worse* than persistence (0.052), so it is a weak readout.
- DAS on the twin, informative pairs, k = 0:
  - velocity: IIA 0.057 [0.048, 0.066], against null 0.088 and factual 0.167;
  - μ: IIA ≈ 0.
- The twin contrast never binds; the binding contrasts remain null and random rotation. The reported quantity is ΔIIA_{null,rand}, and the twin term adds nothing.

**Hashed-input control.** R² ≈ 0 for every variable and regime (see A4).

**Support test.**
- Reference: 20 000 real test latents. A point is out of support if its Mahalanobis or 10-NN distance exceeds the 99th percentile of held-out real latents (by construction, about 1 % of real points are flagged).
- Fraction of edited latents out of support:
  - probe edits for x, y, u, w, μ: 0.4–1.1 % (Mahalanobis) and 0.5–1.1 % (kNN);
  - joint x edits: 0.3 / 0.5 %;
  - random edits of equal norm: about the same.
- All edits are on-support; none fail the support test beyond its 1 % false-positive rate.

**Contact edit.**
- Edit along the contact-probe direction to set the contact logit to +4 (on approaching, non-contact steps) or to −4 (on true contact steps). Read the decoded displacement direction one step later.
- "Reflection predicted" means the predicted displacement points away from the wall.

| Test | Base | Edit | Random (same norm) | Edit − base (boot CI) |
|---|---|---|---|---|
| Induce contact | 0.172 / 0.186 (x / y) | 0.181 / 0.197 | 0.170 / 0.190 | +0.009 / +0.012 [x: 0.001, 0.016] |
| Remove contact | 0.832 / 0.838 | 0.819 / 0.824 | 0.830 / 0.836 | −0.013 / −0.013 [x: −0.019, −0.006] |

- Edit norms are about 0.30 and 0.17, against a latent norm of about 4.8. The edited latents are on-support (Mahalanobis up to 3.9 %).
- **Verdict.** Contact is present (AUROC 0.91) and predicted (sign accuracy 0.80), but **the contact-probe direction is barely used.** Edits move predicted reflection by about 1 percentage point, right-signed with CIs excluding 0. "Mostly used" should become "present and predicted; not used along the probe direction".

## Revision-2 caveats
- The twin readout is poor (RMSE 0.081), so the twin DAS contrast is weak.
- The μ permutation test is mixed across seeds (p = 0.007 / 0.25 / 0.50).
- The N1 rates pair singular values by rank only.
- The oracle for occluded x is invalid (the KF ignores the band constraint).
- The contact-edit target logits (±4) and the "approaching" definition (within 0.15 of a wall, speed > 0.1 toward it) were chosen once, before looking at the results, and not tuned.

---

# Revision 3 (REVIEW_R3 items R2, R3)

**Scope.** Same world models, seeds and data; no world model was retrained. DAS rotations were refitted (4 restarts per seed).

**Files.**
- Code: `code/revision3.py`
- Results: `results.json["revision3"]`
- Tables: `out/rev3_readout_rates.csv`, `out/rev3_das_restarts.csv`

**Compute.** About 150 s.

## R2. Readout-to-readout growth rates
- Definition: λ_i = (1/k)·log σ_i(W M W⁺), at k = 16.
  - M = J_16⋯J_1, the product of the learned transition's Jacobians along imagined collision-free trajectories (86 per seed).
  - W = the stacked 4×64 ridge readout (x, y, u, w).
  - W⁺ = its pseudo-inverse, i.e. the same minimal-norm lift as the joint edit.
- True system: (1/k)·log σ_i(M_true), along the same windows.
- Rates are sorted by singular value.

| Rate per step (per second) | λ1 | λ2 | λ3 | λ4 |
|---|---|---|---|---|
| Model | +0.043 (+0.43) | −0.014 (−0.14) | −0.129 (−1.29) | −0.230 (−2.30) |
| Model, seed CI | [0.016, 0.070] | [−0.016, −0.012] | [−0.142, −0.116] | [−0.263, −0.198] |
| Model, boot CI | [0.037, 0.049] | [−0.021, −0.007] | [−0.138, −0.122] | [−0.247, −0.214] |
| True | +0.010 (+0.10) | +0.010 (+0.10) | −0.159 (−1.59) | −0.159 (−1.59) |

**Changes from Revision 2.** The Revision 2 normalised quantity, σ_i(WM)/σ_i(W), gave −0.016, −0.048, +0.019, −0.005 and supported the statement that "no readout direction contracts at the friction rate". **Under the correct definition that statement is false.** The model has two contracting readout directions, at −0.13 and −0.23 per step, which bracket the true friction rate of −0.16. It also has one expanding direction at +0.043 per step, about 4× the true neutral (shear) rate of +0.010. That expanding direction is consistent with the roughly 1.2× position overshoot from A7. The Revision 2 N1 numbers are withdrawn.

## R3. DAS restart variance
- Setup: 4 random restarts per seed, varying the rotation initialisation and minibatch order. Within a seed, all restarts use the same training pairs and the same 3000 evaluation pairs.
- Interval: a hierarchical bootstrap (1000 resamples) that resamples seeds, then restarts within each seed, then base episodes.
- Metric: corrected ΔIIA on informative pairs, as in Revisions 1–2.

| Quantity | Mean of 12 fits | Hierarchical CI | sd across restarts (within seed) | sd across seed means |
|---|---|---|---|---|
| Velocity ΔIIA, first predicted step (index k = 0) | **0.383** | **[0.327, 0.435]** | 0.025 | 0.057 |
| Velocity, horizon-averaged summary | **0.086** | **[0.078, 0.092]** | 0.007 | 0.006 |
| μ ΔIIA, index k = 1 (first with informative pairs) | 0.001 | [−0.024, 0.026] | 0.016 | 0.023 |
| μ, horizon-averaged summary | **0.0034** | **[0.0017, 0.0047]** | 0.0015 | 0.0006 |

Per-fit values are in `rev3_das_restarts.csv`. Velocity at k = 0 ranges from 0.286 to 0.480; μ summary values range from 0.0005 to 0.0061.

**What changed.**
- **Velocity, first step.** The Revision 1 value (0.41 [0.39, 0.43]) and the Revision 2 value (0.35 [0.33, 0.37]) did not overlap because each used one alignment fit with episode-only intervals. With restart and seed variance included, the estimate is 0.38 [0.33, 0.44], which covers both. Use this interval.
- **Velocity summary.** The Revision 2 value was 0.081 [0.075, 0.086]; it is now 0.086 [0.078, 0.092]. The conclusion is unchanged.
- **μ summary.** The Revision 2 single-fit episode CI [−0.0004, 0.0073] included 0. **The 12-fit hierarchical interval [0.0017, 0.0047] excludes 0**: all 12 fits are positive.
  - The effect is tiny, about 0.3 percentage points of IIA.
  - It sits against a power bound of about 0 (Revision 2, A6).
  - The bootstrap has only 3 seeds at its top level, so its coverage is approximate.
  - Correct reading: *a consistently positive but negligible friction interchange effect*, not "none detectable".
- **Transfer gap (A2) wording.** The transfer failure occurs in **two of three seeds**: transfer R² for u at k = 1 is 0.76, 0.56 and 0.02 for seeds 0, 1 and 2, against refit values of about 0.82. The refit result (0.82 ± 0.02) holds in all three seeds. The seed-level interval on the gap is [−1.35, 0.60].

---

# Case studies (worked examples for the tutorial)

**Data and compute.** Same environment and data. Total compute was about 25 min of CPU.

**Code.**
- `code/case_a.py SEED` (Case A, RSSM)
- `code/tfm.py SEEDS` (train the transformer)
- `code/case_b.py SEED` (Case B analyses)
- `code/aggregate_cases.py` (aggregation and figures)

**Outputs.**
- `results.json["case_studies"]`
- `out/caseA_*.csv` and `out/caseB_summary.csv`
- `out/fig_caseA_rollouts_edits.pdf`, `out/fig_caseA_edit_effects_action_cf.pdf`, `out/fig_caseA_planner.pdf`, `out/fig_caseB_probes_heads.pdf`

**Intervals.** `seed_ci95` is mean ± 4.303·sd/√3 over seeds 0–2. Episode-bootstrap CIs for each seed are stored in `caseA_seedS.pkl`.

## Case A: existing RSSM models (seeds 0–2, no retraining)

**Shared setup.** Edits use the joint minimal-norm edit from Revision 2 (A7): one target readout is changed and the other four probe readouts (x, y, u, w, μ) are held fixed. The start time is t0 = 24 and the horizon is H = 16, on the 600 test episodes.

### A1. Decoded rollouts before and after edits
Figure: `fig_caseA_rollouts_edits.pdf`, seed 0. The three episodes shown are collision-free and sit at the 25th, 50th and 75th percentiles of factual rollout error. They were chosen by that rule only, not by how the edit looks.

| Edit | Quantity | k = 1 | k = 4 | k = 8 | k = 16 |
|---|---|---|---|---|---|
| Position (x ± 0.1) | true effect | 0.097 | 0.085 | 0.083 | 0.075 |
| | model effect | 0.078 | 0.080 | 0.081 | 0.068 |
| | effect error | 0.022 | 0.027 | 0.043 | 0.063 |
| Velocity (u + 0.3) | true effect | 0.026 | 0.076 | 0.109 | 0.116 |
| | model effect | 0.014 | 0.027 | 0.037 | 0.036 |

- The position edit is carried over the whole horizon.
- The velocity edit is carried at only about 30–50 % of the true magnitude. Its effect saturates at about 0.036 while the true effect reaches 0.116, which matches the slope of about 0.3 found earlier.

### A2. Action counterfactuals (rung 3)
- Method: from the same filtered latent z_t0, roll out 8 alternative action sequences (drawn from the AR action prior) for K = 8 steps. Compare them with the simulator run from the true state under the same sequences.
- The action-induced component is each trajectory minus the mean over the 8 sequences.
- Scores: correlation between the predicted and true action-induced components; sensitivity ratio ‖pred‖/‖true‖, where 1 is correct and 0 means the model ignores actions; and the action-ignoring score, 1 − ratio.

| Group | n | corr k=1 / 4 / 8 | sensitivity k=1 / 4 / 8 | R² k=1 / 8 |
|---|---|---|---|---|
| All | 600 | 0.92 / 0.97 / 0.98 | 0.88 / 0.99 / 0.99 | 0.84 / 0.95 |
| Near wall (start < 0.15 from a wall; 60 % of sequences hit a wall) | 436 | 0.90 / 0.96 / 0.97 | 0.86 / 0.98 / 0.99 | 0.80 / 0.95 |
| Open table (> 0.3 from every wall) | 43 | 0.98 / 1.00 / 0.99 | 0.95 / 1.00 / 0.98 | 0.95 / 0.97 |

- The RSSM responds to actions nearly as the simulator does (action-ignoring score about 0.01–0.12).
- The response is weaker near walls, and weakest at k = 1 (sensitivity 0.86).
- Only 43 episodes start in the open-table region, so that row is noisy.

### A3. Action Jacobian and readout-variable Jacobian (400 collision-free states)
**Action Jacobian.** ∂(decoded next position)/∂a_t averages [[0.0087, 0.0001], [0.0002, 0.0085]], against the true dt²·I = 0.01·I.
- Diagonal ratio 0.86 ± 0.01.
- Off-diagonal / diagonal 0.08.
- Relative error 0.27.

Reading: the Jacobian is causally sparse (nearly diagonal), but about 14 % too small.

**Readout-variable Jacobian.** The Jacobian with respect to the probe variables, lifted through W⁺ (columns x, y, u, w, μ), is compared with the truth below.

| Row | Model | True |
|---|---|---|
| x_{t+1} | 0.79, 0.01, 0.046, −0.002, 0.004 | 1, 0, 0.087, 0, ~0.0001 |
| y_{t+1} | 0.03, 0.54, −0.009, 0.049, ~0 | 0, 1, 0, 0.087, ~0.0002 |

- The model has the right sparsity pattern but under-uses the y readout (0.54) and the velocity readouts (about 0.05 vs 0.087).
- The μ column is too small to judge: the true value is about 10⁻⁴. Its correlation with the truth across states is 0.38 ± 0.19.

### A4. Random-shooting MPC, XGap and selection-induced optimism
- Task: a goal g drawn uniformly from [0.1, 0.9]² for each of 200 test episodes per seed.
- Planner: 256 candidate sequences of 10 steps drawn from the action prior with σ_a = 1 (in-distribution) or σ_a = 3 (out-of-distribution, 3× training force).
- Model return = −‖decoded final position − g‖; real return comes from the simulator. Selection-induced optimism Ω (results key `selection_induced_optimism`, called `exploitability_gap` before v5) = (predicted − real) for the chosen plan minus (predicted − real) for a random plan. The paper's XGap is the first term (`pred_minus_real_chosen`).

| Quantity | σ_a = 1 | σ_a = 3 |
|---|---|---|
| Real final distance: MPC / random / best candidate | 0.115 / 0.512 / 0.063 | 0.158 / 0.513 / 0.040 |
| Predicted − real, chosen plan | 0.056 | 0.113 |
| Predicted − real, random plan | 0.009 | 0.011 |
| **Selection-induced optimism Ω** (key `selection_induced_optimism`, formerly `exploitability_gap`; see v5) | **0.046 [0.037, 0.056]** | **0.102 [0.089, 0.115]** |
| Regret vs best candidate | 0.052 | 0.118 |
| Model error percentile of chosen plan among candidates | 0.57 [0.54, 0.60] | 0.53 [0.50, 0.57] |
| Wall contact: chosen / random | 0.26 / 0.59 | 0.74 / 0.89 |
| Model error with / without contact | 0.048 / 0.042 | 0.080 / 0.054 |
| Within-episode corr(predicted, real return) | 0.94 | 0.86 |

- The planner works: real distance to goal drops from 0.51 to 0.11.
- It is optimistically biased: the chosen plan's predicted return exceeds its real return by 0.056, against 0.009 for random plans. The bias roughly doubles with out-of-distribution forces.
- Chosen plans sit only slightly above the median of model error (percentile 0.53–0.57).
- Chosen plans *avoid* walls, where model error is higher. So the delusion here is mostly the winner's curse of argmax over a noisy model, not a search into specific high-error regions such as walls. *(v5: refined by the exchangeable-error null, see v5 B5.)*

### A5. Decision relevance of latent subspaces (σ_a = 1, same candidate set)
- Method: apply a joint edit to z_t0, replan, and compare with a random latent direction of equal norm.
- "True planner changed" means the same planner run in the simulator from the correspondingly edited true state picks a different plan.

| Edit | Plan changed: edit / random | Mean ‖Δa₀‖: edit / random | True planner changed | corr(Δa₀ edit, Δa₀ true) |
|---|---|---|---|---|
| Velocity u + 0.3 | **0.62 / 0.27** | 0.69 / 0.33 | 0.86 | 0.11 [−0.10, 0.31] |
| Position x + 0.1 | 0.80 / 0.60 | 0.91 / 0.70 | 0.74 | 0.22 [−0.03, 0.47] |
| Friction μ + 0.4 | 0.22 / 0.28 | 0.24 / 0.31 | 0.59 | 0.03 [−0.32, 0.39] |

- The velocity and position subspaces are decision-relevant: editing them changes the plan about 2.3× and 1.3× as often as random directions.
- The *direction* of the change agrees only weakly with what the true planner would do (seed CIs include 0).
- The friction subspace is **not** decision-relevant (no more than random), although in the simulator a friction change alters the optimal plan 59 % of the time.

## Case B: small causal transformer world model (new; 3 seeds)

### Model and training
- Inputs: continuous tokens [(o_t − 0.5)·5·(1 − m_t), m_t, a_t] through a linear embedding plus a learned positional embedding.
- Architecture: 2 pre-LayerNorm layers, 4 heads, d = 64, MLP width 128. The output at position t predicts o_{t+1}.
- Training is the same recipe as the RSSM: masked next-step MSE plus random observation-dropout spans of 4–16 steps. AdamW (lr 1e-3, one-cycle schedule), batch 64, **5000 iterations**.
- "Imagination" means appending tokens with m = 1.
- Untrained twin: the saved initial weights.
- **Deviation.** A first run of 2000 iterations gave one-step RMSE 0.037, with occluded queries at 0.097, worse than persistence. It was archived in `out/tfm_pilot2000/`, and all reported numbers use the 5000-iteration models. The choice was based on validation loss only.

### One-step RMSE against the noise-free next position (test, t ≥ 8)

| Model | All steps | Visible queries | Occluded queries |
|---|---|---|---|
| Transformer | **0.027 [0.026, 0.028]** | 0.021 | **0.072 [0.064, 0.079]** |
| RSSM (same seeds) | 0.0185 | 0.014 | 0.049 |
| Persistence | 0.052 | 0.051 | 0.056 |
| Untrained transformer | 0.47 | 0.48 | 0.35 |

**The transformer is worse than the RSSM everywhere. During occlusion it is worse than persistence** (0.072 vs 0.056).

### B1. Linear probes per residual stream
Fit per regime (visible = o_t and o_{t-1} both visible; occluded = o_t masked). Mean R² over seeds for [x, y, u, w, μ]:

| Stream | Visible | Occluded |
|---|---|---|
| Embedding | 1.00, 1.00, 0.08, 0.12, 0.00 | 0.00, 0.20, 0.38, 0.08, 0.00 |
| After layer 1 | 1.00, 1.00, 0.35, 0.44, 0.07 | 0.13, 0.84, 0.84, 0.22, 0.04 |
| After layer 2 | 1.00, 1.00, **0.65, 0.71**, 0.09 | **0.46**, 0.96, 0.94, **0.46**, 0.04 |
| Untrained, after layer 2 | 1.00, 1.00, 0.19, 0.24, 0.05 | 0.03, 0.71, 0.67, 0.17, 0.03 |

- Velocity becomes linearly available only with depth, and stays below the RSSM (0.86 / 0.88 on visible steps).
- μ is essentially absent (≤ 0.09).
- During occlusion, x is poorly represented (0.46 vs 0.80 in the RSSM). This is consistent with the transformer's high occluded error.

### B2. Attention to the last visible step during occlusion
- Query positions are occluded steps (2147 per seed); the uniform-attention baseline is 0.039.
- Layer-1 (second-layer) heads attend strongly to the last visible token: per head 0.36–0.57 on average across seeds, with the top head per seed at 0.82 / 0.86 / 0.78 (L1H1 / L1H2 / L1H3 in seeds 0 / 1 / 2).
- Layer-0 heads are near uniform (0.04–0.09).
- The untrained twin's heads are all about 0.04.
- The "object-permanence" head exists in every seed, but its index differs across seeds.

### B3. Head ablation and activation patching
**Ablation.**
- Base error is 0.053 on occluded queries and 0.017 on visible queries.
- In **every seed** the head with the most attention to the last visible step is also the head whose mean-ablation raises occluded-query error the most: +0.169, +0.279, +0.265, against +0.025, +0.073, +0.061 on visible queries.
- Across the 8 heads, the Spearman correlation between attention-to-last-visible and occluded-error increase is 0.93 / 0.69 / 0.90.
- Layer-0 head ablations cost about +0.015–0.03.

**Patching, first design (invalid; kept for the record).**
- Method: copy each head's output from a clean run (occluder removed) into the occluded run at the occluded positions.
- Result: negative "recovery" for every head and layer (L0 −0.52, L1 −0.68, single heads −0.1 to −1.2).
- Why it is invalid: the two runs differ at the patched positions themselves (observation present vs absent), so a clean head output lands in a residual stream it was not computed with.

**Patching, matched design (valid; `code/case_b_patch.py`, `results.json["case_studies"]["caseB_transformer"]["B3_matched_patching"]`).**
- Base: the occluded test episode. Source: the *same* episode, also occluded, except that the last visible observation before the first occlusion run (t ≥ 8) is shifted by +0.05 in y. So the runs differ at exactly one input token.
- Sample: 452 episodes and 1290 occluded query positions per seed. The mean source − base prediction difference at those queries is 0.051–0.059.
- Fraction recovered = Σ(pred_patched − pred_base)·E / Σ E·E, where E = pred_source − pred_base. 1 means the whole effect moves; 0 means none.

| Patch (source → base) | Fraction of effect recovered |
|---|---|
| Residual stream at the last-visible position, layer-0 input (sanity) | 1.000 |
| Residual stream at the last-visible position, layer-1 input | 0.955 ± 0.001 |
| All layer-1 heads' outputs at the occluded queries | 0.955 ± 0.002 |
| **Top head (largest attention to last visible; L1H1 / L1H2 / L1H3 in seeds 0 / 1 / 2): output at queries** | **0.88 / 1.11 / 1.01** (mean 1.00, seed CI [0.72, 1.28]) |
| **Same head, path-patched (only its K,V at the last-visible position taken from the source)** | **0.88 / 1.11 / 1.01** |
| Other layer-1 heads, path-patched (random-head control) | mean −0.013 (individual −0.19 to +0.29) |
| Layer-0 heads | −0.12 to +0.04 |
| Top head patched at random non-query positions (positional control) | 0.000 |

- **Valid result.** In all three seeds, the effect of the last visible observation on the predictions during occlusion flows almost entirely (88–111 %) through one layer-1 head, along the path last-visible token → that head's K,V → occluded query.
  - Other heads carry roughly nothing on average, with some compensation: −0.19 to +0.29 individually, and values above 1 for the top head.
  - The remaining 4.5 % that is not routed through layer 1 enters via layer 0 / MLP paths.
- This confirms the B2 attention finding and the B3 ablation finding with a causal test.
- **Caveat on the positional control.** The positional control is weak: most random non-query positions lie after the occlusion run, and by causality they cannot affect the earlier queries, so 0.000 is guaranteed. The informative control is the random-head one.

### B4. Action counterfactuals (same protocol as A2)
Context is real up to t0 = 24; the next 8 tokens are masked and carry alternative actions.

| Group | corr k = 1 / 4 / 8 | sensitivity k = 1 / 4 / 8 | R² k = 1 / 8 |
|---|---|---|---|
| All | 0.79 / 0.92 / 0.94 | **1.28** / 1.06 / 0.97 | 0.39 / 0.88 |
| Open table | 0.55 / 0.95 / 0.95 | **1.64** / 1.08 / 0.94 | −0.88 / 0.91 |

- The transformer does not ignore actions. At the first step it *over*-responds to them (sensitivity 1.3–1.6, R² 0.39 overall).
- Its action-effect correlation is below the RSSM's at every k.

## Items not done or partial
- B3: the first (clean vs occluded) patching design was invalid. It is replaced by the matched-source design above, which includes residual-stream and path patching.
- A2/B4 "open table" groups are small (n = 43).
- A1 position edits are x + 0.1, or x − 0.1 when x > 0.9 (98 of 600 test episodes). The A1 numbers pool both signs. *Fixed in follow-up:* each panel of `fig_caseA_rollouts_edits.pdf` is now labelled with its actual edit sign (all three shown episodes are +0.1), and the row label says x ± 0.1.
- No tokenised (discretised-bin) transformer was tried; continuous inputs only.

---

# Techniques (world-model-native audits; BLUEPRINT §3)

**Scope.** Existing RSSM models (seeds 0–2), no retraining. Total compute about 3 min.

**Files.**
- Code: `code/tech.py` (T1–T6), `code/spring_tech.py` (exact spring-ball T3/T4), `code/aggregate_tech.py`
- Results: `results.json["techniques"]`
- Tables: `out/tech_T1.csv` … `out/tech_T6.csv`, `out/tech_springball_exact.json`
- Figures: `out/fig_tech_T1_belief_diff.pdf`, `fig_tech_T2_metamorphic.pdf`, `fig_tech_T3_controllability.pdf`, `fig_tech_T4_surprise.pdf`, `fig_tech_T5_graph.pdf`, `fig_tech_T6_detectors.pdf`

**Conventions.**
- Intervals are seed t-intervals unless stated.
- Start time t0 = 24, horizon 16, 600 test episodes, unless stated.
- "Near wall" means the start is < 0.15 from a wall (n = 436); "open table" means > 0.3 from every wall (n = 43, small).
- **Not done:** no transformer versions were run (not cheap enough to do properly in the budget).

## T1. Imagined-physics identification (the "belief diff")
- Setup: imagine 40 steps from t0 = 16, decode positions, and difference them into velocities.
- Friction fit: one least-squares fit per episode of v_{t+1} − a_t·dt = c·v_t on steps away from walls; μ̂ = (1 − c)/dt.
- Restitution: e = −(v_{t+2} − a_{t+1}dt) / (c·(c·v_t + a_t·dt)) at detected wall reversals.
- Estimator check: the same estimator applied to true simulator trajectories recovers μ with MAE 0.027 (held-in, logged actions), 0.0006 (action-free), and e with median 1.00.

| | Held-in (true μ mean 1.27) | Held-out (true μ mean 2.99) |
|---|---|---|
| μ̂, action-free imagination: median / corr with true μ | **0.89** / 0.06 | **1.04** / 0.08 |
| μ̂, imagination with logged actions: median / corr | 1.84 / 0.04 | 1.93 / −0.02 |
| Restitution e, logged actions: median (seed-0 IQR) | 0.92 (0.55–1.35) | 0.92 (0.55–1.37) |
| Restitution e, action-free: median | 0.56 (few events, ≈ 45–140 per seed) | 0.45 |

Pooling held-in and held-out (action-free fit): Pearson 0.24 [0.19, 0.30], Spearman 0.16 [0.05, 0.27], slope 0.44.

**Reading.**
- The model's imagination runs with a roughly fixed friction of about 0.9–1.0 /s (action-free).
- Within a regime this is unrelated to the episode's true μ.
- It barely moves for held-out μ ≈ 3 (median 0.89 → 1.04).
- This is consistent with μ being 17 % of oracle-decodable (Revisions 1–2) and with T3.

**The two μ estimates disagree (≈ 0.9 vs ≈ 1.9).** The action-driven fit is confounded: the model's action response is about 0.86× too weak (Case A3), and actions correlate with velocity. The action-free fit is the cleaner belief read-out. Restitution is near-elastic in median, but with a very wide spread, so it is unreliable.

## T2. Metamorphic tests in imagination (`fig_tech_T2_metamorphic.pdf`)
All tests compare decoded imagined trajectories (distance in table units). The noise floor is the change caused by re-sampling the observation noise.

| Test (all episodes) | k = 1 | k = 8 | k = 16 |
|---|---|---|---|
| Noise floor | 0.011 | 0.020 | 0.019 |
| (a) Mirror x → 1 − x, a_x → −a_x (occluder symmetric) | 0.006 | 0.023 | **0.038** |
| (b) Translation y + 0.05 (no y-wall contact; occluder independent of y; n = 55; its own floor 0.010 / 0.021 / 0.024) | 0.002 | 0.011 | 0.027 |
| (d) Composition: closed loop feeding back own decoded predictions as observations, vs open imagination | 0.000 | 0.040 | **0.084** |
| True error, for reference (needs a simulator) | 0.013 | 0.056 | 0.106 |

**(c) Action-null test (zero actions).**
- Speed grew from one step to the next (by more than 0.02) on 1.9 % of off-wall steps; the true system never does.
- Median per-step heading change is 2.3° (90th percentile 8.2°); the true value is 0.
- The implied per-step speed ratio is 0.908, against the true median 0.871 (μ ≈ 0.9 vs 1.3).

**Reading.**
- Mirror and composition violations exceed the noise floor by about 2× and 4× at k = 16. Composition violation is about 80 % of the true error.
- Translation stays within its noise floor: no detectable violation, with small n.
- Near-wall and open-table values are similar (mirror 0.038 vs 0.036; composition 0.081 vs 0.091).

## T3. Controllability (`fig_tech_T3_controllability.pdf`)
- Quantity: the readable-variable controllability Gramian at horizon 8 (Σ_j J_j J_jᵀ, where J_j is the Jacobian of the horizon-8 readouts (x, y, u, w, μ) with respect to action a_j), scaled by each variable's std.
- Model side: imagined-state probes and autograd. True side: simulator finite differences.
- Sample: 200 collision-free windows per seed.

| Gramian diagonal (std² units) | x | y | u | w | μ |
|---|---|---|---|---|---|
| RSSM | 0.083 | 0.081 | 0.300 | 0.303 | **0.016 [0.013, 0.019]** |
| True | 0.094 | 0.095 | 0.267 | 0.266 | **0** |

| Eigenvalues | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| RSSM | 0.33 | 0.32 | 0.062 | 0.058 | 0.014 |
| True | 0.33 | 0.33 | 0.030 | 0.030 | 0 (rank 4) |

- The model has the controllable directions about right in size and ranking.
- But it believes friction is slightly controllable by actions: μ/u ratio 0.053 [0.037, 0.069], where the true value is exactly 0.
- Its weak directions are about 2× too strong.

**Spring-ball (exact).** With μ as a constant state, the Gramian has rank 2, and μ's diagonal is exactly 0 at every horizon. Eigenvalues: K = 8: 0.83, 0.078, 0; K = 16: 0.99, 0.41, 0.

## T4. Surprise decomposition (`fig_tech_T4_surprise.pdf`)
- Surprise per variable = |readout(posterior h_t) − readout(prior F(h_{t−1}, a_{t−1}))| / std.
- One joint probe is fitted on prior and posterior states together (R² 0.998 / 0.81 / 0.81 / 0.13 for position, u, w, μ on prior states).
- On occluded steps the surprise is exactly 0 by construction (no observation enters the posterior).

| Step type (n) | Surprise x / y / u / w / μ (std units) | Velocity share | μ share |
|---|---|---|---|
| Visible, no contact (26 614) | 0.03 / 0.03 / 0.19 / 0.16 / 0.14 | 64 % | 25 % |
| Wall contact (4 084) | 0.04 / 0.04 / 0.32 / 0.25 / 0.17 | 69 % | 21 % |
| Occlusion exit (748) | 0.05 / 0.08 / 0.27 / 0.41 / 0.28 | 62 % | 26 % |

- Surprise is carried by velocity. It is about 1.7× larger at wall contacts and occlusion exits than on ordinary visible steps.
- Velocity surprise correlates with the prior's true velocity error (Spearman 0.32–0.45).
- Position surprise correlates more strongly (0.41–0.66).
- **The friction readout "updates" by about 0.14–0.28 std every visible step, but these updates are uncorrelated with its actual error (Spearman ≈ 0.01–0.04).** The model keeps revising a friction belief that it never gets right.

**Spring-ball (exact, Kalman).** RMS surprise in stationary-std units, position / velocity:

| Occluded steps before the observation | Position | Velocity | Velocity share |
|---|---|---|---|
| 0 (steady state) | 0.087 | 0.38 | 95 % |
| 1 | 0.14 | 0.51 | – |
| 2 | 0.21 | 0.58 | – |
| 4 | 0.34 | 0.63 | – |
| 8 | 0.57 | 0.56 | 49 % |

In the spring-ball, the share moves toward position as occlusions get longer.

## T5. Interventional graph (`fig_tech_T5_graph.pdf`, `tech_T5.csv`)
- Method: a joint minimal-norm edit of 0.5 std in one readable variable (the others held fixed); read every readable variable after one imagined step.
- Responses are in std units per std of edit. Steps where the original or edited state touches a wall are excluded.
- Edge rule: mean |response| > 0.02 and above the response to an equal-norm random latent direction in all three seeds.

| | Off-diagonal true edges | Found |
|---|---|---|
| Recovered | x ← u, y ← w | x ← u (0.057 vs true 0.097), y ← w (0.049 vs 0.098), both about half strength |
| Missed | u ← μ, w ← μ (true 0.033) | model |response| 0.158 / 0.097, but not above the random-direction control in every seed |
| False positives | – | 0 |

- **Caveat on false positives.** The next-step velocity and μ readouts respond strongly to *any* latent perturbation. The random-direction responses are 0.9 and 0.6 for x-sized edits, against a model u ← x response of 1.28. The edge rule therefore rejects large spurious-looking entries, but this also limits power for weak true edges.
- Self-edges: model 0.88 / 0.76 / 0.62 / 0.57 / 0.67, against true 1 / 1 / 0.87 / 0.87 / 1. Edits are only partly carried forward, again showing velocity and μ under-carried.

## T6. Auditing without a simulator (`fig_tech_T6_detectors.pdf`, `tech_T6.csv`)
**Cross-seed agreement.**
- Mean pairwise disagreement of the three seeds' imagined trajectories is 0.006 / 0.025 / 0.041 at k = 1 / 8 / 16.
- That is about 40 % of the true error (0.013 / 0.056 / 0.106). The seeds agree more with each other than with the world.
- The 3-seed ensemble barely helps (error 0.103 vs 0.106 at k = 16).
- Disagreement is higher when the start is occluded (0.031 vs 0.025), and about equal near walls and on the open table.

**Detectors of high true error** (top 25 % per-episode error). AUROC, mean (range over 3 seeds):

| Detector | AUROC |
|---|---|
| Cross-seed disagreement | **0.72** (0.71–0.74) |
| Mirror violation | 0.68 (0.67–0.69) |
| Composition violation | 0.67 (0.64–0.70) |
| Noise-resample sensitivity | 0.55 (0.54–0.56) |
| Null-action heading change | 0.48 (0.44–0.51), uninformative |

Simulator-free checks flag high-error episodes moderately (AUROC ≈ 0.7), not reliably. None detects the friction belief error of T1, because all seeds share it.

## Caveats
- Probes on imagined states are refit (transfer gap, Revision 2 A2). The μ readout on imagined states is weak (R² ≈ 0.13), so μ entries in T3/T5 are noisy.
- The T1 restitution estimator is unstable for the model (wide IQR, few events under null actions).
- The translation test has only n = 55, and the open-table group has n = 43.
- The composition test feeds decoded predictions as noise-free observations, which is a slight distribution shift by itself.

---

# v5 (REVISION_PLAN_V5 §B; owner: experiments)

**Scope.**
- No existing PushBall model was retrained or modified.
- New models: the B1 planted controls, two variants × 3 seeds (`code/v5_planted.py`; also `paper_v4/code/wmi_audit/demos/train_planted.py`, same recipe). Each trained in about 3.5 min (CPU).
- Every v5 number is produced by the tested package `paper_v4/code/wmi_audit` (`run_all_demos.py`).
- Results are in `results.json["v5"]`, with CSVs `out/v5_*.csv`.

**Intervals.**
- `seed_ci95` is the t-interval over seeds 0–2 (×4.30).
- Per-seed episode-cluster bootstrap CIs (300–1000 resamples) are in the `per_seed` blocks.

**Splits.**
- Probes and recalibrations are fitted on training episodes (the first 1500) and evaluated on the 600 test episodes.
- Penalties are now chosen by GroupKFold over episodes.
- Held-out-friction episodes are used only for T1 evaluation, as in v4. They are never used for fitting.

**Seeds.** All RNG streams are fixed. The B5/B1 planner replays `case_a.py`'s random stream exactly, including the draws consumed by its bootstraps. Check: seed 0 gives XGap 0.05212 and Ω 0.04216, identical to v4.

## Changelog
1. **Key rename.**
   - `case_studies/caseA_rssm/A4/*/exploitability_gap` is now `selection_induced_optimism` (Ω, value unchanged).
   - The alias note is in `results.json["_key_aliases"]`. The pre-rename file is `out/results_before_v5.json.bak`.
   - `case_a.py` writes the new name, and `aggregate_cases.py` renames old pickles on load.
   - The paper's XGap is `pred_minus_real_chosen`.
2. **New package `wmi_audit`.** It contains the bug fixes the practitioner review asked for:
   - belief-diff pair masks and the pooled 1-D fit;
   - the Gramian via `vmap(jacrev)`;
   - consistent DAS indexing;
   - joint edits with per-sample random norm, whitening and a per-sample support filter;
   - probes with episode-split CV and a shuffled-label control;
   - Ω averaged over candidates.

   Test status: 27 own tests (21 spring-ball oracle + 6 PushBall smoke) pass. The full suite, including other agents' `test_novel_*`, is at 55 passed.

## v5 results (key → `results.json["v5"]`)

### B4 calibration (`B4_calibration`; v4 probe = the probe in the paper/tools/calib.py; t0 = 24, k = 1, 600 test episodes)

| | seed 0 | seed 1 | seed 2 | mean [seed CI] |
|---|---|---|---|---|
| corr(readout, truth), encoded, same time | 0.933 | 0.933 | 0.935 | 0.934 [0.931, 0.937] |
| corr, imagined (k = 1) | 0.873 | 0.806 | **0.696** | 0.79 [0.57, 1.01] |
| R², transfer | 0.762 | 0.560 | 0.019 | 0.45 |
| R², offset-corrected | 0.762 | 0.575 | **0.222** | 0.52 |
| R², affine-recalibrated (= corr²) | 0.762 | 0.650 | **0.484** | 0.63 [0.28, 0.98] |
| R², refit on imagined | 0.823 | 0.798 | **0.825** | 0.82 [0.78, 0.85] |

- Seed 2 reproduces the expert exactly. The cross-fitted versions (recalibration fitted on training episodes) agree to ±0.01.
- Pooling all prior states (t ≥ 8, about 33k rows) gives the same picture: 0.80 / 0.52 / 0.64 / 0.82.
- **The loss is seed-dependent.** In seed 0 the transferred readout is already fine (R² 0.76, no offset). In seed 2 it is mostly scatter, which the offset fix does not remove.

### B2 logged-push confound (`B2_logged_push`; t0 = 16, test split)

| Fit | L = 40 (v4) | L = 16 | L = 8 |
|---|---|---|---|
| no pushes, mean μ̂ (corr with true μ) | 0.99 (0.04 [−0.04, 0.12]) | 1.25 (0.12 [0.11, 0.13]) | 1.30 (0.14 [0.09, 0.19]) |
| logged pushes, gain fixed at 1 | 1.98 | 1.56 | 1.32 |
| logged, gain fixed at 0.86 | 1.77 | 1.37 | 1.15 |
| logged, push gain fitted jointly | 1.26, fitted gain 0.53 [0.49, 0.58] | 1.36, gain 0.93 | 1.35, gain 0.99 |
| simulator, 0.86 push gain, fit with gain 1: bias of μ̂ | +0.21 | +0.20 | – |

- A 14 % push under-response biases the estimator by about +0.2. That explains about 20 % of the 0.99 gap between the logged and no-push fits at L = 40.
- Most of the gap comes from pushes fading over long, off-distribution imagination: the fitted gain is 0.53 over 40 steps against 0.93–0.99 within the trained 4–16 span.
- At in-distribution lengths the two fits nearly agree (L = 8: 1.32 vs 1.30). The no-push friction belief tracks truth weakly but significantly: corr 0.12–0.14, with CIs excluding 0.

### B3 nulls for friction controllability (`B3_controllability_null`, T3 setup, 200 windows, K = 8)
- The trained μ diagonal is **0.012 [0.006, 0.018]**. It was 0.016 in v4; the change comes from the episode-split probe penalty. μ/u is 0.040 [0.018, 0.063].
- Nulls:
  - untrained twin: 0.0049 [−0.0, 0.0097], below the trained value in every seed (0.015/0.011/0.010 vs 0.004/0.007/0.003);
  - 20 shuffled-label probes: ≈1e-4 (ridge shrinks them);
  - shuffled actions as the linearisation point: 0.011;
  - **50 random readout directions with the μ probe's weight norm: 0.14 (seed means 0.22/0.12/0.08).** The trained μ readout is below every one of them in every seed.
- **Reading.** The friction readout moves with actions more than the twin's and the shuffled-label readouts do, but about 12× *less* than a generic readout of the same norm. So 0.012 is not evidence that "the model believes friction is controllable". At most it shows weak leakage, smaller than generic latent sensitivity.

### B5 Ω averaged over candidates, plus the winner's-curse test (`B5_omega`)

| σ_a | XGap | Ω (v4, one random plan) | **Ω (candidate mean)** | per-episode s.d. ratio | episodes for the same CI |
|---|---|---|---|---|---|
| 1 | 0.0556 [0.047, 0.064] | 0.0464 [0.037, 0.056] | **0.0469 [0.043, 0.051]** | 1.26 | ×1.6 |
| 3 | 0.113 [0.094, 0.132] | 0.102 [0.089, 0.115] | **0.101 [0.078, 0.125]** | 1.44 | ×2.1 |

- Within-seed bootstrap CI width at σ = 1: 0.025 → 0.020.
- Error at chosen plans: 0.052 vs 0.046 over all candidates (difference 0.0061 [0.0051, 0.0071]). The error percentile is 0.57 [0.54, 0.60].
- **Exchangeable-error null.** The candidates' model errors are permuted within each episode and the plan is re-selected. This null gives XGap 0.080 (σ = 1) and 0.239 (σ = 3), *larger* than observed. The structured excess is −0.024 [−0.034, −0.014] and −0.126 [−0.137, −0.114].
- The model's return errors are anti-correlated with true return within episodes (corr −0.23 and −0.33). This is shrinkage toward the mean.
- **Reading.** Selection picks plans with slightly higher error (winner's curse). The error structure *damps* the optimism instead of creating exploitable regions, so there is no evidence of error-seeking beyond the winner's curse.

### C6 worked number for the WM-relative guarantee (`C6_guarantee`; τ = 0.02, H = 10, 200 episodes)

| Trajectories | Mean per-step Pr(X_t) | Union bound Σ_t Pr(X_t) | Empirical Pr(any miss) |
|---|---|---|---|
| executed chosen plans, σ = 1 | 0.140 [0.120, 0.160] | **1.40 [1.20, 1.60]** | 0.59 [0.48, 0.70] |
| logged held-out test (same 200 episodes) | 0.137 | 1.37 [1.30, 1.44] | 0.63 |
| executed chosen plans, σ = 3 | 0.424 | **4.24 [3.75, 4.73]** | 0.935 |

- The union bound is vacuous at this τ: one-step misses of 2 % of the table happen on about 14 % of steps.
- The per-step rate on the deployed policy's trajectories equals the logged-data rate at σ = 1, and is 3× higher with 3× forces.

### B1 planted positive control (`B1_planted_positive_control`; corner rules declared in `demos/b1_planted.py` before analysis)

| Model (3 seeds) | 1-step RMSE | Representation: μ R² on imagined states, k = 8 (twin) | Behaviour: belief-diff corr / slope | Intervention: plan changed, edit vs random (Mahalanobis); graph u←μ at k = 4 (random) | Pre-declared verdict (R / B / I) |
|---|---|---|---|---|---|
| original | 0.0185 | 0.11 (0.01), margin 0.10 [0.097, 0.106] | 0.04 [−0.04, 0.12] / 0.09 | 0.49 vs 0.81; 0.14 (0.24) | **+ / − / −** |
| mu_input (μ is an observation channel) | 0.0164 | 0.93 (**0.91**), margin 0.02 [−0.06, 0.10] | **0.31 [0.05, 0.57] / 0.69 [0.18, 1.20]** | 0.50 vs 0.56; **0.135 (0.085), edges pass** | **− / + / −** |
| vel_obs (velocity observed) | 0.0149 | 0.14 (−0.01), margin 0.14 | −0.13 / −0.25 (wrong sign) | 0.26 vs 0.81; 0.07 (0.23) | **+ / − / −** |

- **The positive control does not light up all three corners under the pre-declared rules.**
  - `vel_obs` did not learn to use friction, even though friction is identifiable from its inputs. It is not a positive control.
  - `mu_input` does use friction (behaviour positive, graph edges detected at k = 4). It still fails two default tests:
    - Representation, because the untrained twin also carries a directly-input variable (0.91). The "learned beyond twin" control cannot see input-carried variables; "available" (R² 0.93 vs shuffled −0.003) would pass.
    - Decision relevance, because plan-change rates under a norm-matched random edit are as high as under the friction edit.
- **Post-hoc diagnostics** (`B1_posthoc_diagnostics`, labelled post hoc):
  - The friction-edit effect on decoded positions relative to the matched world edit (slope at k = 8, Mahalanobis edit) cleanly separates the models: mu_input **0.63 [0.43, 0.84]**, original 0.02 [−0.07, 0.12], vel_obs 0.06, random controls ≈0. The Euclidean edit gives 0.28 vs 0.07 vs 0.08.
  - The direction of the plan change correlates with the true planner's change only in mu_input: 0.15 [0.03, 0.26] (Mahalanobis) and 0.061 [0.048, 0.073] (Euclidean).
  - The plan-change *rate* never separates the models, under either metric.

### Package re-run of T1–T6 (`package_T1_T6`): changes from v4 caused by the bug fixes
- **T1** (pair mask now includes the start position):
  - pooled corr 0.23 [0.16, 0.30], slope **0.39 [0.28, 0.50]** (v4 0.44 [0.35, 0.52]);
  - held-in corr 0.04 [−0.04, 0.12];
  - no-push mean 0.99 → 1.75 held-out (v4 1.01 → 1.86); medians 0.88 → 1.03;
  - logged-push mean 1.98.
- **T2.**
  - Mirror at k = 16: 0.0382 [0.029, 0.047] against a declared 2×floor of 0.0382. The difference is −0.0001 [−0.0033, 0.0031]: borderline, not a violation.
  - Composition: 0.084, excess over 2×floor 0.045 [0.027, 0.064], a clear violation.
- **T3.** See B3.
- **T4.**
  - Absolute shares on visible steps: velocity 64 %, μ 25%.
  - Squared shares: velocity 76 %, μ 22 %.
  - μ surprise is linearly explained by the other variables' surprise only at R² 0.036 [−0.001, 0.074], and is uncorrelated with its own error (Spearman 0.013).
- **T5.**
  - The v4 Euclidean edit rule reproduces v4: x←u and y←w recovered, no false positives.
  - **With whitened edits and Mahalanobis-matched random controls, no true edge passes and 4 false edges pass** (u←x, w←y, μ←x, μ←y). Whitening fixes the magnitudes of the true edges (x←u 0.097 vs true 0.097), but the whitened random control is just as large (0.10).
- **T6.**
  - Cross-seed disagreement: AUROC 0.72 (0.71–0.74), **TPR at 5 % FPR 0.21**.
  - Mirror: 0.68 / 0.17. Composition: 0.67 / 0.15.
- **Probes** (seed 0, episode-split CV, visible regime): margin over the strongest control is u 0.061 [0.053, 0.068] and w 0.057 (lag8 binding), μ 0.108 [0.089, 0.123] (twin binding).
- **Joint edit u + 0.3** (seed 0):
  - Whitened: agreement 0.84 at k = 1 and 0.76 at k = 8, slope 0.84 / 0.68.
  - Euclidean: agreement 0.64 / 0.47, slope 0.48 / 0.30.
  - Random controls: ≈0 or below.
  - The support filter passes 99.8 % of edited latents (real-latent flag rate 1.4 %).
- **DAS** (one restart, velocity, seed 0): IIA on informative pairs 0.45 vs null 0.05 at k = 0, matching v4's 0.47.

### B7 cost table (`out/v5_cost_table.csv`, `results.json["v5"]["cost_table"]`)
- Columns: wall-clock and process CPU seconds per run, data per run, and whether the technique needs a simulator, ground-truth labels, real executions or retraining.
- **Caveat.** The machine (2 cores) was shared with other jobs during measurement (1-min load average about 6–7). Wall-clock is therefore about 2–2.5× the CPU time. Use the CPU-seconds column for planning.

### v5 caveats
- The B1 corner rules were declared before analysing the planted models, but after seeing the v4 results for the original model. The post-hoc block is labelled as such.
- `vel_obs` failed as a planted model. This is reported, not replaced.
- In C6, observation noise on executed trajectories is freshly drawn (seeded). Steps occluded during execution are included, which is about 7 %, as in the logged data.
