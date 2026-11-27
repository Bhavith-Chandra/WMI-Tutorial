# Track 1: Control & system-identification methods for world-model interpretability

Date: 2026-11-27. Scope: new WM-specific methods from control and system-ID theory (realization theory, Hankel/balanced truncation, observability, Koopman/modal analysis, frequency response, residual tests, inverse filtering). Every candidate comes with a testbed where the answer is known, and most have a pilot run on (a) the spring-ball linear-Gaussian oracle (`paper_v4/tools/lgcore.py`, with B=(h², h) as in eq. lg-world) and (b) the PushBall GRU models (`experiments/out/model_{trained,untrained}_s{0,1,2}.pt`).

Pilot scripts: `control_sysid_pilots/lg_pilot.py` (exact LG: Hankel, Ho–Kalman, FRF, gain-vs-SNR, exact innovation ACF) and `control_sysid_pilots/pb_pilot.py` (PushBall imagined Markov parameters, free/forced poles, Hankel SVs, planted gain lesion). The frequency-response, innovation and gain pilots were run inline. Their procedures are given exactly below so they can be rewritten as `tools/` scripts. All PushBall numbers are **pilot numbers**: test split, 3 seeds, no intervals yet. Report them as "pilot" until they are rerun with bootstraps.

What the guide already has (do not duplicate): belief diff (fit friction to no-push coasting), readable controllability Gramian (probe-based, K=8), action Jacobian, surprise decomposition, metamorphic tests, latent causal graph, cross-seed disagreement. The candidates below are **probe-free and coordinate-free** where possible. That is the main thing they add: the guide's own lesson is that latent coordinates are identified only up to an injective map P, and input–output (Markov) quantities are exactly the invariants of that map.

---

## Why control/sys-ID suits world models specifically (the one-paragraph pitch)

An LLM has no actions and no physical ground truth for its internal dynamics. A world model is a controlled dynamical system (a_t → z_t → o_t) with a filter (o_t → z_t) and an imagination mode (z_t → z_{t+1} with no o). System theory has a 60-year toolkit for four questions an LLM interpreter never asks: *what input–output map does this system implement* (Markov parameters, transfer function), *how many state dimensions does that map really need* (Hankel rank, McMillan degree), *what does the system believe about noise* (Kalman gain ↔ Q/R), and *is the predictor optimal given its inputs* (innovation whiteness and orthogonality). Each has an exact answer in the linear-Gaussian case, so each can be validated against the spring-ball oracle before use. The key theoretical fact is Ho–Kalman/Kalman realization theory: input–output behaviour is invariant to the choice of state coordinates, and the minimal realization is unique up to similarity. So these quantities sidestep the identifiability problem that weakens probes.

---

## Candidate 1. Imagined realization audit (Ho–Kalman on imagination)

**Question it answers (LLM interp can't):** What input→output dynamical system does the model *imagine*, in coordinate-free form? How many state dimensions does its imagined action→observation map actually use? Where are its poles (damping, oscillation frequency), and how do they compare with the world's? This is answered without any probe and is invariant to the latent basis.

**Definition.** From an encoded (filtered) state z_t, imagine K steps under a nominal action sequence ā (zero, or logged). The *imagined Markov parameters* are G_k(z_t) = ∂ D(ẑ_{t+k}) / ∂ a_t ∈ R^{p×m}, k = 1..K. Get them by autodiff through imagination, or by finite differences, which also work for black-box simulators. Stack them into the block Hankel matrix H_{ij} = G_{i+j+1}. Then:
- *imagined order* = numerical rank of H (normalized singular values, gap test);
- *imagined realization* (Â, B̂, Ĉ) = Ho–Kalman on H (SVD, O = UΣ^{1/2}, Q = Σ^{1/2}V^T, Â = O^+ H_+ Q^+);
- *imagined poles* = eig(Â), mapped to physical parameters where the family is known (spring-ball: det Â = 1 − μh, tr Â = 2 − κh² − μh);
- the world's G_k come from the simulator by the same stencil.

**Key properties / theorems we can prove or cite.**
1. *Coordinate invariance (exact).* If z = P m with P injective and T(z,a) = P A P^+ z + P B a on range(P), then G_k^model = C A^{k−1} B = G_k^world for all k. More generally, Markov parameters and Hankel singular values are invariant under any invertible change of latent coordinates that is compensated in the dynamics and the decoder. This is the Hankel version of the guide's "claims about coordinates are meaningless" result, and it gives readouts that are meaningful without a probe.
2. *Exact learning ⇒ equal Hankel; rank = McMillan degree.* A wide linear model that matches all future predictions has Hankel rank 2 for the spring-ball, whatever its width. Uncontrollable and unobservable "junk" modes are invisible. Pilot, exact: a planted 5-D model with a controllable-unobservable mode, an observable-uncontrollable mode and an inert mode, in random coordinates. Its Markov parameters match the truth to 1.9e-16. Its balanced HSVs are [0.7987, 0.2973, 0, 0, 0], the same as the truth [0.7987, 0.2973]. Ho–Kalman returns the true poles 0.945 ± 0.0835i.
3. *Deviation bound.* With σ_n(L) the n-th singular value of the true Hankel and ‖L − L̂‖ ≤ σ_n(L)/2, there is a unitary U with ‖A − UᵀÂU‖_F ≤ (9√n/σ_n(L))(‖L − L̂‖‖H_+‖/σ_n(L) + ‖H_+ − Ĥ_+‖). Pole Hausdorff distance ≤ (Δ + 2‖A‖)^{1−1/n} Δ^{1/n} (Oymak & Ozay 2021, Thm V.2, as restated in Sun & Wang 2025, 2503.16331, read FULL). So a small Markov-parameter mismatch bounds the "belief diff" in poles. The 1/n root warns that poles are poorly conditioned when σ_n is small: badly excited or weakly observable modes need large mismatches before they are seen.
4. *Belief diff without a parametric family.* For spring-ball models with wrong friction μ_m ∈ {0.5, 1, 2}, Ho–Kalman on the model's Markov parameters returns μ̂ = μ_m and κ̂ = 1 exactly (pilot). Unlike the existing belief diff, this needs no coasting probe and no fitted readout. It reads the law off the input–output map.

**Algorithm.** (i) Select starts away from discontinuities: gate on the *true* rollout having no wall contact under every probe action. (ii) Compute G_k by autodiff (K ≈ 10–16) for model and world. (iii) Compare per-k gains (G_1/ (h²) is the instantaneous push gain), the Hankel SV profile (order), Ho–Kalman poles, and the off-diagonal blocks (cross-axis coupling = false levers). (iv) Check local linearity: G under 2× amplitude equals G (ratio ≈ 1). (v) Report per-episode values against the episode's true μ (does the forced response track the hidden parameter?).

**Cost.** K·m backward passes per start (m = action dim). PushBall: about 1 s for 157 starts × K = 12 on 2 CPU threads. Hankel SVD is negligible.

**Verification.**
- (a) Spring-ball, exact: done (properties 2 and 4 above).
- (b) PushBall pilot (157 test starts with no wall contact in 12 steps, visible history to t = 20; 3 seeds):
  - first push gain G_1/h² = **0.79 / 0.85 / 0.79** (seeds 0/1/2). The model under-responds at the first step by 15–21%, consistent with Case A's "about 14% too weak";
  - relative Markov error over 12 steps 0.20–0.22 in range, **0.43–0.48 held-out** (μ ≈ 3);
  - cross-axis coupling |off|/|diag| at k = 12: 0.044–0.053;
  - MIMO Hankel normalized SVs, model [1, 0.77–0.82, 0.088–0.097, 0.065–0.077, 0.004–0.006, 0.0012–0.0018] vs world [1, 1, 0.079, 0.079, 0, 0]. So the model's imagined order is ≈ 4 (correct: 2 per axis) plus a small fifth/sixth direction (≈ 0.5%, a "delay" mode consistent with the low first-step gain). **The x and y axes respond unequally** (second SV 0.77–0.82 where the world has exact symmetry 1.0). This new, testable anisotropy finding should be checked against the occluder, which is a band in x only;
  - untrained model: Markov ≈ 0 (it ignores actions), rel. error 1.00.
- Planted positive control: scale the action input by 0.8 (an exact lesion; actions enter the GRU input linearly). The recovered ratio is **0.8000000** in all seeds.
- Planted negative control: permute hidden units, or apply an invertible linear map to h with compensated weights in a linearized copy. Markov parameters and HSVs must be unchanged, while probe weights change.

**Nearest prior work and difference.**
- Spotorno et al. 2026 (2609.32512, vehicle JEPA "local response"): finite-difference responses to command pulses compared along three paths. They find predictors under-respond to future-command pulses (latent response norm 5–17% of realized) and over-respond 5–8× to history pulses. That is the closest work, but it stops at per-direction gains and cosines: no Hankel, order, realization or poles.
- Islam & Bhadani 2026 (2606.08431): LTV and Koopman Gramians of a neural ODE on an RLC circuit. It only checks full rank and eigenvalue agreement; there are no latent coordinates, no imagination/filter split, and no world model.
- InputDSA (2510.25943): subspace-ID (N4SID) to compare RNNs' A and B *across systems*, not to audit a model against its world.
- Classic Ho–Kalman / ERA identifies a *plant from data*. We identify *the model's imagination from interventions*, so there is no noise and inputs can be designed freely. That is a much easier, exactly controllable sys-ID problem.

**Risk.** Nonlinearity near contacts. Mitigation: gate starts, check the linearity ratio (PushBall ≈ 1.00 at amplitudes 0.3 and 0.6). Stochastic latents (RSSM): average G over samples or differentiate the mean path. Pixel decoders: use a readout or a low-dimensional decoder statistic, which keeps it probe-light rather than probe-free.

---

## Candidate 2. Innovation-orthogonality audit (simulator-free residual analysis)

**Question:** Is the model's one-step predictor optimal *given what it has seen*? If not, which past information does it fail to use: past surprises, observed velocity, recent actions? This needs only logged real data: no simulator, no labels, no probes.

**Definition.** The innovation is e_t = o_t − D(T(z_{t−1}, a_{t−1})) on steps where o_{t−1} and o_t are visible. For a candidate feature family φ(past) (lagged innovations, prewhitened lagged actions, finite-difference observed velocity, distance to wall, and so on), the *unused-information score* is the held-out R² of a regression of e_t on φ. Classical companions:
- the innovation ACF at lags 1..L (whiteness);
- the cross-correlation with *prewhitened* past actions (Box–Jenkins; Ljung's residual analysis).

**Theorem (general, nonlinear).** If ô_t = E[o_t | o_{<t}, a_{<t}] (Bayes-optimal predictor), then E[e_t φ(o_{<t}, a_{<t})] = 0 for every square-integrable φ. Equivalently, e is a martingale-difference sequence with respect to the data filtration. So any held-out R² > 0 *certifies* sub-optimality. Moreover, MSE(model) − MSE(model + best correction in span φ) = R²_φ · Var(e) is an achievable improvement: a lower bound on how much better the predictor could be, attributed to a named feature. The test is necessary, not sufficient: R² = 0 for one family does not prove optimality. In the LG case this reduces to Mehra's (1970) result that the innovations of the optimal steady-state filter are white. For a filter with wrong (A, K) the innovation autocorrelation is available in closed form from the joint Lyapunov equation of (state, model prediction).

**Algorithm.** (i) Run the filter on held-out logged episodes. (ii) Compute e_t on visible–visible, contact-free steps. (iii) Build φ blocks, prewhitening actions with the logging policy's AR model (PushBall: a_t − 0.9 a_{t−1}). (iv) Use a split-half regression to get held-out R² per block and jointly. (v) Report the ACF and prewhitened cross-correlation with a ±2/√n band.

**Cost.** One filtering pass plus least squares. Seconds.

**Verification.**
- (a) Spring-ball, exact (`lg_pilot.py`):
  - optimal filter ACF = 0 at all lags;
  - filter with μ_m = 2: ACF lag 1–8 = 0.108, 0.107, 0.100, 0.090, 0.077, 0.064, 0.051, 0.039;
  - filter that under-trusts observations (σ_w = 0.02 instead of 0.1): ACF lag 1 = 0.70.
  So the shape of the ACF tells the dynamics error (slow decay ≈ wrong pole) apart from the gain error (large lag-1).
- (b) PushBall pilot (600 test episodes, ≈30k visible steps):
  - oracle predictor (true state + true dynamics) innovation SD 0.0050 (= obs noise), ACF within ±0.012, R² = −0.007/−0.002;
  - trained models: innovation SD **0.012** (2.4× the floor); ACF −0.02…−0.035 at lag 1, +0.024…+0.041 at lags 3–5 (outside the band);
  - **held-out R² of innovation from the past = 0.08–0.11**: past innovations 0.04–0.07, observed velocity 0.024–0.040, prewhitened actions ≤ 0.01.
  The models leave about 10% of their one-step error predictable from information they already have, mostly velocity-related, and their action effects are nearly right at one step.
- Planted positive control: scale the action input of the transition by 0.8 (filter unchanged). Action cross-correlation jumps from 0.001–0.03 to **0.15–0.17** (unwhitened; the decay over lags is the AR(1) action process, which is why prewhitening is required).
- Negative control: the oracle (above), and refitting on shuffled-episode features (R² ≈ 0).
- Untrained model: ACF 0.99 (trivially detected).

**Prior work and difference.** Mehra 1970 (IEEE TAC) gives the correlation test for KF optimality and Q/R identification. Zhang et al. 2020 (IEEE Access) discuss identifiability. Ljung's residual analysis covers model validation. We have not found this applied to latent world models as an *interpretability* tool that names the unused information. The nearest WM work, surprise/confusion directions (2608.21582) and the guide's surprise decomposition, asks whether surprise is *readable*, not whether it is *predictable*. Neural-filter benchmarks (2601.21266) report RMSE and drift only.

**Risk.** Deterministic worlds with tiny observation noise make the floor tiny, so small structured errors dominate. That is fine, but report the R² next to the absolute innovation SD. Occlusion and contact steps create non-stationarity, so gate them out or treat them as separate strata. Pixel observations need a low-dimensional statistic of o, or the innovation in an encoder embedding. The latter is then model-relative, so say so.

---

## Candidate 3. Imagined frequency response (Bode audit) with an excitation-coverage prediction

**Question:** At which time scales (action frequencies) is the model's imagined response to its actions right? The theory predicts *where* it should be wrong: at frequencies the training actions rarely excited. This is a question about the action process and the dynamics together, which has no LLM analogue.

**Definition.** From gated encoded starts, imagine K steps under a_t = A sin(ωt) on one axis, minus the zero-action rollout. Fit the steady-state fundamental (least squares on cos/sin after a burn-in) of the per-step displacement, and do the same on the simulator from the true states. Ĥ(ω) = c_model/c_world gives the gain ratio and the phase error. Harmonics at 2ω and 3ω and amplitude doubling give a linearity / describing-function check.

**Theorems.**
1. For LTI systems, H(e^{iω}) is the DTFT of the Markov parameters, so this is Candidate 1 in the frequency domain. It is equal for model and world iff the Markov parameters are equal.
2. In the spring-ball, friction is identified by the resonance peak. |H(e^{i·0.1})| = 1.0004 for μ = 1 vs 0.5002 for μ = 2, while |H| differs by < 5% at ω ≥ 1 (pilot, exact). A frequency-resolved belief diff therefore shows *which* parameter is wrong.
3. Prediction from the bias distribution of prediction-error methods (Ljung 1999, frequency-domain bias formula; standard result, cite after checking the chapter/section): for a model fitted by one-step least squares under input spectrum Φ_a(ω), the limit model minimizes ∫|H_0 − H_θ|² Φ_a(ω)/|noise model|² dω. So the error concentrates where Φ_a is small. PushBall actions are AR(1) with ρ = 0.9: Φ_a(ω)/Φ_a(0) = (1−ρ)²/|1−ρe^{−iω}|², which is 0.33 at ω = 0.15, 0.012 at ω = 1, and 0.0028 at ω = 3. The theorem is for LTI least squares and is only heuristic for GRUs. The pilot tests it.

**Algorithm.** As above, with ω ∈ {0.15, 0.3, 0.6, 1, 1.5, 2.2, 3} rad/step, K = 40, burn-in 12, amplitude 0.3 (and 0.6 for the linearity check), on starts whose true rollouts have no contact under *every* probe (78 test starts).

**Cost.** 2 × |ω| × 2 axes imagination passes, no gradients. Seconds.

**Verification.**
- (a) Spring-ball, exact (above). Planted wrong-μ model: the error is confined to the resonance.
- (b) PushBall pilot (3 seeds × 2 axes), validated against the same estimator on the simulator:
  - imagination is **linear** in actions (2A response / 2× A response = 0.96–1.06);
  - at ω = 0.3–1.0 the model **over-responds by 15–42%** (gain ratio 1.14–1.42), with a growing **phase lag** (−0.4 to −0.7 rad at ω = 1; −2.8 to −3.0 rad at ω = 3, about one step of extra delay). This matches the low first-step gain in Candidate 1 and is a time-scale-resolved refinement of "pushes are 14% too weak". The model is too weak at the first step but too strong over a few steps, which a single action-Jacobian number averages away;
  - at ω = 2.2–3.0, where Φ_a is ~300× below DC, the gain ratio **spreads across seeds and axes from 0.34 to 1.29**, the predicted signature of unexcited frequencies. Cross-seed disagreement localizes in frequency;
  - low-frequency gain 1.02–1.36 with a positive correlation to true μ (+0.3…+0.8): the model's response does not fall with friction as much as the world's (an under-tracked μ, consistent with the belief diff).
- Planted positive control: the 0.8 action lesion gives a gain ratio of exactly 0.8 at all ω (follows from Candidate 1). A stronger test of the coverage prediction would retrain one model with white-noise actions (flat Φ_a). The prediction is that high-ω disagreement shrinks. This is a cheap retrain (3000 iterations).
- Negative control: the simulator against itself with a different start subsample gives a gain ratio of 1 within its spread (to do: bootstrap band).

**Prior work.** The response-theory probe (Böger et al. 2026, 2610.06798) tests learned *autonomous* stochastic emulators (Lorenz-63) through fluctuation–dissipation and Koopman resonances. Its finding: invariant-statistics fidelity and response fidelity dissociate, and χ(0) alone misses slow-mode errors. Ours is the *controlled* analogue: forced response to the agent's own actions, measured by direct intervention, plus the input-spectrum prediction. Spotorno et al. (2609.32512) note the closed-loop-ID confound (commands correlated with state, Forssell & Ljung 1999). PushBall avoids it by design because its actions are open-loop AR(1), which our guide should state.

**Risk.** Wall contacts limit long low-ω probes. Gating leaves 78 starts, and the very-low-ω regime needs larger tables or a smaller amplitude. Burn-in transients bias the fit at ω = 0.15 (IQR is wide there).

---

## Candidate 4. Free–forced pole consistency (a realization-theoretic self-consistency test)

**Question:** Does the model's *autonomous* imagination (how a coasting ball slows) agree with its *action pathway* (how a pushed ball's response decays)? In the true world both are governed by the same pole d = 1 − μh. A disagreement shows two "physics" inside one model. The test needs no simulator, only the assumption that the world is locally LTI with actions entering through the state.

**Definition.** The free pole d_free comes from the zero-action imagined speed ratio (the existing belief diff, or Hankel-DMD of the free decoded response). The forced pole d_forced comes from Ho–Kalman (or the log-slope of successive Markov differences) on the action Markov parameters. Report μ_free = (1 − d_free)/h against μ_forced, and both against true μ per episode.

**Theorem.** For a minimal LTI realization, the poles of the transfer function equal eig(A), and the free output response from any state is a combination of the same modes. So in a locally LTI world the forced and free poles of the *observable–controllable* part coincide. For PushBall specifically, ∂x_{t+k}/∂a_t = h · ∂x_{t+k}/∂u_{t+1}: actions enter only through velocity. An LTI model whose forced and free poles differ cannot be a minimal realization of any single LTI world. The world's own non-minimality (μ is an observable but uncontrollable mode with eigenvalue 1) does not affect the velocity-decay pole, so the comparison must be made on that mode.

**Verification.**
- (a) Spring-ball: trivially consistent for the oracle. Planted inconsistency: a model with A_free = A(μ = 1) but an action pathway through A(μ = 2) gives different poles, recovered exactly.
- (b) PushBall pilot: in range (true median μ 1.35), **μ_forced = 1.30 / 1.54 / 1.24** vs **μ_free = 1.11 / 1.06 / 1.23**. Held-out (true μ ≈ 3.0): **μ_forced 2.18 / 2.18 / 1.95** vs **μ_free 1.40 / 1.25 / 1.41**. The action pathway's friction is nearer the truth and moves (partly) to the held-out regime, while the coasting pathway does not. Per-episode correlation with true μ is weak for both (forced 0.14–0.26, free −0.11…0.17).
- Caveat seen in the pilot: the model's impulse response is not first-order (it has the delay mode from Candidate 1), so the log-slope fit is crude. Use order-2-per-axis Ho–Kalman, and report the delay mode separately. Untrained models give nonsense poles (μ 3.5–8.6 or negative), so gate on |G_1| above a floor.

**Prior work.** Not found for learned models. It is related in spirit to the guide's metamorphic tests, but the relation comes from realization theory rather than from a world symmetry. That matters because it needs no knowledge of the world's symmetries.

**Risk.** Only meaningful where both pathways are excited and linear. A model can legitimately have different poles if its latent "velocity" estimate itself is being corrected, which is why the test is on imagination only.

---

## Candidate 5. Implied-gain identification: what noise does the model believe the world has? (inverse Riccati)

**Question:** How much does the model trust its sensors versus its own dynamics, and is that trust calibrated? In LG terms: what signal-to-noise ratio Q/R is implied by its filter gain, and does the gain rise after occlusion and decay as the optimal filter's does?

**Definition.** The observation impulse response of the filter is W_j = ∂ g(z_t)/∂ o_{t−j} (through a readout g, or through the decoder for position). For an LG world with optimal filter, W_j = [(I − KC)A]^j K in filter coordinates (readout-invariant when read in physical units). Fit K̂ and invert the steady-state Riccati relation for Q/R.

**Theorem / facts.**
1. K depends on (Q, R) only through Q/R: it is invariant to a common scale (pilot: verified).
2. For Q = q Q_0 with scalar observation, K is monotone in q/R. Pilot: K_pos = 0.29, 0.46, 0.61, 0.75, 0.90 for log10(σ_w²/σ_v²) = 0, 0.8, 1.4, 2.0, 2.8. So the implied SNR is identified. Mehra 1970 shows that only n×r linear functionals of Q are identifiable from the gain, and Zhang et al. 2020 give a rank condition. Full Q is generally not identifiable, so report only the identifiable combinations.
3. Time-varying version: after k occluded steps the optimal gain jumps up and then decays to steady state. This is computable exactly in the LG case, and in PushBall with a Gaussian-sum filter over a μ grid, which is exact away from walls given μ.

**Verification.**
- (a) LG: train or plant models with misspecified σ_w or σ_v and recover them (exact).
- (b) PushBall pilot: the model's same-step position gain ∂D(h_t)/∂o_t is 0.82–1.08, nearly flat in steps-since-occlusion, with a lag-1 weight of +0.10…+0.18 at steady state. **Interpretation requires the exact Bayes reference, which is not yet built.** With observation noise 0.005 and no process noise, the optimal position gain should be well below 1 far from occlusion and should jump after reappearance. If confirmed, the model over-trusts its sensor and under-uses its dynamics, which would be consistent with the innovation R² in Candidate 2. Status: **proposed; oracle needed.**

**Prior work.** Mehra 1970; Zhang et al. 2020 (Q/R identifiability); "inverse filtering" in counter-adversarial settings (2609.05915 found in search, not read, mark unverified). Not found for learned world models.

**Risk.** The decoder reads the *current* position, so gains above 1 or a positive lag-1 weight can mean the decoder is not the posterior mean. Probing the readout choice matters, and calibration against the exact Bayes filter is mandatory.

---

## Candidate 6. Balanced (empirical-Gramian) subspace: the latent directions that carry action→observation dynamics

**Question:** Which r-dimensional latent subspace carries the model's input–output dynamics? Is it the subspace that interventions (DAS, edits) should target? How many latent dimensions are "real" dynamically, separately from how many are linearly decodable?

**Definition.** Empirical controllability Gramian W_c = Σ_trajectories Σ_j J^z_j J^{zT}_j with J^z_j = ∂z_{t+K}/∂a_{t+j}, plus *observation inputs* ∂z_{t+K}/∂o_{t+j}, so that exogenous variables the agent can only *observe* (friction) are included. Empirical observability Gramian W_o = Σ_k (∂D(ẑ_{t+k})/∂z_t)ᵀ(·). Balanced HSVs σ_i = √eig(W_c W_o) and balancing transform T. Then project imagination onto the top-r balanced subspace and measure rollout fidelity (Lall, Marsden & Glavaški 2002: empirical Gramians for nonlinear systems; citation verified on the Caltech resolver, content not re-read).

**Theorem.** For LTI systems, balanced truncation to order r has ‖H − H_r‖_∞ ≤ 2 Σ_{i>r} σ_i (Enns/Glover; standard). With exact learning the nonzero HSVs equal the world's (pilot: [0.7987, 0.2973, 0, 0, 0] for the planted 5-D model). A basis-independent statement of "the model uses r state dimensions" therefore exists, together with a bound on what truncation costs.

**Verification.** (a) LG planted junk modes: exact. (b) PushBall: predict r ≈ 4–5 from the action channel (cf. Candidate 1), with +1 when observation inputs are included (friction). Positive control: project onto the top r and check that the imagined Markov parameters and decision (planner) outputs are preserved. Negative control: a random r-subspace and a top-r PCA subspace (PCA = reachability only; 2607.05457 Test A shows variance-based ranks are far too conservative).

**Prior work.** Moon 2025 (2511.12852): static feedforward Gramians/HSVs on 1-2-2-1 toy nets. Hamadouche & Hussain 2026 (2607.05457): depth-indexed empirical Gramians for DNN compression, MNIST 1024→277 states. Marraffa et al. 2025 (2510.13519): spectral-submanifold reduction of neuroscience RNNs (autonomous). None is applied to world models, uses action and observation as the two input channels, or compares against a known world order.

**Risk.** Gramians are local and depend on the operating region. A 64-D GRU needs many Jacobians (cheap). The action-only Gramian misses exogenous, decision-relevant state. That is why the observation-input channel is part of the definition and should be reported separately.

---

## Ranked shortlist (best 4)

1. **Imagined realization audit (Ho–Kalman on imagination).** The strongest theory and the most WM-specific candidate. It reads the model's imagined physics as a coordinate-free input–output object, which addresses the identifiability problem the guide itself raises for probes, and it gives an imagined order, poles and cross-axis false levers. Exact checks pass on the spring-ball, including a planted 5-D model with hidden junk modes whose HSVs match the truth exactly. There is a published deviation bound (Oymak–Ozay via 2503.16331). The PushBall pilot already produced two findings: a 15–21% first-step push deficit plus a small delay mode, and an x/y response anisotropy (second Hankel SV 0.77–0.82 vs 1.0) that no current tool in the guide reports. Nearest prior (2609.32512) measures pulse gains but not realization, order or poles.
2. **Innovation-orthogonality audit.** The best simulator-free method. It rests on a general theorem (Bayes-optimal innovations are orthogonal to every function of the past, for nonlinear and non-Gaussian systems), so a held-out R² > 0 is a certificate of sub-optimality and names the information the model leaves unused. It runs on logged real data in seconds. Pilot: oracle R² ≈ 0, trained models 0.08–0.11, mostly from past innovations and observed velocity. A planted 0.8 action lesion lights up the action cross-correlation (0.001–0.03 → 0.15–0.17). It belongs in the "Auditing without a simulator" chapter, and it complements surprise decomposition by testing whether surprise is predictable, where the existing tool tests whether it is readable.
3. **Imagined frequency response with the excitation-coverage prediction.** A time-scale-resolved belief diff with a theory that predicts *where* the model will be wrong (low input spectrum, Ljung's bias distribution). Pilot: imagination is linear (ratio 0.96–1.06); the model over-responds 15–42% at mid frequencies with about one step of extra phase delay; and gain at high, unexcited frequencies spreads across seeds from 0.34 to 1.29, exactly where training actions carry ~0.3% of DC power. It reconciles "pushes too weak" (first step) with "too strong" (a few steps), which single-number Jacobians hide. A cheap retrain with white-noise actions gives a decisive test of the prediction.
4. **Free–forced pole consistency.** A simulator-free self-consistency test derived from realization theory: in a locally LTI world the coasting pole and the push-response pole must coincide. Pilot: the PushBall model carries two frictions (forced μ 1.24–1.54 vs free 1.06–1.23 in range; 1.95–2.18 vs 1.25–1.41 held-out at true 3.0). The action pathway partly tracks the regime and the autonomous pathway does not, a new, falsifiable mechanistic finding. It is ranked fourth because it is partly a corollary of #1 plus the existing belief diff, and its first-order fit needs replacing by order-2 Ho–Kalman.

Honourable mention: **implied-gain identification (inverse Riccati)**. It is theoretically clean and the LG checks pass, but interpreting it on PushBall needs an exact Bayes reference (a Gaussian-sum filter over μ), which is not built yet. **Balanced empirical-Gramian subspace** is promising as a *target-selection* tool for DAS and edits, but its prior work is closest (static/DNN Gramians) and it has not been piloted on PushBall.

## To do before any of these enters the guide
- Rewrite the inline pilots (FRF, innovation, gain) as `paper_v4/tools/` scripts; bootstrap intervals over starts × seeds; held-out split for all.
- Candidate 1: check whether the x/y anisotropy comes from the x-band occluder (rerun with starts far from the band, or compare models trained without an occluder if available).
- Candidate 3: retrain one seed with white-noise actions (flat Φ_a) to test the coverage prediction.
- Candidate 5: build the Gaussian-sum Bayes filter over a μ grid for PushBall (exact away from walls); it would also give an exact innovation reference for Candidate 2.
- Verify the Ljung (1999) frequency-domain bias formula's chapter and section before citing, and read Lall et al. (2002) and Oymak & Ozay (2021) in primary form.
