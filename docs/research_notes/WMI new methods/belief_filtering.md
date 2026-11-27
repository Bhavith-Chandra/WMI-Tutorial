# Track 2: belief states, filtering, POMDP and information theory — new world-model-native methods

Status legend: **VERIFIED-LG** = checked in closed form (or exact long simulation) on the spring-ball linear-Gaussian oracle; **VERIFIED-PB** = run on the three PushBall GRU seeds against a near-exact Bayes filter; **PROPOSED** = defined, not yet run where it matters; **UNVERIFIED** = claim from memory / not read.

Code written for this track (all runnable, CPU, outputs in `/home/claude/experiments/out/`):
- `/home/claude/experiments/code/belief_smc.py` — Bayes filter for PushBall: resample-move SMC over the static unknowns θ=(x0,y0,u0,w0,μ) (dynamics are noise-free given θ and the logged actions, so the posterior over s_t is the pushforward of p(θ|o≤t)); random-walk Metropolis moves target p(θ|o≤t) exactly (trajectory recomputed from t=0), occlusion treated as informative (x in band iff masked). Output `belief_smc_test.npz` (posterior mean/var, one-step predictive mean, PIT). 600 test episodes, 1000 particles, 3 moves/step: 1611 s on 2 cores.
- `/home/claude/experiments/code/belief_lg.py` — closed-form spring-ball checks (stationary covariance of the joint system [s, Kalman mean, model state]; screening-off by 2×10^5-step simulation). Output `belief_lg.json`.
- `/home/claude/experiments/code/belief_pushball.py` — audits A–D on the GRU models, 3 seeds, trained + untrained twin. Output `belief_pushball.json`.
- (an earlier Liu–West particle filter, `belief_pf.py`, collapsed at wall contacts and is superseded; do not use.)

**Bayes-filter quality (needed before anything else is believed).** On all 600 test episodes the SMC belief has 90%-interval coverage 0.866–0.880 and 50% coverage 0.466–0.480 (nominal 0.90 / 0.50), but posterior-var/MSE 0.01–0.34: a minority of episodes fail (particle collapse, mostly occluded starts and wall contacts). A truth-free flag (filter's own one-step predictive residual > 6σ on any visible step, t ≥ 8) marks 50/600 episodes (41 of the 50 truly bad ones). On the 550 unflagged episodes: coverage 0.891–0.908 (90%), var/MSE 0.83–1.13, Bayes R² (x,y,u,w,μ) = 1.0000, 0.9999, 0.991, 0.992, 0.990. All PushBall numbers below use these 550 episodes (275 fit / 275 score, t ≥ 8). Caveat: the flag may remove the hardest episodes (occluded starts), so ceilings are slightly optimistic.

## 0. What the paper already has (do not re-propose)
Probe ceiling vs Kalman (Prop. probe-ceiling, linear case only); filtering–imagination gap (transfer vs refit, horizon ceiling); surprise decomposition (|g(z_t) − g(ẑ_t)| per variable + rank correlation with error); belief diff; metamorphic tests; controllability Gramian; latent causal graph; cross-seed agreement; Kwon et al. posterior/prior obstacle probe is cited. The methods below are chosen to be *different in kind*: they compare the model to the **Bayes-optimal observer of the same world**, which LLM interpretability never has (no generative model of text with a computable posterior), while a world-model testbed has a simulator and a declared prior.

## 1. Literature digest (what each gives us)
- Shai et al. 2405.15943 (FULL): affine regression of activations onto the **exact** HMM belief (mixed-state presentation); pairwise-distance RSA (belief R² 0.95 vs next-token 0.31 for RRXOR); shuffle control. Discrete HMMs only, no decomposition of a probe-of-truth into "world's fault" vs "model's fault", no untrained twin. Our Method 1 is the continuous, simulator-based, per-variable generalisation with an exact identity.
- Lambrechts et al. 2208.03520 (PARTIAL): MINE between DRQN hidden state and PF belief (Deep Sets over particles); MI rises with return; MI with irrelevant variables falls. MI lower bounds, no per-variable nats against a ceiling, no causal or update tests.
- Markovian Circuit Tracing 2605.20824: untrained-transformer control already recovers easy-regime HMM transitions (0.120 vs 0.114 KL) → twin control is mandatory for every belief test (our data agree, below).
- Bayes-filtered transformer PMC 2607.17060: black-box rollouts read the implicit posterior; posterior-mean comparisons cannot separate posteriors with equal means → motivates our variance/coverage tests (Method 4) not only means.
- Neural filtering benchmark 2601.21266, transformers-as-state-estimators 2410.16546, stochastic volatility 2607.25459: compare outputs/MSPD to EKF/UKF/PF or probe a latent variable, but never measure what fraction of the Bayes-available information the latent holds, how its update gain compares to the optimal gain, or residual orthogonality.
- Predictive fibers 2609.23366: formal predictive quotient (states with identical conditional futures); PAC audits of separation. Theory for Method 5 (screening-off); their audits need resettable simulators.
- Right Ranking, Wrong Scale 2611.02699: ensemble spread ranks error (Spearman 0.90) but 1σ coverage 4.6% at h=100; σ grows 1.59× while error grows 13.3×. Closest prior work to Method 4, but with no oracle predictive distribution — they cannot separate "uncertainty too small" from "world unpredictable"; we can.
- KAFFEE / DPC gap 2605.31547: G_tan = Spearman between surrogate and true local variance growth; filtered-innovation NLL. Supports Method 3's use of innovations; their tests are on training objectives, not audits of a trained world model's beliefs.
- Baur et al. 2611.34830: RSSM GRU update attenuates single-frame perturbations (gate g≈0.25). Mechanistic cousin of our gain audit (Method 2) — they measure attenuation of a perturbation, we measure update size against the optimal gain.
- Biased Dreams 2604.25416 (in ledger): RSSM OOD uncertainty decays to ID levels. Posterior–prior epistemic gap 2611.14955 (FULL): no refit; single seed.
- Reading the Room 2608.21582 (in ledger, FULL): linear "confusion" direction in DreamerV3 h_t (AUROC 0.72). Our Method 3 gives the oracle for "confusion": excess innovation variance relative to the Bayes innovation.
- Vakalis 2607.06640: reachability / admission / assignment; scalar value target admits R² 0.10 of a 4-dim closure. Consistent with our finding that a latent can omit Bayes-available variables (μ).
- Classical, not read here (UNVERIFIED citations to check): Mehra 1970 innovation whiteness test for Kalman filter optimality; Bar-Shalom et al. NEES/NIS consistency tests; Kailath innovations approach; Littman–Sutton–Singh 2001 PSRs; Ganguli–Huh–Sompolinsky 2008 Fisher memory curve; Ferns–Panangaden–Precup 2004 bisimulation metrics.

## 2. Methods

### Method 1 — Belief sufficiency against the Bayes ceiling ("belief-optimality gap"), in R² and nats  [VERIFIED-LG, VERIFIED-PB]
**Question LLM interp cannot answer.** When a probe of variable v scores 0.13, is that because the observations do not determine v (the world's fault) or because the model threw the information away (the model's fault)? Only a system with a computable posterior p(s_t | o≤t, a<t) can split the two; world-model testbeds have one (simulator + episode prior).

**Definition.** Let m_t = E[v_t | history] (Bayes filter), z_t any history-measurable latent (deterministic h_t, or a posterior sample of a stochastic latent). Bayes ceiling R²_B = 1 − E[Var(v|hist)]/Var(v). Belief sufficiency S = R²(m | z) for the declared probe class (linear by default; kNN for a nonparametric check). Information fraction ι = I_G(v; ẑ)/I_G(v; hist) with I_G = −½ log(1−R²) (Gaussian-equivalent nats).

**Provable property (exact, any world, not only linear-Gaussian).** For any probe class closed under affine maps and any history-measurable z: R²(v|z) = R²_B − (1 − S)·Var(m)/Var(v). Proof: v − m is orthogonal (in L²) to every function of the history, so Cov(v − m, z) = 0; the best linear predictor of v from z equals that of m from z, and MSE(v|z) = E[Var(v|hist)] + MSE(m|z). Corollaries: S = 1 iff the model holds the Bayes estimate of v (linearly); for linear-Gaussian, S = 1 for both coordinates iff the model state contains the Kalman mean (this is the paper's Prop. probe-ceiling, now generalised and made quantitative).

**Algorithm.** (i) Run an exact or asymptotically exact Bayes filter on held-out episodes with the true simulator and the training prior (SMC resample-move over static unknowns when dynamics are deterministic; standard PF otherwise; Kalman when linear). (ii) Check the filter: PIT/coverage of the true state, var/MSE ≈ 1; drop episodes flagged by a truth-free check. (iii) Fit probes z → m and z → v on half the episodes, score on the other half; report S, R²_B, ι per variable and per regime (visible/occluded). (iv) Repeat for the untrained twin and an observation window. (v) Nonparametric check: kNN regression in whitened latent space (merge index; compare to kNN on the Bayes belief itself, which gives the estimator's own ceiling).

**Cost.** Bayes filter dominates: O(N·K·T²) simulator steps for resample-move SMC (here 1611 s / 600 episodes); probes seconds.

**Verification (a) spring-ball, closed form** (`belief_lg.json`): Bayes R² (pos, vel) = 0.9951, 0.7968 (2.66, 0.80 nats). The identity holds to all printed digits for every model. Exact Kalman: S = (1, 1). Gain ×0.3: S = (0.986, 0.812), ι = (0.75, 0.65). Assumes 100× obs noise: S = (0.977, 0.622), ι = (0.68, 0.43). 2-observation window: S_vel = 0.499. Random leaky RNN d=8: S = (1.000, 0.999) — the untrained network is Bayes-sufficient, so S without a twin is not evidence of learning. Wrong friction (μ̂=2) Kalman: S = (1.000, 0.9997) — **a sufficient state can still be a wrong world model** (Method 3 separates these). Nats are more discriminating than R² near the ceiling: gain ×0.3 loses only 0.014 position R² but 25% of the information.

**Verification (b) PushBall** (3 seeds, mean ± sd, 550 episodes):

| | x | y | u | w | μ |
|---|---|---|---|---|---|
| Bayes ceiling R²_B | 1.0000 | 0.9999 | 0.991 | 0.992 | **0.990** |
| trained S = R²(m\|h) | 1.000 | 0.999 | 0.875±0.005 | 0.869±0.007 | **0.130±0.010** |
| trained S, kNN (ceiling of kNN on Bayes belief) | 0.995 (0.951) | 0.991 (0.953) | 0.822 (0.919) | 0.799 (0.917) | 0.089 (0.925) |
| untrained twin S | 0.998 | 0.966 | 0.612 | 0.462 | 0.033 |
| trained info fraction ι | 0.74 | 0.69 | 0.43 | 0.41 | **0.030** |
| decomposition-predicted R²(v\|h) vs measured | 1.000/1.000 | .999/.999 | .867/.863 | .863/.864 | .131/.130 |

Main finding: the paper's friction probe (R² 0.145) is **not** a sign that friction is hard to infer: a Bayes observer of the same observations reads friction at R² 0.990; the model keeps about 3% of the available information (in Gaussian nats), and the kNN index (0.09) shows it is not hidden nonlinearly. Velocity: 0.87 against a ceiling of 0.99 (43% of the information). Under occlusion, position sufficiency drops to 0.79 (twin 0.47). The identity is confirmed empirically in a nonlinear, occluded world.

**Planted controls.** Positive (S must be 1): exact Kalman, wide random RNN (both exact). Negative (S < 1, known value): misspecified gain, short window (exact). PushBall: untrained twin (lower), Bayes belief itself (kNN ceiling). Still to add: a PushBall model trained with an auxiliary friction head (S_μ should approach 0.99) as a positive control on a learned model.

**Nearest prior work and difference.** Shai et al. regress onto the exact HMM belief; Lambrechts et al. estimate MI with a PF belief. New here: the exact decomposition identity (probe-of-truth = ceiling − model shortfall), per-variable nats against the ceiling, continuous physical state with an asymptotically exact SMC filter, twin control, regime split.

**Failure risks.** Needs a simulator and the training prior (no use for real video without a simulator; Section 11 of the paper should say so). Bayes filter can fail silently. Must be checked by coverage (it did fail in 8% of episodes here). Nats under the Gaussian assumption are unreliable at R² near 1 (x shows ι = 0.74 at R² 1.000). Linear S is a lower bound on information, which is why the kNN check is needed.

### Method 2 — Gain calibration audit: does the model update by the right amount?  [VERIFIED-LG, VERIFIED-PB]
**Question.** When an observation arrives, each belief moves. Is the move too large (chasing noise), too small (ignoring evidence) or right, *given how wrong the model's own prediction was*? The paper's surprise decomposition measures how much beliefs move. This method says whether they move by the right amount. It is a property of a filter, so it has no counterpart for feedforward LLM features.

**Definition.** Prior readout ŝ_t = g(ẑ_t) with ẑ_t = T(z_{t−1}, a_{t−1}); posterior readout g(z_t); innovation e_t = o_t − D(ẑ_t). Model gain K_M: regression of g_j(z_t) − g_j(ẑ_t) on e_t. **Oracle gain for the model's own prior** K*: regression of s_{t,j} − g_j(ẑ_t) on e_t (needs only true states). Bayes gain K_B: regression of (posterior mean − predictive mean) on the Bayes innovation. Gain ratio ρ_j = K_M,j / K*_j. For multiplicative parameters (friction) regress on e ⊙ predicted velocity.

**Provable property.** K* is the best linear correction of the model's own prior error, so the linear-update posterior MSE is minimised iff K_M = K*. In linear-Gaussian worlds the exact Kalman filter has K_M = K* = K (ratio 1); any other gain is suboptimal for its own prior.

**Algorithm.** Fit one probe on encoded and imagined states together (as in surprise decomposition). On visible steps compute e, ΔM, ΔO, then the three regressions; report coefficients, ρ, and R² of the linear gain model; split by event (first visible after occlusion, wall contact).

**Cost.** One filter pass plus three regressions; trivial.

**Verification (a) spring-ball (closed form).** Exact Kalman: K = (0.609, 2.757) = K* (ratio 1.000, 1.000). Gain ×0.3: ratio (0.22, 0.44): the audit sees under-reaction. Gain ×3: ratio (1.27, 2.00): over-reaction. Assumes 100× noise: (0.21, 0.11). Wrong friction: (0.93, 0.88).

**Verification (b) PushBall** (3 seeds; per unit position innovation):
- position: K_M = 0.80±0.02, K* = 0.79±0.01 → ratio ≈ 1.01: given its prior, the position update is optimally weighted; the Bayes filter's gain is 0.19 because its prior is far better.
- velocity: K_M = 5.6±0.3, K* = 4.4±0.2 → ratio ≈ 1.27: the model over-corrects velocity by about a quarter (Bayes gain 0.52). After an occlusion, K_M = 3.2±0.3 against a Bayes gain of 0.86.
- friction (on e·û): K_M = −1.4±0.6 (R² of gain model 0.007), K* = −20.2±0.5 → ratio ≈ 0.07: the model's friction belief responds to evidence about 14× too weakly. This mechanistically explains Method 1's μ finding and the paper's "friction moves at every step but uncorrelated with its error".

**Planted controls.** LG exact (ratio 1), ×0.3 / ×3 gains (known ratios). On PushBall the Bayes filter gives an independent reference. Planned: a GRU with a gain perturbation (scale the encoder input) to check the audit recovers a planted ratio.

**Nearest prior work.** KalmanNet-style learned gains (not interpretability); Baur et al. 2611.34830 measure attenuation of perturbations; the paper's surprise decomposition (magnitude only). New here: the gain relative to the oracle for the model's own prior, which needs no Bayes filter, only true states.

**Failure risks.** Linear gain model is a first-order description (μ gain R² is only 0.10 even for the Bayes filter); readout probe errors enter both ΔM and K*; regressing on a noisy innovation attenuates coefficients similarly for K_M and K* (same regressor), so the ratio is more robust than either coefficient.

### Method 3 — Innovation audit: excess prediction error vs the Bayes innovation, and knowledge vs use  [VERIFIED-LG; VERIFIED-PB (oracle version); label-free version NEGATIVE on PushBall]
**Question.** How much of the model's surprise is the world's irreducible randomness, and how much is the model's own failure? And does the model *have* the information but *misuse* it (an ELK-style gap between latent knowledge and the model's own output)?

**Definition.** Own residual r_t = o_t − D(ẑ_t); Bayes innovation e_t = o_t − E[o_t | hist]. Excess ratio X = Var(r)/Var(e). Knowledge-vs-use: compare r_own with r_refit = o_t − best readout of ẑ_t (refit on data); refit residual measures what the latent knows, own residual measures what the model does with it. Label-free variant: R² of predicting r_t from the observable past (window, own latent).

**Provable property.** Bayes innovations are martingale differences: Cov(e_t, f(hist_{t−1})) = 0 for every f (orthogonality principle). For any predictor: Var(r) = Var(e) + E‖ô_Bayes − ô_model‖², so X − 1 is exactly the model's excess mean-square prediction error in units of the irreducible error. X = 1 iff the model's one-step predictions equal the Bayes predictions (a.s.).

**Verification (a) spring-ball (closed form).** Exact Kalman: excess 0 (own and refit). Gain ×0.3: residual 58% predictable (own) / 51% (refit). **Wrong friction: refit 0.07% vs own 4.2%**. The latent holds the information (S ≈ 1, Method 1) but the model's own transition misuses it; this is the knowledge-vs-use gap, measured exactly. Assumes 100× noise: 78% / 65%.

**Verification (b) PushBall.** X = 4.25±0.02 (x) and 4.42±0.09 (y) on visible steps; on the first visible step after an occlusion X = 11.0 / 15.9 (model RMSE 0.021/0.028 vs Bayes 0.006/0.007). Label-free variant: residual predictability from the past 8 steps is R² ≈ 0.00 (ridge, −0.002 to 0.002; MLP −0.003/−0.010) and from the model's own previous latent ≤ 0.007. The model's excess error is invisible to generic regressors of the past, even though theory says it is a function of the past. **Lesson: detecting a filter's suboptimality without a simulator needs a better filter;** generic orthogonality tests have no power here. Positive control: Bayes innovations are unpredictable (R² ≤ 0, as required).

**Nearest prior work.** Mehra-style whiteness and NIS tests for Kalman filters (UNVERIFIED citations); KAFFEE uses innovation likelihoods for training; Reading the Room's confusion direction. New: an oracle-referenced excess ratio by event for learned world models, and the own-vs-refit split as a knowledge-vs-use test.

**Failure risks.** Needs a Bayes filter for the decisive version; the label-free version can pass a bad model (as here), so it may only be used to reject, never to certify.

### Method 4 — Imagination calibration curve and uncertainty provenance (stochastic priors)  [VERIFIED-LG; PROPOSED for learned models — PushBall models are deterministic]
**Question.** Does the spread of the model's imagined futures match how uncertain the future really is, horizon by horizon? And is imagined uncertainty about *now* (the belief) or about *the world's randomness* (process noise)? Only a model that imagines has this property.

**Definition.** For horizon k: coverage C(k) of the nominal 90% interval of the model's imagined predictive distribution (from prior samples) for the true future; variance ratio V(k) = Σ̂_k / E_k against the true error covariance of the model's own imagined mean; provenance share π(k) = (part of Σ̂_k from propagating the current belief) / Σ̂_k (law of total variance: sample several posterior z_t vs several prior-noise paths from a fixed z_t).

**Provable property.** For Gaussian predictive marginals C(k) = 2Φ(1.645·√V(k)) − 1, so C ≡ 0.90 for all k iff V ≡ 1. Misspecified process noise shifts V by a roughly constant factor; misspecified dynamics make V fall with k because bias accumulates. The two errors have different curve shapes.

**Verification (a) spring-ball (closed form).** Exact: C = 0.90 at every k; π = 0.84 (k=1), 0.37 (5), 0.17 (10), 0.002 (30): uncertainty migrates from "not knowing now" to "the world is random". Q×0.25: C = 0.73, 0.63, 0.61, 0.59 (k=1,5,10,30). Q×4: 0.97, 0.995, 0.998, 0.999. Wrong friction with correct Q: 0.87, 0.80, 0.75, 0.73. That is calibrated early and degrading with horizon, which is the dynamics-misspecification signature.

**Verification (b).** Not possible on the PushBall GRUs (no stochastic latent). Required: train a stochastic-latent variant (RSSM posterior/prior) on PushBall and use the SMC filter's k-step predictive distribution (propagate θ-particles) as the oracle. **Status PROPOSED until that exists.**

**Nearest prior work.** Right Ranking, Wrong Scale 2611.02699 (coverage vs horizon on RWM-U; no oracle), KAFFEE G_tan 2605.31547 (variance-growth correlation), Biased Dreams. New: an oracle predictive distribution, the curve-shape diagnosis of noise vs dynamics misspecification, and provenance by total variance.

**Failure risks.** Interval coverage of a multimodal predictive needs PIT rather than Gaussian intervals; with a deterministic model the method does not apply.

### Method 5 — Screening-off (latent sufficiency) test: does the latent make the past redundant?  [VERIFIED-LG; weak power on PushBall]
**Definition.** ΔR²_k = R²(future_{t+k} | z_t, future actions, past window) − R²(future_{t+k} | z_t, future actions); the target can be future observations, so no labels are needed. Property: the Bayes belief is a sufficient statistic, so ΔR² = 0 for every k and every readout class; ΔR² > 0 proves insufficiency.
**LG (2×10^5-step simulation, 8-obs window).** Kalman ΔR² ≈ 0 (≤1e-4); 2-obs window: Δvel = 0.32 (k=1); gain ×0.3: Δvel = 0.12 (k=1), Δpos = 0.066 (k=8); random RNN d=2: Δvel = 0.25.
**PushBall.** Ridge ΔR² ≤ 0.022 for every variable/horizon. MLP readout at k=8 finds Δμ = +0.063±0.005 (h + window still only reaches R² 0.04 for future μ, against 0.98 from the Bayes belief), and the Bayes-belief control gives Δμ = −0.008. The test detects friction insufficiency, but the effect it can resolve is roughly 15× smaller than the true gap. MLP deltas for u,w are negative (−0.03 to −0.26), which is estimator noise. **Use only as a label-free rejection test.** Theory: predictive fibers 2609.23366, PSRs (UNVERIFIED citation).

### Method 6 — Merge index (bisimulation-style; nonparametric belief sufficiency)  [VERIFIED-PB as robustness check inside Method 1]
Variance of the Bayes belief left inside k-nearest-neighbour cells of the whitened latent: S_kNN = 1 − E[Var(m | kNN(z))]/Var(m). It says which belief distinctions the latent merges, with no linear-readout assumption. PushBall: μ 0.089 (ceiling 0.925), u 0.82, w 0.80. Merging of friction is confirmed nonparametrically. A "split" index (latent distance between histories with near-identical Bayes beliefs) was not run.

## 3. Ranked shortlist (best 4)
1. **Belief sufficiency against the Bayes ceiling (Method 1).** It is the cleanest world-model-native idea here. A world model's testbed has a computable posterior, so every probe score can be split exactly into "the world does not determine it" and "the model discarded it", via an identity that holds in any world (verified exactly in LG and to 0.004 in PushBall). It also changes a headline reading in the paper: PushBall friction is inferable at R² 0.990 by the Bayes observer, so the model's 0.13 is a 97% information loss, not a hard variable. Cost is one Bayes filter run; risk is filter failure, which the coverage check catches.
2. **Gain calibration audit (Method 2).** It turns the existing surprise decomposition into a test with a right answer. The oracle gain for the model's own prior needs only true states, not a Bayes filter. Exact in LG (ratio 1 iff the Kalman filter; ×0.3 and ×3 detected). On PushBall it gives a crisp mechanistic story: position update optimally weighted (ratio 1.01), velocity over-corrected (1.27), friction under-reacting about 14× (0.07), which explains Method 1's finding. Cheap and simple to implement.
3. **Innovation audit with knowledge-vs-use split (Method 3).** It puts surprise in units of the world's irreducible randomness (PushBall: 4.3× overall, 11–16× after occlusion). In LG it exactly separates "the latent knows" from "the model uses" (wrong friction: refit 0.07% vs own 4.2%), an ELK-style test with ground truth. It also gives an honest negative result worth publishing as a pitfall: the label-free whiteness version has no power on PushBall (R² ≈ 0), so orthogonality tests without a simulator can reject but never certify.
4. **Imagination calibration curve and uncertainty provenance (Method 4).** This is the only one of the four that is about imagination itself. Closed form in LG shows distinct shapes for noise misspecification (flat offset: 0.73→0.59 for Q×0.25) and dynamics misspecification (calibrated early, decaying: 0.87→0.73), plus where imagined uncertainty comes from (84% belief-now at k=1, under 1% by k=30). It improves on the nearest prior work (RWM-U coverage) by supplying the oracle predictive. It is ranked 4th only because it cannot be run on the deterministic PushBall models: it needs a stochastic-latent PushBall model, about one day of work.
Runner-up: screening-off test (Method 5). Exact in LG, but in PushBall it detects only a sliver of the friction gap.

## 4. Facts for the main session / paper (all from this track's runs)
- PushBall Bayes ceilings (550 episodes, SMC): R² x 1.0000, y 0.9999, u 0.991, w 0.992, μ 0.990.
- Model belief sufficiency: u 0.875, w 0.869, μ 0.130 (twin 0.61, 0.46, 0.03); info fraction μ 0.030.
- Gain ratios: x 1.01, u 1.27, μ ≈ 0.07; Bayes gains x 0.19, u 0.52.
- Excess innovation ratio 4.25/4.42 (visible), 11.0/15.9 (first visible after occlusion).
- The existing s4 text "friction ... never gets right" is consistent with this, but the Prop. probe-ceiling discussion could add the general identity and the PushBall ceiling.
- Nothing here is in the paper yet; all PushBall statements depend on the SMC filter's validity (coverage 0.89–0.91 on unflagged episodes).

## 5. Open items / not done
- Positive control on a learned model (GRU with auxiliary friction head) for Methods 1–2.
- Stochastic-latent PushBall model for Method 4.
- Split index for Method 6; held-out μ regime (SMC script supports `heldout`, not run).
- Classical citations (Mehra 1970; Bar-Shalom NEES/NIS; Littman 2001; Ganguli 2008; Ferns 2004) not read in this session: mark as to-verify before citing.
