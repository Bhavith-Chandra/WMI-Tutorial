# Track 3: symmetry, conservation laws, physics and causal structure of learned world models

Thread date: 2026-11-27. Scope: new interpretability methods that use what only world models have: an imagined
dynamics you can run, an action channel that works as a do-operator, and a hidden-state belief that must
carry exogenous physical parameters. Every method below is checked against testbeds with known answers.

Status tags: **[piloted]** = I ran code on the testbeds this session (numbers below come from the JSON outputs
listed). **[exact]** = closed-form spring-ball check. **[proposed]** = design only, nothing run. Literature
claims are from primary PDF text read via alphaXiv (rows in `read.md`, tag `symmetry_physics_causal.md`),
except where marked [ledger], meaning taken from another agent's ledger row.

Pilot code and outputs (all new this session, nothing in the paper changed):
- `/home/claude/experiments/code/track3_spring.py` -> `out/track3_spring.json` (M1, M2, M3 exact)
- `/home/claude/experiments/code/track3_spring_voe.py` -> `out/track3_spring_voe.json` (M4 exact)
- `/home/claude/experiments/code/track3_pushball.py` -> `out/track3_pushball.json` (M1 charge, M2 Lie, M3 spectral; seeds 0-2, trained + untrained)
- `/home/claude/experiments/code/track3_check_stop.py` (stdout only: horizon-resolved dissipation, M1)
- `/home/claude/experiments/code/track3_abduction.py` -> `out/track3_abduction.json` (M5, LG exact + PushBall)

What is already in the guide (so it is not "new" here): probes, DAS, joint edits, belief diff (friction fit to
no-push imagination), metamorphic tests with *hypothesised* relations (mirror, translation, composition,
action-null), controllability Gramian, one-step latent causal graph, cross-seed disagreement, action
counterfactual ratio/correlation (pooled over states).

---

## Ranked shortlist (best 4)

1. **Imagined conservation and dissipation audit (M1).** It asks something no LLM tool can ask: which
   quantities does the model's imagined world conserve, and at what rate does it dissipate the rest,
   compared with the world? It has a clean theorem (first integrals transport under conjugacy, so invariant
   counts and invariant functions are gauge-free; quadratic case is an exact null space, verified in a random
   latent gauge). It also gave the most interesting new pilot finding of the thread. The PushBall models
   dissipate speed at roughly the right rate for about 10 imagined steps (per-step speed ratio 0.89-0.93 vs
   true 0.863). After about 20 steps they **stop dissipating** (ratio 1.00-1.03 in all three seeds), so
   imagined momentum becomes a false conserved quantity. The 40-step belief diff in the guide averages over
   this change and hides it. Cost is minutes. Nearest prior: Bao 2608.23526 [ledger] probes a known energy in
   DreamerV3 (supervised, one quantity). LatentLieODE 2610.35967 trains a new model to have invariants.
   AI Poincaré and NGCG work on data, not on a trained model's imagination.
2. **Abduction (rung-3) audit (M5).** It asks whether the model's state carries the exogenous variables
   needed for *unit-level* counterfactuals ("this table, this push"), not just average action effects. The
   2026 counterfactual-world-model theory (Balestriero, LeCun & Varaku 2611.24778) shows that the gap between
   individual and conditional-average effects is exactly what factual training cannot identify, so this gap is
   the right audit target. The score is exact on the linear-Gaussian oracle (1 for a model that abducts
   friction, 0.75 for half, about 0 for a fixed-mean friction, negative for a biased one). It is decisive on
   PushBall: the true 8-step push contrast is entirely friction-driven (corr -0.997 with μ). The models get the
   average right (gain 0.86-0.93) but their unit-level contrast correlates only 0.08-0.12 with the truth, so
   they are rung-2 competent and rung-3 incompetent. This is unique to action-conditioned world models.
3. **Action-explained violation of expectation (M4).** It turns VoE into a calibrated test by pairing each
   impossible event with a *lawful twin* that has the same observations but is explained by the logged action.
   That control exists only when a model has an action channel. Surprise is scored against an ideal observer.
   It answers the confound the 2026 VoE critiques raise (2611.01815 [ledger]; localized VoE 2611.18979: global
   and local verdicts disagree on 28.7% of pairs): is the model surprised by *physics* or by *novelty*? Exact
   oracle: a correct model has zero surprise on the lawful twin. With action gain 0.86, specificity is 0.84.
   An action-ignoring model is *more* surprised by the lawful twin than by the violation (specificity -0.11).
   The PushBall demo is designed but not run.
4. **Lie audit of the learned transition (M2).** It discovers the symmetry algebra of the model's dynamics,
   with the action transforming jointly, instead of testing hand-picked symmetries. A symmetry the world has
   but the model lacks is a broken law. A symmetry the model has but the world lacks means the model ignores a
   variable. The Lie-derivative residual is linear in the generator coefficients, so discovery is an SVD
   (global, no GAN). Pilot: trained PushBall models are approximately Aff(2)-equivariant, with relative
   residual 0.08-0.23 per generator versus about 1.0 for the untrained twin. Seed 1 breaks x-translation (0.45,
   the axis of the occluder). It ranks fourth because the pilot shows only graded, approximate symmetry, and
   two pitfalls (dead latent dimensions inflate the algebra; constant-output models fake symmetries) need the
   fixes described below.

Honourable mention: **spectral (probe-free) belief diff (M3)**. It is exact on the oracle, but on PushBall it
overlaps the existing belief diff and its per-episode estimates are unreliable (details below).

---

## M1. Imagined conservation and dissipation audit ("Noether audit") [exact + piloted]

**Question (LLM interp cannot ask it).** Which functions of the state does the model's *imagined* dynamics
keep constant? Which does it dissipate, at what rate, and how much do pushes inject? Do these match the
world's conservation and balance laws? An LLM has no imagined phase space to integrate.

**Formal definition.** Let F̂(z) = T_θ(z, a=0) be the autonomous imagined map (or a fixed action protocol).
A first integral is C: Z → R with C(F̂(z)) = C(z) on the imagined support. Search a function class
{C_w = w·φ(z)} (features φ: whitened latent PCs and their quadratics, or decoded/probed physical quantities)
by the generalized eigenproblem

  min_w  E_traj Var_k[C_w(ẑ_k)] / Var_all[C_w]     (intra / total variance; NGCG-style),

with two gates from NGCG 2603.20474: a constancy gate and a **diversity gate** (C must vary across
trajectories, otherwise Lorenz-type false laws pass; without the gate NGCG got FDR 1.0 on Lorenz). For
non-conserved candidates, fit the **imagined balance law** per horizon k:

  log C(ẑ_{k+1}) − log C(ẑ_k) = −γ̂(k) + b̂·a_k,

so γ̂(k) is the model's dissipation rate and b̂ the action "charge injection". Compare (n_conserved, the
invariants themselves, γ̂(k), b̂) with the same quantities on simulator trajectories, or **on real coasting
data without a simulator**. This last option makes it a simulator-free audit.

Verdicts: **broken conservation** (the world conserves C, the model drifts), **false conservation** (the
model conserves something the world dissipates), and **rate error** (γ̂ ≠ γ).

**Provable properties.**
- *Transport under conjugacy.* If the imagined flow on the support is conjugate to the true flow,
  F̂ = φ∘F∘φ⁻¹ with φ a homeomorphism (the "faithful" case of Gonzalez Laiz & Schneider 2610.37588 [ledger]),
  then C is a first integral of F iff C∘φ⁻¹ is one of F̂. The number of functionally independent invariants
  is equal, the zero set of the variance-ratio objective is exactly the functions of the invariants, and with
  one invariant on connected level sets the recovered C is a monotone reparametrisation of the true one. This
  is why LatentLieODE calibrates monotonically (|ρ| ≥ 0.978 there) and why AI Poincaré needs "gauge fixing".
  Contrapositive: a mismatch in invariant count or form proves that no faithful readout exists, whatever the
  probe.
- *Linear-quadratic case (exact).* Conserved quadratic forms of ẑ' = Âz are null(M ↦ ÂᵀMÂ − M). In a gauge
  z = Ts, M_z = T⁻ᵀ M T⁻¹.
- *Noether link (linear symplectic).* The Hamiltonian generator G = ΩM in the commutant of A conserves its
  form iff det A = 1.

**Oracle verification [exact] (`out/track3_spring.json`).**
- The undamped spring (μ=0) has exactly one conserved quadratic. It is the shadow energy of the symplectic
  integrator, M ∝ [[1, −h/2], [−h/2, 1]] with h=0.1, not the naive energy. The method finds the
  integrator-correct invariant: smallest singular value 7.6e-18.
- In a random latent gauge the count is the same, and pulling the form back through T recovers M exactly
  (`gauge_pullback_matches: true`).
- The damped world (μ=1) has none. Best form changes 6.9% per step.
- Planted negatives/positives:
  - Model μ̂=0 on a damped world: the model has one conserved form. This is **false conservation**, detected.
  - Model μ̂=0.5 on an undamped world: the model has none. This is **broken conservation**, detected.
- Imagined drift rate of the true shadow energy is −0.0100, −0.0512, −0.1004 per step for μ̂ = 0.1, 0.5, 1.0
  (≈ −μ̂h), so the dissipation rate reads off the model's friction.
- Noether check: the Hamiltonian generator conserves its form with relative error 2.8e-17 at det A = 1, and
  0.10 (= μh) at det A = 0.9.

**PushBall pilot [piloted, 3 seeds] (`track3_check_stop.py`).**
- The true invariants of coasting, away from walls, are known: μ, heading, and the rest point
  x_∞ = x + (1−μh)u/μ per axis. The flow is 1-D in 5-D, so there are 4 first integrals.
- Horizon-resolved dissipation, as the median per-step speed ratio |v_{k+1}|/|v_k| on the 190 coast windows
  without wall contact:

  | k | 1 | 3 | 5 | 10 | 20 | 30 |
  |---|---|---|---|---|---|---|
  | world | 0.863 | 0.863 | 0.863 | 0.863 | 0.863 | 0.863 |
  | seed 0 | 0.927 | 0.894 | 0.890 | 0.918 | 1.015 | 1.000 |
  | seed 1 | 0.886 | 0.889 | 0.893 | 0.906 | 1.032 | 1.004 |
  | seed 2 | 0.964 | 0.860 | 0.874 | 0.943 | 1.027 | 0.999 |

- The models dissipate with an implied friction of about 1.1 for k ≤ 10. Past about k=20 they conserve speed
  (false momentum conservation): the imagined ball keeps 26-32% of its initial speed at k=39, where the world
  keeps 0.863³⁹ ≈ 0.3%.
- This plausibly ties to training: imagination spans are at most 16 steps (`train.py` SPAN_MAX=16) [Guessing
  about the cause].
- Consequence for the guide: a single 40-step friction fit mixes two regimes. My own estimators gave
  0.7-1.6 depending on the window. So the conservation view **adds** a finding: the imagined law is
  non-stationary in horizon.
- The fixed-coefficient linear "charge" test was inconclusive: the world's best pooled linear charge already
  has intra/total ratio 0.004 because positions dominate the variance, while the models' is 0.04-0.06. The
  diagnostic signal is the horizon-resolved rate γ̂(k), not the pooled ratio. Untrained twins: no charges
  (ratio 0.86-0.89).
- Planted positive for the charge estimator: a fixed-friction world gives an exact charge (ratio 0.0) and
  recovers μ from its coefficient (0.9000 and 1.2700).

**Algorithm.**
1. Generate imagined coast or fixed-protocol trajectories from encoded real states.
2. Domain-gate them (no contacts).
3. Generalized eigen-solve on a feature library, or a small MLP with restarts as in NGCG.
4. Apply the constancy and diversity gates.
5. Fit γ̂(k) and b̂ for the candidates that are not conserved.
6. Repeat on world (or real) trajectories.
7. Report the invariants, their count, γ̂(k), and matched pairs (monotone-calibrated R²).

**Cost.** One batch of rollouts plus d×d eigenproblems: seconds to minutes. An MLP invariant search needs
about 10 restarts of a small net.

**Controls.**
- Untrained twin.
- Fixed-friction world (planted exact charge).
- Damped vs undamped oracle.
- μ̂=0 model (planted false conservation).

**Nearest prior and difference.**
- Bao 2608.23526 [ledger]: supervised probe of a *known* energy in DreamerV3 pendulum, |ρ| 0.967-0.975,
  drifts in imagination.
- LatentLieODE 2610.35967: trains its own latent ODE with circle/speed priors.
- AI Poincaré 2011.04698 and NGCG 2603.20474: trajectories of real systems.
- HNN 1906.01563 [ledger]: imposes conservation and therefore fails on friction.
- What is new here: post hoc, on a given world model's imagination, hypothesis-free, against the world's full
  set of invariants *and* its dissipation, resolved by horizon, with a simulator-free variant.

**Failure risks.**
- In latent space every 1-D curve has d−1 trivial local invariants, so the count must be taken on the
  support's intrinsic dimension, or in readout/decoded features. Use the diversity gate.
- Variance ratios are scale-confounded when the dynamics converge (seen in the pilot). Use log-rate fits.
- Contacts break invariants: domain gates are mandatory.
- Stochastic latents need expected or median trajectories.

---

## M5. Abduction (rung-3) audit: unit-level counterfactual heterogeneity [exact + piloted]

**Question.** Has the model inferred the hidden, episode-specific causes (friction, mass, disturbance) that
make *this* unit's response to an action differ from the average? An LLM has no persistent exogenous physical
variable and no action do-operator to test this against.

**Definition.**
- For a matched state, let Δ = y_K(a') − y_K(a) be the true unit-level contrast: same state, same exogenous
  variables. In the world it comes from the simulator.
- Let Δ̂ be the model's contrast from the encoded state.
- Let Δ̄ be the population contrast: the best predictor of Δ from observables, excluding the exogenous
  variable. For PushBall away from walls this is the mean.
- Abduction score: **A = 1 − E(Δ̂−Δ)² / E(Δ̄−Δ)²**. A=1 means the model abducts. A≈0 means rung-2 only
  (average). A<0 means its unit-level variation is noise or bias.
- Report alongside it the gain E Δ̂ / E Δ (the rung-2 part) and corr(Δ̂, Δ) (the heterogeneity captured).
- A gain-calibrated A removes the average error.

**Provable property.**
- Balestriero, LeCun & Varaku (2611.24778, eq. 9-10) prove two things: any rule that ignores the realized
  disturbance has squared error at least tr Var(Δ | z), the ITE-CATE gap, and individual counterfactuals are
  not identified from factual data (an action-dependent gauge).
- So A measures exactly the part of rung-3 competence a world model can only get by *inferring* exogenous
  variables from history (filtering = abduction).
- Linear-Gaussian case with per-episode μ: an exact Kalman filter on the augmented state gives A → 1 as the
  posterior on μ concentrates. A fixed-μ̂ model has A = −(Δ(μ̂) − Δ̄)² / Var(Δ) ≤ 0.

**Oracle [exact] (`out/track3_abduction.json`).** μ ~ U(0.5, 2), push impulse, contrast read at K = 4, 8, 16:

| model | A |
|---|---|
| abducts μ | 1.000 |
| half-abducts | 0.750 (= 1 − 1/4) |
| fixed mean μ | −0.001 to −0.036 |
| fixed μ̂=0.9 | −0.49 to −0.63 |

**PushBall pilot [piloted, 3 seeds].** A +1 x-push at T0=24, no-wall windows (n=243 at K=4, n=150 at K=8).
- True contrast heterogeneity is friction-driven: corr(Δ, μ) = −0.9996 at K=4 and −0.997 at K=8. The
  coefficient of variation is 7% and 14%.
- Trained models:
  - gain 0.925/0.930/0.955 (K=4) and 0.867/0.856/0.929 (K=8). This is consistent with the guide's roughly 14%
    under-response.
  - corr_unit −0.02 to 0.02 (K=4) and 0.08-0.12 (K=8).
  - corr with μ 0.01/0.02/−0.01 (K=4) and −0.08/−0.10/−0.12 (K=8), against a true −0.997.
  - A = −9 to −11 (K=4) and −3.1 to −4.3 (K=8). The model's contrast varies across episodes, but not with
    friction.
- Untrained twins: gain about 0, A ≪ 0.
- Verdict: rung-2 competent, rung-3 absent. This matches the guide's "one friction" finding, but now on the
  quantity a planner uses in hindsight ("had I pushed harder, here").

**Algorithm.**
1. Pick matched starts.
2. For each start, use two or more action sequences drawn off-policy.
3. Compute simulator contrasts from the true state with the exogenous variables held fixed, and model
   contrasts from the encoded state.
4. Regress Δ on observables to get Δ̄; take an "oracle without abduction" baseline as in 2611.24778.
5. Compute A, the gain and corr_unit, by horizon and region.
6. Optional: add residual reuse, z_{t+1} + μ(z,a') − μ(z,a), as a second estimator. This tells you whether the
   observed outcome would repair the model's counterfactual. It should fail for friction, because friction
   scales velocity: this is the multiplicative-disturbance failure the paper names.

**Cost.** Two rollouts per start per action pair, a few seconds.

**Controls.** Planted LG models above, untrained twin, and a "μ-oracle" model (the simulator with fixed mean μ)
to anchor A=0.

**Nearest prior.**
- 2611.24778: an estimator plus theory. Not an audit of a given model's state, and not about exogenous
  parameters carried in memory.
- The guide's action-counterfactual ratio and correlation: pooled over states, so it mixes rung 2 and rung 3.
- Driving counterfactual gap 2608.11601 [ledger]: recovers 0.23-0.45 of the counterfactual signal, but without
  a decomposition.

**Failure risk.**
- When true heterogeneity is small (CV 7-14% here), A is dominated by model noise. Always report corr_unit and
  the gain as well.
- Needs the exogenous variable to be identifiable from history, or A=1 is unattainable. Compute the ideal
  filter's A as the ceiling: in the LG case, the Kalman filter on the augmented state.

---

## M4. Action-explained violation of expectation (ideal-observer-normalised, graded) [exact; PushBall proposed]

**Question.** Is the model surprised by *physically unexplained* change, or by any change? How close is it to
an ideal observer? The action channel creates the decisive control: a **lawful twin**, the identical observed
kinematic change produced by a logged push. A video model or an LLM has no such control.

**Definition.**
- Violation family V_ε: for example, an unexplained velocity jump of size ε, a teleport during occlusion, or
  a friction switch.
- Lawful twin L_ε: the same observation sequence, with the action log containing the push that causes it.
- Model surprise S: per-step latent or observation prediction error, or the model's own NLL / KL between
  prior and posterior, maximised as in Garrido et al.
- Report three things:
  - (i) the psychometric curve d'_model(ε) for V_ε against L_ε;
  - (ii) **efficiency** η = d'_model / d'_ideal, with the ideal observer being the Kalman filter on the true
    system (LG) or a particle filter with the true μ (PushBall);
  - (iii) **action specificity** 1 − S(L_ε)/S(V_ε).

**Provable properties.**
- Neyman-Pearson: no detector beats the likelihood-ratio test, so η ≤ 1 for detectors of a known violation
  shape (GLR detectability; approximately for learned surprise statistics).
- A model with correct dynamics and action gain has zero mean innovation on the lawful twin.
- A model with gain β has lawful-twin signature exactly (1−β) times the action-ignoring one (linearity).

**Oracle [exact] (`out/track3_spring_voe.json`).** Velocity jump δ=0.05, K=10 innovations, d' computed from
whitened innovations:

| model | d'_violation | d'_lawful | specificity |
|---|---|---|---|
| correct model | 0.235 | 0 | 1 |
| β = 0.86 | 0.235 | 0.0366 = 0.14 × 0.261 | 0.84 |
| β = 0, action-ignoring | 0.235 | 0.261 | −0.11 |

- The action-ignoring model is more surprised by the lawful twin than by the violation, because the logged
  push also moved position.
- Wrong friction (μ̂ = 0.5 / 2.0) gives a lawful-twin surprise of 0.044 / 0.089: it shows up as lawful
  surprise too.

**PushBall plan [proposed].**
- Violations:
  - (a) inertia: unexplained Δu at a visible step;
  - (b) permanence/continuity: ball displaced while behind the occluder band (0.45-0.55 in x);
  - (c) friction switch mid-episode.
- Lawful twins: the same states with the action log edited to a_t = Δu/h for (a).
- The ideal observer uses true dynamics plus observation noise 0.005.
- Prediction from existing results: specificity ≈ 0.86, from the 14% under-response. Permanence violations
  may be detected weakly, given the filtering-imagination gap.

**Cost.** Generation is cheap (simulator). Scoring is one filter pass per episode. Ideal observer: a closed-form
Kalman filter for LG, or a small particle filter.

**Nearest prior.**
- Garrido et al. 2502.11831 (pairwise VoE, context tuned per property).
- IntPhys 2 2506.09849 [ledger].
- Localized VoE 2611.18979.
- Latent-error confounds 2611.01815 [ledger]: impossible events can have lower error, and appearance changes
  move error.
- What is new: lawful twins via the action channel, normalisation to an ideal observer, graded ε instead of
  binary pairs.

**Failure risk.**
- Deterministic models without a likelihood need a surprise statistic. The prediction-error norm is
  confounded by state-dependent error; use matched twins only.
- Lawful twins require the action to be able to produce the event, so not every violation has a twin.

---

## M2. Lie audit: symmetry algebra of the learned transition, action-coupled [exact + piloted]

**Question.** Which continuous transformations of state *and action* leave the model's imagined dynamics
invariant? Do they form the world's symmetry algebra? A model-only symmetry signals an ignored variable: if
the model is invariant to editing friction, it ignores friction. An LLM has no action-coupled dynamics to be
equivariant.

**Definition.**
- Pick a basis {X_i} of candidate generators acting on observations/states, with induced action generators.
  For PushBall: the 6-dim affine algebra of the plane, acting on positions, with its linear part acting on
  velocities and pushes. Optionally add latent edit directions (probe directions) as candidates.
- Lie-derivative residual of the K-step decoded imagination Y = D∘T^K∘Enc:
  R_i = d/dε|₀ g_ε⁻¹ Y(g_ε o, g_ε a). For a combination X = Σ c_i X_i the residual is R c, which is *linear*
  in c.
- Symmetry spectrum: generalized singular values of (R, S), where S is the generator's own action on
  outputs.
- Algebra dimension: the multiplicative gap (as in LatentLieODE).
- Closure check: brackets projected back onto the span.
- Compare with the world's algebra, computed the same way with the simulator.

**Provable properties.**
- Zero residual for all basis elements ⇔ local equivariance; with a surjective exponential map, global
  equivariance on the connected component (Gruver et al. 2210.02984, App. B.1).
- Linearity in c ⇒ the minimiser is a global SVD solution (unlike LieGAN/LaLiGAN adversarial training).
- Linear models: the symmetry algebra transforms by similarity under a gauge T.
- With actions, {(G, g): GA = AG, GB = Bg} is invariant under the gauge.

**Oracle [exact].**
- Spring-ball commutant span{I, A} is 2-dim. (The JSON shows 3 because it also counts a free action
  generator g when B=0.)
- With the action channel, the only symmetry left is scaling (dim 1; smallest singular value 0, next 0.066).
- **Pitfall found:** in a 4-D latent with two dead contracting dimensions, the commutant jumps to 6 (+1),
  because symmetries of dead dimensions are pure gauge. Restrict to the observable/controllable subspace
  (Kalman decomposition) or to decoded outputs.
- Noether link: see M1.

**PushBall pilot [piloted] (`out/track3_pushball.json`, 32 wall-free windows, K=8, ε=1e-3).**
- World: all 6 generators are exact symmetries of the no-wall dynamics, analytically (linear isotropic law).
  The occluder breaks observation symmetry only.
- Trained relative residuals per generator (tx, ty, rot, sx, sy, shear):

  | seed | tx | ty | rot | sx | sy | shear | spectrum min | spectrum max |
  |---|---|---|---|---|---|---|---|---|
  | 0 | 0.13 | 0.09 | 0.11 | 0.15 | 0.19 | 0.11 | 0.07 | 0.20 |
  | 1 | **0.45** | 0.08 | 0.12 | 0.14 | 0.17 | 0.13 | | |
  | 2 | 0.13 | 0.10 | 0.14 | 0.12 | 0.23 | 0.15 | | |

  Seed 1's x-translation (0.45) is broken along the occluder axis.
- Untrained twins: about 1.0 for every generator.
- **Pitfall found:** untrained spectra still have one small value (0.08-0.11). A constant-output model
  trivially commutes with the generator that fixes its output point. Normalise by the generator's action on
  *true* outputs or inputs, not the model's own outputs (as NGCG's diversity gate does for invariants).
- Planned next: add the latent friction-probe direction as a candidate generator. The guide's finding that
  friction edits barely change rollouts predicts a near-zero residual there, which would flag a spurious
  symmetry (ignored variable).

**Cost.** 2 × #generators × (filter + K-step imagination) per batch via finite differences, or one JVP each.
Seconds.

**Nearest prior.**
- LieGAN 2302.00236 / LaLiGAN 2310.00105: symmetries of the data distribution, adversarial, group dimension
  fixed.
- MIRROR 2610.17422: coupled obs-action transforms of the data, group specified.
- LatentLieODE: bracket residual, but on a model trained for it.
- Gruver LEE: measures known symmetries of image classifiers.
- The guide's metamorphic tests: hypothesised relations.
- What is new: post hoc discovery of a trained world model's symmetry algebra with the action channel
  included, compared with the world's, and model-only symmetries read as ignored variables.

**Failure risk.**
- Graded rather than exact symmetry in trained nets. Thresholds must come from the untrained twin and from
  seed spread.
- Boundaries (walls, occluder) need domain gates.
- The generator basis must contain the true algebra.

---

## M3. Spectral (probe-free) belief diff [exact; PushBall pilot mixed]

**Definition.** Physical constants from similarity invariants of the imagined dynamics: DMD/Koopman eigenvalues
of imagined latent trajectories, det/log-det (Liouville volume contraction rate), and increment ratios.

**Property.** Eigenvalues and determinants on an invariant subspace are invariant under any linear gauge (exact),
and Koopman eigenvalues under conjugacy.

**Oracle [exact].**
- In a random 6-D latent with 4 dead dimensions, DMD recovers the true eigenvalues to 1e-6 and μ from the
  determinant: 0.5000, 1.0000, 2.0000. The determinant of the spring step is exactly 1 − μh.
- PushBall Jacobian determinant per axis: 1 − μh, same form.

**PushBall pilot.**
- Latent increment-ratio estimate: median μ̂_spec 0.735/0.711/0.796 against decoded 0.86/0.96/0.77 and true
  median 1.37.
- Correlation with true μ: 0.24/0.24/0.09. Untrained: 3.6-3.8.
- Correlation between spectral and decoded per episode: about 0 (−0.09 to −0.02).
- Reading: the population-level conclusion agrees (the model's friction is low and untracked), but
  per-episode estimates are unreliable. The cause is the non-geometric, horizon-dependent decay that M1
  exposed.

**Rank.** Below the top 4: useful as a probe-free cross-check of the belief diff, not as a new finding.

---

## M6. Action-anchored identification (action-identifiability audit) [proposed]

**Idea.** Lachapelle et al. JMLR 2026 (Ex. 4) show that an action that sparsely targets latent factors
identifies them up to G^a-preserving maps. Post hoc, use the action channel as a do-operator to *locate*
physical variables without labels:
- V_1 = span ∂z_{t+1}/∂a_t (velocity for PushBall),
- V_2 = V_1 + span ∂z_{t+2}/∂a_t (adds position), and so on (the Krylov/controllability filtration),
- the predictive complement never reached by actions holds the exogenous variables (friction).

**Property.** For a linear model in a gauge T, V_k = T·span{B, AB, …, A^{k−1}B}, so principal angles to the
world's filtration (mapped through readouts) are gauge-free.

**Test.**
- Angles between V_1 and the velocity-probe row space.
- Angles between V_2 ⊖ V_1 and the position probe.
- Friction-probe direction ⟂ V_K.

**Overlap.** Partial overlap with the guide's controllability Gramian. The new part is label-free variable
discovery and identifiability framing. **Risk:** in a 64-D GRU, V_1 also contains gauge directions; restrict
to the observable subspace.

## M7. Mechanism-invariance across environments (ICP audit) [proposed]

**Idea.** Treat episode friction bins as environments. Fit the model's imagined one-step sub-mechanisms per
environment (position update, velocity update) and run an invariant-causal-prediction test: which mechanisms
are invariant across environments?
- World: the position update is invariant and the velocity update varies.
- A model believing one friction shows **over-invariance** of the velocity mechanism.
- A model using spurious context (occlusion state, wall proximity) shows variation where the world has none.

**Rank.** Low novelty relative to a per-episode belief diff; keep it as a one-paragraph extension.

---

## Cross-cutting lessons for the guide (from the pilots)
- The imagined law can be **non-stationary in horizon**: right for k ≤ 10, frictionless after k ≈ 20 in
  PushBall. Any law fit (belief diff, spectral, charge) should be reported per horizon window. Training span
  is a suspect [Guessing].
- **Gauge pitfalls.**
  - Dead latent dimensions inflate symmetry algebras (spring 2 → 6).
  - Constant-output models fake symmetries (untrained 0.08-0.11).
  - Converging dynamics make variance-ratio invariance tests scale-confounded.
  - Remedy in all three cases: restrict to the observable subspace and normalise by the world-side action.
- **Rung 2 vs rung 3.** Getting the average action effect right (gain 0.86-0.93) says nothing about unit-level
  counterfactuals (A ≪ 0). Use A alongside the guide's pooled counterfactual ratio.

## Papers read this thread (rows appended to read.md)
2610.35967 (FULL), 2011.04698 (FULL), 2603.20474, 2310.00105, 2610.17422, 2401.04890, 2209.11924,
2502.11831 (upgrade), 2210.02984, 2611.24778, 2611.25626, 2611.18979 (all PARTIAL, primary text).
Used from the ledger without re-reading: 2608.23526 (Bao), 2610.37588, 2503.02143, 1906.01563, 2611.01815,
2506.09849, 2608.11601, 2602.07050.

## Not done / unverified
- PushBall M4 demo not run.
- M2 friction-direction candidate not run.
- M6 and M7 not run.
- Noether Networks 2112.03321, LieGAN 2302.00236 and AI Poincaré 2.0 2203.12610 were not read (described from
  citing papers).
- No paper read gave a WM-specific conservation-audit protocol beyond Bao's supervised probe [Likely, from
  search results only].
