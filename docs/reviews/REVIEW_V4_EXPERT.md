# Expert review of "World Model Interpretability: A Practical Guide" (draft v4, 63 pp.)

**Reviewer:** senior reviewer (mechanistic interpretability / model-based RL)
**Scope of this review:** every section and appendix in `sections/`, the bib, BLUEPRINT.md and AUTHOR_NOTES.md, and the v3 review.
- **Numbers:** checked against `experiments/out/results.json` (all keys), the CSVs, `paper_v4/tools/*.json` and the figure `.dat` files.
- **Re-computation:** I re-ran one computation myself, the full-sample calibration for seed 2, with `experiments/code` and the saved models. I also recomputed two derived quantities from `data.npz`.
- **Citations:** 13 2026 preprints were read in primary text (alphaXiv). The classic references were checked from knowledge.

**Recommendation:** minor-to-major revision. The bulk of the guide is correct and much improved over v3. The remaining problems cluster in a few places:
- three interpretive claims that the results files do not support (calibration "pure offset", "one fixed friction", the 14% confound);
- one internal contradiction about invariance under ridge probes;
- an independence claim at the heart of the triangulation standard that the guide's own demos violate.

**Scores**
- Scientific correctness: **6.5 / 10**. The proofs are sound and about 95% of the numbers match. The deductions come from a handful of over-read results and the triangulation logic.
- As a reference guide: **7.5 / 10**. The structure, recipes, controls tables, porting checklist and pitfalls table are excellent and genuinely reusable. The "native technique" novelty and the independence of the evidence lines are oversold.

---

## 0. What is verified correct

**Propositions**
- Prop. 1 (probe ceiling, now per variable): correct.
- Prop. 2 (error growth), its attainment, and the certified-horizon formulas for L>1, L=1 and L<1: correct.
- Prop. 3 (leak), with ℓ₂ = −cos θ and joint edit = Δp₁: correct.
- Two-point plan-cost bound: correct.
- Simulation lemma: correct, with the TV convention caveat below.
- Union-bound guarantee and the tube remark: correct.
- Prop. VE: correct. The Cayley–Hamilton step and the zero-action argument are right.
- Minimal-norm edit derivation and the PyTorch interchange sketch (rotation conventions, loss indexing): consistent.

**Spring-ball numbers, all matching `figures/lg/*.dat` and `tech_springball_exact.json`**
- |eig A| = 0.949.
- KF velocity R² 0.797; window-8 0.7963; window-2 0.397.
- Random RNN at width 8: 0.795, 0.772 and 0.667 for no ridge and the two ridges. It equals the KF to three decimals from width 16. Condition number 1.9e7 at width 8.
- Refit ceiling 0.65 at k=1 and 0.29 at k=10.
- Edit leak 0.245Δ at k=10.
- Uniform bound / truth 71 at k=60.
- Surprise: 95% of steady-state surprise is in velocity, about 51/49 after 8 hidden steps.
- Gramian eigenvalues 0.83 and 0.078 at K=8.

**Case A and Case B numbers re-checked**
- Probes, oracle and table margins.
- Transfer 0.76/0.56/0.02 by seed, refit 0.82→0.48, calibration slopes and intercepts.
- Contact, held-out friction, bounds.
- Edits, joint-edit effects (0.078/0.068 vs 0.097/0.075; 0.036 vs 0.116).
- Interchange 0.383 [0.327, 0.435], fit range 0.29–0.48, friction 0.0034 positive in all 12 fits.
- Readout rates, action Jacobian 0.86 / 8%, all of Table `actioncf`.
- Planner: XGap 0.056 / 0.113, Ω 0.046 / 0.102, regret 0.052 / 0.118, percentile 0.57, walls 26% vs 59%, ρ 0.94.
- Decision relevance (all entries), stealth attack (all entries).
- Case B probes, attention, ablation, patching, action counterfactuals.

**Technique demos T1–T6**
- Belief diff: medians 0.89 / 1.04, means of truth 1.27 / 2.99, correlation 0.06, pooled 0.24 [0.19, 0.30], slope 0.44, estimator MAE 0.0006 / 0.027, restitution 0.92 with IQR 0.55–1.35.
- Metamorphic: floor 0.019, true error 0.106, mirror 0.038, composition 0.084, translation 0.027 vs 0.024 with n=55, speed growth 1.9%, turning 2.3°, speed ratio 0.908 vs 0.871.
- Controllability: all diagonals and eigenvalues, friction 0.016, 5%.
- Surprise shares 62–69%, correlations for position and velocity.
- Graph: all entries.
- No-simulator: 0.006 / 0.025 / 0.041 vs 0.013 / 0.056 / 0.106, 0.103, AUROCs 0.72 / 0.68 / 0.67 / 0.55 / 0.48.

**v3 errata.** The exploitability-gap unification is done properly: XGap = 0.056 and Ω = 0.046, named separately everywhere in the PDF.

**Friction probe R² (0.14 vs 0.165?).** There is no true inconsistency; the probes differ:
- 0.165 is the visible-regime ridge probe (`rev1_probes_by_regime`, fit_visible_pair).
- 0.156 is the same probe fitted on all steps.
- 0.15 / 0.13 is the joint posterior+prior probe used for surprise (App. B correctly says 0.13 on prior states).
- About 0.13 is the one-step imagined-state probe in T5.
- 0.14 appears only as a *surprise magnitude* (0.14–0.28 s.d.), not as an R².

The paper should still name which probe each number comes from (erratum N9).

---

## 1. Must-fix list (ranked)

1. **The "pure offset" calibration claim is false** (§4.3 Demo, §10 Step 2 text, Fig. 16b caption). Details in N1. In seed 2 the transferred readout's correlation with truth falls from 0.91 to 0.70 on imagined states. Removing the offset recovers R² only to 0.22, and a full affine recalibration only to 0.48, against refit 0.82. Most of the loss is scatter, not offset: a rotation, as in the LG example. Rewrite as "a change of coordinates: an offset plus a rotation that the encoder's probe direction cannot follow".
2. **"The model imagines one friction for every episode" overstates T1** (Fig. physid caption, §5.2 Demo, Law triangulation box, Table caseA-summary).
   - Within the training range the correlation is indeed 0.06.
   - Pooled over both ranges, the slope is 0.44 [0.35, 0.52] and the correlation 0.24 [0.19, 0.30]; both intervals exclude zero.
   - The *mean* no-push μ̂ moves from 1.01 (in range) to 1.86 (held out), and the held-out within-range slope is 0.69.
   - The model's imagined decay therefore *does* respond to friction, weakly and with heavy tails. "Does not follow the true one at all" must go. Say: "barely tracks it within the training range (r = 0.06), and responds weakly and inconsistently across ranges (pooled slope 0.44)".
3. **The 14%-under-response explanation of the logged-push fit (μ̂ ≈ 1.84 vs 0.89) is quantitatively untenable** (§5.2 Demo).
   - With the estimator actually used (v_{k+1} − a_k h = c v_k), a push gain of 0.86 biases c by −0.14·h·cov(a_k, v_k)/var(v_k).
   - On the test data cov/var = 0.77, so the bias in μ̂ is about +0.11, not about +0.95.
   - Either compute the confound (re-run the logged-push fit on a model with the push gain corrected, or on simulator trajectories with a 0.86 push gain), or state that the two fits disagree for unexplained reasons.
   - Also acknowledge that the no-push probe is itself off-distribution: 40 steps of zero force under an AR(1) action prior, beyond the 4–16-step masked training spans. The "true belief" is therefore probe-dependent, and the headline "0.9" is not identified.
4. **The triangulation standard claims independence that the demos do not have.** Details in §4. The three corners share the same ridge probes (or their pseudoinverse W⁺), the same test episodes and the same latents. A bad friction probe (R² ≈ 0.13–0.17) can make the representation, edit, graph, surprise and Gramian lines fail *together*. Evidence types are also classified inconsistently: the causal graph is "intervention" in Ch. 5 and "behaviour" in Ch. 7, and the action Jacobian is "representation" in Ch. 6. The guide needs:
   - an operational independence criterion (different readouts or estimators, different failure modes);
   - power or positive controls before counting agreement on a *null*;
   - consistent labelling.
5. **Internal contradiction on invariance (§4.2 vs Fig. 5b).** The text says "with linear probes, every rotation and rescaling of the latent is invisible". It also recommends ridge probes, and Fig. 5b shows that ridge penalties change R² dramatically. Ridge readouts are *not* invariant to rescaling or non-orthogonal ψ. In the other direction, the readable controllability Gramian is listed as metric-dependent but *is* invariant: it differentiates fixed readouts with respect to actions. Fix both statements. Note also that whitening is recommended "by default", yet the T5 code does not whiten (N15).
6. **The mirror-symmetry "violation" fails the guide's own pre-declared rule.**
   - The rule (§12.1): violated if the violation exceeds twice the floor, with the interval excluding the floor.
   - At k=16 the mirror value is 0.0382 against 2×0.0190 = 0.0380, i.e. borderline. Its seed interval [0.029, 0.047] straddles the 2× line.
   - The summary table and §5.3 call it violated. Report it as borderline under the declared rule, or change the rule *and say so*.
7. **Winner's curse vs error-seeking: the proposed diagnostic does not discriminate them, and the data show mild error-seeking** (§8.3, Case A Step 5).
   - Under a pure winner's curse with unbiased noise, the chosen plan is selected *for* an optimistic error. Its |error| percentile therefore exceeds 0.5 whenever noise is comparable to the true-cost spread. A percentile above the median is expected under both hypotheses.
   - Observed: percentile 0.57 [0.54, 0.60] excludes 0.5. Model error at chosen plans is 0.052 [0.050, 0.054] vs 0.046 [0.044, 0.048] over all candidates, which does not overlap.
   - In a deterministic model all error is "systematic", so the dichotomy needs a different operationalization, e.g. spatial autocorrelation of error, or whether error at the chosen plan persists under resampled observation noise. Soften "mostly the winner's curse".
8. **Citation misreadings** (details in §5):
   - Tracking-is-not-permanence (CKA was not the method; 0.3 s, not a quarter second);
   - the action-forecaster paper (it shows strong action *dependence*, not action-ignoring);
   - Schäfer et al. (they measure the friction-invariance of a kinematic-consistency residual, not of "imagined motion");
   - Mootz et al. (impossibility requires an unobservable, unstable, unbounded direction; otherwise a margin transfers).
9. **Overclaims in the abstract and Ch. 1.**
   - "Every tool is derived first in a linear-Gaussian model … then demonstrated" is not true for metamorphic tests, the causal graph, patching, SAE, CKA or TCAV.
   - "Techniques … that have no counterpart in the interpretability of language models" is too strong. Intervention graphs have counterparts in circuit and attribution graphs. Optimizer-seeks-error has a counterpart in reward-model over-optimization. Surprise decomposition is classical innovation analysis.
   - Scale the claims to "demonstrated on one 64-d deterministic GRU and one 2-layer transformer, three seeds, in a 2-D toy world".
10. **Reproducibility naming.** `results.json` calls 0.046 `exploitability_gap`, while the paper defines XGap = 0.056 and Ω = 0.046. Since the paper says "every number is read from the results files", rename the key (`selection_induced_optimism`, plus `exploitability_gap` = pred − real at the chosen plan) before release. Also release `tools/` and the T5 edge rule exactly as described: whitened, or drop "whitened" from the text.

---

## 2. Errata table (severity-ranked)

Severity: **A** = changes a scientific conclusion or contradicts the results; **B** = wrong as stated but the conclusion survives; **C** = imprecision or wording.

| # | Sev | Location | Issue | Fix |
|---|---|---|---|---|
| N1 | A | §4.3 "Demo … calibration plot reveals a pure offset"; §10 Step 2 "offset by −0.175 with nearly the same slope … collapses although the velocity information is intact"; Fig. caseA-imag(b) caption "read with the right slope and a shifted intercept" | Full test set, seed 2: corr(readout, truth) is 0.906 on encoded vs 0.696 on imagined states. MSE 0.140, of which offset² 0.029 (21%). Offset-corrected R² 0.22; affine-recalibrated R² 0.48; refit R² ≈ 0.82. The calibration fit's slope 0.84 hides a residual s.d. of about 0.32 vs 0.10. | "A change of coordinates (an offset and a rotation): the encoder's probe direction loses most of its correlation on imagined states, while a refit probe recovers 0.82." Plot the residual scatter; report the offset-corrected and recalibrated R². |
| N2 | A | Fig. physid caption; §5.2 Demo; Law triangulation box; Table caseA-summary ("one fixed imagined friction") | Pooled slope 0.44 [0.35, 0.52] and corr 0.24 [0.19, 0.30] exclude 0. No-push μ̂ mean 1.01 in range vs 1.86 held out (medians 0.89 vs 1.04). Held-out slope 0.69. | Scale the claim (see must-fix 2). Report means as well as medians, and the heavy tail. |
| N3 | A | §5.2 Demo, "a different number because the model under-responds to pushes by about 14% … which the fit absorbs into friction" | Back-of-envelope with the estimator used: Δμ̂ ≈ 0.14·cov(a,v)/var(v) = 0.14·0.77 ≈ 0.11, against an observed shift of about 0.95. The explanation accounts for about 10%. | Measure it, or drop the causal attribution. Add: the no-push probe is off-distribution (40 zero-force steps; training spans 4–16). |
| N4 | A | §3.3 Def. triangulated, §3 "Our view", all "Triangulation check" boxes | "Independent" is undefined. The corners share probes, W⁺ edits, episodes and latents. Agreement of three low-power tests on a null (friction) is weak evidence. Classifications are inconsistent: graph = I (Ch. 5) vs B (Ch. 7); action Jacobian = R (Ch. 6); the Gramian (I) and the action Jacobian (R) are the same derivative. | Define independence operationally; require a positive control (a planted friction-using model) before counting null agreement; fix the labels. See §4. |
| N5 | A | §4.2 "With linear probes, every rotation and rescaling of the latent is invisible"; "controllability Gramian … not invariant to general invertible linear maps" | (a) Ridge probes (the default) are not invariant to rescaling or non-orthogonal ψ, as Fig. 5b demonstrates. (b) The readable Gramian ∂(readout)/∂a is invariant to any ψ when the readout is transported. Only the ridge refit is metric-dependent. | Correct both; say that whitening is needed for ridge probes, edits, ρ_comm and growth rates, not for Gramians of fixed readouts. |
| N6 | B | §5.3 Demo "mirror relation is violated by 0.038, twice the floor"; Table caseA-summary "mirror symmetry violated at 2× noise"; §12.1 rule | 0.0382 vs 2×0.0190 = 0.0380, at the threshold. The seed CI [0.029, 0.047] straddles it. Under the declared rule this is not established. | "Borderline under our declared rule (2× floor)". Composition, at 4.4×, is the clear violation. |
| N7 | B | §8.3 "near the median … for a winner's curse, high for error-seeking"; Step 5 "It is mostly the winner's curse" | Under a winner's curse the selected plan's |error| percentile also exceeds 0.5. Observed: percentile 0.57 [0.54, 0.60]; error at chosen plans 0.052 vs 0.046 over all candidates (CIs disjoint). | Replace the diagnostic (see must-fix 7); soften the conclusion to "selection on error, without evidence of a concentrated high-error region". |
| N8 | B | Fig. lg-random caption (b): "a realistic penalty costs it as much as the gap between a two- and an eight-observation memory" | At ρ=0.5, d=8 the shortfall is 0.031 (ridge 1e-3) and 0.163 (1e-2). The two-vs-eight-observation gap is 1 − 0.397/0.797 = 0.50. | "costs 3–16% of the optimum, a large fraction of what the trained model's margins are measured in". |
| N9 | B | Friction R² across sections: 0.165 (§10 Step 1), 0.13 (App. B surprise probe), about 0.13 (T5 caveat, not printed), "a sixth" | Different probes. Not inconsistent, but unlabelled. | State the probe each time (visible-regime encoded probe 0.165; joint prior/posterior probe 0.13 on prior states). |
| N10 | B | §5.4 Definition / Recipe (i) "Fit and whiten readouts"; App. B causal graph | `tech.py` T5 builds the joint edit as e = W(WᵀW)⁻¹c in *raw* latent coordinates, with no whitening. The random control is isotropic in raw coordinates. | Re-run whitened, or describe what was run. |
| N11 | B | §6.3 spring-ball: "true Gramian has rank two … at every horizon" | Rank 1 at K=1 (`T3_K1/rank = 1`). Friction's s.d. is 0 in the LG model, so "scaled by its standard deviation" is undefined for μ. The zero is by construction (B has no μ entry), so it is not a demo. | "rank two for K ≥ 2"; say that friction's zero is structural; drop or rephrase as an illustration. |
| N12 | B | §6.3 Demo and Lever box, "believes friction is slightly controllable" | No control. The μ readout (R² ≈ 0.13) responds to *random* latent perturbations up to 0.84 s.d. (T5 random-direction matrix), so any push that moves the latent moves the μ readout. 0.016 needs a null, e.g. the Gramian of a probe trained on shuffled μ, or of the twin's μ probe. | Add the null or downgrade to "uncontrolled observation". The box's "to be confirmed" is right; the summary table should match it. |
| N13 | B | §4.4 Demo "surprise is about 1.7 times larger at wall contacts and at the end of occlusions" | Total surprise ratio vs ordinary visible steps: 1.50 (wall) and 2.01 (occlusion exit). | "1.5 and 2.0 times". |
| N14 | B | §4.4 Demo, friction rank correlation "0.01–0.04" | Values 0.013, −0.011, 0.045. | "−0.01 to 0.04". |
| N15 | B | §4.4 Demo, "The model keeps revising a friction belief that it never gets right" | With a μ readout of R² 0.13 that is sensitive to arbitrary perturbations (N12), its per-step changes may be leakage of position and velocity updates onto the μ probe direction (exactly Prop. 3's leak), not "revisions of a friction belief". | Add the caveat, or show that μ surprise is not explained by projecting velocity surprise onto the μ weights. |
| N16 | B | App. A §LG: "Known actions shift means but not covariances, so they do not affect any R²" | False for the random RNN of Fig. 5, which receives o_t but not a_t, and for any network that does not see actions. If a_t is stochastic it also enters the stationary covariance. | State that the LG computations set a_t ≡ 0 (pushes only), or feed a_t to the network. |
| N17 | B | results.json `case_studies/caseA_rssm/A4/*/exploitability_gap` = 0.046 | The repository key contradicts the paper's definition (Eq. xgap = 0.056). | Rename the keys before release. |
| N18 | C | §4.3 LG: "drives the transferred R² … below zero from two steps on, until the ceiling itself has nearly vanished (about twenty steps)" | transfer.dat: negative for k = 2…15, positive from k = 16 (0.004) while the ceiling is still 0.27. | "below zero from two to fifteen steps". |
| N19 | C | §5.1 "the trajectory-wise bound is seven times the true error" | 7.49. | "seven and a half". |
| N20 | C | App. B "a wall contact on 11.7% of steps" | data.npz: 11.5% (train), 11.6% (test). | Check which split was meant. |
| N21 | C | §9.3 Prop. discount, event 𝒳_t | "the model's one-step prediction misses the true next state by more than τ": in which space (decoded or readout)? | Define through g or D_ψ. |
| N22 | C | §8.3 Prop. simulation | Requires TV = sup_A |P(A) − Q(A)| (half-L1); with L1 the bound doubles. Rewards must depend on (s, a) only. | State the convention. |
| N23 | C | App. A Prop. VE, "no linear (or continuous injective) such model" | Injective in what? | "no model whose latent is a continuous function of s_t from which 𝒪s_t is a continuous function". |
| N24 | C | §6.3 Gramian "null space is what actions cannot move at all" | Only for linear or locally linearized systems (local Jacobians along one trajectory). | Say "locally". |
| N25 | C | §12.4 verdict rule | "contradicted when two or more disagree" vs "indicated with one or two agreeing lines" overlap, e.g. 2 agree + 1 disagrees. | Give an exhaustive rule (e.g. established = 3/3; contradicted = any line significantly opposite; indicated otherwise). |
| N26 | C | §5.4 Demo "has no false edges" | The q_x←p_x response is 1.28 s.d. (mean abs) vs 0.91 for random, rejected only because it fails in one seed (CI −1.04 to 3.51). The rule has low power both ways. | "no false edges *under a permissive rule*; the velocity row responds strongly to any perturbation". |
| N27 | C | §1.1 story 2, "within about a quarter of a second" | Source: "loses a moving one within 0.3 s, or 0.5 s under V-JEPA's own tube mask". | "within a third of a second". |

---

## 3. Mathematics (Appendix A and inline): summary

- **Prop. 1 (probe ceiling).** Correct, and now per variable (v3 M1 fixed). Implicit assumptions to state: stationarity of the filter, and actions either absent or input to z (N16).
- **Invariance paragraph (§4.2).** Contradicts the ridge recommendation (N5). The v3 whitening fix was applied in prose but not in code (N10), and was misapplied to the Gramian.
- **Prop. error growth and the certified horizon.** Correct. The L<1 convex-combination statement is right. "Taking expectations gives the same bounds for mean errors" is right (the inequalities are linear in δ).
- **Leak (Prop. 3).** Correct. Note that real probes are ridge fits, not P⁺; one sentence linking the idealization to practice would help.
- **Counterfactual ratio = β.** Correct under Â = A, which is stated.
- **Interchange and DAS.** The equations and code agree. The orthogonal parametrization is correct.
- **Plan-cost bound.** Correct and well used. The two-point form is the right teaching device.
- **Simulation lemma.** Correct up to the TV convention (N22).
- **Union-bound guarantee.** Trivially correct. The tube remark is correct (model Lipschitz constant, d₀ = 0).
- **Prop. VE.** Correct. The PushBall walls-free remark (position absent when rewarding q_x) checks out.

No proof is wrong. The mathematical issues are missing assumptions and one false invariance statement.

---

## 4. Is the triangulation argument logically sound?

The *idea* is sound and is the guide's best contribution: three kinds of evidence with different characteristic failure modes, plus a strongest-control rule. As executed, three gaps remain.

1. **The independence is asserted, not designed.**
   - In Case A almost every corner reads the model through the *same* ridge probes fitted on encoded states, or their W⁺ (edits, graph, Gramian, surprise).
   - A probe that points in the wrong direction, as the transferred velocity probe and the friction probe demonstrably do, fails all corners at once. That is the opposite of independent errors.
   - The belief diff, which uses the decoder, is the one genuinely different estimator, and it is the one that most supports the friction claim.
   - Fix: state an operational criterion, e.g. "two lines are independent if they use different readouts (decoder vs probe), different perturbation types (input vs latent vs action), and different data". Score each box against it.
2. **Agreement on a null is weak.** The friction triangle stacks three low-power tests: a probe at R² 0.17, a graph edge with true strength 0.033 near the 0.02 threshold, and a 0.005 attainable interchange gain. Three non-detections by low-power instruments are not three confirmations. The guide itself makes this point for single tests ("call it uninformative"). Required: the same rule at the triangle level, plus a **positive control**, i.e. a planted model known to use friction (the §14 "planted mechanisms" idea, which the guide could run cheaply in PushBall by giving μ as an input to the transition).
3. **The evidence classes are inconsistent**, so a reader cannot apply the rule:
   - the causal graph (latent edits) is "Intervention" in the Law box and "Behaviour" in the Intervene box;
   - the decoded action Jacobian is "Representation" in the Lever box, while the Gramian built from the same action derivatives is "Intervention";
   - in the Stake box the three corners support *different conjuncts* ("planner does not use friction" vs "optimism from selection"), so neither conjunct is triangulated.

The disagreement-is-diagnostic paragraph ("present but unused", "used but misbelieved") is excellent and should be kept.

---

## 5. Citations

**Read in primary text, 13 of them.** All exist and the bib metadata are essentially right:
- Schäfer 2607.05966; Xie & Alanwar 2610.07355; Song & Lee 2611.11780; Wang et al. DRPE 2609.32322; He 2610.19375; Kwon et al. 2611.14955; Li et al. 2606.17529; Bhamidipaty et al. 2605.15960; GAUGE 2608.05948; Bhosikar et al. 2611.00427; Singh & Da Vitoria Lobo 2611.24840; Berger et al. 2604.25416; Zhang et al. 2608.11601; Mootz et al. 2610.04297.

**Checked from knowledge, correct.** About 40 classics, including:
- Alain & Bengio; Anderson & Moore; Asadi et al. (ICML 2018, pp. 264–273); Belinkov (CL 48(1)); Bricken et al.; Elhage 2021/2022; Engelken et al.; nnsight; Geiger 2021 / DAS (CLeaR PMLR 236) / JMLR 2025; Goldowsky-Dill; Grimm et al.; Ha & Schmidhuber; PlaNet; TD-MPC2; Heimersheim & Nanda; Hewitt & Liang;
- Kalman 1960 and 1963; Kearns & Singh; TCAV; CKA; Lambert et al.; Othello (Li 2023); Tracr; Locatello; Makelov et al.; Marks et al.; Meloux et al.; ROME; IRIS; Paulo & Belrose; Ravfogel et al.; MuZero; Talvitie; Turner et al.; Vafa et al.; Venkatraman et al.; IOI; pyvene; SINDy; Chen et al. 2018; Li 2016; Ljung; Peters et al.; Smith & Winkler; Sontag.

No fabricated reference found.

**Misreadings or overreach**

| Key | Paper's claim | What the source says | Fix |
|---|---|---|---|
| tracking2026permanence | CKA "is how the occlusion failure … was found"; lost "within about a quarter of a second" | Compares predictor output with the encoder's representation using the encoder's own probe and projections. CKA is not mentioned. Loss within 0.3 s (0.5 s under tube masks; ViT-H to 1.1 s). | Remove the CKA attribution; use 0.3 s. |
| actionforecaster2026 | Cited as evidence that the action-ignoring failure "is real" | The forecaster depends *strongly* on the action (shuffling drops mid-term mIoU by up to 23 points, below the no-action model). The lesson: accuracy gain under-reports dependence. | Cite for "gain on logged data says little about action dependence", not for action-ignoring. |
| schaefer2026kinematic | "imagined trajectories barely moved: dependence of imagined motion on friction indistinguishable from zero" | The *iKCE* (residual against a constant-velocity kinematic null) of DreamerV3 imagination on DMC walker-walk is statistically flat across friction, while the physics iKCE is not. The WM conditions on 5 perturbed observations. | Paraphrase precisely ("a kinematic-consistency statistic of imagination did not respond to friction"). "Walking robot" → "a simulated 2-D walker". |
| mootz2026fiber | "if two true states share a latent but differ in safety, no certificate transferred through the latent can tell them apart" | Impossibility needs a direction that is unobservable, unstable *and* unbounded in safety. Otherwise a certificate transfers with a fiber-defect margin. | Add the conditions. |
| li2026metamorphic | "a learned simulator with small one-step error violated a mirror symmetry by an order of magnitude" | The order-of-magnitude figure is the *OOD-stress* mirror test that the source itself downgrades as out of relation domain on the asymmetric mesh. The exact-symmetric-mesh test also fails (rel. L2 1.10). | Cite the exact-symmetry result, which ironically illustrates the guide's own domain-gate point. |
| bhamidipaty2026exploitable | "in finite decision problems essentially every imperfect model admits policies whose ranking it inverts" | True for policy sets containing an open subset (e.g. all stationary policies) in finite MDPs. For *finite policy sets* unexploitability can hold. | Add "over any policy set containing an open set". |
| counterfactualgap2026 | Cited next to action-ignoring | About missing *abduction* from the factual continuation (rung 3), not action sensitivity. | Move it to the counterfactual-vs-intervention note in §6.1, where it fits perfectly. |
| kwon2026posteriorprior | Fine | Single seed, single model. | Add "(single-seed case study)". |
| hafner2023dreamerv3 | arXiv 2023 | Published in Nature 640 (2025). | Cite the Nature version. |
| he2026onestep | Author "He" | The paper lists "Joshua Cheung Zhang He"; the bib gives surname only. | Complete the names. |
| hazineh2023linear, sandmann2026algorithm, sutter2025nonlinear (NeurIPS 2025), gu2026auditing (NeurIPS 2026 workshop), surprise2026, berger2026 venue | Not verified in primary text | — | Verify. In particular, hazineh's "shallow models whose predictions did not depend on it" should be checked against the paper. |

**Related-work fairness: gaps**
- **Othello and board games:** missing Nanda, Lee & Wattenberg 2023 (linear Othello representation, with causal interventions). It directly qualifies the hazineh sentence.
- **Look-ahead in game networks:** missing Jenner et al. 2024 (learned look-ahead in Leela chess, the prior result that sandmann2026 qualifies), and Taufeeque et al. 2024 (planning in a Sokoban RNN, the closest existing mechanistic study of a planning agent).
- **Surprise and JEPA:** missing Garrido et al. 2025 (intuitive physics emerges in V-JEPA, via surprise). It is directly relevant to surprise decomposition. Also LeCun 2022 (the JEPA position paper).
- **Video world models:** dropping GameNGen, DINO-WM and the I-/V-JEPA originals (summary-only reads) is defensible, but leaves the video and JEPA family represented by one citation each. Re-read and restore at least DINO-WM and Kang et al. 2024 (physical-law fitting of video generators, the closest precedent to the belief diff).
- **Causal abstraction:** Geiger et al. is covered well. Rubenstein et al. 2017 and Beckers & Halpern 2019 (exact and approximate abstraction between SCMs) are the formal basis for "the simulator is the high-level model" and should be cited.
- **Ensembles and compounding error:** PETS (Chua et al. 2018) and MBPO (Janner et al. 2019) are absent from a guide that discusses both.
- **The optimizer-selects-the-error parallel in LLMs:** reward-model over-optimization (Gao, Schulman & Hilton 2023). Table 1's row 4 ("a person who reads it") overstates the LLM/WM contrast without it.
- **Controllability:** the empirical Gramian for nonlinear systems (Lall, Marsden & Glavaški 2002) is the direct precedent for Eq. gramian.
- **Surprise decomposition:** innovation and NIS diagnostics in Kalman filtering (e.g. Bar-Shalom et al.) are the classical precedent.

---

## 6. Are the "new techniques" genuinely distinct, and are the status labels honest?

| Technique | Label | My assessment |
|---|---|---|
| Filtering–imagination gap | proposed | A cross-distribution probe-transfer test. Kwon 2026 ran the transfer half. Refit + calibration + horizon ceiling is a useful *packaging*. "Adapted" would be more accurate. Demo honest, except N1. |
| Surprise decomposition | proposed | Per-variable Kalman innovation analysis, a classical filter diagnostic. "Adapted (from filter innovation diagnostics)". The PushBall μ demo is fragile (N15). |
| Belief diff | adapted | Honest. Precedents: GAUGE, Schäfer, SINDy, Kang 2024 (uncited). Best technique in the guide. |
| Metamorphic tests | adapted | Honest. |
| Latent causal graph | proposed | Intervention-based causal discovery over readouts. Analogous to LLM circuit and attribution graphs over features, so "no counterpart" is wrong. Low power (N26). "Adapted". |
| Controllability Gramian | proposed | The most world-model-specific idea (actions as inputs). Precedent: empirical Gramians (uncited). The demo lacks a null (N12). "Proposed" is defensible. |
| Cross-seed agreement | adapted | Honest (ensemble disagreement is standard). |
| Rollout IIA, attainable gain | adapted | Honest and valuable. The attainable-gain rule is a genuine methodological contribution. |

**"Proposed, not demonstrated" honesty.**
- Honest in places: SAE, CKA and TCAV are explicitly "not demonstrated"; the DAS dimension sweep is disclosed; the two-sided monitor is "not tested"; monitor AUROC on natural failures is "not measured".
- Not labelled:
  - the learned-policy variant of decision relevance;
  - whitening "by default", which the demos do not do;
  - all stochastic-RSSM and pixel porting advice (sensible, but untested here, and Case A is deterministic and sees positions, not pixels);
  - per-family applicability (Table family-tools), which is judgement, not evidence.
- Mark the latter two "untested recommendations".

**Claims vs evidence (toy world, 3 seeds).**
- The case-study language is mostly appropriately scaled ("our evidence that this is practical on small models").
- The abstract, §1.2 and the takeaways read as general laws. Examples:
  - "An encoder's probe can fail on imagined states that still carry the variable" is demonstrated, but by a mechanism the guide misdescribes (N1).
  - "A monitor that catches a naive attack may be blinded by one that hides" is shown for one residual monitor, one attack family, ε = 0.01.
- Three seeds give t-intervals with multiplier 4.30. Several "seed intervals that include zero" are correctly flagged. Keep doing that everywhere, including friction controllability [0.013, 0.019] (fine) and the decision-relevance correlations (flagged; good).

---

## 7. Independent view: are the "Our view" boxes defensible?

1. **Ch. 1** ("most analyses stop at readability"; "study the imagined world as a system to identify rather than import more activation tools"). The first half is well supported. The second is defensible as a position but under-argued against the obvious objection, which the guide itself raises in Ch. 14: system identification needs named variables and a parametric family, which is exactly what large video models lack. Say that the two programmes are complementary: dictionaries *propose* variables, system identification *tests* them.
2. **Ch. 3** (triangulation; "the three corners fail for unrelated reasons"). The spirit is right; the letter is overstated (see §4). "Unrelated" should become "different, and only if you choose different estimators".
3. **Ch. 9** ("every failure we know of … comes from an evaluation in which the monitor was not part of the attacker's objective"). As written, this is logically garbled. Monitor *failures* are revealed *by* adaptive attacks, and Berger et al.'s failure involves no attacker. The intended claim is presumably "every monitor *success* we know of was measured against attacks that ignored the monitor". Rewrite. The second sentence (report error on the deployed policy's trajectories) is excellent and correct.
4. **Ch. 11** (consistency detectors are blind to shared errors). This is the best-argued opinion in the guide, and it is demonstrated: the friction error is shared, and disagreement is silent. Keep.
5. **Ch. 14** (fund controlled worlds at scale). Defensible and well motivated.

---

## 8. Smaller points

- **Table 1, row "What you can change: the prompt".** LLM interpretability routinely changes activations. The real difference is that *the world* accepts the same intervention. Reword.
- **App. B data note.** Discloses that the environment step and noise were chosen after a pilot so the model beats persistence (`common.py` comments). Good; keep it.
- **"Five first analyses would have given the wrong answer".** A strong teaching sentence. Add the sixth: the transferred-probe "offset" story (N1).
- **Reporting-card template.** Lacks a column for *power* or positive control. Add it, given §4.
- **REFERENCE_TODO.md.** Is accurate. Also add he2026 (full name), Hafner Nature 2025, and the action-forecaster authors' full names.

---

## 9. Bottom line

The guide is now a coherent, mostly correct and genuinely useful reference. Its main scientific liabilities are three over-read results:
- calibration (N1);
- the "one fixed friction" claim (N2);
- the 14% confound (N3);

and a triangulation standard whose independence assumption the guide's own demos do not satisfy (N4). Fixing these requires one re-analysis (calibration residuals, already scripted in `tools/calib.py`), one small experiment (the logged-push confound, or a planted-friction positive control), and text changes. None requires retraining.

— Reviewer
