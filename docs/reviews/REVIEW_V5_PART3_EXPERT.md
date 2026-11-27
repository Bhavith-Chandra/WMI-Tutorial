# Expert review (v5): Part III "New Methods for World-Model Interpretability"

Scope: `sections/p_newmethods.tex`, `sections_new/novel_{observer,system,counterfactual}.tex`, their `*_proofs.tex`, the
abstract, the contributions paragraph (`s1_why.tex`) and the takeaways. The paper was not edited.
Verification script: `/tmp/review/verify.py` (independent Monte Carlo and closed-form checks that use `wmi_audit.novel`).
Numbers were checked against `/home/claude/experiments/out/novel_*.json` and per-start arrays in
`experiments/out/novel_system_parts/realization_raw.npz`. `pytest tests/test_novel_*.py`: 77 passed.

## Scores

- **Correctness: 7/10.** The proofs are mostly right, short and honest. The numbers are reproducible: about 60 numbers
  spot-checked, all match. The review found one false "iff" statement, a wrong sentence in the VoE oracle check, and
  the unflagged-episode analysis breaking the paper's own "strata must be fixed by the past" rule. Two causal readings
  (the "two frictions" claim and "the occluder causes the anisotropy") go beyond what the experiments establish, and
  one conceptual label is wrong ("rung 3 / abduction" for what is a conditional-interventional query).
- **Contribution: 5/10.** The organising idea is good and clearly stated: use the world's references (the Bayes filter,
  the true input-output map, paired counterfactuals, regret) as ground truth for interpretability. The controls are
  better than the field's norm, and "What did not work" is honest. But almost every proved identity is textbook:
  - the Pythagorean decomposition for a conditional expectation (both observer propositions);
  - Ho–Kalman and the Kalman decomposition;
  - Ljung's frequency-domain bias formula;
  - the performance-difference lemma / Fazel et al. Lemma 6;
  - Shapley efficiency;
  - integrated-gradients completeness;
  - the softmax-covariance derivative.

  Several "what is new" paragraphs claim as new things that are classical: the excitation prediction, the exact
  identity, and the LQ identity used "as an audit". The genuine novelty is applying these tools to imagination, plus
  the specific controls. All evidence comes from one toy 2-D world, 3 seeds and 1-seed retrains.

## Must-fix (summary)

1. Rescope the "new" claims (S1). The belief-sufficiency identity is R²(v|z) = S·R²_B, i.e. noise-ceiling
   normalisation. The excess ratio is the MSE decomposition relative to the Bayes predictor. Ljung's prediction is
   classical. The LQ identity is the performance-difference lemma. Cite the noise-ceiling literature, Beck et al. 2012,
   Orhan & Ma 2017, Hill 2011 (PEHE), Kakade & Langford 2002, Beechey et al. 2023 (SVERL), Covert et al. 2020 (SAGE),
   Amos & Yarats 2020 (DCEM), and IntPhys/PLATO.
2. "Abduction / rung 3" is a misnomer (S2). The score never conditions on a post-action outcome. It measures
   conditional-average-effect (CATE) accuracy given the pre-action history, which is rung 2. Either rename it or
   redefine it with post-outcome evidence, as in Balestriero et al.'s residual reuse.
3. The free–forced test does not show "two frictions" (S3). One nonlinear (speed-dependent) friction law gives
   different free and forced poles: my check gives μ_free = 0.78 vs μ_forced = 1.49 for q' = q − h c q|q|. The model's
   own coasting is horizon-nonstationary, which breaks the corollary's LTI premise.
4. The occluder-rotation test is confounded (S4). Both bands sit at the table centre (x or y ∈ [0.45, 0.55]), so
   "near the band" also means "far from the walls" on that axis. The white-noise and span-40 retrains (unrotated)
   already show contrasts of 0.43–0.46, near the rotated model's 0.53. The experiment needs an off-centre occluder or a
   no-occluder model.
5. Flag-based exclusion conditions on future observations (S5). This is exactly the selection that the paper's own
   stratum rule forbids. The guarantees (X ≥ 1, the exact identity) do not formally hold on the unflagged set. Say so.
6. Fix the false "exactly when" in Prop. `contrastive` (M1), the "ideal observer's twin d′ is exactly 0" sentence (M2),
   and disclose the planted-control misses (M3: VoE β = 0.5 recovered as 0.46/0.32; shuffled abduction control at K=12
   is −2.72 vs theory −1).

## Severity-ranked errata

Severity levels: S = serious (changes a claim), M = major (a wrong statement or an undisclosed failure), m = minor.

| # | Sev | Location | Issue | Exact fix |
|---|---|---|---|---|
| S1 | S | `novel_observer.tex` "Prior work and what is new" (obs-suff); Prop. `obs-decomp-main` | Since R²_B = Var(m)/Var(v) (proved in the appendix), the "exact identity" is just R²(v\|z) = S·R²_B: the probe R² divided by the ceiling is S. That is noise-ceiling normalisation (Hsu, Borst & Theunissen 2004; Schoppe et al. 2016) and Orhan & Ma (2017, fractional information loss against the optimal observer). It is a one-line Pythagoras argument, not a new identity. I verified it numerically in a non-Gaussian discrete-v world (diff ≤ 4e-4 at N = 4e5, finite sample). | State the identity as R²(v\|z) = S·R²_B in the main text. Drop "what is new is the exact identity…"; replace it with "the identity is the standard noise-ceiling normalisation; what we add is a checked ideal observer for a continuous, occluded, controlled world, the twin and planted-head controls, and the use of the identity residual as an observer check". Cite the works above, plus "ideal observer analysis" (Geisler). |
| S1b | S | `novel_observer.tex` innovation "what is new"; Prop. `obs-excess-main` | E r² = E e² + E(ô_B − ô)² is the MSE decomposition relative to the Bayes predictor. "Whose fault is the surprise" is exactly Beck et al. 2012 (Neuron, "Not noisy, just wrong"). The new part is the knowledge/use split via the refit and the WM application. | Cite Beck et al. 2012 and Orhan & Ma 2017. Scope the novelty to the refit split, the event strata and the planted controls. |
| S1c | S | `novel_system.tex` FRF "what is new"; Prop. `sys-ljung` | "What is new is the excitation-coverage prediction": the prediction *is* Ljung ch. 8 (and the persistence-of-excitation literature). New is only the retraining test on a WM. | Reword: "The excitation prediction is classical (Ljung, ch. 8); what is new is testing it on a learned world model by retraining under a flat input spectrum." |
| S1d | S | `novel_counterfactual.tex` PVE "what is new" | The LQ identity is the performance-difference lemma (Kakade & Langford 2002) specialised to LQ, as the text half-admits via Fazel et al. On contact-free PushBall the "admission test" (PVE/regret within 5%) passes *by construction*: the cost is exactly quadratic and the central-difference Hessian is exact. PVE also needs the simulator's u* and Hessian, which already give regret directly. The test therefore checks quadraticity, not informativeness. | Cite Kakade & Langford. Say that the contact-free agreement is a numerical check of exact quadraticity, not evidence for the method. State plainly that PVE's value is diagnostic (regret = decision error in the curvature norm, Prop. iv), since regret itself is computable whenever PVE is. Consider demoting PVE to a proposition plus an LQ oracle, not an "admitted method". |
| S1e | S | Shapley / Jacobian / contrastive "what is new" | These miss directly relevant prior work: SVERL (Beechey, Smith & Şimşek 2023, arXiv 2306.05810; Shapley for RL value/performance); SAGE (Covert et al. 2020; Shapley over model components with a loss-based value); DCEM (Amos & Yarats 2020), which is *named but not cited*. Efficiency "to 1e-16" is a tautology of the Shapley formula, not a check. | Add the citations. Remove "efficiency holds to 1e-16" from the evidence lists (`tab:cf-summary`, the Controls paragraph) or label it an implementation sanity check. |
| S2 | S | `subsec:cf-abduction` (title, Question, "rung-2 competent and rung-3 incompetent") | The model's contrast is computed from z_{t0}, which encodes only the pre-action history. The Bayes ceiling is E[Δ\|H_{t0}]. That is a conditional interventional (CATE) query, rung 2 given history. Rung 3 needs evidence that includes the factual outcome under the other action (cf. Balestriero, LeCun & Varaku 2026, arXiv 2611.24778, where the residual uses z_{t+1}). The "planner that has just pushed and missed" motivation describes rung 3, but the method does not use the miss. A is the standard PEHE-normalised score of heterogeneous-effect estimation (Hill 2011). | Rename it "history-conditional effect score (individualisation)". Replace "rung-2/rung-3" with "average vs history-conditional effect". Cite PEHE/Hill 2011. Either drop the "just missed" motivation, or add a variant that conditions on observed post-t0 steps (true abduction) and report it. |
| S3 | S | `cor:sys-freeforced` text ("A model whose two poles differ carries two different frictions"); PushBall result ("two frictions in every seed", "not the response of a single physical system"); `tab:cf-summary` row | The corollary is for LTI systems. For a nonlinear imagination, the free decay of the trajectory and the Jacobian (forced) pole differ even under one physical law, e.g. q' = q − hc q\|q\|: free ratio 0.922 (μ_free 0.78) vs Jacobian 0.851 (μ_forced 1.49) (`verify.py` §8). The paper's own conservation audit shows the imagined coasting is horizon-nonstationary (speed ratio 0.85 → 1.0), so the LTI premise fails exactly where it is used. The disagreement proves non-conjugacy to the (linear) world, which is a valid result. It does not prove "two frictions". | Replace with "free and forced decay rates disagree (0.38 [0.19, 0.56]); no LTI model and no model conjugate to the world can show this. The disagreement is consistent with either two inconsistent pathways or a state/speed-dependent imagined friction; the time-invariance check covers only the forced response." Add the test that separates the two: the forced pole computed at matched imagined speeds, or the free decay at matched speed. |
| S4 | S | `novel_system.tex` "Is the x–y difference caused by the occluder?" | The bands are at the table centre (`OCC_BAND = (0.45, 0.55)` in `pushball.py`; the y-band analogue). "Near the band" along an axis therefore means "far from the walls" along that axis, and the near-minus-far contrast confounds the occluder with wall proximity. Rotating a centred band cannot separate them. Also, two other x-band retrains not mentioned in the text have contrasts 0.455 [0.31, 0.60] (white) and 0.430 [0.27, 0.60] (span40), the same size as the y-band model's 0.53. Per-axis decomposition (from `realization_raw.npz`, x-band seeds): the band-axis gain rises near the band by +0.05 to +0.39 while the other-axis gain *falls* by −0.04 to −0.18. That pattern is not explained by the occluder story either. | Weaken to "the anisotropy follows the axis of the centred band; with the band at the table centre we cannot separate occlusion from wall proximity". Ideally retrain with an off-centre band (e.g. x ∈ [0.2, 0.3]) or with no occluder, and report the per-axis decomposition. Report the white/span40 contrasts. |
| S5 | S | `subsec:obs-smc` (flag), all "unflagged" results; Props. `obs-decomp`, `obs-excess` | The flag uses observations at all t ≥ 8, including future ones. Restricting rows at time t to unflagged episodes conditions on a σ(o_{>t})-measurable event, so E[v − m \| H_t, unflagged] ≠ 0 in general. Both guarantees then lose their proof. This is the very "strata must be fixed by the past" rule the chapter states. Toy demo (`verify.py` §1b): a future-dependent keep rule breaks the identity by 0.024, and a present-dependent stratum gives X = 0.79 < 1. Empirically the PushBall damage is small (identity residual ≤ 0.003), but the text claims more than is proved. It is also not stated whether the 6σ / t ≥ 8 flag rule was fixed before looking at truth-based diagnostics. | Add to `subsec:obs-smc`: "The flag depends on the whole episode, so on the unflagged set the propositions hold only approximately; the measured identity residual (≤ 0.003) bounds the effect empirically." State whether the flag threshold was pre-specified. Optional: use a causal (past-only, running) flag. |
| M1 | M | Prop. `contrastive` and its proof: "the choice is decided by error exactly when ε_A − ε_B > \|m\|" | False as stated. If m > 0 and ε_A − ε_B > m, then m̂ > 0 and m > 0, so the choice is not decided by error. | "Given m < 0, the choice is decided by error iff ε_A − ε_B > \|m\| (= −m)"; equivalently "iff m < 0 < m + ε_A − ε_B". Also note that Σe_k = ε_A − ε_B requires both returns to be continuous on the path; with jumps, subtract the jump terms. |
| M2 | M | `subsec:cf-voe` Oracle check: "the ideal observer's twin d′ is exactly 0 and its specificity 1" | This contradicts Prop. `twin`(i) (d′_twin = d′_V for the ideal observer). The JSON key `dprime_lawful = 0` is d′(L vs baseline), not d′_twin. | "…the ideal observer's lawful-twin vs baseline d′ is exactly 0 (so d′_twin = d′_V) and its specificity is 1." |
| M3 | M | Admission-rule honesty: VoE and abduction controls | (a) VoE, planted β = 0.5: recovered gain 0.46 (kick) / 0.32 (displacement). The magnitude is wrong, which fails rule (iii) "with the right magnitude". It is explained (wall reflection) but the method is still listed as admitted without qualification. The friction family has no working planted-β check (negative d′_twin for under-gained filters). The JSON flags "occluder family inconclusive", the text does not. (b) Abduction, shuffled-friction control: −1.00 at K=8 but −0.90 at K=4 and **−2.72 at K=12** (theory −1). Not reported, although the text says "the pattern holds at K=4 and K=12". | In `tab:cf-summary` and `subsec:cf-voe`: "admitted for impulse-type twins (kick); the friction and hidden-displacement families lack a passing planted-gain control", and copy the JSON's "inconclusive" verdict for the occluder family. In abduction, report the K=4/12 controls and explain the −2.72 (the shuffle is probably not within the wall-free subset, so the shuffled Δ does not have Δ's law), or fix the shuffle. |
| M4 | M | Prop. `sys-ljung` main-text statement | "a model G_θ fitted by least-squares one-step prediction … converges to argmin ∫\|G0 − Gθ\|²Φu" holds for output-error/FIR structures (noise model H = 1). For ARX or other structures, the one-step prediction error weights by Φu/\|H_θ\|², as the proof's last sentence says. | Add "for an output-error (or FIR) model structure, i.e. fixed noise model H_θ = 1" to the main-text statement. |
| M5 | M | FRF result: "the error rank-correlates with the training input spectrum at −0.89 to −0.79" (typeset as "-0.89---0.79") | The AR(1) spectrum is monotone in ω on [0, π], so this Spearman equals minus the rank correlation with frequency. Any error that grows with ω (e.g. a fixed one-step delay, phase −ω) gives the same number. It is not evidence for the excitation mechanism. | Delete the sentence or say "equivalently, the error grows with frequency; this alone does not discriminate mechanisms; the retraining test does". Fix the dash typesetting ("−0.89 to −0.79"). |
| M6 | M | Innovation audit: knowledge/use split, "the refitted readout does no better (4.13 vs 4.08)… the excess is missing from the state" | In population X_refit ≤ X (ô is in the refit class). The measured X_refit > X is cross-fit overfitting, so the "use" term is estimated negative. At first-visible, q_y has X_refit = 19.4 > X = 16.0 (670 rows), and the split is unreliable there. The conclusion "missing from the state" holds only for the *linear* refit and is within noise. | Add: "In population X_refit ≤ X; values above X are finite-sample refit error, so the use term is ≈ 0 [CI], and the split is not reported for strata with fewer than ~2000 rows." |
| M7 | M | Shapley "Result": "perfect dynamics fed with the filter's belief are no better than the model … belief errors and dynamics errors are not separable" | This is a property of how the dyn player is defined. The true simulator is run from a *point* decoded belief, including a friction readout with error 0.39 on SD 0.43 (nearly uninformative). The learned transition may average over friction uncertainty implicitly, while certainty-equivalent plug-in does not. The non-separability may be an artefact of point-estimate plug-in, not of the model. | Add this caveat. Ideally add a dyn variant that scores candidates with the simulator averaged over the observer's friction posterior (or the prior) and report it. |
| M8 | M | Belief-sufficiency planted positive control | The friction head is *linear* in z, so a linear probe of m from z must reach the head's R² (up to cross-fitting). S_μ = 0.816 vs 0.818 is a near-tautological check of the probe fit, not evidence that the audit detects planted information in general. | Say so. A stronger control is a nonlinear or distributed plant (e.g. friction stored through a nonlinear head) tested with both the linear and the kNN audit. |
| M9 | M | Decision Jacobian result: "p_x 1.32 [1.17, 1.47], p_y 0.90" | The two world references disagree by 20–25% (pathwise vs FD 1e-2: p_x 1.32 vs 1.03, p_y 0.90 vs 0.73), comparable to these effects. Only the velocity (0.40) and friction (0.20) findings survive both references. | Report only reference-robust conclusions in the lesson and the summary table. Put the position ratios in the appendix with both references. |
| m1 | m | `novel_observer.tex` oracle: "loses only 0.014 of position R² but a quarter of the position information, which is why we report nats" vs `subsec:p3-failed` "information fraction near R² = 1 … report ι only for velocity and friction" | Contradictory advice: the oracle uses ι near R² = 1 as the motivating example. | Pick one. Keep the failure-section rule and change the oracle sentence to illustrate ι on velocity (0.65). |
| m2 | m | `subsec:novel-noether` example vs proof | The main text writes the shadow energy as κp² + q² − κh pq with p = position, q = velocity. The proof uses q = position, p = velocity. The matrix [[1, −h/2], [−h/2, 1]] is for κ = 1 only. (Verified: A^T M A − M = 1e-17 for κ = 1.7 with M = [[κ, −κh/2], [−κh/2, 1]]; the textbook form fails by 0.028.) | Use one convention. Write the general matrix [[κ, −κh/2], [−κh/2, 1]], noting "κ = 1 in the oracle". |
| m3 | m | `subsec:cf-pve` "the friction model has regret 0.0106, and on contact-free episodes PVE matches it to 3e-11" | The contact-free regret is 0.0062, not 0.0106 (JSON `regret_friction_nocontact`), so "it" is ambiguous. | "…regret 0.0106 overall (0.0062 on contact-free episodes, where PVE matches it to a relative 3e-11)." |
| m4 | m | `subsec:p3-failed` decision monitor: "the hiding attacker moved the action by 0.064–0.066, less than the natural decision surprise" | True at budget 0.01 only. At 0.02 the action moves by 0.087–0.098, more than the natural 0.072–0.079, so the bound is not vacuous there, yet the AUROC is still at chance. | State the budget, and add the 0.02 case (which makes the "two-sided calibration matters" point stronger). |
| m5 | m | `subsec:novel-noether` | The trajectory search (within/total variance generalised eigenproblem) is Bao 2026's formulation, but the text cites only ray2026ngcg for it. | Cite bao2026invariant for the Rayleigh-quotient search. |
| m6 | m | `subsec:novel-frf` result | The positive phase error at ω = 0.15 (+0.25 [0.20, 0.32] rad, a lead) and at 0.3 (+0.09) goes unmentioned, yet it conflicts with a pure-delay story at low ω. | Mention it. |
| m7 | m | `references.bib` `lambert2020objective` | The author field has surnames only ("Lambert and Amos and Yadan and Calandra"). | Nathan Lambert, Brandon Amos, Omry Yadan, Roberto Calandra. |
| m8 | m | Prop. `obs-decomp-main` "equals the ceiling iff S = 1" | Needs Var(m) > 0. The proof notes this, the main text does not. | Add "(when Var(m) > 0)". |
| m9 | m | Innovation strata | `strata_rows/clear` = `clear_prev_only` = 27421, so the "observer predicts well clear of the occluder" condition removes no rows. | Say it is redundant, or drop it from the definition. |
| m10 | m | Prop. `lq-regret` / PVE (iii) | ∇²J = 2(R + BᵀPB) is the Hessian of the optimal Q-function, not of the deployed average cost. Correct as used, but worth one clause. | "…the action Hessian of the optimal state-action cost q*(x, u)". |

## Proof-by-proof verdict (Part III appendix)

| Result | Verdict | Notes / numerical check |
|---|---|---|
| `prop:obs-decomp` | Correct | Pythagoras for a conditional expectation; equals S·R²_B. MC check in a non-Gaussian world: diff ≤ 4e-4 (finite N). |
| `cor:obs-info` | Correct | Gaussian MI; trivially via the data-processing inequality. |
| `prop:obs-gain` | Correct | (iii) is the normal equation. (iv) needs v_t ⟂ (s_t, ẑ_t), which holds because ẑ_t is H⁻-measurable. |
| `prop:obs-excess` | Correct (population, past-fixed stratum) | My check: past stratum X = 1.0271 vs identity 1.0262; a present-selected stratum gives X = 0.79 vs 1.087, confirming the stated caveat. The stratified refit split requires the refit to be fitted *within* the stratum; state that. |
| `prop:obs-ortho` | Correct | (ii) needs E r = 0 for the 1 − 1/X form, as stated. (iii) construction is fine. |
| `prop:sys-invariance` | Correct (chain rule) | Verified: a 5-D model with 3 junk modes plus a random similarity gives Markov parameters equal to 4e-16, and Hankel SVs and HK poles equal to the world's (0.945 ± 0.0835i). |
| `prop:sys-order` | Correct, standard | Kalman decomposition + Ho–Kalman (cited). det/trace formulas match `A_of` (semi-implicit Euler). |
| `prop:sys-bound` | Correct transcription | Checked against Oymak & Ozay arXiv v2, Thm 5.3, eq. 5.6 (constant 14√n/σ_min(L), condition ‖L − L̂‖ ≤ σ_min/2). Elsner's bound is correctly stated and symmetric. |
| `cor:sys-freeforced` | Correct for LTI; misapplied | See S3. The planted diag(A(μ1), A(μ2)) counterexample is fine. |
| `prop:sys-frf` | Correct | Remainder bound ok; ω → 0 limit h/μ checked. |
| `prop:sys-ljung` | Correct for FIR/OE | See M4. |
| `prop:sys-noether` | Correct | Shadow energy verified (1.4e-17). (iii) is trivial. |
| `prop:abduction` | Correct | (iv) checked against the JSON LG oracle (agrees to 1e-15). The half-abducting value is first-order only, as the paper says. |
| `prop:twin` | Correct | The (1−β)² excess derivation is right: the baseline bias is linear in (1−β). |
| `prop:lq-regret` | Correct | 200 random stabilising gains: max \|exact − identity\| = 1.2e-14. |
| `prop:pve` | Correct | Trivial Taylor; (iv) trivial. |
| `prop:shapley` | Correct | Random 4-player game: efficiency error 0, dummy 0 (package). |
| `prop:dj` | Correct | (iii) closed form = exact Gaussian mean (checked); MC agrees within MC error (±0.004 at 2M samples). |
| `prop:contrastive` | **Error** | See M1. |

## Novelty audit (summary)

| Method | Standard ingredient | Correctly scoped as new? |
|---|---|---|
| Belief sufficiency | Noise-ceiling normalisation; ideal-observer analysis; Shai et al., Lambrechts et al. (cited) | No: "exact identity … new" is an overclaim (S1). |
| Innovation audit | MSE vs Bayes; whiteness tests (Mehra, Kailath, Ljung, Bar-Shalom: cited); "not noisy, just wrong" (Beck 2012, missing) | Partly; the orthogonality-cannot-certify proposition is a nice, honest addition. |
| Imagined realization | Ho–Kalman (cited) | Mostly yes (application to imagination); Spotorno 2026 and InputDSA correctly characterised (verified). |
| Frequency response | Ljung bias (cited) | No for "prediction is new" (S1c); the retraining test is new. |
| Conservation | Bao 2026, Ray 2026, Liu & Tegmark (cited, verified) | Yes for horizon-resolved dissipation on an action-conditioned WM. |
| Abduction | PEHE / CATE vs ITE | Misnamed (S2). |
| Lawful-twin VoE | IntPhys (Riochet et al.) / PLATO (Piloto et al. 2022) matched designs, not cited | Action-log twin is a genuinely nice idea; cite the matched-design precedents. |
| PVE | Performance-difference lemma; value equivalence; objective mismatch | Over-scoped (S1d). |
| Shapley regret | Shapley/SAGE/SVERL | Partly; the belief × dynamics game is new, but the precedents are missing (S1e). |
| Decision Jacobian | Softmax-covariance gradient; DCEM | Partly; the dark fraction tied to probes is new. |
| Contrastive | IG completeness | Yes, as an application; the contact-jump term is a useful observation. |

Citations spot-checked, each existing and saying what is claimed: balestriero2026counterfactual (eqs. 9–10 = ITE–CATE
gap, confirmed); spotorno2026latent (finite-difference command pulses, gains and cosines, under- and over-response);
boger2026response (invariant statistics vs response dissociate, Lorenz-63); bao2026invariant (DreamerV3 pendulum
invariant drifts in imagination); oymak2019nonasymptotic Thm 5.3 (constants match); wiemann2026latentlieode; ray2026ngcg
(constancy gate + diversity filter); qiu2026adwm (counterfactual action discriminability = ranking); huang2025inputdsa
(input-driven linear models comparing RNNs); elsner1985optimal (standard); fazel2018global (Lemma 6 almost-smoothness,
standard). Also confirmed to exist: Beechey et al. 2023 (arXiv 2306.05810), recommended above.

## Number spot-checks (all OK unless noted)

Observer:
- Unflagged set: S_μ 0.150 [0.129, 0.170]; friction-head S_μ 0.816 [0.807, 0.827]; head R² 0.814/0.815/0.825 (mean
  0.818); twin 0.045 [0.032, 0.061]; S velocity 0.880 / 0.866, twin 0.622 / 0.462; occluded p_x 0.729 [0.673, 0.777],
  twin 0.158; kNN 0.117.
- All episodes: S_μ 0.134 [0.110, 0.154].
- ι_μ 0.036 [0.031, 0.041]; ι velocity 0.43 / 0.41; ι p_x 0.75.
- Bayes R² 0.991 / 0.992 / 0.989; coverage 0.87–0.88 → 0.89–0.91 (unflagged); var/MSE 0.011–0.34 → 0.83–1.13.
- Identity max error 0.0018 / 0.0031 / 0.0022 (≤ 0.003); with flagged episodes 0.061 / 0.056.
- X 4.08 [4.00, 4.15], 3.93 [3.83, 4.04]; X_refit 4.13 / 3.99; first-visible 11.0 [9.9, 12.2], 16.0 [13.7, 18.5];
  planted 1.98 [1.92, 2.06], 1.99 [1.94, 2.06]; clear rows 27 421.
- LG oracle: S(×0.3) (0.986, 0.812), ι (0.75, 0.65); X 2.38 / 1.83 / 4.46; refit 2.03; wrong-friction 1.0007 / 1.043;
  example 0.647 / 0.797.

System:
- G1/h² 0.82 [0.79, 0.86]; Markov relative error 0.19 [0.18, 0.21] / 0.67 [0.64, 0.70]; σ2/σ1 0.86, σ3 0.093,
  σ5 0.0045; cross-axis 0.039 [0.035, 0.043]; lesion 0.8000.
- μ_forced 1.07 [0.94, 1.21]; μ_free 0.74 [0.61, 0.85]; difference 0.38 [0.19, 0.56] / 0.29 [0.13, 0.45]; true median
  1.28.
- Gain ratio 1.30 [1.23, 1.33] at ω = 0.15 and 1.26 at ω = 1; phase −0.52 / −2.61 [−2.93, −2.00]; gain at ω = 3 0.62
  [0.40, 0.78].
- Band errors: high 2.29 → 0.81, mid 0.60 → 0.27, low 0.34 → 0.35.
- Speed ratio 0.889 / 0.915 / 1.018 / 1.000; retained speed 0.27 vs 0.031.
- Anisotropy contrasts 0.23 / 0.18 / 0.11, y-band 0.53.

Counterfactual:
- Abduction: A −3.85 [−5.42, −2.65]; gain 0.88 [0.84, 0.93]; correlation 0.10 [0.01, 0.19]; Bayes 0.992; half 0.737;
  population −0.078; shuffled −1.00; untrained −49.9; calibrated −4.09.
- PVE: LQ spearman 0.30; pair 0.0319 / 0; MSE 0.00889; PushBall regret 0.028–0.031; spearman 0.29–0.35;
  no-contact 46–49%.
- Shapley: total 0.050 [0.046, 0.053]; shares 37 / 37 / 24 / 2; interactions 0.027, 0.019; dyn-only 0.053 [0.049,
  0.059]; Δ −0.004 [−0.009, 0.001]; all-corrected 0.003; vel+μ 0.043; planted 97% [92, 102]; placebo −0.106; LQ
  0.0237 / 0.0010 / 0, interaction 0.016, κ-alone 0.032.
- Jacobian: 1.32 / 0.90 / 0.40 / 0.20; correlation 0.59 / 0.59 / 0.25; dark 0.60 [0.55, 0.62]; R² 0.78; first-action
  correlation 0.977; planted dark 0.80 / 0.81 / 0.78.
- Contrastive: 38% [35, 41]; 0.83 / 0.37; world-best −0.24.
- Monitor AUROCs: all match.

Not matching or not disclosed: shuffled abduction control at K = 4/12 (M3); VoE β = 0.5 recovery (M3, disclosed but
not reflected in the admission status).

## Admission rule: per-method status

| Method | Oracle | Positive control | Negative control | Intervals | Tests | Status |
|---|---|---|---|---|---|---|
| Belief sufficiency | ✓ | ✓ (near-tautological, M8) | ✓ | ✓ | ✓ | admit |
| Innovation | ✓ | ✓ | ✓ (twin) | ✓ | ✓ | admit; flag caveat (S5) |
| Realization | ✓ | ✓ | ✓ | ✓ | ✓ | admit; reword free–forced reading (S3) |
| FRF | ✓ | ✓ | twins 0.01–0.76 (weak) | ✓ | ✓ | admit; decisive test is 1 seed, and the converse failed (disclosed) |
| Conservation | ✓ | ✓ | ✓ (excitation gate) | ✓ | ✓ | admit; the span explanation rests on 1 seed (disclosed) |
| Abduction | ✓ | ✓ at K=8; shuffled fails at K=12 (undisclosed) | ✓ | ✓ | ✓ | admit after rename (S2) and disclosure (M3) |
| Lawful-twin VoE | ✓ | kick ✓; β = 0.5 magnitude ✗; friction ✗ | ✓ | ✓ | ✓ | **partial**: admit for impulse twins only |
| PVE | ✓ | passes by construction | equal-MSE pair ✓ | ✓ | ✓ | admit as a proposition plus LQ oracle; not a strong method |
| Shapley | ✓ | ✓ | ✓ placebo | ✓ | ✓ | admit; dyn-player caveat (M7) |
| Decision Jacobian | ✓ | ✓ | ✓ | ✓ | ✓ | admit; reference uncertainty (M9) |
| Contrastive | ✓ | ✓ | ✓ | ✓ | ✓ | admit; fix M1 |

"What did not work" is honest and unusually complete: gain calibration, orthogonality as a certificate, the pilot
target leak, ι near 1, the Lie audit, the low-band converse, the bound looseness, the decision monitor. Missing from
it:
- the VoE planted-β magnitude miss and the friction-family control failure;
- the abduction shuffled control at K = 12;
- the white/span40 anisotropy contrasts (S4);
- the negative use term for the refit split (M6).

## Overclaims given toy testbed / 3 seeds

- Abstract and contributions: "these methods settle a question the borrowed tools leave open". This is acceptable
  only as "on this model". The 15% / 0.99 claim is solid given the observer checks.
- "The occluder therefore causes a position-dependent push gain": overclaim (S4).
- "The push pathway … two frictions", "not the response of a single physical system": overclaim (S3).
- "rung-3 incompetent": wrong concept (S2).
- "Prediction is confirmed where the input power rose": one retrained seed, which also changes the state distribution
  (white-noise actions visit different speeds). Acceptable with the existing "one seed" caveat. Add the
  state-distribution confound.
- "about three-quarters of the trained model's one-step surprise is its own error": fine (1 − 1/X = 0.755) on the
  clear stratum, unflagged; say "on visible, unflagged steps".
- Summary paragraph "none could have been read from a probe score or a rollout error": rhetorical; soften to "none is
  available from a probe score or a rollout error alone".

## Items for the main session's memory (not saved)

None new about the user. This review concerns the WMI tutorial paper already listed in memory
(`/areas/world-model-interpretability-tutorial.md`).
