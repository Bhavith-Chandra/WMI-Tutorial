# Review of "A Tutorial on World Model Interpretability: Probing, Causal Intervention, and Verification of Learned Simulators" (draft v3, 67 pp.)

**Reviewer 2**

**Recommendation:** Major revision.
**Score as a tutorial:** 6/10. The previous draft was a 4/10 because it read as a methods paper. This draft is a tutorial in structure, but not yet in finish.

---

## 0. Summary verdict

This draft is a different manuscript from the one I reviewed before, and the change is in the right direction. It now follows the required blueprint almost item for item:

- abstract that names the audience, what the reader learns and why now;
- introduction with the three why-now shifts, audience and prerequisites, scope, the six-dimension LLM-vs-WM table (Table 1), the three pillars (Fig. 1) and a roadmap;
- background with intuition, a terminology table, the tuple (E, T, D, π), five families, a comparison matrix (Table 3) and a taxonomy figure (Fig. 3);
- Stages I, II and III, with Pearl's ladder in imagination (Fig. 6);
- two worked case studies in step boxes;
- a pitfalls field guide with a checklist;
- tools, a decision table and open problems;
- takeaways and an annotated reading list.

The best teaching device in the paper is the linear-Gaussian "pencil" world model. Each tool is first shown in a system where the answer is known exactly, which is the right way to teach this material. The step boxes ("First attempt" / "What the controls show") are also good.

It is not yet a tutorial I would hand to a student, for four reasons.

1. **The flagship worked example contains a false quantitative claim.** "An untrained network of width ≥ 8 matches the Kalman optimum, R² 0.797, to three decimals" is wrong as stated (§2 below). The result it illustrates is also more fragile than the text admits.
2. **The bibliography prints provenance notes.** These include "consulted only through an AI-generated or secondary summary", "incomplete: full author list to be added" and "venue unverified" (31 entries). Yellow TODO boxes also appear in the body. This is unacceptable in a submitted manuscript, and the "consulted only through a summary" entries are cited for specific factual claims.
3. **Length.** The draft is 67 pp. against a 55 pp. target. Roughly 17 pp. is results dump (Appendix B), duplicated material (Fig. 13 vs Alg. 1, the in-text pitfall boxes vs §7) and a 137-entry bibliography.
4. **Research-paper residue in §6.** The case studies still narrate a revision history: "separate single fits had given 0.41 and 0.35…", "a first run of 2,000 iterations…", twelve-fit hierarchical bootstraps. A tutorial case study should show the reader the audit's arc with a handful of numbers, not a ledger of every number.

The mathematics is mostly sound. I re-derived every proposition. Props. 2, 4, 5, 6, 7 and 8, Cor. 1 and Prop. 9 are correct as stated. Props. 1 and 3 need corrections, and there is one structural issue about metric-dependence that a tutorial built on Prop. 2 must face. Of the case-study numbers, about 95% match the results files exactly. The exceptions are listed in §4.

---

## 1. Top 10 required changes (ranked)

1. **Fix the untrained-network result (Prop. 1, Fig. 5, §3.1 text, Fig. 5 caption, AUTHOR_NOTES).**
   - Recomputing from exact stationary covariances with the authors' parameters, the random RNN at ρ = 0.5 and width 8 gives a median R² of **0.7954** (the authors' own `random_rnn.dat` says 0.7954; my 50-network range is 0.7947–0.7961). The value 0.797 is reached only at **width ≥ 16** (0.7968).
   - Separately, the result rests on an infinite-precision readout of near-singular directions. The latent covariance has condition number about 1.7e7 at d = 8 and about 4e18 at d = 64.
   - A relative ridge of 1e-3 (the regime of any real probe) drops width 8 to **0.717**, width 16 to 0.767 and width 64 to 0.790. At 1e-2 it is 0.52 / 0.63 / 0.75.
   - Required: (i) state "within 0.002 at width 8, equal to three decimals from width 16"; (ii) add one sentence and one curve (gap to the KF optimum on a log axis, with and without a realistic ridge) showing that the random network stores the history in low-variance directions. The lesson survives, and it is sharper: the probe is doing inference and the network is acting as a poorly conditioned memory, which is exactly why the twin must be read with the *same* regularized probe.
2. **Clean the bibliography and remove every printed TODO.**
   - Delete all provenance notes from the .bib (`note`/`addendum` fields). 31 entries are affected; the list is in §6.
   - Nine entries say "consulted only through an AI-generated or secondary summary". These are assran2023ijepa, bardes2024vjepa, ghassemlou2026transcoders, kang2024farfromdistribution, li2025worldeval, maes2026lewm, sobotka2025dreamer, valevski2024gamengen and zhou2024dinowm. Several of them carry specific claims in the text: "features for falls … several times rarer in an untrained control"; "a sparse circuit that carries memory was isolated and edited"; "reproduced the form of the motion and the wrong constants". For each, either read the primary source and confirm the claim, or remove the claim. A tutorial cannot cite what its authors have not read.
   - Several "venue unverified" entries are trivially verifiable from the primary source. Check each one there rather than leaving the flag.
   - Remove the yellow `\todoinline{repository link}` boxes from §6, §9 and App. D; use a neutral placeholder until the link exists.
3. **Cut to ≤ 55 pp.** following the plan in §6. Most of the cut comes from Appendix B, the bibliography, duplicated figures and boxes, and the case-study ledger. Very little teaching content needs to go.
4. **Replace Fig. 16(b).** Its claim is wrong in principle. The panel plots latents on the probe axis versus an *orthogonal* "drift axis" and says this "shows why" the transferred probe fails. A linear probe is blind to any displacement orthogonal to its weight vector, so a shift along the drift axis cannot cause the failure. The failure is a change in the relation between wᵀz and q_x on imagined states. The figure that teaches this is a calibration scatter: probe readout against true q_x for encoded-visible, encoded-occluded and imagined (k = 1) states. It shows the slope and offset change directly. The LG rotation of Fig. 12 is the correct idealization of that picture.
5. **Resolve the self-contradiction about control tasks (§3.1).** The control-task bullet correctly argues that a random label per position cell "measures how accessible position is rather than how much the probe memorizes". The pitfall box immediately after uses exactly that control (MLP 0.828 on cell labels) as evidence that the MLP probe "was better at computing things". Either drop the cell-label number from the pitfall and rely on the shuffle control (MLP selectivity +0.39 against it) together with the untrained twin (MLP 0.22), or rewrite the bullet. As written, the section teaches two opposite readings of the same number.
6. **Make the invariance story consistent (Prop. 2 vs edits, residuals and growth rates).**
   - Prop. 2 tells the reader that latent coordinates are arbitrary up to invertible ψ. But the minimal-norm edit (Eq. 21), the joint edit z + W⁺Δ, the Jacobian residual ρ_comm (Eq. 16) and the readout growth rates σ_i(W M W⁺) (Eq. 17) are invariant only under *orthogonal* ψ.
   - Under a linear ψ, (Wψ⁻¹)⁺ ≠ ψW⁺ unless ψᵀψ = I. The joint edit becomes minimal in the ψᵀψ metric, and the Frobenius norm in ρ_comm changes.
   - Say so explicitly: these tools assume the latent's Euclidean metric. Recommend whitening by the encoded-state covariance, which makes them invariant to every invertible linear reparametrization. This is one paragraph, and without it a careful reader will catch the tutorial contradicting its own Prop. 2.
7. **Make "exploitability gap" mean one thing.**
   - Eq. (27) defines XGap = R̂(π̂) − R(π̂). Step 5 of Case A calls "the exploitability gap of Eq. (27)" a different quantity: (predicted − real) for the chosen plan *minus* the same for a random plan, which is 0.046. By Eq. (27) the number is 0.056.
   - Report 0.056 as XGap and give the differenced quantity its own name (e.g. "selection-induced optimism", 0.046), or change Eq. (27). Fix Fig. 21's caption to match.
   - Relatedly, "winner's curse" is not a consequence of Prop. 6, so cite it as what it is (selection bias of an argmax over noisy estimates).
8. **Tighten the causal framing of Pearl's ladder (§4, Fig. 6).**
   - State what each rung means for a learned simulator. Rung 2 is an intervention on the *model* matched to an intervention on the world, which makes it a causal-abstraction test rather than a do-query on data. Rung 3 is abduction (the encoder's posterior over the past) followed by an action change and prediction.
   - In a deterministic simulator with known state, rungs 2 and 3 coincide. Say so, or a causal-inference reader will object.
   - Fig. 6's rung-3 panel omits the world branches it asks the reader to compare with; add them.
9. **Rewrite §6 as a teaching narrative, not a ledger.**
   - Keep the step boxes, the "first attempt → control → correct reading" pattern and the Case A summary table (Table 6).
   - Remove revision-history narration and seed-level minutiae from the body. "Separate single fits had given 0.41 and 0.35 with non-overlapping episode intervals", "a first run of 2,000 iterations", restart s.d.s and hierarchical bootstraps can go to the repository or a one-paragraph statistics note.
   - Cut the in-text "How the transition treats perturbations" paragraph, which repeats §4.2 verbatim.
   - Unify notation: the figures use x, u, w, while the text uses p_x, q_x, q_y.
   - Fix the wording errors in §4 (errata 2–6).
10. **Deliver reproducibility, which the blueprint requires.**
    - "End-to-end, reproducible" is currently unmet. The repository link is a TODO in three places, and App. D says the snippets are "written for reading, not for running".
    - Release the repository with a single entry script that regenerates every number from `results.json`, or one notebook per case, and make App. D's snippets literally runnable against it.
    - Fix the code appendix's step order (Step 3 is printed before Step 2), its listings, which overflow the right margin, and the missing `hash64` control.
    - Also: the competing-interests TODO about WorldModelLens must be resolved before submission. Attributing that one tool by author name in the text ("WorldModelLens, by Challagundla et al.") is inconsistent with how the other five libraries are cited; cite it like the others.

---

## 2. Mathematical errata (all propositions and closed forms re-derived)

**Verified correct as stated:**
- Prop. 2 (invariance).
- Prop. 4, both bounds and the attainment construction (scalar F(x) = Lx, defect δ̄ ≥ 0).
- Cor. 1, including the L < 1 case in App. A.2. For e₀ ≤ τ < c_∞ the floor formula with log L < 0 is right.
- Prop. 5: ℓ_j = (G⁻¹)_{j1}/(G⁻¹)_{11}, ℓ₂ = −cos θ, the joint edit equals Δp₁, and the commuting-transition claim.
- Prop. 6 and its return form R(π*) − R(π̂) ≤ XGap + [R(π*) − R̂(π*)].
- Prop. 7 (telescoping with the model's Bellman equation; value range N − t − 1; Σ(N − t − 1) = N(N − 1)/2).
- Prop. 8 (Boole; chain rule for the product bound).
- Prop. 9.
- The minimal-norm edit derivation.

Closed-form LG values, recomputed independently with my own script (not the authors' `tools/`):

| Quantity | Recomputed value |
|---|---|
| Eigenvalue modulus of A | 0.9487 (det A = 1 − μh = 0.9, complex pair) |
| ‖A‖₂ | 0.9950 |
| KF filtered velocity R² | 0.79675 |
| KF one-step-ahead velocity R² | 0.6496 (= the "0.65 one step later" refit ceiling) |
| 8-observation window R² | 0.7963 |
| 2-observation window R² | 0.397 |
| KF recursion | eigenvalue modulus 0.594 (memory of about 8 steps, consistent with the window result) |

- LG rollout (Fig. 8): μ̂ = 0.5 error 0.18–0.24 over 60 steps; μ̂ = 2 peak 0.265 at k = 6; trajectory bound / truth 2.1 at k = 20 and 7.5 at k = 60; uniform bound / truth 71 at k = 60; δ̄/(1 − L) = 20.1. All of the text's claims check out.
- LG edit (Fig. 9): ℓ = −0.5 gives 0.376 vs 0.621 at k = 10, off by 0.245Δ ("a quarter"). ✓

**Errata:**

- **M1 (Prop. 1, "if and only if").** "Equality if and only if the filter's estimate m_t is a linear function of z_t" is false in the "only if" direction. For a *single* variable v = bᵀs, equality holds iff bᵀm_t (the filter's estimate *of that variable*) is a linear function of z_t. A one-dimensional z_t equal to the KF velocity estimate attains equality for velocity although m_t is not a function of it. Restate per variable. The window clause ("to the precision considered") is vague; replace it with "equality iff bᵀm_t lies in the span of the window, which holds approximately when L exceeds the filter's memory, 1/|log 0.594| ≈ 2 steps per e-fold".
- **M2 (§2.6, "any linear world model … optimal for predicting observations computes z_t = P m_t").** This needs (i) optimality for *all future* observations, not just the next one (one-step optimality requires only CA m_t); and (ii) minimality, or "z_t = P m_t plus components that do not affect predictions". Observability of (A, C) holds here (CA has non-zero velocity entry h(1 − μh)), so with (i) the statement is right.
- **M3 (Prop. 3, dimension claim).** "No exact value-equivalent model has lower dimension than rank 𝒪" is proved only for *linear* models (or, by invariance of domain, continuous injective encodings). A discontinuous injective map can pack ℝʳ into ℝ¹. Add "linear (or continuous)". In the PushBall example, "horizontal speed" should be "horizontal velocity" (speed is nonlinear and breaks the linear setting).
- **M4 (metric dependence).** See required change 6. Eqs. (16), (17) and (21) and the joint edit are invariant only under orthogonal reparametrization; whitening by Σ_z restores invariance under all invertible linear maps. The readout growth rates additionally depend on the choice of right inverse W⁺; state that this is the same lift as the joint edit, which is why rates and edits agree.
- **M5 (§4.6 LG counterfactual ratio).** "A model whose B̂ is scaled by β has ρ_k^cf = β exactly" requires the model's Â = A. Also, the LG world of Eq. (7) has no action input (pushes are noise), so B is introduced without definition. Add B to Eq. (7), or state the assumption.
- **M6 (§4.7 LG transfer).** "A rotation of 45° … drives the transferred R² below zero" is true only for k ≈ 2–20. The values are 0.225 at k = 0, 0.082 at k = 1, negative from k = 2 to about 20, and positive again by k = 30 (0.037). Say "from two steps on".
- **M7 (Lipschitz constant).** "The exact Lipschitz constant L = 1.030 of its dynamics" (§4.4, §6) is the operator norm of the *wall-free* step, maximized over μ ∈ [0.5, 2] (I get 1.02983 at μ = 0.5). The reflecting dynamics are not Lipschitz across a wall in (position, velocity). Say "of the wall-free step", which is why the guarantee is stated for collision-free windows.
- **M8 (Def. 2 prose).** "An edit is the defect at k = 1": edits are evaluated at k = 1…16 throughout. Say "an edit at horizon k".
- **M9 (Algorithm 2).** It mixes two protocols: latent exponents from long trajectories with burn-in, and readout rates from 16-step windows started at encoded states. Either split it into two algorithms or add a line stating that the readout rates start at an encoded state with no burn-in. Its last line ("must come from the product WMW⁺, not from a QR iteration started in the row space of W") is a valuable remark; keep it.
- **M10 (Prop. 9).** c₀ is undefined; add "for some c₀ > 0". Note that the bound is vacuous until c₀e^{λk} > e^{λ̄k}.
- **M11 (patching pitfall, Case B).** Calling the clean-vs-occluded design "invalid" overstates the point. Classic denoising patching does patch at positions where inputs differ. The precise lesson is that when the runs differ at the patched positions themselves, the patched head output is read in a residual context it was not computed in, so "fraction recovered" no longer isolates a single information path. Phrase it as "answers a different question", not "invalid".

---

## 3. Blueprint compliance, as a tutorial

| Blueprint item | Status | Comment |
|---|---|---|
| Title/abstract: audience, what you learn, why now | ✓ | Good. The abstract can lose about 30% (it lists the five families twice in effect). |
| Intro: why-now shifts | ✓ | Three shifts, well argued; trim citations by half. |
| Intro: audience/prerequisites, scope | ✓ | Clear and honest. |
| Intro: LLM-vs-WM six-dimension table | ✓ | Table 1 is excellent; the right-hand column is the paper's raison d'être. |
| Intro: three pillars, roadmap | ✓ | Fig. 1 is good. Pillar III in the figure lacks the comparison with the world's decision that the text demands. |
| Background: notation, intuition | ✓ | Table 2 plus App. C; good. |
| Unified tuple (E, T, D, π) | ✓ | Def. 1. |
| Five families, comparison matrix, taxonomy figure | ✓ | Table 3 and Fig. 3 overlap heavily; see the figure verdicts. |
| Stage I | ✓ | Probing is taught superbly via LG. SAE/TCAV/attribution/CKA are taught by citation only and not demonstrated (disclosed). Acceptable, but compress. |
| Stage II, Pearl ladder in imagination | ✓ / needs precision | See required change 8. |
| Stage III | ✓ | Recipe, decision relevance, plan-cost bound and simulation lemma are well chosen. |
| Worked case studies, end-to-end and reproducible | ◐ | End-to-end yes; reproducible no (no repository, non-runnable code). Too number-dense. |
| Pitfalls field guide | ✓ | Good, but duplicates five in-text pitfall boxes nearly verbatim. Keep one copy (the field guide) and turn the in-text boxes into one-line pointers. |
| Tools, trade-offs, open challenges | ✓ | Table 9 (decision table) is useful. "Status: proposed" labels are honest; keep them. |
| Conclusion: takeaways and annotated reading list | ✓ | Takeaways are crisp. The reading list is good but leans on 2026 preprints (Peper, Wang 2026d) as "essential reading"; prefer archival sources where they exist. |

Residual "research paper" signals to remove: the "What is new here" paragraph (shorten to two sentences and rely on the "proposed" tags), the revision-history narration in §6, the 6-page interval appendix and the 137-reference bibliography. A tutorial's bibliography should be selective.

The energy-based-learning analogy for controls (§2.7: a small defect means nothing unless the defect of things that should *not* match is kept high) is apt and well placed. It is the kind of unifying intuition this tutorial should have more of.

---

## 4. Number errata (audited against README.md, results.json [revision1–3, case_studies] and the CSVs)

**Verified exact (spot list):**

- Model and probes: model RMSE 0.0185 / persistence 0.052 / linear 0.030; KF oracle 0.981 / 0.970, grid μ 0.971 [0.959, 0.979]; all nine margins of Table 5 and their bootstrap intervals; the single-fit artefact 0.856 vs 0.174, and 0.828 on visible steps.
- Contact and held-out friction: contact AUROC 0.912 / 0.857; post-contact sign 0.80 / 0.75 / 0.95; held-out friction probes 0.9985 / 0.997 / 0.78 / 0.74 (refit 0.84 / 0.81), μ mean 1.35, RMSE 0.0334.
- Imagination: transfer 0.45 (0.76 / 0.56 / 0.02 by seed), refit 0.82 → 0.48; start inside the occluder 0.97.
- Bounds: 3.81 / 6.98, trajectory-wise bound 1.83, e₀ 0.104 → e₁₆ 0.430; 98.5%; δ 0.18 vs about 0.06.
- Edits: k = 1 agreement and slope (0.94 / 0.83, 0.70 / 0.52); μ at k = 6 0.12 / 0.071; contact edit ±1 pp.
- Interchange: velocity informative fraction 0.88 (rev2) and normalized gain 0.37–0.51 (rev2 k = 0–11); rev2 single-fit margins 0.35 / 0.25 / 0.11 / 0.048 / 0.009; rev3 0.383 [0.327, 0.435], range 0.286–0.480; summaries 0.086 and 0.0034; permutation p-values; friction attainable gain ≤ 0.0052.
- Dynamics: readout growth rates and their CI; joint-edit separation ratios.
- Actions and planning: action Jacobian 0.86 / 0.08 / 0.27; action counterfactuals (all groups); planner table (all entries); decision relevance (all entries); stealth attack (0.0088 / 0.025 / 0.018, 57%, AUROC 0.87 / 0.89 / 0.35 / 0.09).
- Case B: RMSE table, layer probes, attention 0.82 / 0.86 / 0.78, Spearman 0.93 / 0.69 / 0.90, patching 1.000 / 0.955 / 0.88 / 1.11 / 1.01 / −0.013, action counterfactuals 1.28 / 1.64 / 0.39 / 0.97 / 0.88 / 0.79.

**Errata:**

1. **§3.1 text, Fig. 5 caption, AUTHOR_NOTES:** "width 8 or more … matches to three decimals", "random network of width 8 reaches the trained optimum". The true value at width 8 is 0.795 (`random_rnn.dat` 0.7954); 0.797 requires width ≥ 16. See required change 1.
2. **§6.1 "Reading the result":** "[the twin] carries vertical velocity to within 0.44 of the trained model". The twin's occluded q_y R² is 0.30 against 0.74 (margin 0.442). That is a large deficit, not near-parity, and the sentence reads as the opposite of §4.8 ("vertical velocity was carried far better by the trained model"). Rewrite as "carries horizontal velocity almost as well (0.969 vs 0.988) but vertical velocity far worse (0.30 vs 0.74)".
3. **§6.2 "What Case B adds":** "consistent with its weak representation of horizontal position and velocity under occlusion". Occluded q_x is 0.94, which is strong. The weak ones are p_x (0.46) and q_y (0.46). Correct to "horizontal position and vertical velocity".
4. **§6.2 ablation:** "from a base of 0.053" vs Table 7's occluded-query error of 0.072. Both are in results.json (`B3_heads/base_err_occluded_query` = 0.0532; `one_step_rmse/occluded_query` = 0.0715), but the paper never says why they differ (a different query set, 2,147 per seed, and/or a different error metric). Define it, or the reader will think one number is wrong.
5. **Fig. 20 caption and §6.1 text, friction:** "the null curve lies on the factual one" / "the null already matches the model's own accuracy". At early informative horizons the null *exceeds* factual accuracy: at paper-k = 2, null 0.556 and factual 0.341, while DAS is 0.551. The null lies on the interchange curve and above the factual one, which is why the attainable gain is negative there (−0.21, −0.11, −0.04). Say "matches or exceeds".
6. **§6.2 ablation:** "0.17, 0.28 and 0.26". The third value is 0.265, which rounds to 0.27 (or give three decimals, as App. B does).
7. **Step 5 / Fig. 21:** "an exploitability gap of 0.046 … (Eq. 27)". By Eq. (27) it is 0.056. See required change 7.
8. **§6.1 setup:** "a Kalman filter recovers velocity at R² ≈ 0.98". q_y is 0.970; write "0.97–0.98".
9. **§6.1 "Side by side":** "consistent with a sixteen-step slope of about 0.3". That slope (0.285 / 0.324, exp2) came from *probe-direction* edits, whereas the side-by-side edits are *joint* edits. Say so, or drop the cross-reference.
10. **§4.7 / Fig. 12 caption:** the 45° claim; see M6.
11. **App. B "Edits":** "q_y 0.71 and 0.57 (0.69 and 0.70 on all pairs)" is ambiguous; the parenthesis refers to q_x and q_y respectively. Say so.
12. **Algorithm and code appendix:** Step 1's code lists `hash512` only, while the text describes two hashes (64 and 512).

No number in the body contradicts the results files in a way that changes a conclusion. These are wording and definition errors, but a tutorial is read literally, so all of them must be fixed.

---

## 5. Figure-by-figure verdicts (24 figures, all pages inspected)

| # | Figure | Verdict | Action |
|---|---|---|---|
| 1 | Three pillars on the pipeline | Good, teaches the organization | Add the world-planner comparison to Pillar III (the text asks "change *correctly*"). |
| 2 | Anatomy of a rollout | Good | Overlaps Figs. 1 and 6 in content. Consider merging 1 and 2 to save about 0.4 pp. |
| 3 | 2-D taxonomy | Weak: a table drawn as a figure, partly duplicating Table 3 | Keep (blueprint item) but halve it. Drop the cell prose, keep the axes and the family names. Remove the unsupported "most published work sits in the left two columns" or cite evidence. |
| 4 | PushBall | Good | None. |
| 5 | LG: untrained network vs Kalman | Teaches the key point, but the caption is numerically wrong and the KF (0.797) and 8-window (0.796) lines coincide, so the "dashed" KF line is invisible | Plot 1 − R²/R²_KF on a log axis, add a ridge-regularized curve, fix the caption. Fix the legend padding. |
| 6 | Pearl's ladder | Good idea | Rung 3 lacks the green world branches it asks the reader to compare with. Add them. |
| 7 | Commutation squares | Excellent; crisp | None. |
| 8 | LG: rollout error and bounds | Excellent; every number verified | None. |
| 9 | LG: probe vs encoding direction | Good concept | Panel (a): the "probe edit" and w₁ labels collide, and (a) is mostly white space. Mark ℓ = −0.5 in (b) as "the 60° case of (a)". |
| 10 | Rollout interchange | Good, if busy | None required. |
| 11 | Bound and certified horizon | Correct; plots a formula | Candidate to cut to save space (keep one sentence: log vs linear growth of k_cert). |
| 12 | LG: transfer vs refit | Good | Fix the caption overclaim (M6). |
| 13 | Causal-verification recipe | Duplicates Algorithm 1 | **Cut** (keep Alg. 1), or keep the figure and move Alg. 1 to App. D. Not both. |
| 14 | Optimizer selects the error | Excellent teaching figure | None. |
| 15 | Case A probes per regime | Correct, dense | Acceptable. Increase the bar-group spacing. |
| 16 | Transfer/refit + latent geometry | (a) good; **(b) conceptually wrong** (orthogonal drift cannot explain a linear-probe failure) | Replace (b) with a calibration scatter (required change 4). |
| 17 | Dynamics: bounds; separation ratio | Good | (a): state which windows the bounds are computed on (collision-free only). |
| 18 | Decoded rollouts before/after edits | Hard to read: four grayscale line styles, matplotlib fonts that differ from the body | Use colour, crop each panel to the trajectory, label the edit sign in-panel (already done) and enlarge. |
| 19 | Edit effects + action counterfactuals | Mixes Step 3 and Step 4 and Cases A and B; right y-label clipped | Split: left and middle go with Step 3; move the right panel to Step 4 or merge it with the Case B action result. |
| 20 | Rollout interchange curves | Good | Fix the caption (number erratum 5). The ΔIIA y-label renders garbled ("n,r IIA" sideways). |
| 21 | Planner | Adequate | Fix the "gap" definition in the caption. |
| 22 | Monitor AUROC | Low information (four bars) | **Cut**; one sentence or a 2×2 table carries it. |
| 23 | Case B probes/heads | **Poor**: legends overlap data in the left and right panels; the variable legend uses x, u, w (not p_x, q_x); y is missing from the legend; dual-axis clutter | Redraw: two probe panels with direct labels; the head panel as two aligned bar rows, not a twin axis. |
| 24 | Case B patching | Message clear | Red seed-interval lines strike through the value labels and are clipped at the top; "top head output" and "top head K,V only" are identical, so merge them into one bar with a note. |

Global figure issues:
- The matplotlib PDFs (Figs. 18, 19, 21, 23) use DejaVu fonts, while the pgfplots figures use Computer Modern. Re-render them with a LaTeX font so every figure matches the body.
- Notation in the figures must match the text: p_x, p_y, q_x, q_y, μ.
- Page 67 carries only Algorithm 3 (an orphan page).

---

## 6. Cut plan to ≤ 55 pages (from 67)

Current layout: front matter 1–2, body 2–51, references 51–57 (about 6.3 pp., 137 entries), appendices 57–67 (about 10.5 pp.).

| Cut | Where | Saving |
|---|---|---|
| A | **Appendix B** (pp. 58–64, about 6 pp.) restates body numbers with intervals. Replace it with a 1-page "Settings and statistics" note (environment, model, training, interval conventions) and one compact table of headline numbers with 95% intervals. Everything else goes to the repository as `results.json` and a rendered `RESULTS.md`. | **−4.5** |
| B | **Bibliography.** Prune from 137 to about 85 entries. Drop citations used once for peripheral colour (the why-now lists, the monitor/attack paragraph, the second and third examples of each point). Removing the provenance notes alone saves about 0.3 pp. Keep `plainnat` at footnotesize in two columns. | **−2.0** |
| C | **Appendix D.** Keep the Step 1 and Step 3 listings (the reusable patterns); move Steps 2, 4 and 5 to the repository. Fold Algorithm 3 into a single line after Eq. (16) (it *is* Eq. 16). This removes the orphan page 67. | **−2.0** |
| D | **Duplicated pitfalls.** §7 repeats five in-text boxes (probe capacity, edits along probe directions, interchange methods, patching on unreachable inputs, reading imagined states). Keep the §7 field guide; replace each in-text box with a one-line "Pitfall → §7" pointer. Keep only the two boxes that carry a PushBall-specific worked number. | **−0.8** |
| E | **Duplicated figures.** Cut Fig. 13 (keep Alg. 1), cut Fig. 22 (to text), halve Fig. 3, merge Figs. 1 and 2 or shrink Fig. 2. Optionally cut Fig. 11 (keep one sentence). | **−1.5** |
| F | **§6 ledger.** Remove revision-history and seed-level narration (about 0.5 pp.); delete §6.1 "How the transition treats perturbations" (it repeats §4.2; about 0.3 pp.); fold Table 7 into one sentence; trim Case B Step 3 to three lines. | **−1.2** |
| G | **§4.2 Lyapunov (optional).** Move it to the appendix as one paragraph with Alg. 2; keep only the readout-rate warning in the body (two sentences). | **−0.5** |
| H | **Intro and Stage I trims.** "What is new here" to two sentences; halve the why-now citations; compress §3.4 (TCAV) and §3.5 (attribution) to about half a page each, since they are taught by citation only. | **−0.8** |
| | **Total** | **≈ −13.3 → about 53–54 pp.** |

None of these cuts removes a blueprint element or a worked LG example. If more room is needed, the next candidate is App. C (merge into Table 2; −0.5).

---

## 7. Smaller points

- The abstract's last sentence is good. "Trusted most exactly where it is checked least, in its own imagination" should be the paper's epigraph.
- §1.3 Table 1 row 3: "logit lens" requires an unembedding. Correct, and a good point. Consider one sentence on "tuned lens" analogues for decoders.
- §2.7: the abstraction defect is the right unifier. Show one worked instance of each knob in a 4-row table (probe, edit, rollout, shift), with the PushBall number that instantiates it. That would replace several paragraphs.
- §3.1: report how the PushBall probes are regularized (ridge chosen on a 20% split) right next to the LG example, so the reader connects M1 and change 1 to practice.
- §5.5: "We conjecture ε_opt ≥ ε_data" is fine. Delete "testing this … is straightforward and, to our knowledge, has not been done" from one of its two occurrences (§5.5 and §8.3).
- §6.2 pitfall: "patching the top head at random positions after the occlusion recovers exactly 0, but this control is guaranteed by causality" is an excellent teaching point; keep it.
- Typesetting: the pitfall box on pp. 14–15 breaks across the page; the code listings overflow the right margin (pp. 65–66); the step order in App. D is 1, 3, 2, 4, 5.
- Author and contact placeholders are expected in a draft, but the acknowledgments, code-availability and competing-interests TODO boxes print in yellow. Use invisible placeholders in any version circulated for review.

— Reviewer 2
