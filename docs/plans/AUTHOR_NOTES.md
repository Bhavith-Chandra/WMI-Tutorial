# Author notes: "World Model Interpretability: A Practical Guide" (v5)

Build: `cd paper_v4 && latexmk -pdf main.tex`. Last build (v5 integration, 27 Nov 2026): **114 pages** (body incl. references to p. 94, appendices 95–114), 0 errors, 0 undefined references/citations, 0 overfull boxes, Part III switched on. Margins 0.8 in, 11 pt. `\includenewparttrue` is set in main.tex; Part III chapters are read from sections_new/novel_{observer,system,counterfactual}.tex; their proofs are \input inside Appendix A (sections/a_proofs.tex); their bib entries are merged into references.bib. Backup of v4: `../paper_v4_bak_prerev`.

## Structure (v5)
Front matter (abstract, two-column contents, "How to read this guide") → Part I Foundations (1 Why, 2 One picture incl. glossary, 3 Understanding) → Part II Toolkit (4 State, 5 Law, 6 Lever, 7 Intervening, 8 Stake, 9 Trust) → **Part III New Methods for World-Model Interpretability** (10: criteria for "native" methods; the separately developed methods material is to be inserted here) → Part IV Practice (11 Case studies, 12 No simulator, 13 Playbook, 14 Pitfalls) → Part V Outlook (15 Open problems, 16 Takeaways + reading list) → back matter → Appendices A Proofs, B Local dynamics (moved from §5.5 and Case A), C Settings and statistics, D Notation, E Code.

**User directives applied (coordinator message):** no boxes anywhere (all tcolorbox environments deleted from the preamble, so any reuse fails the build; technique cards → one opening sentence with provenance label and corner; "Our view" → argued paragraphs "We argue that…"; triangulation boxes → closing "Summary of the evidence" paragraphs; primers → plain paragraphs/description lists; step boxes → "Question / Procedure" paragraphs; pitfall box → paragraph; code listings use top/bottom rules only). New Part III reserved. Provenance labels: probes, edits, DAS, patching = borrowed from LLM interpretability (lit.); surprise decomposition = adapted from Kalman innovation diagnostics (Bar-Shalom et al. 2001); causal graph = adapted interventional discovery (counterpart of circuit/attribution graphs); belief diff and filtering–imagination gap = adapted, kept in place and cross-referenced to Part III. WorldModelLens cited as challagundla2026onelens (arXiv:2606.09936, 10 authors, coordinator-supplied BibTeX) and as software v0.2.0 (MIT, github.com/Bhavith-Chandra/WorldModelLens); no group affiliation printed. Tools table states which guide techniques it supports, could host with scripting, and lacks (per coordinator's code study). Competing interests: "The first author is a co-author of WorldModelLens" (author to confirm). Bugs found in it are not printed.

**New Part III hooks:** sections/p_newmethods.tex holds the Part opener (thesis: every method compares the model to a reference the world provides — Bayes observer, true system, counterfactual, planner's regret), admission rule, chapter overview, and `\IfFileExists` inputs for sections_new/novel_{observer,system,counterfactual}.tex; main.tex conditionally inputs the three *_proofs.tex into the appendix and adds the three .bib files to \bibliography. Abstract, §1 Contributions paragraph and reading paths now point to Part III as the main contribution. The intro's friction framing uses only the existing Case A oracle (Bayes grid estimator R² 0.971 vs probe 0.165); the belief-track numbers are not hard-coded. Page budget ≤70.

## Review item → what was done

### A. Science corrections
- A1 calibration: §4.4 recipe now asks for offset-corrected and affine-recalibrated R²; Case A Step 2 text and Fig. 16b caption say "offset plus rotation": seed 2 corr 0.91→0.70, offset-corrected R² 0.22, recalibrated 0.48, refit 0.82 (expert's full-test-set numbers). Seeds 0/1: from B4 (see "Experiment integration").
- A2 friction: "one fixed friction" removed everywhere (fig. caption, §5.2 demo, Law summary, Case A table, takeaways). Now: compressed toward ≈1; in-range r 0.06, means 1.01 / 1.86, medians 0.89 / 1.04, pooled slope 0.44 [0.35,0.52], r 0.24 [0.19,0.30], heavy tail (all from results.json techniques/T1).
- A3 14% explanation removed; no-push probe flagged as off-distribution (40 zero-force steps vs 4–16-step spans) in §5.2 recipe and App C; logged-push discrepancy left to B2.
- A4a Table 3 (§3.2) maps each technique to exactly one corner; all chapter summaries obey it (graph, action Jacobian, Gramian, counterfactuals = intervention; belief diff, metamorphic, exploitation, monitor quality = behaviour; probes, transfer, surprise = representation).
- A4b operational independence criterion (differ in ≥2 of readout / perturbation / data) in §3.2; every summary states which lines share the encoded-state probes; Ch. 3 argued paragraph no longer claims independence by construction.
- A4c positive control required for null agreement (§3.2, controls table row "planted model", verdict rule, card column); Case A Step 6 reserved for B1.
- A5 invariance (§4.3) rewritten: unregularized linear probes invariant to linear reparametrization; ridge probes, edits, random-norm controls, Mahalanobis support and growth rates are not → whiten; Gramian of fixed readouts invariant (no whitening needed). States that our demos used raw coordinates and the reference package whitens.
- A6 mirror: "borderline under our declared rule"; rule sharpened to "whole interval above 2× floor" (§5.3, §13.1); composition (4.4×) is the clear violation; T2 figure now draws the 2× floor line; summary table updated.
- A7 planner: "mostly winner's curse" removed; percentile 0.57 [0.54,0.60] explained as expected under both mechanisms; error at chosen 0.052 vs 0.046 (disjoint intervals) → mild selection on error; three proposed (unvalidated) discriminating diagnostics in §8.4; Fig. 14 now has (a) error-seeking and (b) winner's-curse panels.
- A8 citations: tracking (CKA attribution removed, 0.3 s), action forecaster (now cited for "accuracy gain under-reports action dependence"), Schäfer (kinematic-consistency statistic; simulated 2-D walker), Mootz (unobservable, unstable, unbounded conditions), Li 2026 (exact-symmetric-mesh result + OOD-stress test set aside), Bhamidipaty (open policy set), counterfactualgap moved to the counterfactual-vs-intervention note, Kwon labelled single-seed, He → Cheung & He (two authors per arXiv listing), DreamerV3 → Nature 640 (2025). Added and verified: Nanda et al. 2023 (BlackboxNLP; read), Jenner et al. 2024 (NeurIPS; read), Taufeeque et al. 2024 (arXiv; read), Garrido et al. 2025 (arXiv; read), Gao et al. 2023 (ICML; read), Rubenstein et al. 2017 (UAI), Beckers & Halpern 2019 (AAAI), Chua et al. 2018 PETS, Janner et al. 2019 MBPO, Lall et al. 2002, Bar-Shalom et al. 2001. Hazineh claim verified in primary text (1-layer model: linear board encoding, interventions not causal) and rewritten precisely. Sutter 2025 (NeurIPS 2025 poster), Sandmann 2026 (NeurIPS 2026 oral), Berger 2026 (RLJ vol. 7; full authors) verified by venue pages.
- A9 abstract: "every tool derived first in LG" → "several tools…"; scaled to "one small recurrent and one small transformer model, toy world, three seeds"; "no counterpart in LLM interp" removed (§1.2 now names relatives).
- A10 errata table: N1–N7 above; N8 Fig. 5 caption "3–16% of the optimum"; N9 every friction R² names its probe (App C lists them); N10 graph described as raw-coordinate; N11 spring-ball Gramian rank 1 at one step, 2 from two steps, friction zero structural; N12 friction 0.016 now needs a null (B3), "believes friction controllable" removed from summaries/tables; N13 1.5×/2.0×; N14 −0.01 to 0.04; N15 friction surprise reinterpreted as possible leak ("uninterpretable until the leak is ruled out"); N16 LG figures set a_t≡0 (App A.6); N17 key rename must be done in experiments/ (writer may not edit it; requested via coordinator); N18 "below zero from two to fifteen steps"; N19 "seven and a half"; N20 11.5%/11.6%; N21 event defined through decoder/fixed readout; N22 TV convention + rewards depend on (s,a); N23 moot (Prop. VE removed per D7); N24 "locally"; N25 exhaustive verdict rule (§13.6); N26 "no false edges under a permissive rule", and edges declared not recovered; N27 0.3 s. Symbol collisions fixed: memory constant γ, surprise η, graph Γ, Gram matrix M, reparametrization χ, kernels 𝒯, projection Π_𝒥, Gramian horizon H_c, DAS horizon H_fit, Jacobian residual r_J, metamorphic maps Φ; RSSM vector no longer symbolized.
- A11 split State verdict ("learned beyond controls" vs "available to the planner") defined in §4.1 and applied to occluded q_x (0.009 margin, 0.99 of oracle) in Case A Step 1 and the summary table; defaults in §13.1.
- A12 key rename: not possible from the writer side (experiments/ is read-only to me); flagged to coordinator.
- A13 friction R² probe named at each use (0.165 visible-regime encoded probe; 0.13 joint prior probe).

### C. Practitioner material
- C1 cost table §13.4: structure written; numbers from B7 (see integration). Protocol table now has a "Needs" column (sim./labels/real executions); DAS, matched edits, decision relevance and exploitation audit are stated to need a simulator or real executions (§7 intro, §7.2 recipe step 2, §8.2, §8.4, porting "No simulator").
- C2 fallback for seeds/twins (checkpoints, multi-head/dropout, fine-tune seeds, re-initialized twin, single model + bootstrap) with what each loses, in §12.2; referenced from defaults.
- C3 assurance-card fields table (§13.7) incl. config ID, ODD, hazard trace, threshold rationale, n/intervals, CAE argument, residual risk, independence, run-time hand-off.
- C4 standards: ISO/PAS 8800:2024 scope (iso.org: development of AI elements not part of the vehicle out of scope), ISO 21448:2022, UL 4600 Ed. 3 (17 Mar 2023, ul.com), EU AI Act 2024/1689, Digital Omnibus = Regulation (EU) 2026/1744 published OJ 24 Jul 2026 (Cuatrecasas summary; dates cross-checked with Orrick 29 Jul 2026): Annex III 2 Dec 2027, Annex I 2 Aug 2028. On-board vs verification-tool distinction; "contributes to", never "satisfies". Article numbers used: 9, 10, 11, 15, 72. No SR 26-2. Clause-level mapping explicitly left to the reader.
- C5 thresholds derived from decisions (§13.2): τ from hazard, counterfactual-ratio band 1±ε/d_max (PushBall: [0.95,1.05] with stated assumed d_max = 0.4; Case A fails at k=1, passes at k=8), monitor operating points; "≈0" and "edges recovered" defined; monitors report detection rate at fixed false-alarm rate + AUROC (§9.1).
- C6 worked guarantee number: text in §9.3 written; per-step miss rates requested from experiments agent.
- C7 no-simulator chapter: driving partial ground truth, log replay (Waymax) and closed-loop sim (CARLA), driving metamorphic relations (DeepTest, DeepRoad), handedness trap, natural-experiment methods, shadow-mode protocol; AUROC 0.72 = triage only; all labelled untested.
- C8 tools table (§13.8) with versions/kinds; nnsight → ICLR 2025, pyvene → NAACL 2024 demos (verified); torch.func, reference WM codebases, CARLA/Waymax added; driving/BEV row (OccWorld ECCV 2024, GAIA-1) added to the families table.

### D. Readability / layout
- D1 empty §12.5 removed (family-tools table merged into Table 2 as a "Toolkit notes" column, labelled untested); App notation table [H] + FloatBarrier; pitfalls table floats before the Part V barrier; no empty headings.
- D2 joint edit defined in §4.2 (with Fig. 13 and the leak argument) before the causal graph uses it.
- D3 demo paragraphs lead with one headline number + lesson; "How the transition treats perturbations" and "How fast imagination drifts" detail moved to App B with an explicit lesson.
- D4 Props 1, 2, 3, simulation lemma, discount stated in words in body; formal statements + proofs in App A. Prop 4 (plan cost) kept in body. Uniform opening sentence (provenance + corner) for every technique.
- D5 Fig 11 (diagonal hatched, shading = accepted response minus random-edit response, grey numbers for rejected cells, 7.5 pt numbers); Fig 17 (one median episode, two panels, occluder labelled); Fig 4/5b legends moved below, distinct styles, clipping stated; Fig 10 legend enlarged and moved outside, 2× floor line added; Fig 12 panel (a) scaled 1.3×, legend below; Fig 19 Case B end-labels spaced; Fig 6 now starts at k=0; Fig 13 interchange labels simplified; Fig 14 two panels.
- D6 newcomer path includes §5.2–5.3; glossary defines posterior/prior (families §), Lipschitz, Mahalanobis, TV, mean-ablation, persistence, CEM, hashed controls.
- D7 cuts: §5.5 + Case A dynamics → App B; Prop VE + A.2 → two sentences; Prop 3 → App A; Prop 6 → paragraph; §4.5 → two short paragraphs (TCAV, logit lens, superposition dropped); ladder → one sentence; Fig 3 merged into Fig 1; App C deduplicated; Tables 2/10 merged.
- D8 placeholders: author/affiliation/contact/acknowledgments kept (author to fill); code link → "code/ directory of the source archive"; competing-interests statement drafted (author to confirm).
- D9 Ch 9 view rewritten ("every monitor *success* we know of was measured against attacks that ignored the monitor"; natural failures also blind monitors); Ch 3 view no longer overstates independence; Ch 1 view argues the dictionary/identification complementarity against the variable-naming objection (cross-referenced from Ch 15).

## Experiment integration (B)
results.json had no "v5" key when I finished; numbers were taken from the tested package's own outputs in code/wmi_audit/out/ (v5_b.json, b1.json, b1_posthoc.json, t1_t6.json, timings_*.json). If the experiments agent writes them into results.json["v5"], the values should be identical; please re-check.
- B1 positive control (Case A Step 6, Table 7; §3.2, §5 and §8 summaries; Case A table): friction-as-input model detected by belief diff (slope 0.69 [0.18,1.20], r 0.31) and 4-step graph (0.135 vs random 0.085, true 0.091); NOT by 1-step graph, probe (twin reads input, 0.91 vs 0.93) or decision relevance (0.50 vs 0.56). Velocity-observed variant did not use friction (slope −0.25). Consequence: "friction not at stake" and "friction edges missed" are now called uninformative; Law claim rests on behaviour, "indicated".
- B2 (§5.2): push-gain correction moves logged median only 1.90→1.69; simulator bias of a 0.86 gain ≈ +0.21; at 8-step horizon the two probes agree (1.09 vs 1.16) — imagined friction is probe/horizon dependent; compression holds at all horizons.
- B3 (§6.3, Lever summary, Case A table): package value 0.012 [0.006,0.018] vs twin 0.005 [0.000,0.010]; shuffled actions 0.011; shuffled labels 0.0001; random directions ≥ trained in all seeds → friction lever not established.
- B4 (Case A Step 2): imagined corr 0.87/0.81/0.70 (encoded 0.93), affine recal 0.76/0.64/0.48, refit 0.82/0.80/0.82, offset-only 0.76/0.57/0.22.
- B5 (Case A Step 5, §8.4): Ω candidate-mean 0.047 [0.043,0.051] vs single 0.046 [0.037,0.056]; exchangeable-error null 0.080 > observed 0.056 (excess −0.024 [−0.034,−0.014]; 3×: 0.239 vs 0.113) → winner's curse, not error-seeking.
- C6 (§9.3, §15): per-step miss rate at τ=0.02 on executed plans 14% (logs 14%); union bound 1.4 (vacuous); 59% of trajectories have ≥1 miss; 3× force: 42%, 94%.
- T5 whitened (§5.4): Mahalanobis edits accept four false edges and lose the p←q edges against the whitened random control → graph is metric-dependent. T4 leak R² 0.036 (§4.5). T6 TPR at 5% FPR 0.21/0.17/0.15 (§12.2).
- B7/C1 cost table (§13.4, Table 11): wall-clock from timings_*.json; DAS and monitor attacks not re-measured (cost_extra.py was killed, SIGKILL) and marked "–".
- Appendix E: 8 verbatim excerpts from code/APPENDIX_D_EXCERPTS.md (pair_mask omitted because its docstring carries a v4 provenance note; planner_audit kept verbatim although one inline comment says "v4 estimator" — ask the experiments agent to reword that comment and regenerate).

## Open / not resolved
- Page budget: 73 pp. without Part III's chapters (target ≤70 was set before the new Part); with three new chapters the total will be well above 70 — needs a decision (e.g., move Case B, App C intervals table and the code appendix to supplementary material).
- results.json key rename (A12) must be done on the experiments side.
- Clause-level standards mapping deliberately not attempted; EU Omnibus number/date from law-firm summaries (verify on EUR-Lex).
- Placeholders still printed by design: author names/affiliations, contact, acknowledgments; competing-interests wording to be confirmed by the author.

## Numbers and sources
All PushBall numbers: experiments/out/results.json (keys case_studies, techniques, revision1–3), CSVs, tech_springball_exact.json, paper_v4/tools/calib.json. New spring-ball surprise shares (≈80% velocity at steady state, ≈even after 8 hidden steps) recomputed from tech_springball_exact.json with the absolute-value share definition used for PushBall (the former "95%" used squared shares). Fig 14b is a constructed illustration (seeded, figures/wc_points.tex), labelled as such.


## v5 integration pass (27 Nov 2026)
Backup before this pass: `../paper_v4_bak_preintegrate`.

**Part III switched on and integrated.**
- `\includenewparttrue`; bibliography = references.bib only (24 Part III entries merged, deduped, provenance notes stripped; 8 recent arXiv entries re-verified on alphaXiv; see REFERENCE_TODO.md).
- Proofs of §§11–13 now subsections A.7–A.9 of Appendix A (inputs in sections/a_proofs.tex, before App. B).
- Cross-references: all resolve (eq:kalman → Eq. 7, prop:probe-ceiling → App. A, sec:state, subsec:lg, subsec:pushball, subsec:physid were already real labels; Shapley's lift ref fixed to subsec:jointedit).
- One voice: new opener §10 (thesis; the friction question Part II left open, answered by the ideal observer; admission rule; notation and testbed paragraph; plan of the part). Chapter openers trimmed of repeated LLM contrasts and linked to one another; notation unified to p_x,p_y,q_x,q_y,μ (axis-letter actions/beliefs renamed; system chapter's coasting velocity v_k → q_k; shadow energy rewritten κp²+q²−κh pq with p position, q velocity; PVE Hessian H → ∇²J to avoid clash with the planner horizon H).
- New §13.7 "What Part III found" (one summary table, tab:cf-summary = tab:p3-summary, for all 11 admitted methods, plus the cross-chapter story) and one consolidated §13.8 "What did not work": gain calibration (with lag figure), orthogonality as certificate, earlier pilot R² 0.08–0.11 explained as a target leak, ι near R²=1, Lie audit, low-band converse of the excitation prediction, Ho–Kalman bound looseness and pooled conserved-form counts, decision-space monitor; plus a part-wide scope statement. Per-chapter failure sections removed; repetition in §§11.3, 12.2, 11.2 limits removed.
- Length: large Part III tables (obs-lg, obs-pb, obs-innov, obs-conflict, sys-oracle, sys-realization) moved to new App. C.1 "Detailed results of Part III"; the orthogonality-conflict discussion compressed to one paragraph. Part III is pp. 39–68 (was 39–70 before tightening).

**v5 science claims now in the text** (all traced in NUMBER_AUDIT.md): A1 seed-dependent calibration with per-seed Table 7; A2 belief diff 0.39 [0.28,0.50] / 0.23 [0.16,0.30] / held-in 0.04 / means 0.99→1.75, medians 0.88→1.03, "strongly compressed toward ~1, not fixed"; A3 push gain explains ~1/5 of the 40-step gap, rest is off-distribution horizon (fitted gain 0.53 vs 0.93–0.99; no-push corr 0.14 [0.09,0.19] at 8 vs 0.04 at 40), linked to §12.3 (dissipation stops after ~15–20 steps; span-40 retrain fixes most); A4/B1 partial positive control with pre-declared verdict row and post-hoc rows (edit slope 0.63 vs 0.02/0.06; direction corr 0.15), null agreement weak, plan-change rate poorly calibrated; A7 winner's curse damped, no error-seeking (null 0.080, excess −0.024 [−0.034,−0.014]); T3 0.012 [0.006,0.018] "weak leakage"; T5 run unwhitened, whitened as sensitivity check (0 true / 4 false); T4 64%/76%; T6 0.21 at 5% FPR; C6 union bound 1.40 vacuous; B5 Ω 0.047 [0.043,0.051]; DAS trivial-rotation pitfall + restarts (§7.2) and interval wording; friction triangulation reframed in §5 summary, §10, §14.1 around S_μ 0.150 / ι 0.036 / ceiling 0.989 with planted control 0.816.
- Abstract, §1 contributions, §16 protocol table (Part III steps added), §18 open problems (ideal observers beyond toy worlds), §19 takeaways updated, modestly scoped (toy testbed, three seeds).
- App. E rebuilt from code/APPENDIX_D_EXCERPTS.md: all 16 excerpts, regenerated after rewording three "v4" comments in the package (belief_diff.pair_mask docstring, stake.planner_audit comment, pushball.py docstring; behaviour unchanged; full suite 104 passed). Text states Part III code lives in `wmi_audit.novel`. Code availability: https://github.com/Bhavith-Chandra/WMI-Tutorial (main.tex, App. E). WorldModelLens citation unchanged.
- Fig. 18 (controllability) panel (a) regenerated from package values; Fig. 14 caption notes it plots the earlier pipeline.

**Open after this pass**
- Length: 114 pp. total (body ~94 incl. references). No restructuring done per instruction; further cuts would need a decision (e.g. Case B or App. C tables to supplementary).
- Notation appendix (App. D) does not yet list Part III symbols (S, ι, 𝖷, G_k, A, d′_twin, PVE, φ_p, J_D).
- §13 (counterfactual) has no fill script; ~45 headline numbers verified by key, the rest not individually traced.
- Fig. 14 and Fig. 18(b) still plot earlier-pipeline data (captioned).
- Author/affiliation/contact/acknowledgment placeholders and competing-interests wording still to confirm.

## v6 revision pass (27 Nov 2026)
Backup before this pass: `../paper_v4_bak_v6pre`. Build: 122 pages, 0 errors, 0 undefined refs/cites, 0 overfull boxes.
New scripts: /home/claude/experiments/novel/v6/; outputs /home/claude/experiments/out/v6_*.json, models out/v6_models/.
Package: `wmi_audit.novel.counterfactual_core.gated_shuffle` (iterative gated shuffled control), `observer_models.AuxFrictionWMNonlinear`
(+ `load_aux(..., nonlinear=True)`); two new tests; full suite 106 passed. All new numbers traced in NUMBER_AUDIT.md §D.

**Science (expert review).**
- Novelty rescoped (abstract, §1 contributions, new §10 "What is old and what is new", every "Prior work and what is new",
  takeaways): classical cores named and cited; contribution = (i) world references, (ii) WM-specific constructions,
  (iii) admission protocol, (iv) findings. New verified bib: Hsu+ 2004, Schoppe+ 2016, Beck+ 2012, Orhan & Ma 2017,
  Geisler 2011, Kakade & Langford 2002, Beechey+ 2023 (SVERL), Covert+ 2020 (SAGE), Hill 2011, Riochet+ (IntPhys, arXiv),
  Piloto+ 2022 (PLATO), Amos & Yarats 2020 (DCEM); lambert2020objective full names.
- Abduction → "per-episode effect" score Ψ (PEHE skill score, rung 2 given history), renamed in text/proofs/tables. Rung-3
  Bayes ceiling computed (0.992→0.997 at K=8): history already identifies friction, so a model-side rung-3 audit was not built.
  Shuffled control: K=12 −2.72 explained (9/82 shuffled rollouts hit walls, 65% of squared error); permutation-averaged
  −1.02/−1.80/−2.60; gated shuffle −0.97/−0.99/−0.95 (≈ theory).
- Free–forced: reframed as non-conjugacy / no LTI model; quadratic-drag counterexample (one-step 0.78 vs 1.56; estimators
  0.31 vs 0.48), script freeforced_nonlinear.py.
- Occluder: 3-seed no-occluder and 3-seed off-centre-band retrains + wall-distance regression/matching. Claim withdrawn: the
  near-band contrast is wall geometry (no-occluder 0.25–0.45; off-centre −0.06–0.08, CIs include 0; matched original seeds
  0.10/0.07/−0.04). σ2/σ1 anisotropy persists without occluder (0.72–0.81).
- Same-pipeline replicas (3 seeds) show the retraining code does not reproduce Case A (G1 0.90–0.95 vs 0.80–0.86). Consequence:
  the white-noise "decisive test" is withdrawn as decisive (10 AR(1) same-pipeline models: high-band error 0.52–2.82; 4/10 have
  no phase lag).
- Flag conditions on the future: stated; causal flag rerun (93% rows; S_μ 0.127; identity residual ≤0.004). Pre-specification
  not documented (stated).
- Prop. contrastive fixed (m<0 condition); VoE oracle sentence fixed; VoE admitted for impulse twins only (β=0.5 magnitude
  miss and friction-family failure disclosed). Ljung prop restricted to OE/FIR; Spearman sentence dropped; phase lead at low ω
  mentioned. Use term: 10-fold residual refit gives use 0.03/0.05 (clear), 3.4 of 10.0 at first-visible p_x.
- Shapley M7 test: prior-averaged friction 0.056 (no better), Bayes-filter friction 0.039 ≈ true 0.038 → not a plug-in
  artefact. Planted head: linear-head caveat stated; nonlinear-head control (S_lin 0.805 vs head 0.821, kNN 0.638) and planted
  spiral code (kNN finds only 0.28 when appended to the state) → friction claim now "linearly readable"; kNN cannot prove absence.
- Decision Jacobian: only velocity (0.40 / 0.35) and friction (0.20) claimed. PVE demoted to diagnostic identity (perf.-diff.
  lemma). Other errata (m1–m10) fixed.

**Reader.** Title block anonymous ("Anonymous Author(s)"), no revision line; acknowledgments "Withheld for anonymous review";
TOC short Part III title, References in TOC; \clearpage before every \part; reading-list self-ref fixed; display-math bug fixed;
abstract 248 words, no "nothing about control" promise; §12 primer (five ideas, spring-ball); MPPI/ESS/LQ/L-BFGS/planted model
defined in §13 intro; "Case A Step k" and "planted model" defined in §2.4; symbols: surprise Σ, coalition 𝒞, stratum 𝒜, score Ψ;
"rung" only for Pearl's ladder ("level" for Fig. 7); italic verdict + one headline per PushBall result; friction headline in
full only in abstract and §11.2; Part III template announced in §10 and in "How to read"; "What did not work" now §14 (closing
Part III, idea/why/lesson items, "Lessons about process"); App. C tables 21–23 at ≥8 pt with stacked intervals; algorithms use
\KwIn/\KwOut uniformly. All caption edits of CAPTION_CHANGES_V6.md applied.

**Open.** Page count grew 114→122 (primer, failures section, larger bibliography font, part breaks). Notation appendix still
lacks Part III symbols. Code-availability URL and competing-interests line still identify the first author (not anonymous).
Fig. 7 TikZ style is named "rung" internally (not printed). Figures agent: abduction figure labels may still say "abduction"/
"half-abducting"; text now says "per-episode effect", "half-shrunk".
