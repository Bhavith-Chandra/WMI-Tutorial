# Practitioner review of v4: "World Model Interpretability: A Practical Guide"

**Reviewer stance.** ML lead at a robotics / autonomous-driving company. I validate a learned world model (stochastic latents, camera/LiDAR inputs, RSSM or transformer/diffusion backbone, used for planning and for closed-loop sim) before deployment, and I report to a safety/assurance team. For most variables we have no simulator with a state interface.

**Test applied.** Could I run this audit at work next week, and could the output go into a safety case?

**Short answer.** Not next week. I could run part of it in a month. The *method* is the best I have seen for this problem. The pre-declaration discipline, the "strongest control" rule, transfer vs refit, the belief diff, action counterfactuals, the exploitation audit and the pitfalls table are all things I would make my team adopt. But the protocol has only been run on a 64-dimensional deterministic GRU with five scalar variables and a perfect simulator. Every step that matters for my model is either assumed or "proposed, not demonstrated": stochastic latents, pixels, many agents, no simulator, rare hazardous regimes. It gives no cost or time numbers. Most pass thresholds are unexplained. The reporting card is a research summary table, not a safety-case artefact. All five code sketches I tested have at least one bug or gap (details in §5). Three of them crash or give a wrong answer when run as written.

**Practical-usefulness score: 5/10** (see §8).

---

## 1. Walking the playbook on *my* model

I go through Table 6 (`tab:protocol`) step by step, with a DreamerV3-style RSSM on multi-camera input (categorical stochastic latents of 32×32, deterministic state about 4k) and a token/diffusion video model as a second target.

| Step | What I would actually do | Where it breaks or assumes things I lack |
|---|---|---|
| **0 Declare** | Write the declaration doc. This is the most transferable idea in the guide. | The defaults (§12.1) were tuned on PushBall and the guide gives no way to derive them for a new system. "τ of a few s.d. of observation noise and a few % of range" has no meaning for pixels or for a 200 m BEV range. τ should come from the **hazard analysis**, i.e. from what error size changes a safety-relevant decision (e.g. lateral error at a TTC threshold), not from sensor noise. The guide never links a threshold to a hazard. |
| **Seeds** "≥3 trained models, each with untrained twin" | Impossible for a production model. One training run takes weeks on hundreds of accelerators. | The guide needs a fallback: checkpoint ensembles, fine-tune-from-checkpoint seeds, head-only retraining, or "one model + episode bootstrap + stated limitation". It also needs to say what is lost in each case. Cross-seed agreement (Ch. 11) depends on this too, so the *no-simulator* chapter silently assumes the most expensive resource. |
| **1 Collect** "per regime (visible/occluded, contact/free)" | Regimes for us are ODD slices: night, rain, occluded VRU, cut-in, unprotected left. | Hazardous regimes are rare (well under 1% of frames). 500 test episodes per seed gives a handful of samples per regime. The guide needs a **targeted mining / scenario-based sampling** step and a power calculation per regime. |
| **2 State** "margin ≥ 0.05 over strongest control" | Probe for per-agent position, velocity, heading, class, lane assignment. | (a) **Variables are object-centric with variable cardinality.** "Probe for q_x" has no direct analogue when there are N agents. You need BEV-grid probes, slot/query probes, or probes conditioned on a box, and none is discussed. (b) **The presence rule answers a scientific question, not a safety one.** In Case A, occluded q_x has margin 0.009 with R²/oracle 0.99, so the default rule declares it *not present* even though the model carries it almost perfectly (the twin does too). For a safety case I need "is the information available to the planner", not "did training add it beyond the architecture". The guide should split the two verdicts explicitly. (c) The untrained twin of a ViT/video encoder gives very strong random-feature baselines at high width (the guide's own Prop. 1 / Fig. 5). Fine, but it is not said how to choose the ridge penalty fairly at d≈4k with heavy temporal correlation (see bug D1). |
| **3 State in imagination** | Refit on prior samples, 16 samples per start. | "16 samples" is not justified. With categorical latents, "the mean" of the stochastic part is a probability vector, and refit probes on it versus on samples give different answers; which one the planner sees depends on the actor. There is no horizon ceiling without a filter, and the stated fallback ("refit score at k on encoded states") is not a ceiling. For a stochastic world the transfer/refit R² should be replaced or accompanied by a **distributional** score (NLL, CRPS, energy distance, minADE/FDE with coverage). The guide says "compare distributions with coupled noise where you can" and stops there. |
| **4 Law** belief diff, metamorphic, causal graph | Belief diff on **ego dynamics** works well for us: fit a kinematic bicycle model (wheelbase, steering gain, max decel, latency) to imagined ego motion. This is the most valuable technique in the guide for AD. | The guide never gives a recipe for a parametric family beyond friction/restitution. It should show a vehicle-dynamics or rigid-body example. "Parameters within declared tolerance" has no guidance on what tolerance. "Edges recovered" is binary: in Case A the friction edges are missed, so does Case A pass Step 4? The table does not say. **Mirror symmetry is wrong for driving** unless you also mirror traffic rules and map (left- vs right-hand traffic). This is a domain-gate example the guide should include, because it is the first thing someone will get wrong. |
| **5 Lever** ratio in [0.8, 1.25], corr ≥ 0.9, exogenous diag ≈ 0 | Ego action counterfactuals: yes. | (a) [0.8, 1.25] is given without justification. Why ±25% in log space and not a tolerance derived from planner sensitivity? (b) "≈0" is undefined: Case A friction diagonal 0.016, CI [0.013, 0.019] excludes 0. Pass or fail? (c) **The safety-critical Lever for AD is how *other agents* respond to ego actions** (does the model believe the cut-in car yields?). Nothing in the guide addresses action effects on other agents, where neither logs nor a simulator give ground truth. (d) Gradients through categorical latents (straight-through) and diffusion samplers are biased or infeasible. The porting box should say: use finite differences with common random numbers, and give the cost. |
| **6 Intervene** (edits, DAS) | Joint edits on ego state: feasible. | DAS needs **thousands of counterfactual targets from a simulator** (recipe step 2). Without a simulator, Step 6 is simply unavailable for most variables. The porting box says "staged or natural interventions for Lever and edits", which cannot supply 4,000 counterfactual pairs. Say plainly that interchange is a simulator-only tool. The support test (Mahalanobis on 20k latents) is ill-conditioned at d≈4k. Recommend kNN in whitened PCA space and give the dimension. |
| **7 Stake** | Decision relevance with our planner. | Algorithm 1 needs `Plan(simulator, s')` as the world's reference. We have no such thing. Closest substitutes are log-replay closed-loop simulators (nuPlan/Waymax-style) or a privileged planner on ground-truth perception. Neither is mentioned. The exploitation audit needs **real returns for all 256 candidates** (and Ω needs real returns for *unselected random* plans). On a vehicle that means executing random plans, which is unacceptable outside a closed course. Ch. 11 lists "decision outcomes" as able to establish both quantities and never mentions this. |
| **8 Trust** "AUROC holds under adaptive attack" | Residual and ensemble monitors. | No numeric pass threshold. **AUROC is the wrong summary for a rare-event safety monitor.** The safety team will ask for TPR at a fixed FPR per hour of operation, or detection latency. The threat model (L∞ observation perturbation) is a security concern. For SOTIF the primary concern is *natural* functional insufficiency under triggering conditions, and that is exactly the evaluation the case study admits it did not run ("AUROC on natural high-error states was not measured"). |
| **9 Report** | | See §3. |

**Cross-cutting assumptions that do not hold for us.**
- *Deterministic world*: every counterfactual metric (agreement, slope, interchange accuracy) assumes a deterministic simulator. Even with a stochastic simulator the code does not use common random numbers.
- *A handful of named scalar variables*: our "state" is a scene. The guide never discusses which variables to choose. That choice should come from the hazard analysis (Stake first, then State/Law). The guide's order (State → Law → Lever → Stake) is the research order. The **assurance order is Stake-first**: identify the decisions and hazards, then audit only the beliefs at stake. Chapter 11's "Our view" box says this, but the playbook does not follow it.
- *"Probe every layer"* for transformers is cheap at 2 layers and expensive at 48 layers × 10⁴ tokens per step. Give a selection heuristic.
- *No demonstration on any model with stochastic latents, pixels, or more than 5 variables.* AUTHOR_NOTES admits "Not demonstrated: … transformer versions of T1–T6". The porting checklist is therefore untested advice.

---

## 2. Compute, cost, data and time: not stated

The guide states sample sizes (500 test episodes, 1,000 pairs, 4 restarts, 3 seeds), DAS hyperparameters and a few counts in App. B. It **never** states wall-clock, GPU-hours, forward-pass counts, labelling effort, or calendar time, for PushBall or for a realistic model. I cannot plan a sprint from it.

What I need, per technique, is a row like the one below. My estimates are counted in transition steps (one model step on one sample), with E episodes, H horizon, S seeds, n samples per start for stochastic models. **The authors should fill in measured PushBall numbers and a scaled estimate for one realistic model.**

| Technique | Dominant cost (my estimate) | Needs simulator? | Needs labels? | Rel. cost |
|---|---|---|---|---|
| Probes + controls | 2·S·E·T encodes (trained + twin), ridge per variable per regime (×L layers for transformers) | no | yes (partial OK) | low |
| Transfer vs refit | S·E·H·n transitions | no | yes | low–med |
| Surprise decomposition | free with the encode pass | no | yes (for error correlation) | low |
| Belief diff | S·E·40·n transitions + one estimator-validation run | for validation only | no for the fit | low |
| Metamorphic tests | R relations × (2 + M noise resamples) × S·E·H | no | no | med |
| Causal graph | m vars × 2 (edit + random) × states × 1 step | for comparison | yes | low |
| Controllability | per start: jacrev over K-step rollout (≈ d_y backward passes), or 2·K·d_a finite-difference rollouts for non-differentiable / diffusion models | for comparison | yes | med–high (video) |
| Edits + controls | (vars + random + null) × E × H × S, kNN support on a bank | **yes** (matched world edit) | yes | med |
| DAS / interchange | ≈400 × 256 × (K+1) fwd+bwd per fit × 4 restarts × 4 dims × vars × S ≈ 10⁸ step-equivalents for one variable | **yes** (counterfactual targets) | yes | **high** |
| Decision relevance | per episode 3 model Plans + 2 world Plans, each 256 × 10 steps | **yes** | yes | high |
| Exploitation audit | 256 candidates in model *and world* per episode | **yes**, or real executions | no | high / unsafe on road |
| Monitor attacks | 30 PGD steps × fwd+bwd × window × episodes × ω grid | no | yes | med |
| Seeds (S ≥ 3) + twins | S full trainings | — | — | **dominant** for production models |

Also missing:
- **Labelling budget** for "partial ground truth": how many labelled episodes give a usable CI on a probe margin of 0.05? A power curve would answer this.
- **Order and parallelism**: which steps can run concurrently, and what a minimum viable audit looks like in one week vs four weeks.
- **Re-audit triggers**: what must be rerun after fine-tuning, a data refresh, or quantization. Quantization matters: the guide itself cites planners exploiting quantization error.

---

## 3. Is the reporting card usable for a safety case or regulator?

**The guide cites no safety standard at all.** There is no reference to UL 4600, ISO 21448 (SOTIF), ISO/PAS 8800, ISO 26262, the EU AI Act, ISO/IEC 42001 or simulation-credibility standards anywhere in the sources or the bibliography. So nothing is overclaimed. The only assurance claim is in §9.3: "the single most useful number a world-model-based safety case can report". That sentence is reasonable but unsupported. The gap is the absence of a mapping, not inaccuracy.

**The card (Table 7, `tab:card`) is not usable as-is.** It is a variable × target matrix of evidence types with a four-level verdict. For an assurance case it lacks:

1. **Configuration identity**: model hash, training-data snapshot, code version, decoder/probe versions, planner version. These are needed so the evidence is traceable to the deployed artefact.
2. **ODD and scope**: which operating conditions the claims cover. The card has a "shift" column, but no ODD.
3. **Hazard / requirement linkage**: each row should trace to a hazard or safety requirement ID, with the *at-stake* determination (Step 7) as the reason the row exists.
4. **Acceptance criteria with rationale**: currently "default" thresholds with no derivation. An assessor will reject thresholds that are not tied to a risk argument.
5. **Quantified uncertainty per cell**: n, CI method, seeds. A category alone ("established") is not enough.
6. **Claim–argument–evidence structure**: the triangulation verdict is a natural *argument* pattern (three independent evidence legs). Writing it as a GSN/CAE fragment would make it directly ingestible by a safety team.
7. **"Not tested" with justification and residual-risk statement**, rather than a blank.
8. **Independence**: who ran the audit, and whether they are independent of the model team.
9. **Operational monitoring hand-off**: which Trust monitors go to runtime, with operating points (FPR/TPR) and the field data that will re-validate them.

**Suggested mapping table for the authors to add** (one page; clause numbers to be verified against the current editions):

| Guide element | ISO 21448:2022 (SOTIF) | ISO/PAS 8800:2024 | UL 4600 (Ed. 3) | EU AI Act |
|---|---|---|---|---|
| Stake (decision relevance, exploitation) | functional insufficiencies affecting vehicle-level behaviour | AI safety requirements derived from vehicle-level hazards | hazard → claim linkage in the safety case | Art. 9 risk management |
| Metamorphic tests, belief diff, shift | identification of triggering conditions; evaluation of known/unknown hazardous scenarios | AI component V&V; robustness and generalization evidence | validation of ML components and of simulation/tool credibility (if the world model is used as a sim) | Art. 15 accuracy, robustness |
| Trust monitors | measures to reduce SOTIF risk; field monitoring | safety monitoring of AI in operation | runtime monitoring and field-feedback loop | Art. 72 post-market monitoring |
| Declaration (Step 0), reporting card | V&V strategy and acceptance criteria | safety analysis and assurance argument for AI | safety case structure | Art. 11 / Annex IV technical documentation |
| Data / probes / labels | — | data-quality and dataset-lifecycle requirements | data and ML lifecycle | Art. 10 data governance |

Notes the authors should get right if they add this:
- **ISO/PAS 8800** (Dec 2024) covers AI elements in safety-related E/E systems of series-production road vehicles. It does not cover AI elements developed outside the vehicle ([ISO](https://www.iso.org/standard/83303.html)). A world model used only for **offline sim or policy training** may therefore fall outside 8800 and be argued under tool/simulation credibility instead (UL 4600's simulation-validity expectations; ASME V&V 40 / NASA-STD-7009-style credibility frameworks). This distinction, **world model as on-board component vs world model as a verification tool**, is the single most useful thing the guide could add for an assurance reader. It changes which standard applies.
- **EU AI Act**: for road vehicles under EU type-approval (Annex I Section B), the high-risk requirements apply mainly through the type-approval framework, not directly. For robots under the Machinery Regulation (Annex I Section A), the high-risk regime applies directly. The Digital Omnibus on AI, formally adopted in mid-2026, postponed high-risk obligations to 2 Dec 2027 (stand-alone) and 2 Aug 2028 (product-embedded) ([Addleshaw Goddard, 1 Jul 2026](https://www.addleshawgoddard.com/en/insights/insights-briefings/2026/technology/eu-ai-act-ai-omnibus-formally-adopted/); see also [Orrick, Jul 2026](https://www.orrick.com/en/Insights/2026/07/EU-AI-Act-Update-Digital-Omnibus-Finalizes-8-Compliance-Changes)). Any dates in the guide must reflect that.
- Do not claim the audit *satisfies* any clause. Say which evidence it can *contribute*.

**Prop. 9 (world-model-relative guarantees)** is the one result an assurance team would use directly. It needs a worked number: the per-step miss rate Pr(X_t) measured *on the deployed policy's trajectories* in Case A, and the resulting bound at H. Without that, readers cannot see how loose the union bound is (at H=50 and 1% per step it is vacuous).

---

## 4. "Auditing without a simulator": actionable?

**What is good.** Table 9 (what each substitute can and cannot establish) is correct and useful. The rule "self-generated evidence can only flag, external evidence confirms" is right. The shared-error lesson (all seeds agree on the wrong friction) is the most important single finding for practitioners and is well demonstrated.

**What is missing for real deployments.**
1. **It is a 3-page chapter with one demonstrated technique** (cross-seed agreement). That technique needs ≥3 trained seeds, which is the most expensive resource (§1). The other six substitutes in Table 9 get one line each and no recipe.
2. **AD has abundant partial ground truth that the chapter ignores**: 3D box tracks from the perception label pipeline, HD maps, ego odometry/IMU/CAN (near-perfect ground truth for ego state and ego actions), LiDAR depth. With these, State and Law for ego and tracked agents are *checkable*. The chapter treats partial labels as rare ("motion capture, tags"). For driving they are the default, so "no simulator" becomes "partial simulator", and the chapter should be organised around that.
3. **Log-replay and closed-loop re-simulation** (non-reactive or reactive agents) are the industry's de-facto simulator substitute and are not mentioned.
4. **Natural experiments**: the chapter says "if the variation really is unrelated" but gives no method for checking that. Fleet action variation is confounded by driver policy. At least name propensity weighting, instrumental variables (e.g. software-version rollouts, A/B planner configs), and regression discontinuity at planner thresholds.
5. **Metamorphic relations for driving** need examples: weather/lighting changes that should not alter dynamics; inserting a distant parked car that should not alter ego-lane prediction; time-shift invariance; and the left-/right-hand traffic trap. Cite the AD metamorphic-testing literature (e.g. DeepTest, DeepRoad) for credibility with a safety audience.
6. **Decision outcomes on a real vehicle** need a safety protocol: shadow mode, open-loop comparison with the human/production planner, closed-course execution. Executing candidate or random plans to measure Ω on public roads is not possible.
7. **Detector quality**: the best simulator-free detector reaches AUROC 0.72 on a toy. The chapter should state what that means operationally: it cannot serve as a runtime monitor, only as a triage signal for where to spend labelling.
8. **No end-to-end example.** Re-run the Case A audit as if there were no simulator (partial labels on 5% of episodes, a few staged interventions), fill the card, and compare its verdicts with the simulator-backed ones. That one table would show readers what they lose. It is the most persuasive experiment the authors could add.

---

## 5. Code sketches (App. D + §7 DAS): bugs found by running them

I ran each sketch against mock models and a mock PushBall law (scripts in `/tmp/rv/`, not part of the paper). Findings, in order of severity:

**B1. Belief diff for friction: crashes, and the regression is ill-posed even after fixing the crash.**
```python
ok = away_from_walls(pos[e])                 # length 40 (positions)
c = lstsq(vel[e, :-1][ok], vel[e, 1:][ok])   # arrays have length 38 -> IndexError
mu_hat[e] = (1 - c) / h
```
- The mask is computed on 40 positions but indexes 38 velocity pairs, so it raises `IndexError` (reproduced).
- `vel` is 2-D, so `lstsq` fits a **2×2 matrix**, not a scalar c. Worse, with zero pushes the velocity direction never changes, so the 2×2 problem is **rank-deficient**. On perfect simulator data I got the minimum-norm matrix [[9.39, −2.2], [−2.2, 2.07]] for (I−C)/h instead of μ·I. `mu_hat[e] = matrix` then fails.
- Fix: build the mask on velocity pairs (both endpoints and the step between them away from walls), then fit a scalar by pooled 1-D regression, `c = (x@y)/(x@x)` on flattened components. With this fix the true μ is recovered to 4 decimals. App. B describes the fit as `v_{k+1} − a_k h = c v_k`. The sketch should show the action term even though it is zero here, so that it generalizes to the logged-push check.

**B2. Controllability Gramian: wrong axes when there is a batch of starts.**
`imagine(...)[:, -1]` implies a batch dimension, so `jacobian(readout_K, acts)` returns shape (n_starts, d_y, K, d_a). `Jac[:, j]` then indexes the *readout* axis, not the action step, and the sum raises a shape error (reproduced). It works only for a single start. Fix: `torch.func.vmap(jacrev(f, argnums=1))` over starts, then `einsum('nikd,njkd->nij')`. I verified this matches the single-start result. Also: (i) the recipe says "whiten the latent before differentiating", but a Gramian of *refit readouts* with respect to *actions* is invariant to latent reparametrization, so whitening is unnecessary here. Table 8's "whiten" note for controllability is misleading. (ii) For stochastic or categorical latents, state that gradients must go through the prior mean or use finite differences with common random numbers.

**B3. DAS sketch (§7.2): off-by-one between recipe, loss and code.**
Recipe step 2 records targets for k = 0…K_train (K_train+1 entries). Eq. (das-loss) and the code use `y_cf[:, k+1]` for k up to K_train, which needs K_train+2 entries. With targets shaped as the recipe says, the loop raises `IndexError` at k = K_train (reproduced). The same applies to `acts[:, k]`. Make the three consistent, e.g. "record y^cf_1 … y^cf_{K_train+1}". The interchange function itself is correct (orthogonality and `interchange(z, z) == z` checked).

**B4. Joint edit: the random-control norm is wrong for batched latents.**
`random_direction(norm=np.linalg.norm(z_edit - z0))` takes the Frobenius norm over the whole batch: √n times the per-episode edit norm (24.5× for n = 600, reproduced). The random control then becomes far larger than the edit. That biases every "edit vs random edit" comparison (Step 6 and the decision-relevance rates in Step 7) towards making the real edit look *less* specific. Use `norm(axis=-1, keepdims=True)` per episode. Also: the sketch does not whiten, although §4.2 recommends whitening by default. In a correlated-latent mock, the raw minimal-norm edit had a Mahalanobis size about 300× larger than the whitened one, i.e. far off support. `in_support` is asserted on the whole batch, but should filter per sample. `agreement` is pooled over all horizons, while Eq. (agreement) is per k. `simulate(s_edit)` and `simulate(s0)` need common random numbers if the simulator is stochastic.

**B5. Probes: validation split leaks within episodes.**
`choose_ridge_penalty(X_fit, y_fit)` runs on rows that have already been masked and flattened to steps, so the "20% split" is over time steps. Adjacent steps of one episode are nearly identical, so the split leaks and favours too-small penalties. The paper's own Fig. 5b shows this is the quantity that decides whether the twin matches the model. Split by episode (GroupKFold on episode id). Also: the shuffled-label control listed in the recipe is missing from `feats`.

**B6. Stake: minor issues.**
`z0` must be tiled to 256 candidates. Ω uses a single random plan per episode. That is unbiased, but in my simulation the per-episode s.d. was 1.47× that of using the mean over all candidates (2.2× more episodes for the same CI). Use `xgap - np.mean(ret_model - ret_world)`, which also matches the "unselected plan drawn from the candidates" definition in expectation.

**General.** The sketches mix NumPy and PyTorch, rely on undefined helpers (`ridge`, `window`, `in_support`, `random_direction`, `probe_K`), and use PushBall-specific indices (`QX`, `[..., :2]`). The repository link is still a placeholder. I would not hand these to an engineer as-is. Ship a **tested, minimal reference implementation** with an adapter interface (`encode`, `prior_step`, `posterior_step`, `decode`, `sample_noise`) and unit tests on the spring-ball model with exact answers. The spring-ball model is ideal as a test oracle, and the guide does not use it that way.

---

## 6. Tools and libraries table (§12.7)

- It is a paragraph, not a table. For a practitioner it should be a table: library, version tested, families supported, which techniques it implements, licence, maintenance status, access date.
- **TransformerLens, nnsight, pyvene, SAELens**: correctly described in broad terms and real, maintained projects. But: no versions or access dates. pyvene is cited as an arXiv preprint although it appeared as a NAACL 2024 system demo (REFERENCE_TODO already flags this). nnsight should be checked for a peer-reviewed venue. The SAELens URL should be checked for a redirect to the current organisation.
- **WorldModelLens** (arXiv:2606.09936) exists and is the only world-model-specific entry. It is described as "early-stage software" ([arXiv](https://arxiv.org/html/2606.09936)). The **competing-interests placeholder must be filled** because the back matter itself says the statement covers involvement with the cited libraries. Readers will weigh the recommendation by it. State which techniques of the guide it implements and whether the guide's numbers were produced with it. AUTHOR_NOTES suggests they were not.
- **Missing, and expected by an AD/robotics reader:**
  - `torch.func` (jacrev/jvp/vmap) for Jacobians and Gramians.
  - Captum, for attribution baselines.
  - Reference world-model codebases to hook into: DreamerV3 (JAX), community PyTorch ports, TD-MPC2, DIAMOND, IRIS. This matters because "where is h_t vs the stochastic state" differs per codebase.
  - Closed-loop and log-replay simulators as partial ground truth (CARLA, nuPlan, Waymax, MetaDrive).
  - AD world-model families in Table 2 (BEV/occupancy and driving video models, e.g. GAIA-style, OccWorld-style, Cosmos-style). The family table has no driving-specific family, although most deployed driving world models are BEV/occupancy or video.
  - Evaluation suites for physical plausibility of video models.
- The closing line "if you build world models, build [a simulator] alongside" is good advice for researchers. For deployment teams it should say *what* to build: a state-labelled log-replay harness.

---

## 7. What would make this the document I hand to my team, and what to cut

**Add (in this order):**
1. **A worked audit on a realistic model class**: an RSSM with stochastic categorical latents on pixel input (e.g. DMC or a driving sim with privileged state), run end to end through the playbook, with the card filled and *the cost table measured*. Until then, the porting checklist is untested advice.
2. **A Stake-first assurance version of the protocol**: hazards → decisions → at-stake beliefs → targeted State/Law/Lever/Trust tests → card rows. Keep the current research order as an alternative.
3. **Threshold derivation**: a short subsection on deriving τ, ratio bands and monitor operating points from planner sensitivity and hazard severity. Show one derivation for PushBall. For instance, the counterfactual-ratio band that keeps regret below X.
4. **A safety-case-ready card** (§3 list) plus the standards mapping table, and the "on-board component vs verification tool" distinction.
5. **A cost/data/time table** (§2) and a one-week / four-week minimum-viable-audit plan.
6. **A tested code package** with adapters and spring-ball unit tests. Fix B1–B6.
7. **A no-simulator worked example** (§4 item 8) and the AD-specific substitutes (log replay, perception labels, ego odometry).
8. **Monitor evaluation at operating points** (TPR at fixed FPR, detection latency) on *natural* failures, not only adversarial ones.

**Cut or move to an appendix (for the practitioner path; keep for the researcher path):**
- The vocabulary primer and the LLM-vs-world-model comparison (keep one paragraph).
- The spring-ball derivations of Ch. 2 and Fig. 5/6 details (keep the lessons as one-line rules; the exact computations belong in an appendix, and as unit tests).
- Dynamics analysis / readout growth rates / Lyapunov discussion (§5.5 and the App. D paragraph). It is marked optional and is the least actionable tool.
- Case B patching narrative (keep the two rules, already in §7.3).
- Open problems (Ch. 14) and the annotated reading list, for the practitioner path.
- Repeated "What it can and cannot show" prose where Table 9 or the pitfalls table already says it.
These cuts would free 8–10 pages for items 1–5 at roughly constant length.

**Keep as is (these alone justify reading the guide):** the Step 0 declaration discipline; "report against the strongest control, name it, call uninformative tests uninformative"; transfer vs refit with the calibration plot; the belief diff with estimator validation and confound-avoiding probes; action counterfactuals with off-policy alternatives; the exploitability gap / Ω separation with the error-percentile test; the "agreement is not truth" lesson; the pitfalls table (I would print it as a review checklist).

---

## 8. Score

**Practical usefulness: 5/10.**
- +3 for methodology that is correct, well controlled, and full of failure modes I would otherwise rediscover the hard way.
- +1 for the playbook structure, declaration step and pitfalls checklist.
- +1 for an honest no-simulator chapter with the right epistemics.
- −2 for no demonstration on stochastic or pixel or multi-agent models: the porting advice is untested.
- −1 for no cost, time or data figures.
- −1 for no link to hazards, thresholds or standards: the card is not safety-case ready.
- −1 for code sketches that crash or give wrong answers.

With fixes P0–P1 below, I would expect 7–8/10 and would hand it to my team.

---

## Prioritized fixes

**P0 (blocking for practitioner use)**
1. Fix code bugs B1 (belief-diff mask and rank-deficient 2-D regression), B2 (Gramian batch axes), B3 (DAS off-by-one), B4 (per-sample random-edit norm), B5 (episode-level validation split). Add the missing shuffled-label control. Publish the repository with tests.
2. Add a cost/data/time table per technique (measured on PushBall + scaled estimate), and state which steps need a simulator, labels, or real executions.
3. Give a fallback for "≥3 seeds + twins" when retraining is infeasible, and state what each fallback loses (this also affects Ch. 11).
4. Split the State verdict into "learned beyond controls" (scientific) and "available to the planner" (safety). Fix the default rule's behaviour on cases like occluded q_x (margin 0.009, R²/oracle 0.99).
5. State that interchange/DAS, edits with matched world interventions, Algorithm 1 and the exploitation audit **require a simulator** (or unsafe real executions). Mark them as such in Table 6 and the card.

**P1 (needed for a safety/assurance audience)**
6. Add the safety-case-ready card fields (config ID, ODD, hazard trace, acceptance-criteria rationale, n/CI per cell, CAE/GSN argument, residual risk, independence, runtime hand-off).
7. Add a one-page standards mapping (SOTIF, ISO/PAS 8800, UL 4600, EU AI Act as amended by the Digital Omnibus), phrased as "evidence contributes to", not "satisfies". Explain the on-board-component vs verification-tool distinction and simulation-credibility frameworks.
8. Derive thresholds from decision sensitivity or hazard severity. Define "≈0" and "edges recovered". Say whether Case A passes Steps 4–5 under the defaults.
9. Replace AUROC-only monitor criteria with operating-point metrics on natural failures. Give a numeric pass rule.
10. Give a worked number for Prop. 9 on the deployed policy's trajectories.
11. Add distributional metrics for stochastic models (NLL/CRPS/energy distance/minADE with coverage) and justify the "16 samples" default with a convergence check.

**P2 (makes it the document I hand over)**
12. Run one realistic end-to-end audit (stochastic latents, pixels).
13. Expand Ch. 11 with AD/robotics substitutes (log replay, perception labels, ego odometry, causal methods for fleet natural experiments, AD metamorphic relations including the traffic-handedness trap, a shadow-mode protocol for decision outcomes) and a no-simulator re-run of Case A compared with the simulator-backed verdicts.
14. Add a Stake-first assurance ordering of the protocol and guidance on choosing variables for object-centric scenes.
15. Turn §12.7 into a versioned tools table. Add `torch.func`, reference world-model codebases and closed-loop simulators, and add a driving/BEV family to Table 2. Fill the competing-interests statement.
16. Cut or move the material listed in §7 for the practitioner path.
