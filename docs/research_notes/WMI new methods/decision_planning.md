# Track 4: Decisions, planning and safety. New world-model-specific interpretability methods

Scope: interpret a world model *through the planner that uses it*. These are new methods for the Stake and Trust chapters of "World Model Interpretability: A Practical Guide" (paper_v4). The guide already has decision relevance by intervention, decision-weighted error (two-point plan-cost bound), the exploitation audit (XGap, selection-induced optimism Ω, error percentile), monitors and their evasion, and conformal tubes. Everything below either goes beyond those or is labelled as literature.

Code and outputs (all run in this session, no retraining):
- `/home/claude/experiments/new_methods_dp/lq_decision.py` → `lq_decision.json` (spring-ball LQ oracle, exact answers)
- `/home/claude/experiments/new_methods_dp/pushball_decision.py SEED` → `pushball_decision_s{0,1,2}_lam0.1.json` (+ `s0_lam{0.01,0.03,0.3}` for the smoothing sweep)
- `/home/claude/experiments/new_methods_dp/pushball_monitor.py SEED` → `pushball_monitor_s{0,1,2}_eps0.01.json`, `s0_eps0.02`

Testbeds. LQ: the lgcore spring-ball (h=0.1, A_of(μ,κ)) with B=[h²,h]ᵀ, which matches the semi-implicit Euler form of A_of. I added a decoupled, cost-free nuisance mode n'=ρn+noise as a planted "readable but decision-irrelevant" variable. Cost Q=diag(1,0.1,0), R=0.1, true (μ,κ,ρ)=(1,1,0.9), average-cost LQR. PushBall: the Case A RSSM checkpoints (`out/model_trained_s{0,1,2}.pt`), test split, t0=24, 200 episodes, the same random goals in [0.1,0.9]², and 256 AR(1) candidate sequences with H=10 (Case A's σ=1 set). Case A's planner is random shooting (argmax), not CEM. To get derivatives I use its MPPI-smoothed version, ā=Σᵢwᵢuᵢ,₀ with w=softmax(R̂/λ), over the same fixed candidates. The ridge probe and the lift L=pinv(Wallᵀ) are those of case_a.py.

---

## 0. Literature digest (formal objects these methods build on)

All of these are in read.md. "Primary" means I read the PDF pages via alphaXiv this session.
- **Value equivalence** (Grimm et al. 2020, 2011.03506, primary). Models m and m̃ are VE w.r.t. (Π,𝒱) iff T^π v = T̃^π v for all π∈Π and v∈𝒱. The VE class shrinks as Π or 𝒱 grows, and depends only on p-span(Π) and span(𝒱) (Prop 1). The MLE model can miss an existing VE model (Prop 3). VAML (Farahmand) is the worst-case-v variant (per Grimm §7; Farahmand's papers were not read).
- **Objective mismatch** (Lambert et al. 2020, ledger FULL earlier). Likelihood and reward decouple. An adversarial last-layer edit keeps LL (4.83→4.85) while reward falls 176→98.
- **Reward-model overoptimisation** (Gao, Schulman, Hilton, 2210.10760, primary). Gold score vs d=√KL: d(α−βd) for BoN and d(α−β log d) for RL. Goodhart taxonomy: regressional ↔ α, extremal ↔ β.
- **Goodhart in the planner** (Bakshi & Bose 2611.09670, primary; authors disclose AI-assisted derivations). Tight change of measure: |Δ(p)−Δ̂(p)| ≤ σ_e·√χ²(p‖q), where σ_e is the spread of the scorer error *over the planner's proposals*. χ²-MPPI at λs=σ is worst-case optimal. No gain can be certified once σ_e ≥ sd(Ĵ). ρ_q on proposals is unrelated to held-out accuracy (0.07 vs accuracy 0.88).
- **Round-trip check / adversarial rate** (Tian, Wen, Li 2611.27124, primary). Execute the plan after every CEM/MPPI iteration. "Adversarial rate" = solved-then-lost fraction: 7 of 13 released-WM combinations lose 14–68%. Predicted cost keeps falling while true cost rises after iteration 11. The fix is an inverse-dynamics penalty on block sums (Wall 0.39→0.76).
- **EFE stopping** (2610.28011, primary). Cost-stall stopping cannot detect post-peak exploitation. Identical cost traces can come with different optimal depths (their App. F).
- **CURE** (Kim et al. 2611.22561, primary). Reg ≤ ε‖α_π*−α_π‖ + predicted-utility gap, a support-weighted certificate. Certified decisions have regret 0.06 vs 0.38. PSNR does not track regret.
- **AD-WM** (2609.30264, primary). Elite regret R_k on a shared candidate bank tracks success (ρ=0.86) better than whole-bank rank (CAD) or MSE. The identity predictor has low MSE and zero action discrimination.
- **DCEM** (Amos & Yarats 2020, 1909.12830, primary). The soft top-k (LML) makes CEM differentiable w.r.t. parameters, used for *learning*, not as a diagnostic.
- Already in the ledger and used here: DRPE 2609.32322, plan-cost/predictability theorem 2607.10362, ordinal exploitability 2605.15960, dithered quantisation 2611.11780, operator-on-F 2607.04464, 2610.05550 (component dominating MSE ≠ component whose repair helps ranking), Events-not-Pixels 2610.29435 (oracle restoration of event transitions removes a median 70% of return error), TrojanWorld 2609.07051, ARB4WM 2606.16605, GSAI 2405.06624, Dual-Frontier 2609.26293 (passive agent-vs-WM blame is non-identifiable).

**Gap the methods fill.** The literature has (i) aggregate decision-aware errors (DRPE, elite regret, σ_e, CURE) and (ii) oracle "repair one component" ablations (2610.05550, 2610.29435). None of it gives (a) a map of which latent/readable directions the *decision* is sensitive to, compared with the world's own sensitivities, (b) an exact, additive split of regret over belief variables and dynamics with interaction handling, or (c) a check that the model prefers plan A over B *for the world's reasons*. None of these has an analogue in LLM interpretability, because they all need a planner's argmax over imagined futures and a world-side counterfactual of the same planner.

---

## M1. Planner-visible error: the Hessian-weighted decision error (value-equivalence diagnostic)

**Question (LLM interp cannot ask).** Which of the model's errors can the planner see? Two models with the same prediction error can have entirely different regret. Is the difference predictable from the model alone plus a planner, without rollouts of every policy?

**Definition.** Let a*(s) be the decision of the planning algorithm run on the true world, â(s) = the same algorithm run on the model (from the model's belief of s), and Q_s(a) the true cost-to-go of taking a at s and then acting optimally. The *planner-visible error* at s is
  PVE(s) = ½ (â(s)−a*(s))ᵀ H_s (â(s)−a*(s)),  H_s = ∇²_a Q_s(a*(s)).
The model's *decision-equivalence class* is the set of models with â≡a* on the deployment distribution. This is Grimm's VE class specialised to Π = {the planner's own policy} and 𝒱 = {the planner's cost-to-go}. Errors outside the class are invisible to this planner by definition.

**Provable properties.**
- *P1.1 (general, second order).* If Q_s is C² near a*, then regret(s) = Q_s(â)−Q_s(a*) = PVE(s) + o(‖â−a*‖²), because the gradient vanishes at the optimum. Prediction errors enter regret only through the action error â−a*, and to second order only through its H-weighted norm.
- *P1.2 (LQ, exact, any size).* For gains K̂ and K*, J(K̂)−J(K*) = tr(Σ_K̂ (K̂−K*)ᵀ (R+BᵀP*B)(K̂−K*)), where Σ_K̂ is the stationary state covariance under the deployed gain. Proof: the standard cost-difference argument for LQR. I believe this is Lemma 12 of Fazel et al. 2018 (arXiv 1801.05039), **not read this session; verify before citing**. It is checked numerically below. Consequence: in LQ the whole regret is the decision-Jacobian error in a Hessian×state-covariance norm.
- *P1.3 (invisible errors).* If a model error leaves K̂=K* (for example an error in a mode that is uncontrollable and cost-free), regret is exactly 0 whatever its prediction MSE. Mirror case: two models of equal MSE can have regret 0 and regret >0.

**Algorithm.** (1) Run the planner on model and simulator from matched states and record â, a*. (2) Estimate H_s by finite differences of the simulator's Q along action directions, or skip H and report sampled regret directly. (3) Report PVE (or regret) next to one-step MSE. Report the ratio and flag *iso-error/different-regret* pairs. (4) For model comparison, rank models by PVE, not MSE.
**Cost.** 2 planner calls per state plus 2·dim(a)² simulator rollouts for H. With no simulator, H must come from a trusted local model, which is the main limitation.

**Verification (LQ oracle, `lq_decision.json`).**
- T1, identity P1.2 over 200 random (μ,κ,ρ) models: max |exact regret − formula| = 5.1e-15 (median regret 0.016, max 0.30; J_opt=1.753).
- T2, planted iso-error control. Friction model μ̂=1.6 vs nuisance model ρ̂=0.9−0.0617, tuned to the **same one-step MSE on logged data (0.00889 each)**. Regret: friction 0.0319 (1.8% of J_opt), nuisance **exactly 0**. Decision Jacobians: true (2.059, 1.342, 0); friction model (2.107, 1.028, 0); nuisance model identical to the truth. The nuisance variable is perfectly readable (it is a state coordinate) and decision-irrelevant: the "readable ≠ decisive" point of §8.1, now with an exact answer.
**Positive/negative controls.** Positive: the friction error (visible). Negative: the nuisance-mode error (invisible, equal MSE).
**Nearest prior work.** Grimm VE (definition only, used for *learning*). DRPE (relevance-weighted error, learned weights). Bakshi σ_e (error spread over proposals). AD-WM elite regret. 2607.10362 (regret ≤ 2 sup error). The guide's two-point bound. New here: the curvature-weighted action-error form, the exact LQ identity used as an audit, and the iso-error planted test as a standard control.
**Failure risk.** Non-smooth Q (contacts, walls: PushBall reflections) breaks the second-order expansion. Discrete or multimodal action sets need the sampled-regret version. H needs a simulator. Status: **proposed; demonstrated exactly on LQ; PushBall version not run (needs Q-Hessians through wall contacts).**

---

## M2. Shapley regret attribution over belief variables and dynamics

**Question.** The agent lost R units of return against the best plan available. How much of that loss is due to the model's *belief* about each variable (position, velocity, friction) and how much to its *dynamics*, with interactions shared fairly? An LLM has no regret, no belief/dynamics split, and no world-side oracle for each part.

**Definition.** Players 𝒫 = {belief-pos, belief-vel, belief-μ, dynamics}. For a coalition S ⊆ 𝒫, run the planner with the corrected parts S set to truth and everything else from the model:
- belief variable v ∈ S → the model's latent is edited along the probe lift so that its readout of v equals the true value (dynamics = model), or the simulator starts from the true v (dynamics = simulator);
- dynamics ∈ S → candidates are scored by the true simulator started from the (partly corrected) decoded belief ŝ;
- v(S) = mean regret of the chosen candidate (true return of the best candidate − true return of the chosen one).
φ_p = Σ_{S⊆𝒫∖p} |S|!(|𝒫|−|S|−1)!/|𝒫|! · [v(S) − v(S∪{p})].

**Provable properties.** These are the Shapley axioms, specialised. (i) *Efficiency*: Σφ = v(∅) − v(𝒫), and v(𝒫)=0 exactly because the fully corrected planner is the oracle over the same candidates. So the attribution splits the whole regret. (ii) *Dummy*: a player whose correction never changes the decision gets φ=0. (iii) *Symmetry* and *additivity* over episodes. (iv) Link to M1, for smooth problems: if regret ≈ ½ δaᵀHδa with δa ≈ Σ_p δa_p, then φ_p ≈ ½ δa_pᵀHδa_p + ½ Σ_{q≠p} δa_pᵀHδa_q. Cross terms are split equally; this is the "Hessian-Shapley" approximation.

**Algorithm.** 2^|𝒫| coalitions (16 here), each one planner call per episode. Dynamics coalitions call the simulator; belief coalitions edit the latent with the probe lift (the guide's joint edit). Report φ, the coalition table (interactions), and the belief-read RMSE per variable. Planted control: inject a known belief bias and check that the right φ absorbs it.
**Cost.** 16 × (planner cost) per episode, 75 s for 200 episodes × 256 candidates on CPU. Beyond ~10 players use permutation sampling.

**Verification.**
- LQ (exact; players = parameter errors μ̂=1.6, κ̂=0.6, ρ̂=0.6): total regret 0.0247. **φ_μ = 0.0237 (96%), φ_κ = 0.00099 (4%), φ_ρ = 0 exactly (dummy)**, sum exact. One-step-MSE shares point the *opposite* way: ρ 97.9%, μ 1.8%, κ 0.2%. The Hessian-Shapley approximation gives 0.0219 / 0.0014 / 0.
- PushBall, 3 seeds (`pushball_decision_s*_lam0.1.json`, P2). Total regret 0.055 / 0.043 / 0.052 (distance units vs best of 256). φ (seed 0/1/2):
  pos 0.0018/0.0017/0.0002; vel 0.018/0.016/0.019; μ 0.014/0.012/0.014; dyn 0.021/0.014/0.019. Shares are about 35% velocity, 26% friction, 35% dynamics and ≤4% position, consistent across seeds. Belief-read RMSE: x 0.007, u 0.12–0.15, μ 0.38–0.40.
  **Planted control** (+0.15 x-belief bias, inserted along the probe lift): Δtotal regret 0.090 / 0.090 / 0.076, Δφ_pos 0.084 / 0.086 / 0.077, so **93% / 96% / 101%** of the planted regret went to the right player. The other players moved by ≤0.01, except dynamics (+0.007 to +0.010, an interaction).
  **Interaction finding.** Correcting dynamics alone barely helps: 0.055→0.052 in seed 0, and seed 1 gets *worse* (0.043→0.048). Correcting dynamics + velocity + friction belief removes almost everything (0.003 / 0.004 / 0.002). Model dynamics and model belief errors are not separable here: replacing the transition by the true simulator pays off only once the filter's belief is right. Single-component repair studies (2610.05550, 2610.29435) would miss this.
**Nearest prior work.** Oracle component repair (2610.05550 center vs response repair; 2610.29435 event restoration); Shapley for features (SHAP); Dual-Frontier 2609.26293, whose passive blame non-identifiability is circumvented here by *active* oracle interventions. New: the coalition game over belief variables *and* dynamics of a world model, with regret as the value, efficiency against an exact oracle, and the planted-bias control.
**Failure risk.** The belief players are only as good as the probe lift. An edit that sets the readout to truth may not set the model's *usable* belief, which is the RolloutFaith/editability issue. The corrected μ readout passes through a probe with R²≈0.17. Shapley of a non-additive game is one convention among several (interaction indices may be preferable). Needs a simulator and a state interface. Status: **proposed; demonstrated (LQ exact; PushBall 3 seeds with planted control).**

---

## M3. Decision Jacobian and decision-relevant subspace (incl. "dark" decision sensitivity)

**Question.** In which latent directions does the planner's *choice* move, and does it move the way the world's best choice would? How much of the decision's sensitivity lies in directions no probe can read? Decision relevance by intervention (the guide) tests one edit at a time. This gives the whole map at once.

**Definition.** For a smoothed planner ā(z) = Σᵢ wᵢ(z) uᵢ,₀ with w = softmax(R̂ᵢ(z)/λ) over a fixed candidate set:
  J_D(z) = ∂ā/∂z = (1/λ) Σᵢ wᵢ (uᵢ,₀ − ā) ∇_z R̂ᵢ(z)ᵀ   (covariance identity).
- Per-variable decision sensitivity: J_D · L_v, with L_v the probe lift of readable variable v. The world counterpart is ∂ā*/∂s_v for the same smoothed planner run on the simulator (central differences).
- Decision-relevant subspace: the row space of J_D.
- Dark fraction: ‖J_D(I−Π_W)‖²_F/‖J_D‖²_F, where Π_W projects onto the probe-weight span. Baseline (d−k)/d for a random gradient. Natural-variation version: R² of J_D Π_W δh for J_D δh over natural latent differences δh.

**Provable properties.**
- *P3.1 (identity).* The covariance identity is exact for any differentiable R̂ (softmax derivative). Hard argmax / CEM elites have J_D = 0 almost everywhere, so smoothing is required. This is the same reason DCEM soft top-k exists.
- *P3.2 (LQ closed form).* With Gaussian proposals u~N(0,σ²I), quadratic cost J = uᵀMu + 2uᵀNs + c, and N→∞, the MPPI mean is the posterior mean ā(s) = −(M + λ/(2σ²)·I)⁻¹N s. So J_D^∞(λ) = −[(M+λ/(2σ²)I)⁻¹N]₀ → −K_LQR as λ/σ²→0 (with terminal cost P* the open-loop first gain equals K*). The smoothing bias is exactly a control-penalty inflation of λ/(2σ²).
- *P3.3 (link to M1).* â−a* ≈ J_D^model δz + (J_D^model L − J_D^world) δs to first order, so per-variable sensitivity mismatches predict where PVE comes from.

**Algorithm.** One backward pass per action dimension through the planner's rollouts (autograd), or the covariance identity from per-candidate return gradients. World side: 2·dim(s) planner runs on the simulator. Choose λ so that the effective sample size (ESS) is ≳ 30; report ESS.
**Cost.** About one planner call plus a backward pass, i.e. 2–3× a planning step.

**Verification.**
- LQ (`T4`, 200k samples, horizon 20). Covariance identity = autograd to ~1e-13. Finite-N vs closed form P3.2: λ=5 (ESS 61,826): (−0.819, −0.652) vs (−0.830, −0.664); λ=1 (ESS 297): (−1.588, −1.167) vs (−1.553, −1.085). Closed form → −K = (−2.059, −1.342) as λ→0, and the open-loop first gain matches −K to 1e-14. **Planted failure:** λ=0.1 gives ESS = 1.0 and the estimate collapses to (−0.0007, −0.0011), although the true derivative of the λ=0.1 planner is (−1.99, −1.31).
- PushBall, 3 seeds, λ=0.1 (ESS 40–44). Covariance identity rel. error ≤ 1e-6. First-action agreement model vs world: r = 0.977 / 0.980 / 0.977. Yet **per-variable decision sensitivities agree only weakly and the model is systematically under-sensitive** (mean |∂a/∂v|, model vs world): x 1.34/1.60, 1.28/1.91, 1.16/1.58; y 0.75/1.70, 0.88/2.15, 0.94/1.60; **u 0.20/0.67, 0.17/0.80, 0.26/0.66; w 0.24/0.80, 0.20/0.78, 0.21/0.78** (velocity about 3–4× too weak); **μ 0.057/0.254, 0.039/0.309, 0.041/0.370** (friction 4–9× too weak). Per-entry correlations model vs world: 0.11–0.52 for position and velocity, 0.04–0.15 for friction.
  This matches the guide's Case A Step 5: velocity edits change plans (0.615 vs 0.273 random), but the change correlates with the world's only at 0.11 [−0.10, 0.31]. Friction is not used. M3 adds the magnitudes and directions.
  Dark fraction: 0.61 / 0.63 / 0.56 vs 0.92 for a random gradient. The planner's sensitivity is concentrated in the 5-dim probe span, but most of its squared norm is still outside it. Over natural latent variation the probe span explains R² = 0.75 / 0.79 / 0.80 of first-order action changes, so **about a fifth to a quarter of decision-relevant variation is "dark"** (not readable by the probes). Sensitivity per unit latent norm along probe lifts is 2–3.5× a random direction for x, y, u, w, and 0.7–1.2× for μ.
  Smoothing sweep (seed 0): λ=0.01 (ESS 1.7): the entries are noise (corr x 0.12, w 0.00) and |J| is inflated 6×. λ=0.03 (ESS 5): corr 0.05–0.24. λ=0.3 (ESS 184): corr 0.20–0.54, the same under-sensitivity pattern. **Positive control**: first-action agreement 0.98. **Negative control**: random latent directions.
**Nearest prior work.** Policy saliency (perturbation/gradient saliency of policy networks), DCEM (differentiates the planner for learning), differentiable MPC (Amos et al. 2018, cited in DCEM, not read). New: the planner-through-imagination Jacobian *compared with the world's* Jacobian of the same planner, per readable variable, and the dark-sensitivity measure tied to probes.
**Failure risk.** It is the Jacobian of the *smoothed* planner, not the deployed argmax (LQ shows the exact bias). It needs ESS ≳ 30. It is local (first order). Finite differences on the simulator break at contacts. The probe lift may not be the model's own coordinates. Status: **proposed; demonstrated (LQ closed form + PushBall 3 seeds).**

---

## M4. Contrastive plan explanation: "why plan A and not B", checked against the world

**Question.** The model preferred plan A over plan B. Which parts of the plan (which actions, when) made A look better to the model? Are those the parts that make A better (or worse) in the world? Did model error decide the comparison?

**Definition.** For action sequences u_A, u_B and the straight path u(α) = u_B + α(u_A−u_B), the per-step attribution of the model's margin m̂ = R̂(u_A) − R̂(u_B) is
  attr̂_k = ∫₀¹ ∇_{u_k} R̂(u(α)) dα · (u_{A,k} − u_{B,k}),
and attr_k is the same with the true return (differentiable simulator). Error attribution: e_k = attr̂_k − attr_k. Flags: *decided by error* if m̂·m < 0. *Right for the wrong reasons* if m̂·m > 0 but corr(attr̂, attr) is low.

**Provable properties.** Completeness: Σ_k attr̂_k = m̂ exactly (fundamental theorem of calculus along the path) and Σ_k e_k = (ε_A − ε_B), the difference in return error. So model error that decided the choice is split exactly over plan steps. Exact flip condition: the decision is error-decided iff |ε_A−ε_B| > |m| with the opposite sign to m.
**Algorithm.** 32-point midpoint rule, batched. One backward pass through model and simulator rollouts per pair.
**Cost.** ~32 rollouts per pair per side.

**Verification (PushBall, 3 seeds, P3).**
- Completeness on the model side: max |Σattr̂ − m̂| ≤ 0.008 (quadrature). World side: median 0, but **17–31% of pairs are off by >0.01**, because the path crosses wall reflections where the gradient is discontinuous. This is a failure mode to report: piecewise-smooth worlds need path splitting at contacts.
- A vs the model's runner-up: decided by error in **43% / 34% / 38%** of episodes (true margin opposite in sign; mean predicted margin 0.026–0.030). Attribution agreement with the world: median corr 0.62 / 0.76 / 0.80. **When the choice was right: 0.82 / 0.82 / 0.90. When decided by error: 0.13 / 0.50 / 0.33.** Agreement of reasons separates sound from error-decided choices.
- A vs the world's best candidate (A≠B in 63–74% of episodes): median attribution corr −0.23 / −0.36 / −0.01. Error attribution is largest on the **first** action and decays monotonically (mean |e_k| 0.043 at k=0 → 0.008 at k=9 in all seeds). Early actions act on the final position through velocity over many steps, and M3 shows the model under-reacts to velocity: two methods agree on one mechanism.
**Nearest prior work.** Chosen-vs-rejected concept contrast (Schut et al. 2310.16410, ledger). Integrated gradients (completeness). AD-WM counterfactual action discrimination. New: contrastive *plan* attribution checked against the same attribution in the world, with the exact error split and the decided-by-error flag.
**Failure risk.** Needs a differentiable simulator or finite differences. Contact discontinuities (shown). Per-step attribution of an action sequence is only one decomposition; per-variable imagined-future attribution needs a richer return. Status: **proposed; demonstrated (PushBall 3 seeds).**

---

## M5. Selection-strength audit with a change-of-measure certificate (literature-adapted, not run)

Run the planner at increasing search strength (CEM iterations, candidate count N, 1/λ) and plot true return, imagined return and their gap against d = √χ²(p‖q) of the planner's final weights over its proposals. The Bakshi–Bose lemma gives the certificate |Δ−Δ̂| ≤ σ_e·d, with σ_e the imagined-return error spread over the proposals (needs simulator labels on ~100 proposals). The 2611.27124 "adversarial rate" (solved-then-lost) is the per-problem counterpart. What is new relative to the guide's exploitation audit (single strength): the curve shape separates regressional (α) from extremal (β) Goodhart in the Gao sense, and the χ² certificate says how hard the planner can search before no gain is certifiable. Verification plan: LQ with Gaussian model error has closed-form σ_e and χ²; PushBall with case_a candidates at N ∈ {16…4096}. **Not implemented here; status: adapted from literature.** Risk: the lemma bounds the *weighted mean*, not the executed averaged plan (their Prop 1 adds a smoothness term).

## M6. Decision-space surprise monitor: a negative result (not shortlisted)

Idea: monitor m_dec = ‖ā(h_post) − ā(h_prior)‖, the replan disagreement caused by the observation, instead of the residual ‖dec(h_prior) − o‖. The exact bound m_dec ≥ ‖Δa_attack‖ − m_dec,clean (triangle inequality) means no attack can move the action by more than threshold + natural decision surprise without firing.
Test (`pushball_monitor.py`, 200 episodes, ℓ∞ budget ε on o_t, 30-step PGD, MPPI λ=0.1, 3 seeds):
- Naive attack (ω=0), ε=0.01: AUROC residual 0.66–0.69, decision 0.63–0.66. At ε=0.02: 0.91 vs 0.84.
- Residual-hiding attack (ω=100), ε=0.01: AUROC residual 0.35–0.36, **decision 0.41–0.44**. At ε=0.02: 0.48 vs 0.53.
- The bound held on every episode but was vacuous. The achieved action change (0.062–0.068) was below the natural decision surprise (0.072–0.079): the hiding attacker pulls the posterior *towards the prior*, so the action moves toward the prior plan and the decision monitor goes down too.
Conclusion: no better than the residual monitor. Both fall below chance under hiding, so two-sided calibration (already in the guide) matters more than the choice of signal. Keep as a documented failure.

---

## Ranked shortlist (best 4)

1. **M2 Shapley regret attribution (belief × dynamics).** Exact efficiency against an oracle. LQ dummy axiom exact, and MSE shares point the opposite way (ρ 98% of MSE, 0% of regret). PushBall planted bias recovered at 93–101% in 3/3 seeds. New finding: belief and dynamics errors interact (fixing dynamics alone does not help). Directly actionable ("fix the filter's velocity belief first").
2. **M1 Planner-visible error (Hessian-weighted decision error / decision-equivalence).** Exact LQ identity (5e-15). Clean iso-error planted control (equal MSE, regret 0.032 vs 0). Gives the guide's "which model errors the planner can see" a theorem. A PushBall version still needs a contact-robust Q-Hessian.
3. **M3 Decision Jacobian + dark decision sensitivity.** Closed form in LQ including the exact smoothing bias, and a planted ESS-collapse failure. PushBall shows near-perfect action agreement (0.98) hiding 3–4× velocity and 4–9× friction under-sensitivity, and ~20–25% "dark" decision-relevant variation. Consistent with Case A Step 5.
4. **M4 Contrastive plan explanation with world check.** Exact completeness. Agreement of reasons separates sound from error-decided choices (0.82–0.90 vs 0.13–0.50). Error mass on early actions, consistent with M3. Known failure at wall contacts.
Not shortlisted: M5 (literature-adapted, not run) and M6 (negative result).

## Caveats that apply to everything here
- Every PushBall number uses the MPPI-*smoothed* planner (λ=0.1) or the argmax over the fixed 256 candidates, not CEM. The task brief says "CEM planner", but case_a.py is random shooting.
- PushBall world-side derivatives use central differences (ε=1e-3) of a simulator with wall reflections.
- Regret is relative to the best of the 256 candidates, not the global optimum.
- Probe-lift edits are the guide's joint edit. Their faithfulness limits M2's belief players and M3's per-variable split.
- The Fazel et al. attribution of the LQ identity is from memory and unverified. The identity itself is verified numerically.
