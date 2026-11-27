# Learner review: "A Tutorial on World Model Interpretability" (v3, draft of 26 Nov 2026, 67 pp.)

Reviewer persona: a first-year ML PhD student. I know deep learning, basic probability and linear algebra, and I have trained a few models. I have never studied interpretability, causal abstraction or model-based RL. I read the PDF start to finish (text plus page renders at 60 dpi) to find out whether it would let me audit a world model myself.

---

## 1. Verdict: does this teach me? **6 / 10**

**What works.** The tutorial's best ideas really do teach:

- The three pillars (Fig. 1, p.5) gave me a structure I kept using.
- The encoded-versus-imagined distinction (§2.1, Fig. 2) is clear.
- The linear-Gaussian examples changed how I think, which a tutorial should do:
  - an untrained RNN matches the Kalman filter (Fig. 5, p.14);
  - probe directions are not encoding directions (Prop. 5 and Fig. 9, p.23–24);
  - a transferred probe fails under a lossless rotation (Fig. 12, p.28).
- In §6 the boxes follow the pattern "First attempt → What the controls show → Reading the result" (Step 1, p.33; "a failure that is not one", p.35; friction interchange, p.38; the invalid patching design, p.43). This is the best teaching in the paper: it shows how the wrong answer gets caught. Case B's attention → ablation → patching sequence (p.42–43) was the first time I understood activation patching.

**Why it isn't higher:**

1. **It assumes the interpretability background it says it doesn't need.** It says it is written for RL people, but the first 12 pages are full of LLM-interpretability terms I could not decode (unembedding, logit lens, path patching, SAEs, CKA, RSA, TCAV, Myhill–Nerode, steering).
2. **The hardest tool can't be implemented from the text.** That tool is interchange intervention / DAS (§4.5), and the case study relies on it.
3. **Section 4 is ordered for the authors, not the learner.** The readout of imagined states, which every rung needs, comes last (§4.7).
4. **Sections 3–5 keep quoting PushBall numbers before I know the model, the planner or τ.** Section 6 then repeats them.
5. **I could not turn it into a procedure for my own model.** The case-study model avoids the hard parts of a real audit: pixel observations, a stochastic posterior/prior RSSM, and no simulator. Table 8 is a reporting checklist, not a protocol.
6. **About a quarter of the body reads as a survey of 2026 preprints.** Examples: §3.3–3.5, §5.5–5.6, §8. I can't evaluate those citations, and the case study never demonstrates the tools they describe.

With the fixes below it could be an 8–9.

---

## 2. The ten biggest learning obstacles (ranked), with fixes

### 1. Jargon is front-loaded before it is defined (p.4 Table 1; p.9 Table 3; p.10 Fig. 3; abstract)

- **The problem.**
  - Table 1 is written for LLM-interpretability readers: "unembedding W_U", "logit lens", "patching swaps activations between prompts", do(a_t), "delusional exploitation".
  - Table 3's "Best-fit tools" column and Fig. 3 list ~20 tools before any of them is explained: path patching, SAEs, CKA, RSA, TCAV, Lyapunov rates, Myhill–Nerode probes, logit-lens analogues, steering.
  - Some terms are never defined anywhere:
    - "Myhill–Nerode" (appears once, in Fig. 3);
    - "logit lens";
    - "delusional exploitation" (defined only implicitly on p.30);
    - "residual stream" (used from p.8);
    - "teacher forcing" (only in App. B).
  - Activation patching, which the abstract and §1.2 treat as known, is defined on p.20.
  - Reading pp.4–10, I had no idea which of these I needed to know. Fig. 3 felt like a map of a country I hadn't visited.
- **Fix.**
  - Move Fig. 3 and the tools column of Table 3 to the end of §5, or into §8 as a recap, where they would be useful.
  - Rewrite Table 1 so that each row is understandable without LLM knowledge. One option is a "what you'd do in an LLM" column with a one-line gloss.
  - Add a ½-page "Toolbox in one sentence each" box at the end of §2: probe, control, edit/steering, activation patching, interchange, SAE, CKA. Each entry gets one sentence and a pointer to its section.
  - Delete Myhill–Nerode or explain it.

### 2. No end-to-end "how do I run this on *my* model" protocol; the case model avoids the hard parts (§2.5 p.11; §6; Table 8 p.46)

- **The problem.**
  - The PushBall RSSM differs from a real world model in three ways:
    - it is deterministic, with no posterior/prior split, which Table 3 calls *the* blind spot of RSSMs;
    - it observes a 2-D position, not pixels;
    - its planner is introduced only at Step 5 (p.39).
  - So I don't know how to:
    - pick z in DreamerV3 (h? z? their concatenation? sample or mean?);
    - build the "observation baseline" when observations are 64×64 images;
    - roll out a stochastic prior (sample, average, couple seeds?);
    - get ∂_s F and an "exact Lipschitz constant 1.030" from a simulator that isn't differentiable;
    - set friction mid-episode in a simulator.
  - There are no decision rules:
    - When is a margin "present"? 0.05? A confidence interval that excludes 0?
    - How do I choose τ, H, the number of pairs or the number of episodes?
  - Table 8 says what to report, not what to do or in what order.
  - "What if I have no simulator?" gets only TCAV (§3.4) and a few sentences in §8.3.
- **Fix.**
  - Add a 1–1.5-page **"Audit protocol"** section, between §5 and §6 or as §6.0. It should be numbered steps with these fields: input, output, controls, default thresholds, and typical failure.
  - Then add a **"Porting to your model"** box covering:
    - RSSM posterior vs prior and which tensor to probe;
    - pixel observations (baseline = same probe on a frozen random CNN or on PCA of a pixel window);
    - stochastic rollouts;
    - finite-difference world Jacobians;
    - estimating L;
    - what changes with no simulator (only Pillar I and behavioural Pillar II).
  - State default thresholds, e.g. "call a variable present if the margin's CI excludes 0 and the margin is >0.05".

### 3. Interchange intervention / DAS can't be implemented from the text (§4.5 pp.24–26; Step 3 p.38; App. D)

- **The problem.**
  - Causal abstraction gets one sentence.
  - Eq. (22) appears with base/source/U/P_J, but the text never says:
    - how U is fitted (objective, optimizer, training pairs);
    - how the subspace dimension is chosen;
    - what "read through the decoder" means for a velocity subspace;
    - why τ = 0.02 is appropriate for velocity read out as position.
  - The normalized metric "(rIIA − IIA_null)/(Acc − IIA_null)" is introduced in one sentence.
  - Fig. 20's y-axis label γ^IIA_{n,r} is never defined.
  - Appendix D has code for every step except interchange.
  - This is the method the tutorial calls its strongest Pillar II test, and the friction-interchange lesson (p.38) is one of its best. I could follow the lesson but not reproduce it.
- **Fix.**
  - Add a concrete PushBall walk-through before Eq. (22): "base = episode A, source = episode B, swap the velocity subspace, the simulator copies B's velocity into A's state". Add a small figure showing the two balls.
  - Give the DAS training loss in one equation, e.g. MSE between the readout of the interchanged prediction and the counterfactual simulator outcome.
  - Add a DAS code snippet to App. D.
  - Define γ in the Fig. 20 caption.

### 4. Section 4's order works against the reader (pp.18–28)

- **The problem.**
  - §4.7 says "every rung needs a readout of imagined states", yet it comes *after* all three rungs.
  - Before the ladder (§4.4–4.6) the reader gets Jacobians (§4.1), optional Lyapunov exponents (§4.2) and transformer circuits (§4.3).
  - I hit the commutation diagram (Fig. 7, drawn with tangent spaces T_zZ) before I knew why commutation mattered. That is the natural place to give up.
- **Fix.** Reorder §4 as follows:
  1. reading imagined states (transfer/refit);
  2. Rung 1;
  3. Rung 2;
  4. Rung 3;
  5. local tools (Jacobians, Jacobian residual);
  6. circuits in token models;
  7. occlusion stress test.

  Also:
  - Move §4.2 Lyapunov (and Prop. 9, Alg. 2) to an appendix; it is already marked optional.
  - Drop the right half of Fig. 7, the tangent square. Eq. (15)–(16) say the same thing in plain matrices.

### 5. Case-study numbers are cited in §§2–5 before the case study, then repeated (dozens of "(Section 6.1)" references)

- **The problem.** Examples of numbers quoted ahead of the case study:
  - "advantage of about 0.7… shrank to 0.05" (p.14);
  - "residual 0.37 vs 0.50" (p.19, again on p.39);
  - readout growth rates (p.20, repeated verbatim on p.38);
  - "mean-form bound reaches 3.8… 1.1^16 = 4.6 against 1.03^16 = 1.6" (p.22; p.35 instead gives 7.0 for L = 1.1, which looks like a contradiction until you realise the two pages quote different quantities);
  - "0.45 vs 0.82" (p.28, repeated on p.35);
  - "ratio 0.88… 1.28" (p.27);
  - planner results (p.30).

  Each time, I didn't yet know the model, τ, the readout or the planner, so the numbers were noise. They also spoil and duplicate §6. Some examples recur 3–4 times:
  - Xie & Alanwar's occluder (pp.2, 5, 17, 28);
  - "17% of friction" (pp.14, 34, 41, 49);
  - "twin carries horizontal velocity" (pp.14, 28, 34).
- **Fix.**
  - In §§3–5 illustrate with the linear-Gaussian model only, plus at most one sentence per tool: "Step k of §6 shows this on a trained network."
  - Keep each PushBall number in exactly one place (§6), with intervals in App. B.

### 6. The "abstraction defect" (Def. 2, p.12) is too abstract to anchor anything

- **The problem.**
  - Def. 2 has five symbols, an intervention pair (I_M, I_S), a distribution D and a readout class G. Its name, "abstraction", is never explained.
  - It never says how I_M is constructed for "setting a readout's value"; that only arrives on p.23.
  - The LeCun energy-based-learning analogy pulled me away from the subject.
  - After §2.7 the defect is barely used: no result in §6 is reported as a Δ_k.
  - The key lesson of the section, "every result is only evidence against its strongest control", is excellent but buried in the last paragraph.
- **Fix.**
  - Replace the definition with a small table of PushBall instances. Columns: tool | k | I_M | I_S | D | G | control. Rows: probe, edit, rollout test, shift.
  - Explain "abstraction": the simulator's variables form a high-level model of which the network should be an implementation.
  - Cut the energy analogy.
  - Promote "report against the strongest control" to a boxed rule.

### 7. The linear-Gaussian prerequisites are not actually provided (§2.6 p.11; §4.7 p.27)

- **The problem.**
  - §1.2 says "no background in dynamical systems is assumed". Yet p.11 uses all of these without explanation:
    - the steady-state Kalman filter;
    - the gain "fixed by the Riccati equation";
    - stationary covariance;
    - "discrete Lyapunov equations";
    - an "injective P" with transition PAP⁺.
  - I had to stop and work out why the encoder update is (I−KC)A while the imagined transition is A: imagination has no observation. The text never says so.
  - §4.7's whitened rotation S_θ = L_s R_θ L_s⁻¹ came with no intuition.
- **Fix.**
  - Add a 6–8-line box covering:
    - Kalman filter = the optimal running estimate;
    - the gain is a fixed matrix you can compute;
    - stationary covariance = the spread of states in the long run, solved by a linear equation (scipy one-liner);
    - "you only need to know these are computable".
  - Add one sentence on the encoded vs imagined update in the linear model.
  - In §4.7 say in words: "rotate the coordinates in a way that preserves information".

### 8. Pillar III is muddled: the planner, Algorithm 1 and the exploitability gap (§5.2–5.4 pp.29–31; Step 5 p.39; App. D)

- **The problem.**
  - The PushBall planner (random shooting, 256 candidates) first appears on p.39. Before that, Algorithm 1's "a* ← planner run in the simulator from s′" made no sense to me. Which planner? With what model?
  - π is a distribution in line 8 but is compared as a single action in line 9.
  - Eq. (27) defines XGap = R̂(π̂) − R(π̂), the chosen plan's optimism, which the App. D code computes (`xgap = ret_model[chosen] − ret_world[chosen]`, i.e. 0.056). But the text and Fig. 21 report "exploitability gap 0.046", which is the chosen plan's optimism *minus* a random plan's.
  - I spent a while trying to reconcile these.
- **Fix.**
  - Introduce the planner in §2.5, next to the model.
  - State in Algorithm 1 that the same planning algorithm is run with the simulator as its model.
  - Make Eq. (27), the text and the code use one definition, or name the random-baseline difference separately.

### 9. Notation slips and contradictions that cost me rereads

- **Contradictory advice on control tasks (p.14).** The control-task bullet says a random label per position cell is a bad control, because it "measures how accessible position is". The Pitfall box right after it uses exactly that control (MLP gets 0.828) as its evidence. Meanwhile App. B uses shuffled labels across episodes.
- **ζ̂, ζ in the edit-agreement formula (p.23)** are undefined, and the formula renders garbled in the PDF.
- **Variable names change between text and figures.** Velocity is written q_x, q_y in the text but u, w in Figs. 16b, 18 and 23; position is x in Fig. 23.
- **C has two meanings**: the observation matrix and a plan cost.
- **"Mean-form bound" (pp.22, 35)** is never defined.
- **"Fails in two seeds (0.56 and 0.02)" (p.35)** leaves me asking why 0.56 counts as a failure. There is no stated threshold.
- **Fig. 16's panel title says "seed 1"** while the caption says "median seed".
- **Eq. (4)'s argmax sum** has no range on k.
- **The Appendix D steps run in the order 1, 3, 2.**
- **Fig. 18** is unreadable at normal zoom: four line styles in black and grey.
- **Fix:** correct each of these.

### 10. Survey-style subsections and tools that are taught but never demonstrated (§3.3–3.6, §5.5–5.6, §8.1, §8.3; references)

- **The problem.**
  - These subsections are mostly strings of "in X, Y was found (Author, 2026)". The paper says itself (p.44) that SAEs, TCAV, CKA/RSA and retrieval are not run on PushBall.
  - §5.5 (ε_opt, Prop. 8) proposes a quantity, conjectures about it, and says it has never been measured.
  - For a learner each citation is a claim I can't evaluate. 138 references, many flagged "consulted only through an AI-generated or secondary summary", don't help.
  - The release code is "TODO" in three places, so I can't run anything.
- **Fix.**
  - Compress §3.3–3.5 into one ~1-page "tools that need no labels" subsection: SAE with Eq. (11) and the validation tip, and TCAV with Eq. (12). Drop attribution to a paragraph.
  - Cut §5.5 to a paragraph or move it to §8.3.
  - Keep §5.6 only as the Tip box plus the Case A result.
  - Prune references to the ~60 that a learner would follow.
  - Release the repo.

---

## 3. Section-by-section reading log

**Abstract and contents (p.1–2).**
- The abstract promises a lot: five families, three stages, hands-on protocols.
- "Recurrent state-space, value-equivalent, token, joint-embedding" were meaningless to me here. That's acceptable in an abstract.

**§1.0 Introduction (p.2).**
- Motivating failures (friction ignored, occluded object lost) are vivid and good.
- Citation density is high; seven 2025–26 preprints in one paragraph.

**§1.1 Why now (p.2–3).**
- Reads like a grant proposal. It could be half the length.

**§1.2 Audience and scope (p.3).**
- "We assume no causal inference or dynamical systems" is not true in practice (see Obstacle 7).
- "What is new here" (p.3–4) listed five constructions I couldn't yet understand. This belongs in §8, not before I know what a probe is.

**§1.3 Table 1 (p.4).**
- **Lost.** Written for LLM-interpretability readers. I reread it after §4 and only then did it make sense.
- The rows "Nature of computation" and "Downstream usage" are the valuable ones.

**§1.4 Pillars and Fig. 1 (p.5).**
- **Very helpful.** Fig. 1 is the best figure in the front matter. I returned to it often.

**§1.5 Roadmap (p.6).**
- Good. The "reader in a hurry" path is useful.

**§2.1–2.2 (p.6–7).**
- §2.1 (physics-engine analogy; encoded vs imagined; the world is queryable) is excellent.
- Table 2 is fine, but "readout class G" and "intervention do(·)" are named without intuition.

**§2.3 Definition 1 (p.7).**
- Eqs. (1)–(4) are fine for an ML student.
- The planner equation has no range on the sum.

**§2.4 Five families (p.7–9).**
- The paragraphs are readable.
- Table 3's tools column and Fig. 3 (p.10) are jargon dumps (Obstacle 1).
- Fig. 3 didn't help me at this point; it would make a good recap.

**§2.5 PushBall (p.9–11).**
- Clear, and Fig. 4 helps.
- "Each feature has a purpose" is great pedagogy.
- The model paragraph is fine, but the planner isn't mentioned (Obstacle 8).
- The numbers 0.0185 / 0.052 / 0.030 are useful context.

**§2.6 Linear-Gaussian (p.11).**
- **Difficulty jump.** Riccati, the Lyapunov equation and the pseudoinverse transition all arrive at once, and I reread the page twice.
- The lesson "claims about coordinates are meaningless" is great but deserves a box.

**§2.7 Abstraction defect (p.12).**
- **Lost.** Too abstract (Obstacle 6).
- The final paragraph on controls is the most important sentence so far, and it's buried.

**§3.1 Probing (p.12–15).**
- Fig. 5 and Prop. 1 are **the best teaching moment in the paper**. I genuinely learned that a probe accuracy of 0.8 can mean "remembers 8 observations".
- The control-task bullet contradicts the Pitfall box below it (Obstacle 9), and I reread it three times.
- The "oracle estimator" is mentioned but I don't know how to build one until App. B.

**§3.2 Prop. 2 (p.15).**
- The proof is fine.
- "Transported by ψ" is undefined. The takeaway (claim subspaces, not coordinates) repeats §2.6.

**§3.3–3.5 SAE, TCAV, attribution (p.15–16).**
- Survey mode. These are never used later in the paper.
- The SAE validation Tip is useful; the rest I skimmed.
- **Boring/overlong.**

**§3.6 CKA, RSA, retrieval, Prop. 3 (p.17).**
- CKA is defined, so that part is fine.
- Prop. 3 (observability) is elegant. The sentence "a minimal value-equivalent model contains exactly the part that can influence reward" is a great payoff.
- The MuZero citations are survey material.

**§3.7 Table 4 (p.18).**
- Useful. The closing paragraph ("Stage I establishes at best…") is excellent.

**§4 intro and Fig. 6 (p.18–19).**
- Pearl's ladder is a nice frame, though I didn't know Pearl. One sentence on the original ladder would help.
- Fig. 6 is OK.

**§4.1 Jacobians (p.18–19).**
- Eq. (15) is understandable.
- Fig. 7's right panel (tangent spaces) intimidated me and added nothing.
- "Jacobian residual 0.37 vs 0.50" came with no context (Obstacle 5).

**§4.2 Lyapunov (p.20).**
- I skipped it as advised.
- It is still referenced in the §6 summary ("five first analyses… latent Lyapunov exponents"), so skipping it isn't entirely safe.

**§4.3 Circuits (p.20–21).**
- First definition of activation and path patching, 16 pages after first use.
- The adaptations to world models are good. The Pitfall box is good.

**§4.4 Rung 1, Prop. 4, Fig. 8 (p.21–22).**
- Prop. 4 is clean, and Fig. 8 is helpful.
- "Closed variables" is a good, clearly explained concept.
- The last paragraph (mean-form bound, 1.1^16) confused me (Obstacle 5).

**§4.5 Rung 2 (p.22–26).**
- **The longest and hardest stretch.**
- Edits, controls and informative pairs are understandable.
- ζ is undefined.
- Prop. 5 and Fig. 9 are excellent: "a perfect world model looks wrong under a careless edit" is memorable.
- **Got lost** at interchange/DAS (Obstacle 3).
- Definition 3 and Fig. 10 are OK.
- Corollary 1 and Fig. 11 are dense, and §6 says the corollary doesn't apply to the case study. I wondered why I'd read it.

**§4.6 Rung 3 (p.26–27).**
- Clear and short; the linear sanity check (ρ = β) is nice. Good.

**§4.7 Transfer vs refit (p.27–28).**
- The concept is great and Fig. 12 is convincing.
- It is misplaced (Obstacle 4).
- The S_θ construction is opaque.

**§4.8 Occlusion stress test (p.27–28).**
- The four-part recipe (i)–(iv) is the first place I knew exactly what to DO. More of this, please.

**§5.1 (p.28).**
- Clear: "three different facts" is a good line.

**§5.2 Recipe, Fig. 13, Algorithm 1 (p.29).**
- Fig. 13 is a good, actionable figure.
- Algorithm 1 is ambiguous about "planner run in the simulator" (Obstacle 8).

**§5.3 (p.30).**
- Fine, but mostly citations.

**§5.4 Prop. 6, winner's curse, simulation lemma (p.30–31).**
- Prop. 6 and Fig. 14 are very clear. The winner's curse is explained well.
- XGap is inconsistent with what's reported (Obstacle 8).
- The simulation lemma is fine; its proof could be cited instead.

**§5.5 Guarantees (p.31–32).**
- Research-paper mode: a new quantity, a conjecture, no data.
- **Felt overlong** for a learner.

**§5.6 Monitors (p.32).**
- Survey paragraph, then a good Tip box.

**§6 intro (p.32–33).**
- "How often the first analysis one would run gives the wrong answer" is exactly the right framing.
- "TODO: repository link" is disappointing.

**§6.1 Step 1 (p.33–34).**
- Excellent format.
- Table 5's "R²/oracle" column and the "–" entry needed the caption of Fig. 15 to decode.
- The hashed-input controls differ from §3.1's control task, and the connection isn't stated.

**§6.1 Step 2 (p.34–36).**
- "A failure that is not one" is the highlight of the paper.
- Fig. 16b is a great picture of *why* the probe transfer fails.
- The drift-bound paragraph repeats §4.4.

**§6.1 Step 3 (p.36–39).**
- Fig. 18 is too small and low-contrast.
- The friction-interchange story is excellent but depends on DAS (Obstacle 3).
- "How the transition treats perturbations" repeats §4.2 verbatim.

**§6.1 Step 4 (p.39).**
- Clear and short.

**§6.1 Step 5 (p.39–40).**
- The planner appears here for the first time.
- The XGap number issue again.
- Decision relevance vs the world's decision is a great, clear result. The monitor evasion is clear.

**Table 6 (p.41).**
- **Very useful.** This is what an audit report should look like. Put a blank template of it in the protocol.

**§6.2 Case B (p.41–44).**
- The clearest mechanistic-interpretability teaching in the paper.
- Matching circuits by role, not index, is a great lesson, and so is the invalid-patching pitfall.
- The "untrained transformer" row in Table 7 (0.47) is surprising and unexplained: an untrained model with an untrained head, presumably?

**§7 Pitfalls (p.44–46).**
- Good as a recap, but about 80% repeats the Pitfall/Tip boxes and earlier text.
- Table 8 is a fine reporting standard.
- **Repetition.**

**§8 Tools, Table 9, open challenges (p.47–49).**
- Table 9 (2 pages) overlaps Tables 4 and 8 and §7.
- The tool list is useful but short. The open challenges are research-agenda material.
- **Felt like a survey.**

**§9 Conclusion (p.49–51).**
- The takeaways are good and could serve as the front-page summary.
- The reading list is useful.

**Appendices A–D (p.57–67).**
- A: I read the proofs of Props. 3 and 4; both fine.
- B: dense number dumps, valuable for reproducibility only.
- C: the notation table is useful, but it should also list ζ, γ and XGap's actual reported form.
- D: the most useful appendix for a learner, but it's missing interchange, out of order and not runnable.

---

## 4. The audit I could reconstruct, and what's missing

Below is my attempt to write the procedure for my own model, say a DreamerV3-style agent on a simulated environment.

0. **Prepare.**
   - Choose the variables v(s) and confirm the simulator can set and read them.
   - Train ≥3 seeds and keep each initialization as its untrained twin.
   - Pre-declare τ, H, the thresholds and a shifted distribution.
   - **Missing:** how to choose τ and H, how many episodes or pairs, and a power/sample-size rule of thumb.
1. **Collect latents.**
   - Encoded latents z_t on visible and occluded (or otherwise information-poor) steps, separately.
   - **Missing:** which tensor to use in a real RSSM (h_t, z_t, both; posterior sample vs mean), and which layer in a transformer beyond "the residual stream at the last token of step t".
2. **Pillar I: probing.**
   - Ridge probes per regime. Controls with the same probe class:
     - the observation window (2 and 8 steps plus actions);
     - the hashed-input window;
     - the untrained twin, refitted;
     - shuffled labels.
   - Compute an oracle ceiling. Report the margin over the strongest control.
   - **Missing:** an observation baseline for *pixel* observations; how to build an oracle in general; a threshold for "present".
3. **Pillar II-a: read imagined states.**
   - Roll out k = 1..H, fit refit probes on imagined states from disjoint episodes, and compare them with transferred probes and with the horizon ceiling.
   - **Missing:** how to roll out a stochastic prior; how to estimate the ceiling without a linear-Gaussian model (the Kalman oracle at k steps?).
4. **Pillar II-b: drift.**
   - Rollout error e_k against the bound in Eq. (19), with measured defects and L.
   - **Missing:** how to compute the world's L ("exact L = 1.030" is never derived).
5. **Pillar II-c: edits.**
   - Stack the probes into W and use the joint edit z + W⁺Δ, with the matched simulator intervention.
   - Controls: null edit, random edit of equal norm, support test (Mahalanobis or kNN, 99th percentile).
   - Report agreement and slope on informative pairs (|true change| > τ) over horizons.
   - I can do this from the text plus App. D. ✔
6. **Pillar II-d: interchange.**
   - Fit orthogonal U, interchange a subspace between base and source, and report the rIIA curve with null, random and twin controls, the normalized margin, restarts, and an "uninformative" call when Acc ≈ IIA_null.
   - **Missing:** how to fit U (objective, data, subspace dimension), code, and how to read the result "through the decoder" for a non-position variable.
7. **Pillar II-e: actions.**
   - Use eight alternative action sequences, centre them across sequences, and report the counterfactual ratio and correlation, near walls and in open space.
   - Doable. ✔
8. **Pillar II-f: local.**
   - Action and state Jacobians through the readout; Jacobian residual against the twin.
   - **Missing:** how to obtain ∂_s F from a non-differentiable simulator (finite differences? at which step size?), and what residual counts as good (0.37 vs 0.50: is that good or bad?).
9. **Pillar III-a: exploitation.**
   - Plan inside the model and evaluate the chosen and random plans in the simulator. Report the exploitability gap and regret, and repeat with off-distribution candidates.
   - **Missing:** a consistent XGap definition; what to do if my agent uses a learned policy (Dreamer's actor) rather than a shooting planner, which is the common case. The policy-form version is only in Eq. (27) and Prop. 7.
10. **Pillar III-b: decision relevance.**
    - Make the joint edit, then replan or re-query π, against a random edit, and correlate the result with the same planner run on the edited simulator state.
    - **Missing:** for a learned policy, there is no "same planner in the simulator". What is the world-side reference decision then?
11. **Monitors.**
    - Use an adaptive attack that includes the monitor in its objective, and calibrate two-sided.
    - **Missing:** the attack procedure is in App. B only (PGD, budget, ω). Fine for experts, thin for me.
12. **Report.**
    - Produce a Table 6-style matrix and tick Table 8.
    - **Missing:** a template and an overall verdict rule. What does "the model passes the audit" mean?

**Biggest structural gap.** The "no simulator" case is barely covered, and it's most real models: video world models, or a robot without a state interface. That case gets §3.4 (TCAV) and an open-challenge paragraph. A learner needs to know which subset of the audit still works and how to state its limits.

---

## 5. What to cut to reach ≤55 pages (currently 67) without hurting learning

| Cut / move | Est. saving |
|---|---|
| Prune references from 138 to ~60–70; drop the provenance notes from the printed bibliography | ~3 pp |
| Appendix B: drop the restatement of numbers already in §6; keep a compact intervals table and settings | ~2.5 pp |
| §3.3–3.5 (SAE / TCAV / attribution) → one ~1-page "tools without labels" subsection; drop most citation sentences | ~1.5 pp |
| §4.2 Lyapunov + Prop. 9 + Alg. 2 → short appendix note or cut; keep the direct perturbation test in §6 | ~1 p |
| Corollary 1 + Fig. 11 → appendix (it doesn't apply in the case study) | ~0.8 p |
| §5.5 guarantees + Prop. 8 → one paragraph in §8.3; §5.6 → Tip box only | ~1.2 pp |
| §7 field guide: merge into Table 8 as one column ("habit") and drop the prose that repeats the in-text boxes | ~1.5 pp |
| Table 9: merge with Table 4 or cut (it duplicates Table 8 and §7) | ~1.5 pp |
| Fig. 3 + Table 3's tool column → one recap table at end of §5 | ~0.7 p |
| §1.1 "Why now" and "What is new here" → half length; move "new" to §8 | ~0.6 p |
| Remove PushBall numbers from §§3–5 (they're in §6) | ~0.7 p |
| Fig. 7 right panel; trim the reading list to ~12 | ~0.4 p |
| **Total cut** | **~16 pp → ~51 pp** |

Spend about 3 pages of the savings on additions, landing at ~54 pages:

- **Toolbox primer box** (½ p): one-sentence definitions of probe, control, steering/edit, activation patching, interchange, SAE and CKA, at the end of §2.
- **Kalman/covariance mini-box** (⅓ p) in §2.6.
- **DAS walk-through + loss + code** (¾ p) in §4.5 and App. D.
- **Audit protocol + "porting to your model" + "no simulator" box** (1.5 p), placed before §6, with a blank Table 6 template and default thresholds.

Reorder §4 as described in Obstacle 4; this costs no pages.

---

## 6. Short list of concrete errata spotted while reading

- **p.23:** the agreement formula with ζ̂, ζ is undefined and garbled.
- **p.14:** the control-task bullet contradicts the Pitfall box below it.
- **p.39 / Eq. (27) / App. D:** the reported "exploitability gap 0.046" ≠ Eq. (27) as coded (0.056); it is actually the difference from a random plan.
- **p.22 vs p.35:** a crude-L bound of "1.1^16 = 4.6" vs "7.0 for L = 1.1": different quantities, unexplained.
- **Figs. 16b, 18, 23:** velocity is labelled u/w and position x, vs q_x/q_y/p_x in the text.
- **Fig. 16:** "seed 1" in the panel title vs "median seed" in the caption.
- **Fig. 20:** γ^IIA_{n,r} is undefined.
- **App. D:** steps run 1, 3, 2; there is no interchange snippet; the repository link is TODO (pp.32, 50, 51, 65).
- **"Myhill–Nerode" (Fig. 3)** and **"logit lens" (Table 1)** are never defined.
- **C** means both the observation matrix and a plan cost (acknowledged in App. C, but avoidable).
