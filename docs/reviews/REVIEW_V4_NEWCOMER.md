# Review of v4, "World Model Interpretability: A Practical Guide", from a newcomer

**Reviewer persona:** first-year ML PhD student / ML engineer. Comfortable with deep learning, backprop, RNNs and transformers, basic RL (state, action, policy, return). Has never worked on world models or interpretability. Has heard of the Kalman filter but never used it, and knows no control theory.
**What I read:** all 63 pages (pdftotext), plus about 25 pages viewed as rendered images (pp. 6, 8, 11, 12, 14, 16, 18, 21, 23, 24, 27, 29, 30, 34, 38, 39, 41, 42, 45, 48, 52, 60, 62, with zoomed crops of Fig. 5b and Fig. 11). I also read BLUEPRINT.md.

**Score: 6 / 10 as a tutorial.** It is a serious, honest and well-evidenced document, and several of its parts teach very well. As a *tutorial for a newcomer* it is still too dense, carries too much notation, and has a framework whose evidence labels move around to fit. It also has visible layout bugs. Justification is at the end.

---

## 1. Could I follow it start to finish?

Mostly, but not without effort. I followed Part I (pp. 3–13) on a first read. The three stories in §1.1 are excellent hooks. The PushBall setup (§2.4) is the clearest part of the guide: each feature of the environment says what it tests. Part II is where I started rereading paragraphs. I was fully lost in five places:

| Page | Where I got lost | Quote / reason |
|---|---|---|
| p. 8 | "The best possible world model, and the first lesson" | "its transition is T(z,a) = PAP⁺z + PBa on the range of P … The data do not determine P". The point (coordinates are arbitrary) is simple, but it comes as linear algebra two pages into the guide. Footnote 1 ("optimality for the next observation alone only requires CAm_t…") confused me more. |
| p. 15 | §4.2 "Coordinates do not matter; metrics do" | "If the probe class is closed under composition with ψ⁻¹, every probe score … transported by ψ is the same". Here ψ is a reparametrization, while D_ψ (the heads) uses ψ as a parameter subscript. Whitening is introduced here as a default, but no code sketch (App. D) ever whitens. |
| p. 16 | §4.3 spring-ball paragraph | "The refit readout reaches the ceiling, 1 − (Σ_{t+k\|t})_qq/(Σ_s)_qq … a 45° rotation drives the transferred R² from 0.23 at k = 0". Why is anything rotated at k = 0, if the rotation only applies to imagined states? Fig. 6 starts at k = 1, so I could not check this. |
| pp. 29–30 | §7.2, rIIA with null, factual, random, attainable gain, margin and normalized margin | Five reference quantities defined in one paragraph. The idea of the attainable gain is good, but I needed Fig. 19 and the friction story on p. 42 to understand it. |
| p. 41 | "How the transition treats perturbations" | Fourteen numbers in one paragraph (gains 0.79/0.54/0.05 vs 1/0.087, residual 0.37 vs 0.50, four growth rates against four, ratio 0.82, overshoot 20%, Lyapunov −0.05 to −0.08). I could not say what I was meant to learn. |

### Terms used before they are defined (or never defined)

- **posterior / prior** (Table 2, p. 7): used for RSSM states. They are explained only in the porting checklist (p. 51).
- **joint edit**: used in §5.4 (p. 23, Eq. 14) and §5.5 (p. 24), but defined only in §7.1 (p. 28). This is the worst ordering problem, because the causal graph depends on it entirely.
- **Lipschitz** (Prop. 2, p. 19): no plain-words gloss such as "how much the world's step can stretch a small error".
- **Mahalanobis distance** (p. 29, support test): not explained.
- **TV** (total variation, Prop. 5, p. 35): not defined.
- **random shooting** (p. 9) is explained; **cross-entropy method** (p. 33) is not.
- **observability matrix** (p. 19, §4.5): a control-theory object dropped into the State chapter.
- **persistence** (Fig. 17, Table 8, Case B): the term never appears where "predicting no motion" is defined (p. 9).
- **hashed-input / random-cosine-feature controls** (Case A Step 1, p. 37): introduced as "pure memorization controls" with no explanation of why a random-feature hash measures memorization.
- **mean-ablate** (Case B, p. 44): the primer covers patching but not ablation.
- **Lyapunov exponents** (§5.5): named without explanation and then dismissed. A newcomer cannot tell why they appear at all.
- **Riccati / Lyapunov equation** (Kalman box, p. 7): handled well ("you only need to know they are computable"). Keep this pattern and use it more.

### Reading paths
The newcomer path on p. 3 (Part I → §4 → §7 → Case A → takeaways) **skips Chapter 5 (Law)**. Chapter 5 holds the belief diff, which the guide itself calls its centre of gravity. The path should include §5.2 and §5.3.

---

## 2. Is it readable and friendly?

**Good:**
- The voice is calm and direct.
- Every technique opens with a concrete example.
- "Our view" boxes keep opinion apart from evidence.
- The "First attempt → What the controls show → Reading the result" structure in Case A is the best teaching device in the guide.
- The Kalman box is the right model for handling prerequisites.

**Not good:**
- **Number walls.** Demo paragraphs are written as streams of point estimates: p. 17–18 (surprise), p. 21 (belief diff), p. 22 (metamorphic), p. 24 (causal graph), p. 27 (controllability), pp. 40–43 (Case A), p. 45 (patching). A newcomer needs one headline number and one sentence of interpretation. Everything else belongs in a table or in Appendix B.
- **Math before intuition in several cards:**
  - Prop. 1 and its proof sit inside the very first technique (p. 14).
  - Prop. 2 with its proof is in the main text (p. 19).
  - Prop. 3 has a Gram-matrix derivation (p. 28).
  - Prop. 7 with the Cayley–Hamilton theorem is in the appendix, but the main text still names the observability matrix.
  - Prop. 6 (p. 36) is a one-line union bound dressed as a proposition.

  For a tutorial, each of these can be stated in words with the proof moved to the appendix.
- **Notation overload, and Table 13's claim "Each symbol has one meaning" is false:**
  - ρ means the memory constant (§4.1), the counterfactual ratio ρᶜᶠ (§6.1) and the Jacobian residual ρ_comm (§5.5).
  - G means the Gram matrix PᵀP (Prop. 3) and the causal-graph entries G_ji (Eq. 14), and a calligraphic 𝒢 is the probe class.
  - P means the encoding matrix, a probability ℙ, the true kernel P (Prop. 5) and the projection P_J.
  - ψ means both the head parameters D_ψ and a reparametrization (§4.2).
  - σ means surprise σ_{t,j}, singular values σ_i and noise sd σ_ν.
  - K means the Kalman gain, the Gramian horizon and K_train.
  - h means the time step and the RSSM deterministic state h_t.
  - W means the stacked readout, while 𝒲_K is the Gramian.
- **Cost vs return sign flip.** §8.3 minimizes cost J; §8.4 maximizes return R. A newcomer trying to relate Prop. 4 to XGap has to flip signs in their head.
- **Abstract overclaim (p. 1).** "Every tool is derived first in a linear-Gaussian model where answers are exact." That is not true: the belief diff, metamorphic tests, causal graph, action counterfactuals (apart from one line) and monitors have no spring-ball derivation.

---

## 3. Do the technique cards teach? Could I implement three?

Yes, I could implement these three with confidence:
1. **Probes with controls (§4.1 + App. D).** The recipe is clear, the controls are listed, and the code sketch is directly usable.
2. **Belief diff (§5.2 + App. D).** This is the best card in the guide. It has a clear example, the "validate the estimator first" step, the no-push/logged-push confound explained with data, and a good figure (Fig. 9).
3. **Action counterfactual ratio (§6.1).** The definition is short, the spring-ball check "ρ = β exactly" is a lovely sanity test, and the recipe is three lines.

I could also implement joint edits (§7.1 + App. D) and, with effort, DAS interchange (§7.2 has an actual recipe and code, which is a real improvement).

Cards that would trip me up:
- **Controllability (§6.3):**
  - What is "probe_K", a probe refit at horizon K on imagined states?
  - "with each variable scaled by its standard deviation": the std of what distribution?
  - The spring-ball paragraph "treating friction as a constant state variable" confuses, because in the spring-ball model μ is a known constant (μ = 1). Appending it as a state is never motivated.
  - The code does not whiten, although the recipe says to.
- **Surprise decomposition (§4.4):**
  - The share is defined with absolute values (Eq. 10). Yet the "95% of the surprise is in velocity" for the spring-ball model matches Fig. 7b only if the shares are of *squared* RMS (0.38² vs 0.09² gives 95%; absolute values give about 80%). Please check, and define the share once.
  - "Fit one probe on imagined and encoded states together" contradicts the message of §4.3 that the two need separate readouts. Explain why pooling is right here.
- **Causal graph (§5.4):** the edge rule (|G| > 0.02 *and* above the random direction *in every seed*) is arbitrary, and the reason for 0.02 is never given. Fig. 11 (below) makes it harder.
- **DAS recipe:**
  - Off-by-one. Step 2 records y_k^cf for k = 0…K_train, but Eq. (22) and the code use y_{k+1}^cf up to k = K_train, which needs K_train+1 targets.
  - Step 5 recommends a dimension sweep that the case study did not run. Fine, but say "we did not validate this step".

**Card format is inconsistent.** Only 7 techniques get the header box (Status / Triangulation partner). §5.1, §6.2, §7.1, §8.2–8.4 and §9.1 put the status inline or omit it. The blueprint asks for a uniform card, so a reader skimming for "what can I use" cannot.

---

## 4. Figures

The figures that work are Fig. 2 (PushBall), Fig. 4 (triangle), Fig. 9 (belief diff, the best figure in the guide), Fig. 15 (selection), Fig. 16, Fig. 21 and Fig. 22. Problems:

| Fig. | Problem | Fix |
|---|---|---|
| **5 (p. 14)** | Panel (b): the legend box sits on top of the unregularized curve between widths 4 and 8. The "last 8" and "last 2" dash-dot styles are almost identical. The floor at 10⁻⁵ looks like a clipping artefact. | Move the legend outside, use distinct styles, and mark the clip ("exact optimum; clipped"). |
| **6 (p. 16)** | The text refers to k = 0, but the plot starts at k = 1. The transferred-probe curves can't be matched to the 0.23 quoted in the text. | Start at k = 0, or fix the text. |
| **10 (p. 23)** | The legend font is tiny, maybe 5pt. | Enlarge it, or label the lines directly. |
| **11 (p. 24)** | **Confusing.** The caption says "diagonal omitted", but the diagonal is drawn as solid dark squares. In panel (b) the darkest off-diagonal cell (q_x←p_x, 1.28) is a *spurious* response, so the eye goes to the wrong cell. Cell numbers are about 4pt. | Mask the diagonal (white or hatched). Shade by *response minus random-direction response*, or grey out cells not above the random control. Enlarge the numbers. |
| **13 (p. 29)** | Panel (a) is tiny, with labels at about 5pt. Panel (b)'s legend overlaps the curves. | Make (a) larger and give (b) a legend below. |
| **14 (p. 30)** | The labels "Y₀ \| Y_J \| ⋯", "enc" and the null-branch label are tiny and cluttered. | Simplify: base, source, swapped block, null branch. |
| **15 (p. 34)** | It illustrates *error-seeking* (a narrow systematic dip), yet Case A finds the *winner's curse* (selection on noise). A newcomer learns the mechanism that did not happen. | Add a second panel with unbiased noisy estimates, where the max is still optimistic, or say in the caption that this is the other mechanism. |
| **17 (p. 39)** | Panel (a) has six line styles with a three-row legend split awkwardly. | Drop the "occluded start" and "persistence" lines, or move them to (b). |
| **18 (p. 41)** | **Barely readable.** Six panels with tick labels at about 4pt, an unexplained grey band (the occluder?) and different axis ranges per panel. | Keep one episode (the 50th percentile), two panels, and label the grey band. |
| **19 (p. 42)** | Readable but small. The middle-row band is "episode resampling only", which contradicts the headline interval that includes restarts. | Use the hierarchical band, or say so in the text. |
| **20 (p. 45)** | The end-of-line labels (p_x/p_y, q_x/q_y) overlap. Panel (c) has tiny y-labels. | Use a legend or offset the labels. |

Redundancy: Fig. 3 (targets on the pipeline) and Fig. 1 (pipeline) share most of their content. Fig. 3 could be Fig. 1 with five coloured labels, which saves half a page.

---

## 5. The framework (State / Law / Lever / Stake / Trust, triangulation)

**The five targets are memorable and well motivated.** The p. 10 paragraph ("Picture the PushBall model at the moment the ball enters the occluder…") is exactly right, and separating Law from Lever is justified convincingly. I would keep the targets.

**The triangle feels imposed in places.** The R/I/B labels for the same tool change from chapter to chapter:
- The **action Jacobian** is "representation" in §6.1's header and in Ch. 6's check box. It is computed by differentiating the transition, which is closer to intervention.
- The **Gramian** is "intervention" in Ch. 6's check.
- The **causal graph** is "intervention" in §5.3's header and in Ch. 5's check, but "behaviour" in Ch. 7's check.
- **Surprise tracking error** is "behaviour" in Ch. 4's check.
- **Weak friction readability** is counted as representation *support* for "the model imagines a single friction" (Ch. 5 check). It is at best consistent with that claim, not evidence for it.

The corners are also less **independent** than Definition 2 claims. The belief diff, the causal graph, the surprise decomposition and the edits all read the latent through the *same fitted linear readouts*, so a bad readout fails all three corners together. Say this, and give the rule for what counts as independent.

**Three taxonomies at once:** 5 targets × 5 ladder rungs × 3 corners, plus a status label and an "Our view" box. The ladder adds little once the triangle exists, and its rungs overlap with the targets (rung 4 is Stake, rung 5 is Trust). I would cut the ladder to a single sentence ("readable ≠ used ≠ decisive") or merge it into the reporting card.

---

## 6. What to cut to reach about 55 pages (−8 pages) without losing learning value

| Cut / move | Pages saved |
|---|---|
| §5.5 Dynamics analysis plus Case A "How the transition treats perturbations" and "How fast imagination drifts": move to an appendix "Optional: local dynamics", keeping one sentence of lesson ("latent Lyapunov exponents mislead; read rates through the readout") | ~1.3 |
| Proposition 7 + A.2 + the "When not finding a variable is correct" paragraph: replace with two sentences and a citation (Grimm et al.) | ~0.9 |
| Appendix D code sketches: move each sketch into its technique card (belief diff, Gramian, joint edit, XGap); drop the duplicate prose and Table 12 duplication | ~1.0 |
| Prop. 3 + Gram derivation: keep Fig. 13a and one sentence ("an edit along a probe leaks into correlated variables; use W⁺Δ"); move the proposition to the appendix | ~0.5 |
| §9.3 + Prop. 6: shorten to one paragraph ("a certificate inside a model is discounted by the model's error on deployed trajectories; certify a tube") | ~0.5 |
| Prop. 2's proof and the certified-horizon parenthetical: move to the appendix (already partly duplicated in A.1) | ~0.3 |
| §4.5 label-free tools: three sentences; drop TCAV, logit lens and superposition from the primer | ~0.5 |
| Fig. 3: merge into Fig. 1 | ~0.5 |
| Fig. 18: reduce to one episode | ~0.3 |
| Evidence ladder (§3.2): one sentence | ~0.4 |
| Triangulation-check boxes: cut each to 2–3 lines, and drop the ones that admit they are incomplete or forced (Ch. 9) | ~0.6 |
| Appendix B: drop text duplicated in the main text (planner, interchange counts already given in §7.2/§10) | ~0.5 |
| Table 2 / Table 10: merge "which family, which tool" into one table | ~0.4 |
| **Total** | **~7.7** |

Do **not** cut: Case A's "first attempt / what the controls show" pairs, §5.2, §5.3, §11, Table 7, Table 8 or Table 11. These are where the learning is.

---

## 7. Prioritized fix list

### P0: visible defects (a reader notices within a minute)
1. **p. 52, §12.5 "Which tools for which family" is an empty heading.** Table 10 floats above it. Put the table inside §12.5 with one sentence of text, or delete the heading.
2. **p. 52, §13 pitfalls has no content on its page.** Table 11 floats to p. 53, after the "Part IV. Outlook" banner, so the pitfalls appear to belong to Ch. 14. Force Table 11 placement (`[H]` or `\FloatBarrier` before Part IV). Also, the TOC lists §13 and Part IV both on p. 52.
3. **p. 60, Appendix C "Notation" is an empty heading.** Table 13 floats to p. 62, in the middle of a code sketch that it splits (the belief-diff code breaks across pp. 61–63). Use `\FloatBarrier` or place the table with `[H]`.
4. **Placeholders still in the PDF:** author names, contact, "[Repository link]", "([link])" on p. 61, acknowledgments, competing interests. For a *practical* guide the missing code link is critical: the reader cannot run anything.
5. **Table 13 says "Each symbol has one meaning". It doesn't** (ρ, G, P, ψ, σ, K, h; see §2). Rename the collisions: memory constant → γ; Jacobian residual → r_J; causal graph → Γ_ji; reparametrization → φ or χ; Gram matrix → M. Then the claim is true.

### P1: teaching blockers
6. **§5.4 uses the joint edit before §7.1 defines it.** Either move the joint edit definition (Eq. 18 and W⁺Δ) into §4 right after probes ("reading and writing a variable"), or move §5.4 after §7. I recommend the former: put a short "Writing a variable: the joint edit" subsection at the end of §4.1, with Fig. 13a.
7. **Fix the triangle labels so each tool has one corner, everywhere.** Add a small table in §3.3 mapping every technique to its corner (probes → R; edits, interchange, causal graph, Gramian, action Jacobian, decision relevance → I; belief diff, metamorphic, rollout error, counterfactual ratio, monitors' AUROC → B). Then make every header box and check box obey it. Also add a sentence admitting that shared readouts couple the corners.
8. **p. 41, rewrite "How the transition treats perturbations" or move it.** If it stays, give one lesson sentence and at most three numbers.
9. **Demo paragraphs: one headline number plus one interpretation sentence.** Move the rest to a per-technique mini-table or to App. B. Apply this on pp. 17–18, 21, 22, 24, 27, 40–43 and 45.
10. **Check the surprise share definition against the "95%" claim (p. 17, Fig. 7b).** Absolute values give about 80% at zero hidden steps, while squared values give 95%. Define one share and use it everywhere.
11. **p. 3 newcomer path: add §5.2–5.3.**
12. **Abstract (p. 1): remove "Every tool is derived first in a linear-Gaussian model".** Say "Several tools are first derived…".
13. **Propositions to the appendix.** In the main text, state Props. 1, 2, 3, 6 and 7 in words, with the formal version and proof in App. A. Keep Prop. 4: it is two lines and is the clearest argument in Ch. 8.
14. **Unify the card format.** Every technique gets the header box (Status, partner, corner). This covers §5.1, §6.2, §7.1, §8.2, §8.3, §8.4 and §9.1.

### P2: figures (see §4 table)
15. **Fig. 11:** mask the diagonal, shade relative to the random control, enlarge the numbers.
16. **Fig. 18:** one episode, two panels, label the grey band.
17. **Fig. 5b:** move the legend and distinguish the window styles. **Fig. 10:** enlarge the legend. **Fig. 13:** enlarge panel (a) and fix the legend overlap in (b). **Fig. 20:** fix the label overlap.
18. **Fig. 15:** add the winner's-curse panel, or caption it as the mechanism Case A did *not* find.
19. **Fig. 6:** align the k = 0 claim with the plot.
20. **Fig. 3:** merge into Fig. 1.

### P3: precision and smaller confusions
21. **Glossary additions** (in the primer or inline): posterior/prior (RSSM), Lipschitz, Mahalanobis, total variation, mean-ablation, persistence baseline, cross-entropy method, random-feature (hash) controls and *why* they test memorization.
22. **DAS recipe off-by-one:** make the targets run k = 1…K_train+1, or change Eq. (22) and the code.
23. **Whitening:** if it is "default", whiten in the App. D code (the joint edit and Gramian sketches), or say "omitted for brevity".
24. **§6.3 spring-ball:** explain why friction (known, μ = 1) is appended as a state, or demo the Gramian on PushBall only.
25. **§8.3/8.4:** use one sign convention (cost or return) throughout Ch. 8.
26. **§5.3 demo:** "Vertical translation stays within its own noise floor (0.027 against 0.024)". 0.027 is *above* 0.024. Say "within its interval" if that is what is meant, using the 2× floor rule from §12.1.
27. **Fig. 19 band vs text interval:** say which uncertainty is shown.
28. **§1.4 / p. 2:** "the annotated reading list in Section 15". It is an unnumbered section after §15. Fix the reference.
29. **Footnote 1 (p. 8):** delete it, or rewrite it in plain words.
30. **Case A Step 1:** explain in one clause why the occluded p_x oracle is omitted. The current reason ("the filter ignores that the occlusion flag itself places the ball in the band") is good but sits only in the figure caption.

---

## 8. Score and justification: 6 / 10

**What earns the score:**
- The content is genuinely useful and, as far as I can tell, honest. Negative results are reported (friction interchange uninformative, the monitor's triangle incomplete, friction lever "to be confirmed").
- The case study shows real mistakes being caught, which no survey does.
- At least four techniques (probe controls, belief diff, counterfactual ratio, joint edits) are implementable from the text.
- The State/Law/Lever/Stake/Trust split is a framework I will remember.
- Table 7 (simulator substitutes) and Table 11 (pitfalls) are things I would print out.

**What holds it back:**
- About a third of Part II reads as a methods paper, not a tutorial. There are propositions inline, notation collides, and demo paragraphs are dense with numbers.
- The triangle, which the guide presents as its standard of validity, is applied with labels that shift to fit. A sceptical reader notices.
- A key operation (the joint edit) is used before it is defined.
- Several figures are unreadable at print size (11, 18, and the legends of 5b, 10 and 13).
- Visible layout bugs: three empty headings, and a floating table that lands in the wrong part.
- The code link is a placeholder, so the "practical guide" cannot be practised.
- At 63 pages it is about 8 pages over target, and the excess sits in exactly the densest material.

With the P0 and P1 fixes, and the cuts in §6, I would expect this to reach about 7.5–8. Getting higher would need a runnable notebook accompanying the belief-diff, counterfactual and probe-control cards.
