# Review V5: reader and presentation pass

**Reviewer stance:** an ML engineer who is new to world models, reading alongside an experienced NeurIPS reviewer who looks hard at presentation.
**What I read:** all 114 pages of `main.pdf` at overview resolution (40 dpi contact sheets). I read about 60 pages in detail at 110–300 dpi: pp. 1, 2, 5–7, 9, 10, 12, 13, 16, 17, 19, 20, 22, 26, 31, 36, 38, every page from 39 to 70, and pp. 72, 73, 76, 89–91, 93, 99, 104, 107, 110 and 114. I also checked the PDF's fonts (`pdffonts`) and extracted its text with word positions (`pdftotext -bbox`).

**Scores:** presentation **5/10**, readability **5/10** (Part III on its own: **4/10**).

The guide is substantive and mostly clean: I found no `??` references, no boxes and no overfull lines. Four things still hold it back from the professional NeurIPS look:

- placeholder text is visible on the title page and in the acknowledgments;
- figures in Parts I–II and Part III look like they come from two different papers;
- a few figure bugs are obvious to any reviewer (one is a LaTeX string leaking into a tick label);
- Chapter 12 is a control-theory wall, even though the abstract promises that no control background is needed.

---

## 1. Fix list in priority order

### P0: visible bugs (any reviewer will notice)

| Page | Problem | Fix |
|---|---|---|
| 64 | **Fig. 36c x-tick label shows raw LaTeX: `-R^2$, natural`.** | Fix the matplotlib label (`r'$1-R^2$, natural'`). Re-render. |
| 1, 93 | Placeholders `[Author names and affiliations]`, `[Contact address]` and `[Acknowledgments and funding statement.]` are visible. "Draft of … (revision 5)" is printed on the title page. | Fill them in, or use the NeurIPS anonymous author block. Remove the revision line. |
| 49 | Broken display math: "the third is" is followed by a centred line holding only `6.7 × 10^{-17}`, and the next paragraph begins with `).` | Put it inline: "the third is $6.7\times10^{-17}$)." |
| 6 | "the annotated reading list after Section 19 (Section 19)". This happens because `\cref` points at an unnumbered `\subsection*`. | Write "the annotated reading list at the end of Section 19", or give the subsection a number. |
| 51 | Fig. 29c: the legend text ("∘ in range, △ held out; open = world") collides with the panel title "(c) free vs forced". | Move the legend inside the plot at lower right, or write the key into the caption. |
| 66 | Fig. 37a: the legend has a green "no contact on path" entry, but no green bars are drawn. | Draw the no-contact bars (they are near 0; show them, or annotate "0") or remove the entry. |
| 58 | Fig. 32b: the legend has a green "planted: true μ" entry, but the series is hidden under the black Bayes-filter line. | Offset it, use an open marker, or say in the caption "coincides with Bayes filter". |
| 16 | Fig. 9: the legend block sits on top of the x-axis label "width d of the untrained network"; the label is clipped in both panels. | Add bottom padding, or move the legends inside the axes. |
| 47 | Fig. 27b: the legend text "ideal-observer innovation (null)" overprints the rightmost data point. | Move the legend to the upper left. |
| 61 | Fig. 34b: the in-axes legend text ("random models", "planted: …") is overprinted by grey scatter points. | Put the legend outside the axes, or give it a white frame. |
| 2 | TOC: "III New Methods for World-Model Inter-pretability" hyphenates across a line. | Shorten the part title ("New Methods") or set the TOC entry with `\protect\\`. |

### P1: things that break the professional look

| Page(s) | Problem | Fix |
|---|---|---|
| All figures | **Two visual systems.** Parts I–II (pgfplots/TikZ) use muted red and blue with "(a) title" panel labels. Part III and parts of IV (matplotlib, STIX font) use the Okabe–Ito palette with bold "**a**" letters plus a separate title (Figs. 32–37). | Pick one panel-label convention (NeurIPS papers usually use "(a)") and one palette. Apply both everywhere. |
| 21, 25, 32, 33, 36, 39 | **The colour for "trained model" changes from figure to figure:** red in Fig. 21, blue in Figs. 25, 39 and 42, orange in Figs. 32, 33 and 36c. The untrained twin is grey in some figures and pink in others. | Fix a global semantic map (trained = one colour, twin = grey, ideal observer = black, planted = one colour, world = green) and re-render. |
| 7 | Fig. 3 schematic text is about 4 pt ("loss in embedding space", "repeat over noise levels", "separate model"). Illegible in print. | Enlarge to at least 7 pt, or drop the small annotations into the caption. |
| 42–66 | Part III figures: legends and tick labels are about 6 pt effective (I measured ~4.3 pt cap height on Fig. 35). Fig. 36a's legend is smaller still. | Set matplotlib to 8 pt, use `figsize` equal to the final printed width, and do not shrink the figure in LaTeX. |
| 93–95 | The bibliography is set at `\scriptsize` (about 6.4 pt) in two columns. It looks cramped and is not NeurIPS style. | Use `\small` in one column, or the NeurIPS default. |
| 107 | Tables 21 and 22: the bracketed intervals are about 4 pt; the min glyph height I extracted is 2.8 pt. | Split each table into a value table and an interval table, or put the intervals in an appendix CSV. |
| 1 | The abstract is about 370 words and runs to 22 lines. That is long for a NeurIPS abstract and reads like an introduction. | Cut it to about 200 words. Keep the five targets, the triangulation rule, the headline result (0.99 vs 0.15) and "toy models". |
| 42, 44, 48, 54 | algorithm2e glitch: a lone "**:**" sits on its own line after "Output". Algorithms 6–11 use "Input:" with no Output line, while Algorithms 2–5 use "Input :" / "Output :". | Use `\KwIn`/`\KwOut` consistently, or `\SetKwInOut` with a fixed width. |
| 89–90 | Section 17 has a heading and three lines on p. 89, followed by about 40% of the page left blank. Table 18 then sits alone on p. 90 with a blank top. | Use `[t]` placement and let the text flow, or put `\clearpage` before Section 17. |
| 39, 69, 91 | Parts start mid-page as centred run-in headings. Together with a two-column TOC that lists five Parts, this makes it look like a book squeezed into an article. | Either use `\clearpage` before each `\part`, or demote Parts to unnumbered group headings. A tutorial of this length can carry part pages. |
| 44–47, 67–68, 99–100, 107 | The sans-serif `X` (excess ratio, `\mathsf`) is the only non-Times glyph in the text (NimbusSans). | Fine if intentional; otherwise use $\Xi$ or $\rho_{\mathrm{exc}}$. |
| 10 | Fig. 5: the legend for panel (c) floats beneath the whole figure, far from (c), and also covers markers from (a). | Put the legend under (c) only. |

### P2: readability and structure

| Page(s) | Problem | Fix |
|---|---|---|
| 1 vs 46–55 | The abstract says "we assume … nothing about causal inference or control". Chapter 12 then uses Markov parameters, block Hankel matrices, Ho–Kalman, poles, DTFT, symplectic Euler, shadow energy, first integrals, a Lie-derivative audit and the Riccati/LQ setup, with no primer. | Add a one-page "system identification in five ideas" primer at the start of Chapter 12: impulse response → Markov parameters → Hankel rank = order → poles = time constants → frequency response. Use one picture: the impulse response of the ball. Or weaken the abstract's claim. |
| 56–64 | Chapter 13 drops in jargon without definition: "rung 2/3 of Pearl's ladder", MPPI, ESS, L-BFGS, Shapley interaction index, DCEM. | Define each in one clause where it first appears. "Rung" also clashes with the evidence-strength "rungs" of Fig. 7. Rename one of the two (e.g. "Pearl's level 2"). |
| 40–66 | **Symbol overload within Part III:** *S* is belief sufficiency (Def. 4), summed surprise (Def. 7) and a coalition (Def. 9). *A* is a stratum (Def. 5), a system matrix, the abduction score (Def. 6) and plan *A*. *X* is the excess ratio, a regressor and XGap. | Rename the second and third uses: Σ for surprise, 𝒞 for a coalition, 𝒜 for a stratum, $\mathsf{AB}$ or α for the abduction score. |
| 40–66 | Part III uses a new per-method template: Question / Example / Definition / Oracle check / Controls / PushBall result / Limits and cost / Prior work. Part II's template is Example / Definition / Recipe / Demo / What it can and cannot show, with LITERATURE/ADAPTED/PROPOSED tags. "How to read" announces only the Part II template. | Announce the Part III template in Section 10's "Plan of the part", or align the paragraph names (e.g. "Demo" ↔ "PushBall result"). |
| 49, 52, 57, 61, 63 | The "PushBall result" paragraphs are number walls; p. 49 has about 15 bracketed intervals in one paragraph. A newcomer cannot tell which number matters. | Start each with a one-sentence plain-language verdict, in italics as in Part II. Move secondary intervals to Table 5 or Appendix C. |
| 26, 40, 43, 65, 70, abstract | **The headline result (friction: ceiling 0.989, S = 0.150, planted 0.816) is restated in full at least six times,** including a Part II chapter summary that cites forward to Part III. | State it in full once (Section 11.2). Elsewhere give one sentence and a cross-reference. Drop the Part III forward-citation from the Section 5 summary, or make it one clause. |
| 66–69 | §13.8 "What did not work" is clear in intent, and the bold header + "(chapter)" tag on each item works. But: (a) it sits inside Chapter 13 while covering all three chapters; (b) "An earlier pilot result was a target leak" is about pilot analyses the reader never saw (inside-baseball); (c) "Two smaller results" is a grab-bag. | Make it its own unnumbered closing section of Part III. Open each item with "Idea → why it failed → lesson" in one line each. Move the pilot-leak story to Appendix C. Split "Two smaller results" into two items, or drop it. |
| 5 vs 7 | Fig. 1 (top strip) and Fig. 2 both draw the world-model pipeline with the five audit targets. | Keep Fig. 2 as the pipeline. Drop the top strip of Fig. 1 and keep Fig. 1 as the technique × corner map. |
| 5 vs 13 | The middle of Fig. 1 and Table 3 give the same corner assignment. | Keep one; Table 3 is easier to cite. |
| 12–76 | Case A results appear piecemeal in Part II "Demo" paragraphs (Case A Step k) before Case A is introduced (p. 69). Figs. 21 and 22 are drawn in Part II and cited again from p. 76, about 40 pages later. | Accept the forward references but add one line in Section 2.4: "Case A … is analysed step by step in Section 14; Part II previews its results." |
| 35 | Fig. 35b: two groups of three bars with no group labels. The title "split of regret ∣ planted x bias Δφ" is cryptic. | Label the groups "trained" and "+ planted p_x bias". |

---

## 2. Does it look like a professional NeurIPS-style paper?

**Partly.** What already works: Times throughout the body text, NeurIPS-style title rules, bold "Figure N:" captions, booktabs tables, 0.8 in margins, no callout boxes, and consistent "Notice that…" captions in Parts I–II.

What breaks the impression, roughly from most to least visible:

1. **Placeholders and the revision line on page 1.**
2. **Two figure styles**, which read as two papers stitched together:
   - Parts I–II: pgfplots/TikZ, muted colours, "(a) title" panels.
   - Part III: matplotlib, Okabe–Ito palette, bold letter panels, and STIX glyphs that are visibly different from TeX Gyre Termes.
3. **Concrete plotting bugs:** the LaTeX leak in Fig. 36c, the phantom legend entries in Figs. 32 and 37, and the overlaps in Figs. 9, 27b, 29c and 34b.
4. **Text too small:** about 4 pt in Fig. 3, about 6 pt in the Part III figures, the bibliography and the appendix tables.
5. **Page furniture:**
   - a 22-line abstract;
   - a TOC with a line-broken part title;
   - Parts as mid-page run-ins;
   - a half-empty p. 89;
   - stray "**:**" lines in the algorithms.
6. **Density:** Part III is equations, algorithms and number paragraphs with almost no air. It looks like a dense workshop appendix, not the main contribution of a tutorial.

## 3. Readability of Part III for a newcomer

- **Opening (pp. 39–40): good.**
  - Section 10 states a clear thesis: the world supplies four references (ideal observer, true system, counterfactuals, planner regret).
  - It motivates the part with an open question from Part II: is the low friction probe the model's fault or the world's? It answers that question immediately.
  - It states an admission rule and gives a map ("Plan of the part") that links each chapter to the Part II tool it extends.
  - This is the best-written stretch of the part.
- **Chapter 11 (ideal observer): followable.** The spring-ball example of a 0.3-gain filter (S = 0.647 vs ceiling 0.797) is exactly the right intuition pump. I slowed down at the "information fraction" in nats (why nats?), and the SMC sampler paragraph (p. 41) is heavy, but I stayed on track.
- **Chapter 12 (imagined system): where I got lost.** By p. 48 I hit Markov parameters, block Hankel matrices, Ho–Kalman, the Oymak–Ozay bound and Elsner's theorem, all in one page. The free/forced pole test (Corollary 1) is a lovely idea, but it is buried under Proposition 6. The frequency-response and conservation sections (pp. 51–55) assume DTFT, symplectic integrators and first integrals. That contradicts the abstract's "nothing about … control". A newcomer needs a primer (see the P2 fix) and fewer propositions inline; Proposition 6 could move to the appendix.
- **Chapter 13 (counterfactuals and the planner): uneven.**
  - The abduction question ("had I pushed harder, *here*…") is excellent.
  - The lawful-twin idea is clear.
  - The planner-visible error, Shapley regret, decision Jacobian and contrastive attribution sections come quickly and rely on LQ/Riccati and MPPI.
  - The *S*/*A* notation clashes caused real confusion for me.
- **§13.7 "What Part III found": good.** It tells one coherent story. It belongs as the closing synthesis, and readers should be told in Section 10 that they can jump to it.
- **§13.8 "What did not work": mostly clear.** Each item names the idea, the check it failed and the number, and gain calibration is explained well with Fig. 38. Two weaknesses: the pilot-leak paragraph is about the authors' process rather than a method, and "Two smaller results" is muddled. The section is also mis-scoped (inside Chapter 13; see P2).

## 4. Figure quality

**The five weakest figures:**

1. **Fig. 36 (p. 64).** LaTeX leaks into a tick label; the rotated category labels are crowded; in panel (c), only two of six bars have error bars and it never says why; the panel (a) legend is tiny. *Fix:* fix the label, use horizontal bars with category names on the y-axis, and say in the caption which bars are exact.
2. **Fig. 29 (p. 51).** The legend and title in (c) collide; (b) is an unreadable cloud of hundreds of tiny dots in three colours, with one diamond. *Fix:* in (b), plot per-seed medians with error ellipses (or a hexbin); in (c), put the symbol key in the caption.
3. **Fig. 32 (p. 58).** The symlog axis ("−10², −10¹, −10⁰, 0, 10⁰") is hard to read; one series is hidden; it uses bold letter panels; the six-entry legend sits under only panel (b). *Fix:* plot (b) as "1 − A" on a log axis, or as two panels (controls / models); make the planted-true series visible.
4. **Fig. 37 (p. 66).** Panel (a) is a three-bar chart with a phantom legend entry; it barely needs to be a figure. *Fix:* replace (a) with one sentence, or a two-colour stacked bar per seed showing both strata; keep (b) and (c).
5. **Fig. 3 (p. 7).** The text is about 4 pt and the five schematic panels are too small to read. *Fix:* split it into two rows, or show the three families the guide actually uses and move the others to the appendix.

**Runners-up:** Fig. 9 (legend/axis overlap), Fig. 34b (legend over data), Fig. 35b (unlabelled groups), Fig. 30c (grey right axis that is nearly invisible), Fig. 5 (detached legend).

**Duplicates and near-duplicates:**
- Fig. 1 (top strip) and Fig. 2 both show the pipeline with the five targets.
- The middle of Fig. 1 and Table 3 give the same corner assignment.
- Fig. 25 and Fig. 39 both show probe R² per variable for trained vs twin, with an oracle ceiling, in different styles (Fig. 39 uses R² of the truth, Fig. 25 uses S). Readers will see them as the same plot twice. Cross-reference them, or align their colours.

## 5. Remaining seams

- **Repeated headline numbers:** 0.989 / 0.150 / 0.816 appear in the abstract and on pp. 26, 40, 43, 65 and 70.
- **Two templates:** Part II uses "Recipe/Demo/What it can and cannot show" with LITERATURE/ADAPTED/PROPOSED tags; Part III uses "Question/Oracle check/Controls/PushBall result/Limits and cost/Prior work", with no tags and no announcement.
- **Two meanings of "rung":** evidence strength (Fig. 7) and Pearl's ladder (§13.1).
- **Overloaded symbols:** *S*, *A* and *X* in Part III (see P2). Also ι (information fraction) is easily misread as *i*.
- **Section 5 summary leans on Part III:** p. 26 cites Section 11.2 to settle a Part II question. Fine as a pointer, but it currently re-reports the full result.
- **Terms used before they are defined:**
  - "Case A Step k" from p. 12 onward (defined p. 69);
  - "planted model" (p. 13, defined in practice on p. 76);
  - "untrained twin" in How-to-read and Fig. 1 (defined p. 9);
  - MPPI and ESS (p. 56, p. 63; never expanded);
  - "LQ" (p. 59, first expanded at Proposition 12 on p. 60).
- **The admission rule (p. 40) requires "a tested implementation",** but Appendix E (p. 110) says the Part III code "is longer than the excerpts and not reproduced". Fine, but say once that the tests are in the repository.
- **The TOC lists Acknowledgments but not References,** and the appendices start without a part heading.

## Summary verdict

The content is strong, and Part III's framing (references supplied by the world, an admission rule, a candid failures section) is the most original thing in the guide. The presentation is not yet camera-ready:

- one LaTeX leak, three phantom or hidden legend entries and four overlaps;
- two figure systems with conflicting colour semantics;
- text that is too small in figures, the bibliography and the appendix tables;
- visible placeholders.

On readability, Chapter 12 needs a primer, Part III needs symbol hygiene, and the repeated headline numbers should be stated in full only once.
