# Poster copy

`poster.tex` sets this copy. Bullet lead-in labels are set in SemiBold on the poster (see `poster_layout.md`). Section names follow the usual research-poster order: Introduction, Task & Data, Methodology, Results, Discussion, Conclusion, References. Each number is followed by its source in the camera-ready paper.

## Title block

**Hierarchical Projection as a Validity Layer for Multilingual ESG Promise Verification**

Sheng-Xun Chen, Chun-Wei Chen, Hsin-Cheng Han, Shi-Yu Huang

National Central University, Taiwan · Team_10537 · NTCIR-19 AI CUP Special Session · VeriPromiseESG Task

Logos: NCU (left) and NTCIR (right, white letters with the green leaf).

## 1 · Introduction

- ESG promise verification labels each paragraph with **four linked fields**, and the output is meant for audit-oriented use. (Section 1)
- A record is only usable if its fields agree, yet independent per-field argmax combines plausible labels into an invalid tuple on **12.55%** of rows. (Section 1, Table 2)
- The official metric scores each field on its own, so an invalid tuple still earns **44.3%** of the weighted field credit on average. (Section 1, Table 5)
- **Question.** When a retraining-free decision rule makes every output legal, how do field-wise and whole-tuple scores change? (Section 1)

## 2 · Task & Data

**Labels**

- Fields [3]: promise status (**PS**: Yes, No), verification timeline (**VT**: already, <2, 2–5, >5 years), evidence status (**ES**: Yes, No), evidence quality (**EQ**: Clear, Not Clear, Misleading). (Section 3)
- Hard rules: PS = No ⇒ VT = ES = EQ = N/A; PS = Yes ⇒ VT, ES ≠ N/A; ES = No ⇒ EQ = N/A; ES = Yes ⇒ EQ ≠ N/A. (Section 3)

**Datasets**

- AI CUP 2026 [1, 2]: 2,000 labeled Chinese development paragraphs from 49 reports, all gold tuples legal. (Section 3, Table 1)
- ML-Promise [4]: English, French, and Japanese (400 paragraphs each), Korean (500 pages). (Section 3)

## 3 · Methodology

Figure 1 of the paper, with the right-hand column below.

**Validity-preserving output rules**

- Projection: greedy and top-down. Pick PS, then the best substantive VT and ES if PS = Yes, then the best substantive EQ if ES = Yes. (Section 4.3)
- 17-state decoding: return the legal state with the highest summed log-score. (Eq. 5)
- Calibration: none, global, or conditional per-class biases tuned on a held-out fold. Conditional biases use only rows whose gold parent is Yes. (Section 4.2)

**Evaluation**

- Backbone: `hfl/chinese-roberta-wwm-ext-large` with four independent heads. (Section 4.1)
- Protocols: document-disjoint, same-document; five-way cross-fitting, three seeds. (Section 5.1)
- Metrics: official **wF1** weights each field's macro-F1 by 0.20/0.15/0.30/0.35 (PS/VT/ES/EQ); **tuple accuracy** counts a row only if all four fields are right. (Eq. 6, Section 5.2)
- Significance: paired report-cluster bootstrap, Holm-adjusted. (Section 5.2)
- External: 4 backbones × 4 languages, each trained with and without a structural loss that penalizes invalid tuples = 32 arms. (Sections 4.1 and 5.1)

## 4 · Results: Chinese Anchor

Tables 2 and 3 of the paper, side by side.

- Projection removes every invalid tuple (**12.55% → 0**) and raises tuple accuracy by **+0.035** (p_Holm = .001), while its official wF1 contrast is undetected (Δ = −0.001, p_Holm = 1.000). (Tables 2, 3)
- Searching all 17 states does not help: joint decoding loses **−0.006** tuple accuracy to projection (p_Holm = .028). (Table 3)

## 5 · Multilingual Replication

Table 4 of the paper.

- Tuple accuracy rises in **32/32** external arms; wF1 rises in only **14/32** (EN 7/8, FR 5/8, JA 0/8, KO 2/8). (Section 6)
- These are within-arm directions, not a ranking of languages. (Section 6)

## 6 · Why the Metrics Disagree

- A wrong parent can make projection overwrite a correct substantive child with N/A; a right parent lets it repair an unsupported child. (Section 7.1)
- In each of the five preselected arms, correct N/A predictions increase, correct substantive predictions decrease, and tuple accuracy rises. (Table 4)
- Pooled over both protocols (document-disjoint, same-document) and three seeds, joint decoding revises PS on **339 of 12,000** rows: 225 become correct and 114 wrong, but whole-row correctness on them falls **114 → 47**. (Section 7.1)
- Only 47 of the 225 PS corrections yielded a fully correct row; breaking a correct parent always loses it. (Section 7.1)

## 7 · Implications for Audit Use

- Validity is a **precondition** for a usable record, not proof that the record is right. (Section 7.2)
- A repair can hide an inconsistency, so a deployed validity layer should **log the rows it repaired**. (Section 7.2)
- Pick the metric by how outputs are used (Section 7.2):
  - records: tuple accuracy among valid outputs
  - single-field actions: that field's F1, or recall for a rare class
  - portfolio statistics: class-level scores, keeping validity
  - leaderboards: official wF1, with uncertainty reported for score differences

## 8 · Conclusion

- Hierarchical projection is a **retraining-free validity layer**: it eliminates invalid tuples by construction. (Conclusion)
- It improves whole-tuple accuracy on the Chinese anchor and in all 32 external arms. (Conclusion)
- Its field-score effect varies across models and corpora; its logical guarantee does not. (Conclusion)
- For audit use, make validity a precondition, and pick the metric that matches the unit at which errors have consequences. (Conclusion)

## Footer

**References**

1. AI CUP 2026 Organizers. ESG Sustainability Commitment Verification Competition 2026 (VeriPromiseESG4K). 2026.
2. M.-Y. Day et al. VeriPromiseESG4K: A Traditional Chinese ESG Promise Verification Dataset for AI CUP 2026. IEEE IRI, 2026.
3. C.-C. Chen et al. SemEval-2025 Task 6: Multinational, Multilingual, Multi-Industry Promise Verification. SemEval, 2025.
4. Y. Seki et al. ML-Promise: A Multilingual Dataset for Corporate Promise Verification. EMNLP, 2025.

**Code & reproduction**: github.com/tom1030507/ntcir19-esg-validity-layer, printed as text and as a QR code. Both are links in the PDF. No e-mail address is printed.
