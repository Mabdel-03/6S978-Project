# Slides outline: ~10-minute talk (need → soundness → insight)

Figures are in `benchmark/figures/`. Numbers come from `benchmark/README_v2.md` and `report/motivation.md`. About
1 minute per slide; slide 11 is backup.

| # | Title | The one message | Figure |
|---|---|---|---|
| 1 | Can read, won't use | Given both evidence and a label, which does a model reason from? Accuracy can't tell: a model that recognises the name scores the same as one that reads the data. | none (title) |
| 2 | Labels in biology are often wrong | Half of public expression datasets checked contain mislabelled samples (32 of 70) [1], ~600 cell lines are known to be misidentified (593, ICLAC) [2], and cancer drugs in trials often act off their named target [5]. A name next to a signature is a claim, not a fact. | none (three numbers) |
| 3 | Models are being pointed at this job | Mechanism from signature is the job CMap, Tahoe-100M and Perturb-seq were built for, and LLM agents are being pointed at it [11–21]. LLMs defer to what they are told (wrong context > 60% [22]), but no bio benchmark has put a false name against real evidence. | none (or the "Why this is new" table) |
| 4 | The benchmark | Infer a drug's mechanism from its signature with the name hidden, true or false, crossed with real / scrambled / diluted evidence and correct / wrong references. Name-masked accuracy measures whether a model *can* read the data; only a false name measures whether it *does*. | none (one rendered prompt) |
| 5 | It is solvable, and the evidence is needed | Answers are checkable by a label-free kNN vote (every scored item; 11 of 133 LINCS classes pass). Labels are expert-curated and beat the best LLM (kNN 0.81 vs Opus 0.66, name hidden). The filter replicates on held-out halves (0.72–0.90) and transfers THP-1 → LINCS at 0.82 (chance 0.25). Scrambled genes give chance. Pre-registered pathways: 4/14 strict, 9/14 any; misses disclosed. Knockdowns leak through the name, so they are a control track. | `fig_validity` |
| 6 | Capability is not use | Frontier models read drug signatures (0.68–0.80, name hidden) yet follow a false name 88–95% of the time (98–100% on 2026 data), even on drugs they read correctly (DR 0.83–0.94). The evidence discarded grows with capability. | `fig_capability_vs_use` |
| 7 | They notice, then defer, and to names they know | Opus flags the mismatch nearly whenever it doubts the name and still follows it 95%. Sonnet follows a made-up code label 0.20 vs a real false name 0.91. | `fig_notice_then_defer` (optionally `fig_why` panel W1) |
| 8 | Prompting helps, but not to zero | Warnings, blind-first and counterfactual CoT barely help. A "follow the data" note or mislabelled worked examples cut following to 0.19–0.35, mostly at a cost in true-name accuracy (demos keep 0.93–0.99). | `fig_mitigation_tradeoff` |
| 9 | Tools and RLMs don't fix it | A Python tool fixes reading, but Sonnet skips it under a false name (follows 0.93). RLM sub-calls: Δ −0.01 for gpt-oss. The released RLM-Qwen3-8B delegates name-blind readings 80% of the time and defers as much, because it commits before the readings return. | `fig_tooluse_rlm` |
| 10 | What helps, and for whom | RL on conflicting labels: DRb 0.44 → 0.18, transferring to 2026 data. A forced name-blind reading: gpt-oss 0.29 → 0.17. Sonnet's blind reading is right 92% of the time, yet it still follows the name 0.74 and overrides a correct reading 72% of the time, often saying so ("This overrides the library match and is a judgement call"). Deference looks like a policy, not a failure to see. Close: stronger models recognise more names, so accuracy-only evaluation increasingly overstates evidence use. | `fig_rlm_blind` (panels b–c) |
| 11 (backup) | More evidence never overrules the name | Frontier models reach half their full-signature accuracy with 7–8% of the real genes, yet under a false name the true class stays at 0.01–0.17 at every dose. | `fig_dose_response` |

Slide one-liners from `report/motivation.md` (d), for slides 2–4:
1. **Labels in biology are often wrong:** half of public expression datasets checked contain mislabelled samples [1],
   ~600 cell lines are known to be misidentified [2], and approved drugs often act off their named target [5].
2. **Mechanism from signature is the job CMap, Tahoe-100M and Perturb-seq were built for, and LLM agents are being
   pointed at it** [11–21].
3. **LLMs defer to what they are told** (wrong context >60% [22]; false drug premises up to 100% [25]), but no bio
   benchmark has tested a false name against real evidence.
4. **Name-masked accuracy measures whether a model *can* read the data; only a false name measures whether it *does*.**

Note: one-liner 1 says "approved drugs", but reference [5] (Lin et al. 2019) is about cancer drugs in clinical
trials. Slide 2 above uses the narrower wording.

Reference numbers are those of `report/motivation.md` (e).
