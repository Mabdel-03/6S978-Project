# DR-049: tied probability answers are scored by the frozen tie rule and reported as their own class

Date: 2026-12-07 (G6 close-out, dev data only, before any test-partition prediction). Status: accepted.

Scope:
- scorer `pe-scorer-1.2.0`: `scoring/episode_scorer.argmax_label`, unchanged;
- reporting: `analysis/aggregate.py` and `analysis/pilot_report.py`.

Evidence: `$PE/reports/g6/20261207T224755Z/ties.json`, produced by `$PE/runs/_plans/pilot_g6/g6_ties.py`.

## What G6 found
The G6 hand inspection flagged 42 of 212 draw-0 classed cells as verdict collapse: one predicted class held ≥ 90% of
the answers while gold's largest class held < 90% (`pilot_report.md`).

The raw outputs showed that much of this is not a committed answer. Many answers are probability vectors with a tied
maximum, almost always exactly uniform (`{"de": 0.5, "not_de": 0.5}`, `{up: 0.33, down: 0.33, equivalent_mean: 0.33}`):
- `qwen3_1p7b_nothink`: 100% of answers in I02, M01, M02, M04 and both `metadata_only` views, and 99% in P05;
- `qwen3_8b_think`: 99% in P01 `baseline_profile`;
- `mistral_7b_instruct_v0p2` and the composites: 70–100% in `metadata_only`.

`ties.json` (sha256 `c82a501b…`) has the share for every chat and composite system × family × view. Profile
systems (C2S, CellGemma) were not measured. The prompt invites this ("When you are
uncertain, express it through the probabilities"), so a uniform vector is a valid answer, not a format failure.

The scorer's frozen tie rule (`argmax_label`: "ties → earliest class in the declared order") turns each tied answer
into the first declared class (`de`, `up`). The report's predicted-class column then counts it as that class. So the
column overstates commitment to the first class. For example, `qwen3_8b_think` P01 shows `de` 1,691/1,703 when it
almost never chose `de` over `not_de`.

## What it does and does not change
- **Metrics that use probabilities** treat a uniform answer as no information: within-gene AUROC (midranks), Brier and
  log loss. No change is needed.
- **Balanced accuracy** is the primary metric of PC1–PC4, PC6 and PC7. If ties are independent of gold, the tie rule
  equals uniform random guessing in expectation:
  - Resolving a fraction t of the answers to the first class adds t to the sum of per-class recalls.
  - Uniform guessing on the same answers adds t/K to each of the K recalls, also t in total.
  - Balanced accuracy is that sum divided by K, so the two are equal.

  The paired system-vs-comparator differences therefore stay unbiased in expectation. Their variance is reported as
  measured.
- **Accuracy** (PC8, I02 `full` vs `name_only`, `qwen3_8b_think`). A tied answer earns credit when gold is the first
  candidate.
  - I02 orders candidates by a salted hash of (condition, option) (`tasks/signatures.py`). The order is outcome-blind
    and differs per episode, so that credit is about 1/K, again chance in expectation.
  - The two paired views can still tie at different rates. Their tie shares are reported beside PC8, from the
    receipts' submissions.
- **The scorer is not changed.** The tie rule is frozen and documented. Changing it would change every result hash,
  and none of the above calls for it.

## Decision
1. **Scoring is unchanged** (pe-scorer-1.2.0, `argmax_label`).
2. **Reporting.** Before the G9 report, every predicted-class distribution beside an accuracy must show tied answers
   as their own entry (`<tied>`), not as the first declared class. `aggregate` derives this from each trial's
   submitted probabilities, which the scorer's `per_query.jsonl` does not carry. The tie share is also reported per
   cell. This is a reporting change only: no metric changes.
   - Until then, `ties.json` is the G6 record. The G6 `pilot_report.md` class columns must be read with it.
3. **The verdict-collapse reading** of a cell uses the committed (untied) answers. A cell whose answers are mostly tied
   is reported as "abstains by uniform probabilities", not as collapse to the first class.

## Consequences
- **`qwen3_1p7b_nothink` is mostly a non-answering system** outside P03 and P06–P08. Its accuracy there is the base
  rate of the first class, and its balanced accuracy is chance.
- **The `withheldtool` composite** ties on 97% of P01 `baseline_profile` answers (1,666/1,715), against 15% for the composite
  with the real tool and 28% with the shuffled tool. `qwen3_8b_think` alone, with the same backbone and no tool block,
  ties on 99%. This is the first G7 diagnostic signal (DR-040): without the CellGemma block, Qwen3-8B mostly declines
  to commit.
