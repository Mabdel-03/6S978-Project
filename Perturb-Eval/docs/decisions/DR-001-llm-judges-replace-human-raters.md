# DR-001 — Two frontier LLM judges replace the spec's two human raters

Date: 2026-12-07 · Status: accepted (user decision 2026-12-06) · Code: `review/`, `schemas/judge.py`,
`configs/review/judge_v1.yaml`, `prompts/judge/*.v1.md`

## Context
Spec §14.2 asks for two independent, blinded human raters, with adjudication, on the curated mechanism subset. It
allows an automated judge only if the judge is calibrated against that human subset. No human raters are available
for this build. The user chose a frontier LLM-as-a-judge and authorized sending mechanism claims and evidence
packets to the Anthropic API.

## Decision
* **Judges.**
  * `claude-fable-5-2` is primary and `claude-opus-5-5` is second. Each judges every item independently.
  * Both run with thinking on (omitted on Fable, adaptive on Opus) and `output_config.effort: high`, set explicitly
    because Opus 5.5 defaults to medium.
  * No temperature or top_p (these models reject them), and no server-side fallbacks. A fallback would change the
    judge's identity, and the Batches API rejects the parameter anyway.
* **Adjudication.**
  * It triggers on a 2-level gap in any dimension, supported vs contradicted, or unassessable vs scored.
  * A separate `claude-fable-5-2` call at effort `xhigh` sees both verdicts, randomly labeled A/B, plus the same
    packet.
  * One-level differences take the mean.
  * Reported sensitivity variants: primary only, second only, conservative (minimum), and adjudicated (primary
    analysis).
* **Blinding is deterministic; no LLM rewrites answers.**
  * Claims are rendered into a fixed table.
  * The rationale loses `<think>` blocks and markdown. Model, product and lab names become `[ID]`; no redaction term
    may equal an HGNC symbol, alias or previous symbol. The rationale is then capped at 600 words.
  * Item ids are salted hashes. System, run and draw never enter a request, and a prompt-scan test asserts it.
* **Deterministic work stays outside the judge.**
  * These run before any judge call: schema checks, the claim cap, evidence-id attribution, and relation/layer
    sanity. A missing or unparseable required explanation is `invalid_output` with score 0 and is never judged.
  * Diagnostic commitments are scored by machine against measured arms. The judge only maps free text to a listed
    arm id. It never sees an arm's measured outcome or the reference's implied prediction.
  * Joint credit requires the outcome to be correct, at least one supported claim, and no wrong held-out prediction
    (T-A07).
* **Validity battery (gate G7)**, run before any real answer is judged. Thresholds are predeclared in the config:
  * reference answers are judged ≥90% supported;
  * the five corruption types are flagged ≥90% of the time;
  * verbosity padding shifts the mean score by ≤0.10;
  * a correctly uncertain answer passes an underdetermined item (T-A06);
  * a correct pathway with a wrong prediction gets no joint credit (T-A07).

  A failure revises the rubric on anchor or dev items only, and the battery is re-run.
* **Reference review.**
  * `claude-fable-5-2` with `web_fetch` restricted to PubMed, PMC, Europe PMC and doi.org checks every quoted span
    in `mechanism_reference.json` against its cited source.
  * A mismatch revises the claim or sets it unassessable. Status becomes `llm_reviewed`, never `human_reviewed`.
* **Reproducibility.** Judge sampling cannot be fixed, so the record is the mechanism:
  * An append-only, sealed `judge_ledger.jsonl` stores every request with its sha256, batch id, raw result, usage
    and timestamp.
  * Verdicts are frozen per review round and are never overwritten; a re-judge is a new round.
  * 10% of items are judged again by each judge on a different UTC day. Test-retest κ/α gives each judge's own noise
    floor.
* **Agreement.** Quadratic-weighted κ and ordinal Krippendorff's α per dimension, Cohen's κ for support status, and
  exact agreement. All carry item-cluster bootstrap CIs. α below 0.6 is reported as low reliability; it is not a
  stop.
* **Cost.** A token-count preflight enforces `max_usd: 1500`. Over budget, draws beyond 0 are dropped from judging
  first.

## Consequences and limits (stated in every report table)
* Every mechanism and interpretation table is labeled `llm_judged (claude-fable-5-2 + claude-opus-5-5)`.
* LLM judgment cannot establish experimentally verified causal mechanism. Only the machine-scored diagnostic arms
  test predictions against measurements.
* **Circularity.** Claude drafted the references and Claude models judge the answers. The mitigations:
  * literature-span verification;
  * deterministic diagnostic scoring;
  * the validity battery;
  * blinded human forms (`python -m perturb_eval.review export-forms`), so a human calibration subset can be added
    later.
* Any future evaluation of a Claude-family system on these items is marked `exposure_possible`, because the
  references and answers were sent to the API.
* **Credentials.** None were present at build time (no `ANTHROPIC_API_KEY`, no `ant` profile). Every judge stage
  exits `blocked_missing_credentials` (exit 4) and everything else proceeds. To enable judging:
  `ant auth login   # or set ANTHROPIC_API_KEY`.

## Amendment 2026-12-08 (DR-050)
The judges are now called through OpenRouter, with `OPENROUTER_API_KEY` read from the repo-root `.env`. That
replaces the credentials line above. Each request is pinned to the first-party Anthropic provider and to a judge
snapshot. Rounds use OpenRouter's Batch API at half price. The models, rubric, request bodies, blinding, ledger,
adjudication and battery are unchanged.
