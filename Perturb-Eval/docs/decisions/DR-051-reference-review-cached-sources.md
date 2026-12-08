# DR-051: the reference review reads the cached cited abstracts, and its outcome is an overlay

Date: 2026-12-08 (G7). Status: accepted.

Scope:
- `review/refreview.py`;
- `prompts/judge/reference_review.v2.md`;
- `configs/review/judge_v1.yaml` (`reference_reviewer`);
- `configs/mechanism_refs/_llm_review.json`.

## Context
- **DR-001 design.** The second review of `configs/mechanism_refs` gives `claude-fable-5-2` the Anthropic
  `web_fetch` server tool, restricted to PubMed, PMC, Europe PMC and doi.org.
- **OpenRouter (DR-050).** OpenRouter does not document passing that tool through. Its own `openrouter:web_fetch`
  uses a different fetch engine, and its domain filtering varies by engine.
- **What the review checks.**
  - All 160 quoted spans in the four frozen M01 references are from PubMed abstracts (`locator: abstract`).
  - Their 14 PMIDs were fetched once with NCBI efetch and cached under `$PE/derived/refs_cache/pubmed`, each with a
    sha256.
  - Each span was verified verbatim against that cache (`_quote_check.json`, 160/160).
- **Freeze.** The references were frozen at 2026-12-07T03:06:34Z, before any answer. G6 pilot answers to M01 now
  exist, so the frozen reference content must not change.

## Decision
1. **Sources.** The reviewer receives the reference and, for every cited PMID, the title and abstract text from the
   cached XML. Entities are unescaped and whitespace is normalized, the same text the quote check used. Each source
   carries its xml sha256.
   - No tool is used, and no other source is allowed. The reviewer may not use its own knowledge to rescue a
     statement.
   - The evidence each verdict saw is therefore exactly reproducible.
   - Rubric `reference_review.v2.md` differs from v1 only in where the sources come from. It also spells out how
     contradictions are checked: the cited spans must refute the statement.
2. **One check per cited statement:** every supported claim, alternative claim and disqualifying contradiction gets
   `span_status`, `semantic_status` and a `recommendation` (`keep`, `revise` or `set_unassessable`). A check set that
   misses a statement, or a `revise` without wording, is invalid and re-requested once.
3. **Outcome is an overlay, not an edit.**
   - The overlay file is `configs/mechanism_refs/_llm_review.json`. It is sealed, written once with O_EXCL, and bound
     to each frozen reference's sha256.
   - The outcome is applied wherever packets are rendered for judging (`refreview.apply_overlay`, used by the
     battery builder).
   - `keep` becomes `llm_reviewed`.
   - `revise` or `set_unassessable` becomes `unassessable` in v0.1.0. The narrower wording is recorded for the next
     version and never substituted after answers exist.
   - A contradiction that is not kept is dropped from the packet.
   - The reviewer never sees a model answer, so the overlay is outcome-blind. It can only remove material from what
     the judges see; it never adds any.
4. **Labels.** Status is `llm_reviewed`, never `human_reviewed`. The circularity (Claude drafted the references, and
   Claude reviews them and judges answers against them) is stated with every mechanism table (DR-001).

## Consequences
- **Gold is unchanged.** The release gold for M01 keeps `draft_unreviewed`, because releases are immutable. The
  report reads review status from the overlay.
- **Battery rebuild.** A battery built before the overlay existed used unreviewed references. If the overlay changes
  any status, the battery is rebuilt from the reviewed references and re-run as a new round before real answers are
  judged.
