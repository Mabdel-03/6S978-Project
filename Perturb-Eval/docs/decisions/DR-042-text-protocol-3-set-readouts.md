# DR-042: Text protocol 3 — set readouts get a universe baseline

Date: 2026-12-07. Status: accepted. Scope: `models/prompting.py` (the chat text protocol). It affects every chat
system, the CellWhisperer variants (which hash `prompting_helpers`) and the composite (which nests its chat config).
Supersedes protocol 2 (DR-034) for all predictions from now on. DR-034 allows protocol changes only before test
predictions; none exist.

## Defect

Found by hand inspection of rendered core-b pilot prompts, before any chat P04 request existed.

Protocol 2 built the baseline line only from **gene** readouts. Episodes whose readouts are **sets** therefore got:

> Baseline measurements:
> - matched_control_pseudobulk_mean_log1p_tp10k over 10691 matched control cells (mean log1p(counts per 10,000) per
>   query gene): .

Two families were affected:

- **P04.** Every episode has `set mapped_universe` readouts. The frozen question asks for "every gene of the mapped
  universe given by the baseline profile", but no gene was shown. The answer contract asked for genes "by HGNC ID".
  A chat model cannot produce HGNC numbers it was never given, so the task was close to unanswerable by construction.
- **P01/P02, legacy K562-Set.** The readout is a named gene cluster (for example `18-cell cycle`) whose membership is
  deliberately not public (plan D4). These got the same empty line. In the G6 pilot that was 13 episodes: 4 P01 and
  9 P02, all in the `baseline_profile` view.

## Decision

1. **Universe listing for set readouts.**
   - A `profile` baseline of an episode with set readouts (and no gene or program readouts) renders the universe
     size.
   - It also renders the `P04_BASELINE_GENES = 1000` genes with the highest control mean, ties broken by HGNC id.
     Genes are named by approved symbol, highest first, grouped in `[lower, upper)` bins of `P04_BIN = 0.25`
     log1p(counts per 10,000). The line also states the bound "every other universe gene has a control mean of at
     most x".
   - 1,000 is the number of control genes in CellGemma's native `Source` sentence, so chat systems get the same
     control information as the profile systems, and no more. They also get the binned means, which CellGemma's
     ranked sentence does not carry.
   - In binned symbol form the largest prompt over all 63 (family, control asset) cases is 5,751 tokens for Qwen3,
     6,180 for Mistral and 5,607 for Gemma-4. The tightest budget, max_model_len − max_new_tokens for the thinking
     systems, is 16,384, so every prompt fits.
   - Two-decimal values for every gene would have cost about 9.5k tokens. HGNC ids would have cost about 17k tokens,
     which overflows the thinking budget.
2. **Gene naming.** The P04 contract asks for approved HGNC symbols (as listed) or HGNC ids. Any universe gene may be
   named, listed or not. Both caps (200 genes) are stated, and the signed_rank cap is now stated as well.
   - The parser was already strict per query and is unchanged.
   - `run predict`'s existing `gene_id_of` maps an approved symbol, or its upper-case form, through the locked HGNC
     table. Names it cannot map, including previous symbols, are counted (`unmapped`) and dropped.
   - On all 61 P04 control assets, every asset symbol maps back to its own HGNC id (0 mismatches).
   - Out-of-universe genes are counted by the scorer (`n_outside_universe`) and never penalized.
3. **Unchanged.** Gene-readout and program-readout rendering is unchanged.
   - Of the 1,278 G6 pilot episodes (built9 + core-b), all 1,215 non-set episodes render byte-identically under
     protocols 2 and 3. Only the 50 P04 and the 13 K562-Set P01/P02 episodes differ.
   - The digest of the per-episode comparison is `ad06e448…`.
4. **Consequence for runs.** `text_protocol_sha256` and CW `prompting_helpers` change, so chat and CW request ids
   change and nothing replays across protocols.
   - The G6 pilot re-predicts the full union (built9 + core-b) for every chat and CW system under protocol 3. The
     protocol-2 pilot took 4–28 min per system.
   - Protocol-2 pilot results stay as evidence of protocol 2. They are not scored as the current config.
   - The G5 chat-template parity receipts (Qwen3 ×4, 44/44) are protocol-2 receipts. Parity is re-run on the
     protocol-3 ledgers.
   - CellGemma, C2S, the parents' profile protocols and the baselines do not hash `prompting.py` and are unaffected.

## Coverage this choice gives (dev/train gold only, recorded, not tuned on)

On 400 dev/train P04 episodes, this is the share of the gold evaluation sets inside each episode's top-K control
genes:

| K | gold top-20 | gold top-100 | affected genes |
|---|---|---|---|
| 300 | 0.37 | 0.26 | 0.40 |
| 500 | 0.51 | 0.39 | 0.49 |
| **1000** | **0.73** | **0.63** | **0.66** |

Genes outside the listing can still be named by symbol. The listing limits what the model sees, not what it may
answer.

K was fixed by the information-parity rule (CellGemma's 1,000) and the token budget, both before this table was
computed.
