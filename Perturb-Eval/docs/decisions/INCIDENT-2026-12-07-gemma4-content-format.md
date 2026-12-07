# INCIDENT 2026-12-07: `gemma4_e4b_it` served prompts differ from the declared template rendering (HARD STOP)

Status: **resolved**. The fix is declared and the pilot is being re-run (job 32061011). Packaging of the affected
results was stopped before any of them was used. Hard-stop class: a served model config that differs from the
declared one (plan, "Hard stops").

## Detection
The protocol-3 template-parity check (`models/template_parity.py`, run `pilot-g6-20261207`, job 32049221) compares
each served request's `usage.prompt_tokens` with the declared rendering: the snapshot's chat template applied by the
HF tokenizer to the rendered messages. The check had never run for Gemma-4; it was the first G5 template check for
the exact-parent chat systems.

| system | requests checked | equal |
|---|---|---|
| `mistral_7b_instruct_v0p2` | 39 | 39 (pass) |
| `gemma4_e4b_it` | 39 | **0 (fail)** |

Every Gemma-4 request was exactly **one token longer** when served (for example 1,632 vs 1,631).

## Cause
vLLM 0.21 auto-detects how to pass message content to a chat template. For the multimodal Gemma-4 template it chose
`openai` ("Detected the chat template content format to be 'openai'"): content goes in as a list of
`{"type": "text"}` parts. For Qwen3 and Mistral it chose `string`.

Gemma-4's template renders a list-of-parts system message with **one extra space** after the text
(`…nothing after it. <turn|>` instead of `…nothing after it.<turn|>`). Nothing else differs:
- reproduced on CPU with the processor's `apply_chat_template` in both transformers 5.9.0 (served env) and 5.23;
- the processor and tokenizer templates are byte-identical;
- with string content the render equals the tokenizer render.

The model card's text-only example (snapshot `README.md`, line 155) passes system and user content as **strings**.
The declared protocol is that example, so the served prompts deviated from it by one whitespace token in the system
turn.

## Scope
- **Affected:** only `gemma4_e4b_it` among served chat systems. Its earlier runs were served the same way:
  - protocol-2 pilot (config `d60a124e…`);
  - the DR-035 completion data (S03 12/47 at 4,096).

  Both configs are already superseded. The DR-035 cap decision rests on response length, which one space at the end
  of the system turn does not plausibly change, so it is kept.
- **Not affected:**
  - Qwen3 ×4 and Mistral auto-detected `string` (template parity 44/44, 44/44, 39/39);
  - CellGemma, C2S, Pythia and the other profile systems use `/v1/completions` with their own wrappers;
  - CellWhisperer uses its own worker;
  - the composite's chat side is Qwen3.

## Actions
1. **Packaging stopped.** The nine Gemma-4 packaging jobs were cancelled. 32059901 left no receipt. 32059904 had
   already finished with a receipt under the old config `10adb88c…`. Both directories went to
   `runs/pilot-g6-20261207/harbor/gemma4_e4b_it/_superseded/content_format_openai/`. The predict summary and request
   list went to `predict/_superseded/gemma4_content_format_openai/`. The ledger is append-only and keyed by request
   id, so the old records cannot be replayed under the new config.
2. **Format declared.** `configs/models/serving.yaml`, `gemma4_e4b_it`: `chat_template_content_format: string`. The
   system config hash moves `10adb88c…` → `bba2b1c9…`, so every request id changes and nothing replays.
3. **Format passed to vLLM.** `slurm/pe_predict.sbatch` passes `--chat-template-content-format` to every chat
   system's vLLM server: the declared value, or `string` by default (what vLLM already chose for Qwen3 and Mistral).
   Profile systems get no flag. The hashes of every other system are unchanged; verified against their predict
   summaries:
   - Mistral `79b7ff33…`;
   - Qwen3-8B think `b6cd9466…`.
4. **Re-run.** The Gemma-4 protocol-3 pilot was re-run under `bba2b1c9…`. Job 32061011 had not started and was
   replaced by 32064094 on the all14 + P05 k7 union (DR-045). Template parity on the re-run: **28/28 equal** across
   all 14 pilot families (`reports/g5_template_parity/protocol3/gemma4_e4b_it.json`, job 32069639). The failing
   report is kept under `protocol3/_superseded/gemma4_content_format_openai/`. Packaging followed parity.
