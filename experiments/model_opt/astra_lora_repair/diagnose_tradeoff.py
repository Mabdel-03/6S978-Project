"""Trace and patch development activations without editing stored weights."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM

def prepare_pair(builder, recipient, donor, label_names):
    from eval import canonical_gold

    tokenizer = builder.tokenizer
    prefix = "<think>\n\n</think>\n\nAnswer:"
    prefix_ids = tokenizer.encode(prefix, add_special_tokens=False)
    tails = []
    for row in (recipient, donor):
        suffix = " " + label_names[canonical_gold(row["answer"])]
        combined = tokenizer.encode(prefix + suffix, add_special_tokens=False)
        if combined[:len(prefix_ids)] != prefix_ids or len(combined) <= len(prefix_ids):
            raise ValueError("Candidate label changes tokenization at the answer prefix.")
        tails.append(combined[len(prefix_ids):])
    sequences, targets = [], []
    for row in (recipient, donor):
        _, embeddings, *_ = builder.build(row, "intact")
        for tail in tails:
            continuation = torch.tensor(prefix_ids + tail[:-1], device=embeddings.device)
            sequences.append(torch.cat((embeddings, builder.embedding(continuation)), dim=0))
            targets.append(torch.tensor(tail, device=embeddings.device))
    width = max(len(item) for item in sequences)
    padded = sequences[0].new_zeros((len(sequences), width, sequences[0].shape[-1]))
    mask = torch.zeros(padded.shape[:2], dtype=torch.long, device=padded.device)
    for row, embeddings in enumerate(sequences):
        padded[row, -len(embeddings):] = embeddings
        mask[row, -len(embeddings):] = 1
    return padded, mask, targets


def tail_hidden(hidden, targets):
    return tuple(hidden[index, -len(tokens):] for index, tokens in enumerate(targets))


def margins(decoder, states, targets, normalize):
    logits = decoder.lm_head(decoder.model.norm(states) if normalize else states)
    scores = []
    cursor = 0
    for tokens in targets:
        stop = cursor + len(tokens)
        log_probs = logits[cursor:stop].float().log_softmax(dim=-1)
        scores.append(log_probs.gather(1, tokens[:, None]).mean())
        cursor = stop
    left, left_other, right_other, right = torch.stack(scores).tolist()
    return [left - left_other, right - right_other]


def trace(decoder, inputs):
    padded, mask, targets = inputs
    states = []

    def capture(_, _args, hidden):
        states.append(torch.cat(tail_hidden(hidden, targets)))

    hooks = [layer.register_forward_hook(capture) for layer in decoder.model.layers]
    try:
        positions = (mask.cumsum(-1) - 1).clamp_min(0)
        result = decoder.model(inputs_embeds=padded, attention_mask=mask, position_ids=positions,
                               use_cache=False)
    finally:
        for hook in hooks:
            hook.remove()
    scores = [margins(decoder, state, targets, normalize=True) for state in states]
    scores.append(margins(decoder, torch.cat(tail_hidden(result.last_hidden_state, targets)),
                          targets, normalize=False))
    return scores, states


def restore_answer_positions(decoder, inputs, layer_index, original_states):
    padded, mask, targets = inputs

    def restore(_, _args, hidden):
        restored = hidden.clone()
        cursor = 0
        for index, tokens in enumerate(targets):
            stop = cursor + len(tokens)
            restored[index, -len(tokens):] = original_states[cursor:stop]
            cursor = stop
        return restored

    handle = decoder.model.layers[layer_index].register_forward_hook(restore)
    try:
        positions = (mask.cumsum(-1) - 1).clamp_min(0)
        hidden = decoder.model(inputs_embeds=padded, attention_mask=mask, position_ids=positions,
                               use_cache=False).last_hidden_state
        return margins(decoder, torch.cat(tail_hidden(hidden, targets)), targets, normalize=False)
    finally:
        handle.remove()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, required=True)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    sys.path.insert(0, str(args.stage))
    from eval import normalize_label_text
    from qwen_followup.benchmark import Dataset, sha_file
    from qwen_followup.run import atomic_json
    from wsp.model_inputs import InputBuilder
    from wsp.runtime import ForwardLog

    args.out.mkdir(parents=True, exist_ok=False)
    checkpoint = args.stage / "checkpoints/runtime"
    adapter_path = args.control / "sft-control-adapter"
    dataset = Dataset()
    pairs = list(dataset.swaps(dataset.populations["dev"]))
    if len(pairs) != 79:
        raise ValueError("Expected the frozen 79 directed pairs.")
    pairs = pairs[:args.limit]
    label_names = {normalize_label_text(label): label for label in dataset.labels}
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    builder = InputBuilder(checkpoint=checkpoint)
    original = AutoModelForCausalLM.from_pretrained(
        checkpoint, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
    ).to("cuda")
    model = PeftModel.from_pretrained(original, adapter_path, is_trainable=False, local_files_only=True).eval()
    model.requires_grad_(False)
    decoder = model.get_base_model()
    log = ForwardLog(args.out)
    traces, originals = [], []
    with log.run(phase="diagnosis", population="dev", condition="same_text_label_likelihood",
                 n_queries=len(pairs) * 2, purpose="Matched base and adapter layer traces"):
        with torch.inference_mode():
            for position, pair in enumerate(pairs, 1):
                inputs = prepare_pair(builder, *pair, label_names)
                with model.disable_adapter():
                    base, states = trace(decoder, inputs)
                adapter, _ = trace(decoder, inputs)
                originals.append([state.cpu() for state in states])
                traces.append({"base": base, "adapter": adapter})
                if position % 10 == 0 or position == len(pairs):
                    print(f"Layer traces: {position}/{len(pairs)}", flush=True)
    base = np.asarray([record["base"] for record in traces])
    adapter = np.asarray([record["adapter"] for record in traces])
    losses = (base - adapter).mean(axis=(0, 2))
    # Restoring the final block's readout positions would replace the answer
    # state directly, so select among earlier blocks only.
    layer = int(np.argmax(losses[:-2]))
    restored = []
    with log.run(phase="diagnosis", population="dev", condition="restore_original_activations",
                 n_queries=len(pairs) * 2, purpose=f"Restore base answer activations at block {layer}"):
        with torch.inference_mode():
            for pair, states in zip(pairs, originals, strict=True):
                inputs = prepare_pair(builder, *pair, label_names)
                restored.append(restore_answer_positions(decoder, inputs, layer, states[layer].to("cuda")))
    patched = np.asarray(restored)
    summaries = {
        "pairs": len(pairs),
        "selected_block_zero_based": layer,
        "layer_margin_base": base.mean(axis=(0, 2)).tolist(),
        "layer_margin_adapter": adapter.mean(axis=(0, 2)).tolist(),
        "final_margin_base": float(base[:, -1].mean()),
        "final_margin_adapter": float(adapter[:, -1].mean()),
        "final_margin_restored": float(patched.mean()),
        "both_labels_preferred": {
            "base": int((base[:, -1] > 0).all(axis=1).sum()),
            "adapter": int((adapter[:, -1] > 0).all(axis=1).sum()),
            "restored": int((patched > 0).all(axis=1).sum()),
        },
        "checkpoint_sha256": sha_file(checkpoint / "model.safetensors"),
        "adapter_sha256": sha_file(adapter_path / "adapter_model.safetensors"),
        "runner_sha256": sha_file(Path(__file__)),
        "method": "Mean conditional label log likelihood per token after a fixed empty-thinking "
                  "answer prefix. Intermediate states are read through the final norm and LM head.",
    }
    atomic_json(args.out / "summary.json", summaries)
    print(summaries, flush=True)


if __name__ == "__main__":
    main()
