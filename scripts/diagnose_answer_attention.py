"""Dev-only teacher-forced attention at the visible generated Answer: prefix.

This re-tokenizes visible generated text; the original generated token IDs were
not retained. It is an approximate answer-prefix diagnostic, not a recording of
the exact vLLM decoding state. No gold answers enter these attention statistics.
"""
import os
os.environ["TORCHDYNAMO_DISABLE"] = "1"
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import json
import re
import numpy as np
import torch
from transformers import AutoModelForCausalLM
from scripts.diagnose_read import last_query_attention_hook
from wsp.model_inputs import InputBuilder
from wsp.runtime import ForwardLog
from eval import load_rows, populations, read_predictions


def main():
    rows = populations(load_rows())["dev"]
    outputs = read_predictions(ROOT / "runs/baseline/predictions.jsonl")["intact"]
    eligible, prefixes = [], {}
    for row in rows:
        raw = outputs[row["example_id"]]
        matches = list(re.finditer(r"\banswer\s*:", raw, flags=re.IGNORECASE))
        if matches:
            eligible.append(row)
            prefixes[row["example_id"]] = raw[:matches[-1].end()]
    if not eligible:
        raise RuntimeError("No explicit Answer: marker in development generations.")
    builder = InputBuilder()
    model = AutoModelForCausalLM.from_pretrained(builder.checkpoint, dtype=torch.bfloat16,
                                               attn_implementation="flash_attention_2").to("cuda").eval()
    model.requires_grad_(False)
    statistics, context, lengths = {}, {}, []
    hooks = [layer.self_attn.register_forward_pre_hook(last_query_attention_hook(index, statistics, context), with_kwargs=True)
             for index, layer in enumerate(model.model.layers)]
    with ForwardLog(ROOT).run(phase="diagnosis", population="dev", condition="teacher_forced_answer_attention",
                              n_queries=len(eligible), attempt=1,
                              purpose="Approximate answer-prefix attention from visible unedited dev generations; no gold-label grouping"):
        with torch.inference_mode():
            for index, row in enumerate(eligible):
                ids, embeds, dna, projected, _ = builder.build(row)
                decoded = builder.tokenizer.decode(ids.cpu().tolist(), skip_special_tokens=False)
                tokenized = builder.tokenizer(decoded, add_special_tokens=False, return_offsets_mapping=True)
                if tokenized["input_ids"] != ids.cpu().tolist():
                    raise RuntimeError("Cannot align original prompt gene positions losslessly.")
                gene = list(re.finditer(r"effect of this (\S+) allele", decoded))[-1]
                lo, hi = gene.span(1)
                positions = [i for i, (start, end) in enumerate(tokenized["offset_mapping"]) if start < hi and end > lo]
                suffix = builder.tokenizer(prefixes[row["example_id"]], add_special_tokens=False, return_tensors="pt")["input_ids"][0].to("cuda")
                if not positions or not len(suffix):
                    raise RuntimeError("Missing gene or answer-prefix tokens.")
                extended = torch.cat((embeds, builder.embedding(suffix)), dim=0)
                if len(extended) > 8192:
                    raise RuntimeError("Answer-prefix diagnostic exceeds the original context budget.")
                dna_indices = dna.nonzero().flatten()
                context.update(dna=torch.cat((dna, torch.zeros(len(suffix), dtype=torch.bool, device="cuda"))), gene=positions,
                               reference=dna_indices[:len(projected[0])], variant=dna_indices[len(projected[0]):])
                model.model(inputs_embeds=extended.unsqueeze(0), attention_mask=torch.ones((1, len(extended)), dtype=torch.long, device="cuda"), use_cache=False)
                lengths.append(len(suffix))
                if (index + 1) % 12 == 0:
                    print(f"Teacher-forced answer attention: {index+1}/{len(eligible)} dev queries", flush=True)
    for hook in hooks:
        hook.remove()
    destination = ROOT / "runs/diagnosis"
    baseline = np.load(destination / "dev_attention_values.npz")
    lookup = {str(eid): index for index, eid in enumerate(baseline["ids"])}
    before = baseline["values"][[lookup[row["example_id"]] for row in eligible]]
    after = np.stack([np.stack(statistics[layer]) for layer in sorted(statistics)], axis=1)
    # Give each dev genome equal weight after averaging its eligible questions.
    genomes = sorted({row["genome_id"] for row in eligible})
    grouped_before, grouped_after = [], []
    for genome in genomes:
        mask = np.array([row["genome_id"] == genome for row in eligible])
        grouped_before.append(before[mask].mean(0))
        grouped_after.append(after[mask].mean(0))
    first, last = np.mean(grouped_before, axis=0), np.mean(grouped_after, axis=0)
    report = {"dev_queries": len(rows), "eligible_queries": len(eligible), "missing_explicit_answer_marker": len(rows)-len(eligible),
              "eligible_genomes": len(genomes), "label_use": "No gold answers; positions come from visible generated Answer: markers.",
              "method": "Teacher force re-tokenized visible generation through its final Answer: marker.",
              "limitation": "Original generated token IDs and exact vLLM decoding states are not reconstructed; omitted special tokens or noncanonical generated tokenization can change states.",
              "averaging": "Equal-genome average after averaging each genome's eligible questions; paired before/after subset.",
              "generated_prefix_token_quantiles_05_50_95": np.quantile(lengths, [.05, .5, .95]).tolist(),
              "columns": ["dna_mass", "gene_mass", "dna_per_token", "gene_per_token",
                          "reference_mass", "variant_mass", "reference_per_token", "variant_per_token"],
              "last_prompt_heads_by_layer": first.tolist(), "answer_prefix_heads_by_layer": last.tolist(),
              "answer_minus_prompt_heads_by_layer": (last-first).tolist()}
    (destination / "answer_attention_statistics.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({"eligible_queries": len(eligible), "eligible_genomes": len(genomes),
                      "mean_dna_mass_last_prompt": float(first[..., 0].mean()),
                      "mean_dna_mass_answer_prefix": float(last[..., 0].mean())}, indent=2))


if __name__ == "__main__":
    main()
