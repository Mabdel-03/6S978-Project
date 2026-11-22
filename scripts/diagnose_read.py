"""Label-free projector and attention diagnosis, restricted to development genomes."""
import os
os.environ["TORCHDYNAMO_DISABLE"] = "1"
os.environ["BIOREASON_USE_VORTEX_PYTORCH_LINEAR"] = "1"
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import json
import re
import numpy as np
import torch
from transformers import AutoModelForCausalLM
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb, repeat_kv
from wsp.model_inputs import InputBuilder
from wsp.runtime import ForwardLog
from eval import load_rows, populations


def last_query_attention_hook(layer_index, statistics, context):
    def hook(module, args, kwargs):
        hidden = kwargs.get("hidden_states", args[0] if args else None)
        shape = hidden.shape[:-1]
        q = module.q_norm(module.q_proj(hidden).view(*shape, -1, module.head_dim)).transpose(1, 2)
        k = module.k_norm(module.k_proj(hidden).view(*shape, -1, module.head_dim)).transpose(1, 2)
        cos, sin = kwargs["position_embeddings"]
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        k = repeat_kv(k, module.num_key_value_groups)
        probability = torch.softmax((q[:, :, -1:].float() @ k.transpose(-2, -1).float()) * module.scaling, dim=-1)[0, :, 0]
        dna, gene = context["dna"], context["gene"]
        values = torch.stack((probability[:, dna].sum(-1), probability[:, gene].sum(-1),
                              probability[:, dna].mean(-1), probability[:, gene].mean(-1)), dim=-1)
        reference, variant = context["reference"], context["variant"]
        values = torch.cat((values, torch.stack((probability[:, reference].sum(-1), probability[:, variant].sum(-1),
                                                probability[:, reference].mean(-1), probability[:, variant].mean(-1)), dim=-1)), dim=-1)
        statistics.setdefault(layer_index, []).append(values.cpu().numpy())
    return hook


def main():
    rows = populations(load_rows())["dev"]
    builder = InputBuilder()
    model = AutoModelForCausalLM.from_pretrained(builder.checkpoint, dtype=torch.bfloat16,
                                               attn_implementation="flash_attention_2").to("cuda").eval()
    model.requires_grad_(False)
    statistics, context = {}, {}

    hooks = [layer.self_attn.register_forward_pre_hook(last_query_attention_hook(index, statistics, context), with_kwargs=True)
             for index, layer in enumerate(model.model.layers)]
    projected_means, raw_means, second_moments, norms = [], [], [], []
    seen_genomes = set()
    with ForwardLog(ROOT).run(phase="diagnosis", population="dev", condition="attention_read",
                              n_queries=len(rows), attempt=1, purpose="Last-prompt attention and label-free projected-token moments"):
        with torch.inference_mode():
            for index, row in enumerate(rows):
                ids, embeds, dna_mask, projected, _ = builder.build(row)
                decoded = builder.tokenizer.decode(ids.cpu().tolist(), skip_special_tokens=False)
                tokenized = builder.tokenizer(decoded, add_special_tokens=False, return_offsets_mapping=True)
                if tokenized["input_ids"] != ids.cpu().tolist():
                    raise RuntimeError("Cannot align diagnostic gene positions by a lossless tokenizer round-trip.")
                matches = list(re.finditer(r"effect of this (\S+) allele", decoded))
                if not matches:
                    raise RuntimeError("Missing target gene in dev prompt.")
                lo, hi = matches[-1].span(1)
                gene_positions = [i for i, (start, end) in enumerate(tokenized["offset_mapping"]) if start < hi and end > lo]
                if not gene_positions:
                    raise RuntimeError("No gene tokens identified.")
                dna_indices = dna_mask.nonzero().flatten()
                context.update(dna=dna_mask, gene=gene_positions,
                               reference=dna_indices[:len(projected[0])], variant=dna_indices[len(projected[0]):])
                model.model(inputs_embeds=embeds.unsqueeze(0), attention_mask=torch.ones_like(ids).unsqueeze(0), use_cache=False)
                if row["genome_id"] not in seen_genomes:
                    seen_genomes.add(row["genome_id"])
                    values = torch.cat(projected).float()
                    projected_means.append(values.mean(0).cpu())
                    second_moments.append(float(values.square().sum(-1).mean()))
                    norms.append(values.norm(dim=-1).cpu())
                    keys = builder.manifest["references"][row["example_id"]]["intact"]
                    raw_means.append(torch.cat([builder.raw(key) for key in keys]).float().mean(0).cpu())
                if (index + 1) % 12 == 0:
                    print(f"Attention read: {index+1}/{len(rows)} dev queries", flush=True)
    for hook in hooks:
        hook.remove()
    mean = torch.stack(projected_means).mean(0)
    raw_mean = torch.stack(raw_means).mean(0)
    second = float(np.mean(second_moments))
    weights = builder.projection.weight.float()
    singular_values = torch.linalg.svdvals(weights).cpu().numpy()
    energy = singular_values**2 / np.sum(singular_values**2)
    text_norms = model.get_input_embeddings().weight.float().norm(dim=-1)
    dna_norms = torch.cat(norms)
    report = {"dev_queries": len(rows), "dev_genomes": len(seen_genomes),
              "label_use": "None: only sequence activations and known DNA/gene token positions enter these statistics.",
              "model_parameter_count": sum(p.numel() for p in model.parameters()),
              "projector_parameter_count": sum(p.numel() for p in builder.projection.parameters()),
              "projector": {"singular_values": singular_values.tolist(),
                            "effective_rank": float(np.exp(-np.sum(energy * np.log(np.maximum(energy, 1e-30))))),
                            "largest_singular_value": float(singular_values.max()),
                            "smallest_singular_value": float(singular_values.min())},
              "projected_tokens": {"centroid_norm": float(mean.norm()), "mean_squared_norm": second,
                    "centroid_energy_fraction": float(mean.square().sum()) / second,
                    "centered_rms_norm": max(0, second - float(mean.square().sum())) ** 0.5,
                    "norm_quantiles_05_50_95": torch.quantile(dna_norms, torch.tensor([.05, .5, .95])).tolist(),
                    "averaging": "Equal weight to each development genome's token moments."},
              "text_embedding_norm_quantiles_05_50_95": torch.quantile(text_norms, torch.tensor([.05, .5, .95], device="cuda")).cpu().tolist(),
              "attention": {str(layer): {"heads": np.mean(values, axis=0).tolist(),
                            "columns": ["dna_mass", "gene_mass", "dna_per_token", "gene_per_token",
                                        "reference_mass", "variant_mass", "reference_per_token", "variant_per_token"]}
                            for layer, values in statistics.items()}}
    destination = ROOT / "runs/diagnosis"
    destination.mkdir(exist_ok=True)
    (destination / "read_statistics.json").write_text(json.dumps(report, indent=2))
    np.savez_compressed(destination / "dev_attention_values.npz",
                        ids=np.array([row["example_id"] for row in rows]),
                        values=np.stack([np.stack(statistics[layer]) for layer in sorted(statistics)], axis=1))
    torch.save({"projected_mean": mean, "raw_mean": raw_mean, "n_genomes": len(seen_genomes)}, destination / "unlabeled_moments.pt")
    print(json.dumps({"projected_tokens": report["projected_tokens"], "text_embedding_norm_quantiles": report["text_embedding_norm_quantiles_05_50_95"],
                      "projector_effective_rank": report["projector"]["effective_rank"]}, indent=2))


if __name__ == "__main__":
    main()
