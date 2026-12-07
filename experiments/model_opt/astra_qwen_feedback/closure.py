"""Measure how layer 23 columns affect the end-of-thinking token margin."""
import torch


def probe(study, row, early_count=32, late_count=16):
    model = study.model
    text = model.model.language_model
    projection = text.layers[-1].mlp.down_proj
    norm = text.norm
    head = model.get_output_embeddings()
    [stop_id] = study.tokenizer.encode("</think>", add_special_tokens=False)
    closing_index = row["ids"].index(stop_id)
    prefix = row["ids"][:closing_index]
    if len(prefix) < early_count + late_count:
        raise ValueError("Need disjoint early and late windows before the first thinking stop")
    input_ids = study.prompts([row])["input_ids"]
    width = input_ids.shape[-1]
    early = list(range(early_count))
    late = list(range(closing_index - late_count, closing_index))
    positions = torch.tensor([width - 1 + i for i in early + late + [closing_index]], device="cuda")
    input_ids = torch.cat((input_ids, torch.tensor([prefix], device="cuda")), dim=1)
    saved = {}

    def capture(name):
        def hook(_module, args):
            saved[name] = args[0][0, positions].detach()
        return hook

    with torch.inference_mode():
        hooks = [projection.register_forward_pre_hook(capture("activation")),
                 norm.register_forward_pre_hook(capture("residual"))]
        try:
            logits = model(input_ids=input_ids, attention_mask=torch.ones_like(input_ids),
                           use_cache=False, logits_to_keep=positions).logits[0].float()
        finally:
            for hook in hooks:
                hook.remove()
        final_nonstop = logits[-1].clone()
        final_nonstop[stop_id] = -float("inf")
        alternatives = [prefix[i] for i in early + late] + [int(final_nonstop.argmax())]
        direction = head.weight[stop_id].float() - head.weight[alternatives].float()
        residual = saved["residual"]
        activation = saved["activation"].float()
        base = (norm(residual).float() * direction).sum(-1)
        actual_delta = (projection.weight.float() * 1.25).to(projection.weight.dtype).float() - projection.weight.float()
        effects = []
        for start in range(0, activation.shape[1], 128):
            stop = start + 128
            estimated = residual.float()[:, None, :] + activation[:, start:stop, None] * actual_delta[:, start:stop].T[None]
            perturbed = norm(estimated.to(residual.dtype)).float()
            effects.append((perturbed * direction[:, None, :]).sum(-1) - base[:, None])
        gains = torch.cat(effects, dim=1)
    early_effect = gains[:early_count].mean(0)
    late_effect = gains[early_count:-1].mean(0)
    final_effect = gains[-1]
    score = (late_effect + final_effect) / 2 - early_effect.clamp(min=0)
    measured = logits[-1, stop_id]
    data = {"question_id": row["id"], "closing_token": stop_id,
            "position": closing_index + 1, "rank": 1 + int((logits[-1] > measured).sum()),
            "margin": float(measured - final_nonstop.max()),
            "columns": [{"column": int(i), "early": float(early_effect[i]), "late": float(late_effect[i]),
                         "final": float(final_effect[i]), "score": float(score[i])}
                        for i in score.topk(32).indices]}
    return data, {"residual": residual.cpu(), "activation": activation.cpu(),
                  "directions": direction.cpu(), "base_margins": base.cpu(),
                  "early_effect": early_effect.cpu(), "late_effect": late_effect.cpu(),
                  "final_effect": final_effect.cpu()}
