"""RegMech native batch runner (plan B3, D3). It covers models the gateway does not serve (bio-posttrain DNA
base/CPT/SFT/RL, qwen3-4b) and the Harbor-vs-batch agreement cell. It uses offline vLLM with exactly the
pieces RegMechDirectAgent + gateway use:
  * render:    bm.regmech.render.render_messages(instruction.md, environment/inputs.json, representation)
  * handles:   serving.native.apply_handle_policy(messages, route="direct", native, release handles.json)
  * prompt:    the model's TextRenderer / BioReasonRenderer.build(..., enable_thinking=policy)
  * seed:      serving.native.seed_from_base(seed_base_for(episode, served name, policy, attempt), call 0)
  * budget:    max_tokens = min(policy max_tokens, max_generated_tokens, max_model_len - n_prompt - 8)
  * fingerprint: serving.native.prompt_fingerprint(built, dna_shas)
  * answer:    the final channel after serving.native.split_thinking, UTF-8, like answer.txt
It reads ONLY public task files of its ledger rows (job == "batch:<model>", label == --label); it never opens
_meta/index.jsonl or gold.json.

    python -m dnaharness.bm.regmech.batch --run <run_id> --label <label> [--limit N]   # envs/serve, GPU node
    (slurm/regmech_batch.sbatch)

Output: $R/regmech/runs/<run_id>/batch/<label>/answers.jsonl (append-only; resumable by task_name).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

RUN_SCHEMA = "regmech.batch_answer.v1"

# served name -> (HF repo, revision, native DNA, Evo2 cache key). Names equal to a gateway-served model are the
# agreement cell: the same name enters seed_base, so seeds match Harbor's exactly.
BATCH_MODELS = {
    "bioposttrain-1.7b-base": ("Qwen/Qwen3-1.7B", "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e", False, None),
    "bioposttrain-1.7b-cpt": ("mims-harvard/bio-posttrain-qwen3-1.7b-cpt",
                              "b0900ae164b61422e467ed9073349f6295c9c6ff", False, None),
    "bioposttrain-1.7b-dna-sft": ("mims-harvard/bio-posttrain-qwen3-1.7b-dna-sft",
                                  "0fc8d19d6a0fc3046cc3aa7b75e3627c4e2f225f", True, "official"),
    "bioposttrain-1.7b-dna-rl": ("mims-harvard/bio-posttrain-qwen3-1.7b-dna-rl",
                                 "3409da28fb0ab53017c2cf1667c826bec8344d6f", True, "official"),
    "qwen3-4b": ("Qwen/Qwen3-4B", "1cfa9a7208912126459214e8b04321603b3df60c", False, None),
    # agreement cells (batch twins of gateway-served models; same served name -> same seeds)
    "qwen3-1.7b": ("Qwen/Qwen3-1.7B", "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e", False, None),
    "bioreason-1.7b-te": ("local:ckpts/bioreason-1.7b-te", None, True, "official"),
    "bioreason-1.7b": ("local:ckpts/bioreason-1.7b", None, True, "blocked"),
}


def run_dir(run_id: str) -> Path:
    from .planner import runs_root
    return runs_root() / run_id


def hf_snapshot(repo: str, rev: Optional[str]) -> Path:
    from dnaharness import config
    hub = Path(os.environ.get("HF_HOME", str(Path(config.path("root")) / "hf_cache"))) / "hub"
    base = hub / f"models--{repo.replace('/', '--')}" / "snapshots"
    if rev:
        return base / rev
    snaps = sorted(base.iterdir())
    if len(snaps) != 1:
        raise SystemExit(f"{repo}: pin a revision ({len(snaps)} snapshots cached)")
    return snaps[0]


def cell_for(plan: dict, model: str) -> dict:
    """The plan cell of `model` (regmech_direct): its policy and kwargs override the plan defaults, as in Harbor."""
    cells = [c for c in plan.get("cells", []) if c.get("model") == model and c.get("arm", "regmech_direct") ==
             "regmech_direct"]
    if len(cells) > 1:
        raise SystemExit(f"{model}: more than one regmech_direct cell in the plan")
    return cells[0] if cells else {}


def ledger_rows(run_id: str, label: str) -> List[dict]:
    rows = [json.loads(x) for x in (run_dir(run_id) / "expected_ledger.jsonl").read_text().splitlines()]
    return [r for r in rows if r["expected"] and r["label"] == label and (r["job"] or "").startswith("batch:")]


def public_task(release_root: Path, condition: str, task_name: str) -> tuple:
    t = release_root / condition / task_name
    return (t / "instruction.md").read_text(), json.loads((t / "environment" / "inputs.json").read_text())


def prepare(rows: List[dict], release_root: Path, model: str, policy: dict, policy_name: str,
            handle_map: Dict[str, str], renderer, max_model_len: int, max_generated_tokens: int) -> List[dict]:
    """Everything up to the vLLM call, for every row (pure given the renderer): used by the runner AND by the
    agreement check's dry run."""
    from dnaharness.bm.regmech.render import seed_base_for          # harbor-free (vLLM env has no harbor)
    from dnaharness.serving import native as N
    from .render import render_messages
    out = []
    for r in rows:
        instr, inputs = public_task(release_root, r["condition"], r["task_name"])
        rr = render_messages(instr, inputs, inputs["representation"])
        res = N.apply_handle_policy(rr.messages, "direct", renderer.native, handle_map)
        built = renderer.build(res, enable_thinking=policy.get("enable_thinking", True))
        sb = seed_base_for(inputs["episode_id"], model, policy_name, r["attempt_index"])
        room = max_model_len - int(built["n_prompt"]) - 8
        out.append({"row": r, "rr": rr, "res": res, "built": built, "seed_base": sb,
                    "seed": N.seed_from_base(sb, 0), "room": room,
                    "max_tokens": int(min(policy["max_tokens"], max_generated_tokens, room)),
                    "fingerprint": N.prompt_fingerprint(built, res.dna_shas)})
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-model-len", type=int, default=int(os.environ.get("DNAH_MAX_MODEL_LEN", "32768")))
    ap.add_argument("--max-generated-tokens", type=int, default=12288)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    ap.add_argument("--tensor-parallel-size", type=int, default=1)
    a = ap.parse_args(argv)
    os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
    os.environ.setdefault("VLLM_USE_DEEP_GEMM", "0")
    from dnaharness import config
    from dnaharness.serving import native as N
    rows = ledger_rows(a.run, a.label)
    if not rows:
        raise SystemExit(f"no batch rows for label {a.label} in run {a.run}")
    model = rows[0]["model"]
    if any(r["model"] != model for r in rows):
        raise SystemExit("one label must name one model")
    if model not in BATCH_MODELS:
        raise SystemExit(f"{model} is not a batch model")
    man = json.loads((run_dir(a.run) / "run_manifest.json").read_text())
    plan = __import__("yaml").safe_load((run_dir(a.run) / "plan.yaml").read_text())
    # the SAME cell the Harbor path renders: a per-model policy / budget (M2 freeze item 4) applies to both paths
    cell = cell_for(plan, model)
    policy_name = cell.get("policy") or plan.get("policy") or "regmech_sampled"
    policy = dict(config.models()["decoding"][policy_name])
    a.max_generated_tokens = int((cell.get("kwargs") or {}).get("max_generated_tokens", a.max_generated_tokens))
    family, rel = man["release"].split("/")
    release_root = Path(config.path("datasets")) / family / rel
    handle_map = N.load_handle_map([str(release_root / "_meta")])
    repo, rev, native, evo2 = BATCH_MODELS[model]
    if repo.startswith("local:"):
        ckpt = Path(config.path("root")) / repo.split(":", 1)[1]
    else:
        ckpt = hf_snapshot(repo, rev)
    if native and not repo.startswith("local:"):
        from dnaharness.bm.models.bioposttrain_dna_ood import rope_patched
        ckpt = rope_patched(ckpt)
    if native:
        evo2_dir = Path(config.path("root")) / ("evo2_cache_te" if evo2 == "official" else "evo2_cache")
        renderer = N.BioReasonRenderer(str(ckpt), str(evo2_dir))
    else:
        renderer = N.TextRenderer(str(ckpt))
    out_dir = run_dir(a.run) / "batch" / a.label
    out_dir.mkdir(parents=True, exist_ok=True)
    out_p = out_dir / "answers.jsonl"
    done = set()
    if out_p.exists():
        done = {json.loads(x)["task_name"] for x in out_p.read_text().splitlines() if x.strip()}
    todo = [r for r in rows if r["task_name"] not in done][: a.limit or None]
    print(f"[batch] {a.label}: {len(todo)} to run ({len(done)} done) model={model} ckpt={ckpt}", flush=True)
    if not todo:
        return 0
    prep = prepare(todo, release_root, model, policy, policy_name, handle_map, renderer, a.max_model_len,
                   a.max_generated_tokens)
    from vllm import LLM, SamplingParams
    llm = LLM(model=str(ckpt), dtype="bfloat16", max_model_len=a.max_model_len,
              gpu_memory_utilization=a.gpu_memory_utilization, enable_prompt_embeds=native,
              tensor_parallel_size=a.tensor_parallel_size, seed=0)
    t0 = time.time()
    with open(out_p, "a") as fh:
        for i in range(0, len(prep), 256):
            chunk = prep[i:i + 256]
            prompts, sps, keep = [], [], []
            for p in chunk:
                if p["room"] < 64:                 # the gateway's "context window full": no call
                    fh.write(json.dumps(_record(p, model, policy_name, policy, None, a, status="context_full")) + "\n")
                    continue
                b = p["built"]
                prompts.append({"prompt_embeds": b["prompt_embeds"]} if "prompt_embeds" in b
                               else {"prompt_token_ids": b["prompt"]})
                sps.append(SamplingParams(temperature=policy["temperature"], top_p=policy["top_p"],
                                          top_k=policy["top_k"], max_tokens=p["max_tokens"], seed=p["seed"],
                                          stop_token_ids=renderer.stop_token_ids, skip_special_tokens=True))
                keep.append(p)
            outs = llm.generate(prompts, sps) if prompts else []
            for p, o in zip(keep, outs):
                fh.write(json.dumps(_record(p, model, policy_name, policy, o, a, status="completed")) + "\n")
            fh.flush()
            print(f"[batch] {min(i + 256, len(prep))}/{len(prep)} ({time.time() - t0:.0f}s)", flush=True)
    return 0


def _record(p: dict, model: str, policy_name: str, policy: dict, o, a, status: str) -> dict:
    from dnaharness.serving import native as N
    r, b, res = p["row"], p["built"], p["res"]
    rec = {"schema_version": RUN_SCHEMA, "task_name": r["task_name"], "label": r["label"], "model": model,
           "attempt_index": r["attempt_index"], "condition": r["condition"], "episode_id": r["episode_id"],
           "status": status, "seed_base": p["seed_base"], "render_sha256": p["rr"].render_sha256,
           "dnaharness": {"seed": p["seed"], "policy": policy_name,
                          "decoding": {"temperature": policy["temperature"], "top_p": policy["top_p"],
                                       "top_k": policy["top_k"], "max_tokens": p["max_tokens"],
                                       "policy_max_tokens": policy["max_tokens"],
                                       "enable_thinking": policy.get("enable_thinking", True)},
                          "handles_resolved": res.n_resolved, "handles_neutralized": res.n_neutralized,
                          "dna_shas": list(res.dna_shas), "prompt_fingerprint": p["fingerprint"],
                          "n_prompt": b["n_prompt"], "n_dna": b["n_dna"], "max_model_len": a.max_model_len},
           "t": time.time()}
    if o is not None:
        text = o.outputs[0].text
        reasoning, content, trunc = N.split_thinking(text)
        rec["answer"] = content
        rec["dnaharness"].update({"finish_reason": o.outputs[0].finish_reason, "truncated_in_think": trunc,
                                  "completion_tokens": len(o.outputs[0].token_ids),
                                  "reasoning_chars": len(reasoning)})
    return rec


if __name__ == "__main__":
    sys.exit(main())
