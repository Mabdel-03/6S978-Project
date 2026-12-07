"""Run a forward-only Astra weight edit study against Qwen3.5-0.8B."""
import argparse
from collections import Counter
from contextlib import contextmanager
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import random
import re
import time

MODEL = "Qwen/Qwen3.5-0.8B"
DATASET = "openai/gsm8k"
CHECKPOINTS = (10, 25)
BATCH_SIZE = 4
MAX_TOKENS = 768
SEED = 67291
NUMBER = r"[-+]?\d[\d,]*(?:\.\d+)?"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, separators=(",", ":")) + "\n", encoding="utf-8")
    temporary.replace(path)


def setup(run):
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download
    from transformers import AutoConfig

    api = HfApi()
    source_path = run / "sources.json"
    if not source_path.exists():
        write(source_path, {"model": MODEL, "model_revision": api.model_info(MODEL).sha,
                            "dataset": DATASET, "data_revision": api.dataset_info(DATASET).sha})
    source = read(source_path)
    snapshot_download(MODEL, revision=source["model_revision"], local_dir=run / "model",
                      allow_patterns=["*.safetensors", "*.json", "*.jinja", "merges.txt", "vocab.json"])
    AutoConfig.from_pretrained(run / "model", local_files_only=True)
    sets = {}
    for split, size in (("train", 16), ("test", 40)):
        file = hf_hub_download(DATASET, f"main/{split}-00000-of-00001.parquet",
                               repo_type="dataset", revision=source["data_revision"])
        rows = pq.read_table(file, columns=["question", "answer"]).to_pylist()
        order = random.Random(f"{SEED}/{split}").sample(range(len(rows)), size)
        sets[split] = [{"id": i, "question": rows[i]["question"],
                        "gold": str(Decimal(rows[i]["answer"].split("####")[-1].strip().replace(",", "")))}
                       for i in order]
    if {r["question"].strip() for r in sets["train"]} & {r["question"].strip() for r in sets["test"]}:
        raise RuntimeError("Duplicate across sampled development and held-out splits")
    for name, split in (("dev", "train"), ("heldout", "test")):
        write(run / f"{name}.json", sets[split])
    print("Prepared pinned model and disjoint GSM8K samples", flush=True)


def parse_answer(completion):
    answer = completion.split("</think>")[-1]
    if "</think>" not in completion:
        return None
    boxed = re.findall(r"\\boxed\{\s*\$?(" + NUMBER + r")\s*\}", answer)
    marked = re.findall(r"(?im)(?:####|(?:final )?answer\s*:)\s*\$?(" + NUMBER + r")", answer)
    standalone = re.findall(r"(?m)^\s*\$?(" + NUMBER + r")[.!]?\s*$", answer)
    matches = marked or boxed or standalone
    return str(Decimal(matches[-1].replace(",", ""))) if matches else None


def repetition(ids):
    grams = list(zip(*(ids[i:] for i in range(8))))
    return round(1 - len(set(grams)) / len(grams), 3) if grams else 0.0


def digest(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().view(-1).view(__import__("torch").uint8).numpy()).hexdigest()


class Study:
    def __init__(self, run, checkpoints=CHECKPOINTS):
        import torch
        from transformers import AutoModelForImageTextToText, AutoTokenizer, LogitsProcessor

        self.run = run
        self.checkpoints = tuple(checkpoints)
        if self.checkpoints != tuple(sorted(set(self.checkpoints))) or min(self.checkpoints) < 1:
            raise ValueError("Checkpoints must be distinct positive pass counts in ascending order")
        self.budget = self.checkpoints[-1]
        self.torch = torch
        if not torch.cuda.is_available():
            raise RuntimeError("This runner expects one CUDA GPU")
        self.model = AutoModelForImageTextToText.from_pretrained(
            run / "model", local_files_only=True, dtype=torch.bfloat16,
            attn_implementation="sdpa",
        ).eval().to("cuda")
        self.reference = {int(name.split(".layers.")[1].split(".")[0]): param
                          for name, param in self.model.named_parameters()
                          if ".layers." in name and name.endswith(".mlp.down_proj.weight")}
        if len(self.reference) != 24:
            raise RuntimeError(f"Unexpected number of text MLP projections: {len(self.reference)}")
        self.original = {i: p.detach().clone() for i, p in self.reference.items()}
        self.tokenizer = AutoTokenizer.from_pretrained(run / "model", local_files_only=True, padding_side="left")
        self.dev = read(run / "dev.json")
        self.tape = run / "requests.jsonl"
        self.used = sum(1 for _ in self.tape.open()) if self.tape.exists() else 0

        class PresencePenalty(LogitsProcessor):
            def __init__(self, prompt_width):
                self.width = prompt_width

            def __call__(self, input_ids, scores):
                mask = torch.zeros_like(scores, dtype=torch.bool)
                mask.scatter_(1, input_ids[:, self.width:], True)
                return scores.masked_fill(mask, 0) + (scores - 1.5).masked_fill(~mask, 0)

        self.penalty = PresencePenalty

    def prompts(self, rows):
        messages = [[{"role": "user", "content": row["question"] +
                     "\nGive the final numeric result on its own line as #### <number>."}] for row in rows]
        return self.tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, enable_thinking=True,
            return_dict=True, return_tensors="pt", padding=True,
        ).to("cuda")

    def generate(self, rows, seed):
        torch = self.torch
        encoded = self.prompts(rows)
        width = encoded["input_ids"].shape[-1]
        eos = self.model.generation_config.eos_token_id
        stops = {eos} if isinstance(eos, int) else set(eos)
        torch.manual_seed(seed)
        with torch.inference_mode():
            generated = self.model.generate(
                **encoded, max_new_tokens=MAX_TOKENS, do_sample=True,
                temperature=0.6, top_p=0.95, top_k=20, repetition_penalty=1.0,
                logits_processor=[self.penalty(width)],
                eos_token_id=eos, pad_token_id=self.tokenizer.pad_token_id,
            )[:, width:].tolist()

        output = []
        for ids, row in zip(generated, rows, strict=True):
            stop = next((i for i, token in enumerate(ids) if token in stops), len(ids))
            ids = ids[:stop]
            completion = self.tokenizer.decode(ids)
            answer = parse_answer(completion)
            output.append({**row, "answer": answer, "correct": answer is not None and
                           Decimal(answer) == Decimal(row["gold"]), "tokens": len(ids),
                           "hit_limit": stop == MAX_TOKENS, "repetition": repetition(ids),
                           "completion": completion, "ids": ids})
        return output

    def trace(self, source, indexes):
        torch = self.torch
        collected = {layer: [] for layer in self.reference}
        rows = [source[i] for i in indexes]
        encoded = self.prompts(rows)
        width = encoded["input_ids"].shape[-1]
        device = encoded["input_ids"].device
        length = max(len(row["ids"]) for row in rows)
        if min(len(row["ids"]) for row in rows) < 8:
            raise ValueError("Need at least 8 generation tokens per selected trace")
        tails = [row["ids"] + [self.tokenizer.pad_token_id] * (length - len(row["ids"])) for row in rows]
        tail_ids = torch.tensor(tails, dtype=torch.long, device=device)
        tail_mask = torch.arange(length, device=device)[None] < torch.tensor(
            [len(row["ids"]) for row in rows], device=device)[:, None]
        tokens = torch.cat((encoded["input_ids"], tail_ids), dim=1)
        mask = torch.cat((encoded["attention_mask"], tail_mask), dim=1)

        def capture(layer):
            def hook(_module, args):
                for i, row in enumerate(rows):
                    n = len(row["ids"])
                    start = args[0][i, width:width + min(32, n // 2)].float().mean(0)
                    end = args[0][i, width + n - min(32, n // 2):width + n].float().mean(0)
                    collected[layer].append((end - start).cpu())
            return hook

        handles = [module.register_forward_pre_hook(capture(int(name.split(".layers.")[1].split(".")[0])))
                   for name, module in self.model.named_modules()
                   if ".layers." in name and name.endswith(".mlp.down_proj")]
        try:
            with torch.inference_mode():
                self.model(input_ids=tokens, attention_mask=mask, use_cache=False, logits_to_keep=1)
        finally:
            for handle in handles:
                handle.remove()
        return {i: torch.stack(values).mean(0) for i, values in collected.items()}

    @contextmanager
    def apply(self, changes):
        torch = self.torch
        try:
            with torch.no_grad():
                for layer, weight in changes.items():
                    self.reference[layer].copy_(weight)
            yield
        finally:
            with torch.no_grad():
                for layer in changes:
                    self.reference[layer].copy_(self.original[layer])

    def make_change(self, recipe):
        torch = self.torch
        changes = {}
        for op in recipe:
            layer = int(op["layer"])
            scale = float(op["scale"])
            if not (0 <= scale <= 2) or layer in changes:
                raise ValueError("Use one edit per layer and a scale in [0,2]")
            patch = self.original[layer].float()
            if op["kind"] == "gain":
                cols = op["columns"]
                if not 0 < len(cols) <= 128 or len(cols) != len(set(cols)) or min(cols) < 0 or max(cols) >= patch.shape[1]:
                    raise ValueError("Choose 1–128 distinct valid columns")
                patch[:, cols] *= scale
            elif op["kind"] == "project":
                trace_id = int(op["trace"])
                width = int(op["top_columns"])
                if not 0 < width <= 128:
                    raise ValueError("Choose 1–128 columns")
                contrast = torch.load(self.run / f"trace-{trace_id:03}.pt", weights_only=True)[layer].to("cuda")
                direction = patch @ contrast
                if not torch.isfinite(direction).all() or direction.norm() == 0:
                    raise ValueError("Activation contrast has no usable output direction")
                direction = direction / direction.norm()
                impact = (direction @ patch) * contrast
                cols = impact.abs().topk(width).indices
                patch[:, cols] -= scale * direction[:, None] * (direction @ patch[:, cols])[None, :]
            else:
                raise ValueError(f"Unknown edit kind {op['kind']}")
            changes[layer] = patch.to(self.original[layer].dtype)
        return changes

    def describe(self, changes):
        result = {}
        for layer, weight in changes.items():
            difference = weight.float() - self.original[layer].float()
            result[layer] = {"changed": int(difference.count_nonzero()), "l2": float(difference.norm()),
                             "before_sha256": digest(self.original[layer]), "after_sha256": digest(weight)}
        return result

    def feedback(self, command):
        torch = self.torch
        if self.used >= self.budget:
            raise ValueError("Development budget exhausted")
        if self.used in self.checkpoints and not (self.run / f"frozen-{self.used}" / "selection.json").exists():
            raise ValueError("Freeze the current checkpoint before using more passes")
        indexes = command["indexes"]
        if len(set(indexes)) != len(indexes) or not 1 <= len(indexes) <= BATCH_SIZE or min(indexes) < 0:
            raise ValueError("Select one batch of up to four distinct development indexes")
        action = command["action"]
        changes = self.make_change(command.get("recipe", []))
        self.used += 1
        with self.tape.open("a", encoding="utf-8") as log:
            log.write(json.dumps({"pass": self.used, **command}) + "\n")
        with self.apply(changes):
            if action == "generate":
                rows = self.generate([self.dev[i] for i in indexes], command.get("seed", SEED))
                write(self.run / f"dev-{self.used:03}.json", rows)
                return [{k: v for k, v in row.items() if k not in ("ids", "completion")} |
                        {"end": row["completion"][-450:]} for row in rows]
            if action == "trace":
                source = read(self.run / f"dev-{int(command['source']):03}.json")
                stats = self.trace(source, indexes)
                torch.save(stats, self.run / f"trace-{self.used:03}.pt")
                return {layer: {"output_norm": round(float((self.reference[layer].float() @ value.to("cuda")).norm()), 4),
                                "top_cols": value.abs().topk(4).indices.tolist()}
                        for layer, value in stats.items()}
            if action == "trace_closure":
                from closure import probe

                source = read(self.run / f"dev-{int(command['source']):03}.json")
                if len(indexes) != 1:
                    raise ValueError("A closing-token trace takes one source row")
                result, states = probe(self, source[indexes[0]])
                torch.save(states, self.run / f"closure-{self.used:03}.pt")
                return result
        raise ValueError(f"Unknown feedback action {action}")

    def freeze(self, command):
        from safetensors.torch import save_file

        checkpoint = int(command["budget"])
        if checkpoint not in self.checkpoints or self.used != checkpoint:
            raise ValueError("Select the candidate at exactly the allocated pass count")
        changes = self.make_change(command["recipe"])
        info = self.describe(changes)
        proposal = self.make_change(command["comparison_recipe"]) if "comparison_recipe" in command else None
        name = self.run / f"frozen-{checkpoint}"
        name.mkdir(exist_ok=False)
        save_file({str(k): v.cpu().contiguous() for k, v in changes.items()}, name / "weights.safetensors")
        receipt = {"weights": info}
        if proposal is not None:
            save_file({str(k): v.cpu().contiguous() for k, v in proposal.items()}, name / "comparison.safetensors")
            receipt["comparison_weights"] = self.describe(proposal)
        write(name / "selection.json", {**command, **receipt})
        return receipt

    def final(self):
        from safetensors.torch import load_file

        root = self.run / "final"
        root.mkdir(exist_ok=True)
        arms = {"base": {}}
        for checkpoint in self.checkpoints:
            directory = self.run / f"frozen-{checkpoint}"
            weights = load_file(directory / "weights.safetensors", device="cuda")
            arms[str(checkpoint)] = {int(k): v for k, v in weights.items()}
            proposal = directory / "comparison.safetensors"
            if proposal.exists():
                arms[f"proposal{checkpoint}"] = {int(k): v for k, v in load_file(proposal, device="cuda").items()}
        heldout = read(self.run / "heldout.json")
        all_rows = {}
        evaluated = {}
        for name, changes in arms.items():
            fingerprint = tuple((i, digest(weight)) for i, weight in sorted(changes.items())
                                if (weight != self.original[i]).any())
            if fingerprint in evaluated:
                all_rows[name] = evaluated[fingerprint]
                continue
            rows = []
            with self.apply(changes):
                for batch, start in enumerate(range(0, len(heldout), BATCH_SIZE)):
                    out = root / f"{name}-{batch:02}.json"
                    if not out.exists():
                        write(out, self.generate(heldout[start:start+BATCH_SIZE], SEED + batch))
                    rows.extend(read(out))
                    print(f"Held-out {name}: {len(rows)}/{len(heldout)}", flush=True)
            all_rows[name] = rows
            evaluated[fingerprint] = rows
        base = all_rows["base"]
        summary = {name: {"n": len(rows), "correct": sum(r["correct"] for r in rows),
                          "hit_limit": sum(r["hit_limit"] for r in rows),
                          "closed_thinking": sum("</think>" in r["completion"] for r in rows),
                          "repetition_ge_0.25": sum(r["repetition"] >= .25 for r in rows),
                          "wins_vs_base": sum(a["correct"] and not b["correct"] for a, b in zip(rows, base, strict=True)),
                          "losses_vs_base": sum(b["correct"] and not a["correct"] for a, b in zip(rows, base, strict=True))}
                   for name, rows in all_rows.items()}
        write(root / "summary.json", summary)
        return summary

    def serve(self):
        inbox = self.run / "inbox"
        inbox.mkdir(exist_ok=True)
        outbox = self.run / "outbox"
        outbox.mkdir(exist_ok=True)
        write(self.run / "ready.json", {"gpu": self.torch.cuda.get_device_name(),
              "weights": {i: {"shape": list(p.shape), "rms": float(p.float().square().mean().sqrt())}
                          for i, p in self.reference.items()}})
        last_work = time.monotonic()
        while time.monotonic() - last_work < 720:
            for request in sorted(inbox.glob("*.json")):
                destination = outbox / request.name
                if destination.exists():
                    continue
                command = read(request)
                action = command["action"]
                try:
                    if action == "freeze":
                        result = self.freeze(command)
                    elif action == "final":
                        result = self.final()
                    else:
                        result = self.feedback(command)
                    write(destination, {"used": self.used, "result": result})
                    print(f"Finished {request.name}, used {self.used}/{self.budget} passes", flush=True)
                    if action == "final":
                        return
                except (ValueError, IndexError, KeyError, FileNotFoundError) as error:
                    write(destination, {"used": self.used, "error": str(error)})
                    print(f"Rejected {request.name}: {error}", flush=True)
                last_work = time.monotonic()
            time.sleep(1)
        print("Stopped after 12 minutes without a request", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("setup", "serve"))
    parser.add_argument("run", type=Path)
    parser.add_argument("--checkpoints", type=int, nargs="+", default=CHECKPOINTS)
    args = parser.parse_args()
    if args.mode == "setup":
        setup(args.run)
    else:
        Study(args.run, args.checkpoints).serve()
