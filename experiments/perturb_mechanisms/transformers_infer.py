"""Run the frozen gene-mechanism prompt subset with Hugging Face Transformers."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def read_items(path: Path) -> list[dict]:
    items = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not items:
        raise ValueError(f"No prompt items in {path}")
    ids = [item["id"] for item in items]
    if len(ids) != len(set(ids)):
        raise ValueError(f"Duplicate prompt IDs in {path}")
    return items


def read_existing(path: Path, ids: set[str], model_name: str, thinking: bool) -> set[str]:
    done: set[str] = set()
    if not path.exists():
        return done
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row["id"] not in ids or row["model"] != model_name or row["think"] != thinking:
            raise ValueError(f"Existing output does not match this run: {row.get('id')}")
        if row["sample"] != 0 or row["id"] in done:
            raise ValueError(f"Duplicate or unexpected saved output: {row['id']}")
        done.add(row["id"])
    return done


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--model", default="Qwen/Qwen3-8B")
    parser.add_argument("--revision", default="b968826d9c46dd6066d109eabc6255188de91218")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-thinking", action="store_true")
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    items = read_items(args.items)
    thinking = not args.no_thinking
    done = read_existing(args.out, {item["id"] for item in items}, args.model, thinking)
    pending = [item for item in items if item["id"] not in done]
    if not pending:
        print(f"All {len(items)} outputs already exist in {args.out}", flush=True)
        return
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; run this job on an allocated GPU node")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("The allocated GPU does not support bfloat16")

    print(f"Loading {args.model} on {torch.cuda.get_device_name(0)}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, revision=args.revision, dtype=torch.bfloat16, low_cpu_mem_usage=False
    )
    model.to("cuda").eval()

    im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    stop_ids = [token_id for token_id in (tokenizer.eos_token_id, im_end) if token_id is not None]
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("a", encoding="utf-8") as stream:
        for index, item in enumerate(pending, 1):
            prompt = tokenizer.apply_chat_template(
                [{"role": "user", "content": item["prompt"]}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=thinking,
            )
            encoded = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to("cuda")
            torch.manual_seed(args.seed)
            torch.cuda.manual_seed_all(args.seed)
            with torch.inference_mode():
                generated = model.generate(
                    **encoded,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=True,
                    temperature=0.6,
                    top_p=0.95,
                    top_k=20,
                    eos_token_id=stop_ids,
                    pad_token_id=pad_id,
                )
            new_tokens = generated[0, encoded["input_ids"].shape[1]:]
            finish = "length" if new_tokens.numel() >= args.max_new_tokens else "stop"
            text = tokenizer.decode(new_tokens, skip_special_tokens=False)
            for marker in ("<|im_end|>", "<|endoftext|>"):
                if text.endswith(marker):
                    text = text[: -len(marker)]
            row = {
                "id": item["id"], "sample": 0, "model": args.model,
                "revision": args.revision, "think": thinking,
                "max_new_tokens": args.max_new_tokens,
                "text": text.strip(), "finish": finish,
            }
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            stream.flush()
            print(f"{index}/{len(pending)} {item['id']} tokens={new_tokens.numel()} finish={finish}", flush=True)

    print(f"Wrote {len(pending)} outputs to {args.out}", flush=True)


if __name__ == "__main__":
    main()
