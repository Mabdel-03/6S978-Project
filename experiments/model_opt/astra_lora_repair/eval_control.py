"""Paired held-out evaluation for the synthetic Astra LoRA control.

Run inside the same Apptainer image/environment used for training. This evaluates
the two training skills with fresh generated tasks and a deliberately restricted
Python subset so model-produced REPL code cannot access the host environment.
"""
from __future__ import annotations

import argparse
import ast
import json
import random
import re
import time
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from dnaharness.adapters.harness_tasks import t_stop_budget, t_tool_recovery
from dnaharness.runtime.prompts import system_prompt

ALLOWED_AST = (
    ast.Module, ast.Assign, ast.AnnAssign, ast.Expr, ast.For, ast.Try,
    ast.ExceptHandler, ast.Continue, ast.Break, ast.Pass, ast.If,
    ast.AugAssign, ast.BinOp, ast.UnaryOp, ast.Compare, ast.BoolOp,
    ast.Subscript, ast.Constant, ast.Name, ast.Load, ast.Store, ast.Call,
    ast.Attribute, ast.List, ast.Tuple, ast.Dict, ast.Add, ast.Sub, ast.Mult,
    ast.Div, ast.FloorDiv, ast.Mod, ast.Pow, ast.USub, ast.UAdd, ast.Not,
    ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.In, ast.NotIn,
    ast.And, ast.Or, ast.Slice,
)
SAFE_BUILTINS = {
    "abs": abs, "all": all, "any": any, "enumerate": enumerate,
    "int": int, "len": len, "list": list, "max": max, "min": min,
    "range": range, "sorted": sorted, "str": str, "sum": sum,
    "tuple": tuple, "zip": zip, "ValueError": ValueError,
    "IndexError": IndexError, "KeyError": KeyError, "TypeError": TypeError,
}
SAFE_METHODS = {"split", "partition", "strip", "count", "startswith", "isdigit"}


def extract_program(text: str) -> str:
    blocks = re.findall(r"```(?:repl|python)?\s*(.*?)```", text, flags=re.S | re.I)
    return blocks[0].strip() if blocks else text.strip()


def execute_safely(program: str, context: dict) -> tuple[bool, str, str | None]:
    try:
        tree = ast.parse(program, mode="exec")
        for node in ast.walk(tree):
            if not isinstance(node, ALLOWED_AST):
                raise ValueError(f"disallowed syntax: {type(node).__name__}")
            if isinstance(node, ast.Name) and node.id.startswith("__"):
                raise ValueError("dunder names are not allowed")
            if isinstance(node, ast.Attribute) and node.attr not in SAFE_METHODS:
                raise ValueError(f"disallowed attribute: {node.attr}")
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name) and node.func.id not in SAFE_BUILTINS:
                    raise ValueError(f"disallowed function: {node.func.id}")
                if isinstance(node.func, ast.Attribute) and node.func.attr not in SAFE_METHODS:
                    raise ValueError(f"disallowed method: {node.func.attr}")
                if not isinstance(node.func, (ast.Name, ast.Attribute)):
                    raise ValueError("disallowed call target")
        env = {"context": context, "answer": {"content": "", "ready": False}}
        exec(compile(tree, "<model-repl>", "exec"), {"__builtins__": SAFE_BUILTINS}, env)
        answer = str(env["answer"].get("content", "")).strip().strip("\"'")
        if not answer:
            return False, "", "empty answer"
        return True, answer, None
    except Exception as exc:
        return False, "", f"{type(exc).__name__}: {exc}"


def build_examples(n: int) -> list[dict]:
    examples = []
    for task_name, generate in (("stop_budget", t_stop_budget), ("tool_recovery", t_tool_recovery)):
        rng = random.Random(f"heldout-eval-20261129|{task_name}")
        for index in range(n):
            inputs, gold = generate(rng, (1000, 2048), "train")
            keys = ", ".join(inputs)
            system = system_prompt(subcalls=False, native=False, task="generic").format(custom_tools_section="")
            user = (f"Answer the following: {inputs['question']}\n\n"
                    f"The REPL context has these keys: {keys}.")
            examples.append({"task_type": task_name, "index": index, "inputs": inputs,
                             "gold": str(gold["answer"]),
                             "messages": [{"role": "system", "content": system},
                                          {"role": "user", "content": user}]})
    return examples


def generate_one(model, tokenizer, messages: list[dict], device: torch.device) -> str:
    encoded = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, return_dict=True,
        return_tensors="pt",
    )
    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded.get("attention_mask")
    if attention_mask is not None:
        attention_mask = attention_mask.to(device)
    with torch.inference_mode():
        output = model.generate(input_ids, attention_mask=attention_mask,
                                max_new_tokens=320, do_sample=False,
                                pad_token_id=tokenizer.eos_token_id,
                                eos_token_id=tokenizer.eos_token_id)
    return tokenizer.decode(output[0, input_ids.shape[-1]:], skip_special_tokens=True)


def evaluate_condition(model, tokenizer, examples, condition, out_jsonl, device):
    rows = []
    with out_jsonl.open("a", encoding="utf-8") as sink:
        for position, item in enumerate(examples, start=1):
            raw = generate_one(model, tokenizer, item["messages"], device)
            program = extract_program(raw)
            valid, answer, error = execute_safely(program, item["inputs"])
            row = {"condition": condition, "task_type": item["task_type"],
                   "index": item["index"], "gold": item["gold"], "valid": int(valid),
                   "correct": int(valid and answer == item["gold"]), "answer": answer,
                   "error": error, "completion": raw}
            sink.write(json.dumps(row, ensure_ascii=False) + "\n")
            sink.flush()
            rows.append(row)
            if position % 16 == 0 or position == len(examples):
                print(f"{condition}: {position}/{len(examples)}", flush=True)
    return rows


def summarize(rows: list[dict]) -> dict:
    result = {}
    for condition in ("base", "adapter"):
        by_type = {}
        selected = [row for row in rows if row["condition"] == condition]
        for task_type in ("stop_budget", "tool_recovery"):
            group = [row for row in selected if row["task_type"] == task_type]
            by_type[task_type] = {
                "n": len(group),
                "valid": sum(row["valid"] for row in group),
                "correct": sum(row["correct"] for row in group),
                "accuracy": (sum(row["correct"] for row in group) / len(group)) if group else None,
            }
        result[condition] = by_type
    paired = {}
    for task_type in ("stop_budget", "tool_recovery"):
        base = {(r["task_type"], r["index"]): r for r in rows if r["condition"] == "base"}
        adapter = {(r["task_type"], r["index"]): r for r in rows if r["condition"] == "adapter"}
        pairs = [(base[(task_type, i)]["correct"], adapter[(task_type, i)]["correct"])
                 for i in range(len([r for r in rows if r["condition"] == "base" and r["task_type"] == task_type]))]
        paired[task_type] = {
            "same": sum(b == a for b, a in pairs),
            "adapter_only_correct": sum(b == 0 and a == 1 for b, a in pairs),
            "base_only_correct": sum(b == 1 and a == 0 for b, a in pairs),
        }
    return {"conditions": result, "paired": paired}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--n-per-type", type=int, default=64)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    predictions = out.with_name("eval_predictions.jsonl")
    predictions.write_text("", encoding="utf-8")
    examples = build_examples(a.n_per_type)
    print(f"Fresh held-out tasks: {len(examples)} ({a.n_per_type} per type)", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(a.tokenizer, local_files_only=True)
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        a.base, dtype=dtype, attn_implementation="sdpa", local_files_only=True
    ).to("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    device = next(model.parameters()).device
    rows = evaluate_condition(model, tokenizer, examples, "base", predictions, device)
    model = PeftModel.from_pretrained(model, a.adapter, is_trainable=False, local_files_only=True)
    model.eval()
    rows += evaluate_condition(model, tokenizer, examples, "adapter", predictions, device)
    summary = {"created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               "n_per_type": a.n_per_type, "total_tasks": len(examples),
               "generation": {"do_sample": False, "max_new_tokens": 320},
               "scoring": "REPL completions pass a restricted AST evaluator and exact integer scoring",
               **summarize(rows)}
    out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
