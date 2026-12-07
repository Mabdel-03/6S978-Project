#!/bin/bash
# Submit setup on CPU, then train on one GPU with an afterok dependency.
# Arguments: <setup|train> <new-run-dir> <space-weight-repo> <native-stage>
set -euo pipefail
mode="${1:?Pass setup or train}"
run="${2:?Pass an existing isolated run directory}"
repo="${3:?Pass the project repository}"
stage="${4:?Pass the existing native evaluation stage}"
image="$stage/evo2-30869827.sif"
base="$stage/checkpoints/runtime"
test -r "$image"
test -r "$base/model.safetensors"
test -r "$repo/src/dnaharness/sft/train_lora.py"
cd "$run"

module load apptainer
unset APPTAINER_BINDPATH APPTAINER_BIND APPTAINER_MOUNT
unset SINGULARITY_BINDPATH SINGULARITY_BIND SINGULARITY_MOUNT
container=(apptainer exec --containall -B "$run:$run,$repo:$repo:ro,$stage:$stage:ro" --pwd "$run"
  --env "DNAH_ROOT=$run" --env "PYTHONPATH=$repo/src" --env "HF_HOME=$run/hf_cache"
  --env "PIP_CACHE_DIR=$run/pip_cache" --env "TMPDIR=$run/tmp"
  --env "OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}" --env TOKENIZERS_PARALLELISM=false)
python="$run/env/bin/python"

case "$mode" in
setup)
  test ! -e "$run/ready"
  mkdir -p ckpts hf_cache pip_cache tmp
  test -L ckpts/bioreason-1.7b || ln -s "$base" ckpts/bioreason-1.7b
  "${container[@]}" "$image" python -m venv --system-site-packages "$run/env"
  # The image sets a global PIP_CONSTRAINT that pins pyarrow 19.0.1, but
  # datasets 4.6.1 requires pyarrow >=21. Override it only for this isolated
  # venv install and install the compatible Arrow version explicitly.
  "${container[@]}" "$image" env -u PIP_CONSTRAINT "$python" -m pip install --disable-pip-version-check \
    'transformers==5.1.0' 'peft==0.18.1' 'trl==0.29.0' 'datasets==4.6.1' \
    'accelerate==1.12.0' 'pyarrow==21.0.0'
  "${container[@]}" "$image" "$python" - <<'PY'
import json
import random
from pathlib import Path

from huggingface_hub import snapshot_download
from peft import LoraConfig
from transformers import AutoConfig, AutoTokenizer
from trl import SFTConfig, SFTTrainer

from dnaharness.adapters.harness_tasks import SPLITS, t_stop_budget, t_tool_recovery
from dnaharness.runtime.prompts import system_prompt

snapshot_download(
    repo_id="Qwen/Qwen3-1.7B",
    revision="70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
    local_dir="ckpts/qwen3-1.7b",
    allow_patterns=["tokenizer.json", "tokenizer_config.json", "config.json", "merges.txt", "vocab.json"],
)
AutoConfig.from_pretrained("ckpts/bioreason-1.7b", local_files_only=True)
tokenizer = AutoTokenizer.from_pretrained("ckpts/qwen3-1.7b", local_files_only=True)
system = system_prompt(subcalls=False, native=False, task="generic").format(custom_tools_section="")
split = SPLITS['train']
tasks = (("stop_budget", t_stop_budget), ("tool_recovery", t_tool_recovery))
rows = []
for name, generate in tasks:
    rng = random.Random(f"train|{name}|{split['seed']}")
    for index in range(128):
        inputs, gold = generate(rng, split["len"], "train")
        question = inputs["question"]
        if name == "stop_budget":
            left, right = question.split()[1:4:2]
            right = right.rstrip(".")
            assert int(left) * int(right) == gold["answer"]
            code = f'answer["content"] = str({left} * {right})'
        else:
            code = '''total = 0
for record in context["records"]:
    try:
        total += int(record.split(";value=", 1)[1])
    except (ValueError, IndexError):
        continue
answer["content"] = str(total)'''
        completion = f'```repl\n{code}\nanswer["ready"] = True\n```'
        prompt = [{"role": "system", "content": system},
                  {"role": "user", "content": f"Answer the following: {question}\n\n"
                    f"The REPL context has these keys: {', '.join(inputs)}."}]
        messages = prompt + [{"role": "assistant", "content": completion}]
        assert len(tokenizer.apply_chat_template(messages, tokenize=True, return_dict=False)) < 2048
        rows.append({"prompt": prompt, "completion": messages[-1:], "task_id": f"train/{name}/{index}"})

random.Random(0).shuffle(rows)
with Path("control_train.jsonl").open("w", encoding="utf-8") as out:
    for row in rows:
        out.write(json.dumps(row) + "\n")
print(f"Prepared {len(rows)} synthetic nonbiological training examples.", flush=True)
PY
  sha256sum control_train.jsonl > control_train.sha256
  "${container[@]}" "$image" "$python" -m pip freeze --local > requirements.resolved.txt
  touch ready
  ;;
train)
  test -f ready
  sha256sum -c control_train.sha256
  test ! -e sft-control-adapter
  "${container[@]}" --nv --env HF_HUB_OFFLINE=1 --env HF_DATASETS_OFFLINE=1 "$image" "$python" -u \
    -m dnaharness.sft.train_lora --base bioreason-1.7b --data "$run/control_train.jsonl" \
    --out "$run/sft-control-adapter" --max-steps 60 --grad-accum 4 --max-length 2048 --seed 0
  test -s sft-control-adapter/adapter_model.safetensors
  ;;
*) printf 'Unknown phase: %s\n' "$mode" >&2; exit 2 ;;
esac
