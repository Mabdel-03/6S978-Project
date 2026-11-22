"""Download only the pinned model; retain immutable original and runtime configs."""
import json
from pathlib import Path
from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[1]
source = json.loads((ROOT / "data/raw/sources.json").read_text())
target = ROOT / "checkpoints/original"
snapshot_download(source["model"], revision=source["model_revision"], local_dir=str(target))
# Runtime copy uses hard links for tensor files, separate config copies.
runtime = ROOT / "checkpoints/runtime"
runtime.mkdir(exist_ok=True)
for file in target.iterdir():
    if not file.is_file():
        continue
    out = runtime / file.name
    if out.exists():
        continue
    if file.suffix in (".safetensors", ".pt"):
        out.hardlink_to(file)
    else:
        out.write_bytes(file.read_bytes())
config = json.loads((runtime / "config.json").read_text())
config["rope_theta"] = config["rope_parameters"]["rope_theta"]
(runtime / "config.json").write_text(json.dumps(config, indent=2))
tokenizer_path = runtime / "tokenizer_config.json"
tokenizer_config = json.loads(tokenizer_path.read_text())
extra = tokenizer_config.get("extra_special_tokens")
if isinstance(extra, list):
    # Transformers 5 saves a list here; 4.57 expects a named-token dictionary.
    # These are additional tokens, whose IDs remain in tokenizer.json.
    existing = tokenizer_config.get("additional_special_tokens", [])
    tokenizer_config["additional_special_tokens"] = list(dict.fromkeys(existing + extra))
    tokenizer_config.pop("extra_special_tokens")
    tokenizer_path.write_text(json.dumps(tokenizer_config, indent=2))
from transformers import AutoTokenizer
tokenizer = AutoTokenizer.from_pretrained(runtime)
assert tokenizer.convert_tokens_to_ids("<|dna_pad|>") == 151670
print("Pinned checkpoint available; equivalent RoPE/tokenizer runtime metadata adapted; DNA pad ID verified.")
