"""Prepare local runtime metadata around the pinned BioReason decoder and projector."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "checkpoints/qwen_followup/bio17"
ORIGINAL = ROOT / "checkpoints/original"
RUNTIME = ROOT / "checkpoints/runtime"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def keep(path, content):
    if path.exists():
        if path.read_bytes() != content:
            raise RuntimeError(f"Runtime file already contains different data: {path.name}")
    else:
        with path.open("xb") as stream:
            stream.write(content)


def main():
    proposal = read(ROOT / "attempts/astra_attention/proposal.json")
    if read(SOURCE / "source.json") != proposal["base"] or not (SOURCE / "download_complete").is_file():
        raise RuntimeError("The pinned BioReason decoder has not been downloaded.")
    config = read(SOURCE / "config.json")
    config["rope_theta"] = config["rope_parameters"]["rope_theta"]
    tokenizer = read(SOURCE / "tokenizer_config.json")
    extra = tokenizer.get("extra_special_tokens")
    if isinstance(extra, list):
        prior = tokenizer.get("additional_special_tokens", [])
        tokenizer["additional_special_tokens"] = list(dict.fromkeys(prior + extra))
        del tokenizer["extra_special_tokens"]
    contents = {
        "config.json": json.dumps(config, indent=2).encode("utf-8"),
        "tokenizer_config.json": json.dumps(tokenizer, indent=2).encode("utf-8"),
    }
    for name in ("tokenizer.json", "generation_config.json"):
        contents[name] = (SOURCE / name).read_bytes()
    for name in ("dna_projection.pt", "dna_model_config.json"):
        contents[name] = (ORIGINAL / name).read_bytes()
    RUNTIME.mkdir(parents=True, exist_ok=True)
    weights = RUNTIME / "model.safetensors"
    source_weights = SOURCE / weights.name
    if not weights.exists():
        weights.hardlink_to(source_weights)
    elif not weights.samefile(source_weights):
        raise RuntimeError("Runtime weights are not a link to the original decoder.")
    for name, content in contents.items():
        keep(RUNTIME / name, content)
    print("Native decoder metadata and projector are ready.")


if __name__ == "__main__":
    main()
