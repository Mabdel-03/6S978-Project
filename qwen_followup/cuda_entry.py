"""Use the isolated CUDA wheel for one local benchmark command."""
import os
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "cache/qwen_cuda"))


def main():
    module = sys.argv.pop(1)
    if module == "preflight":
        import torch
        import transformers
        value = torch.ones(2, device="cuda", dtype=torch.bfloat16).sum().item()
        print(f"Torch {torch.__version__}. Transformers {transformers.__version__}. GPU {torch.cuda.get_device_name()}. BF16 sum {value}.")
    elif module in ("run", "analyze", "suite", "likelihood", "render"):
        if module in ("run", "likelihood"):
            os.environ.setdefault("PYTORCH_ALLOC_CONF", "garbage_collection_threshold:0.82")
        runpy.run_module(f"qwen_followup.{module}", run_name="__main__")
    else:
        raise ValueError(f"Unsupported benchmark command: {module}")


if __name__ == "__main__":
    main()
