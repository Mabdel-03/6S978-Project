"""Dev-only 32-token vLLM throughput and in-pass feature capture check."""
import os
os.environ["TORCHDYNAMO_DISABLE"] = "1"
os.environ["BIOREASON_USE_VORTEX_PYTORCH_LINEAR"] = "1"
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import json
import time
import numpy as np
from vllm import LLM, SamplingParams
from wsp.model_inputs import InputBuilder
from wsp.runtime import ForwardLog
from wsp.feature_io import decode_prompt_features
from eval import load_rows, populations


def main():
    builder = InputBuilder()
    requests = [{"prompt_embeds": builder.build(row)[1]} for row in populations(load_rows())["dev"][:12]]
    model = LLM(model=str(builder.checkpoint), dtype="bfloat16", enable_prompt_embeds=True,
                gpu_memory_utilization=0.65, max_model_len=8192, max_num_seqs=24,
                max_num_batched_tokens=65536, enable_chunked_prefill=False,
                enable_prefix_caching=False, generation_config="vllm", seed=0,
                compilation_config={"level": 0, "cudagraph_mode": "FULL_DECODE_ONLY"},
                worker_extension_cls="wsp.vllm_features.FeatureWorker")
    print(model.collective_rpc("install_feature_capture"), flush=True)
    start = time.monotonic()
    with ForwardLog(ROOT).run(phase="diagnosis", population="dev", condition="setup_vllm_features", n_queries=12,
                              attempt=1, purpose="32-token kernel throughput and prefill-feature plumbing; no accuracy scoring"):
        outputs = model.generate(requests, SamplingParams(temperature=0, top_p=1, max_tokens=32, seed=0), use_tqdm=False)
    features = decode_prompt_features(model.collective_rpc("pop_prompt_features")[0])
    if set(features) != {output.request_id for output in outputs}:
        raise RuntimeError("Prompt feature request IDs do not match generation request IDs.")
    result = {"seconds": time.monotonic() - start, "queries": len(outputs),
              "feature_shapes": sorted({tuple(value.shape) for value in features.values()}),
              "generated_tokens": sum(len(output.outputs[0].token_ids) for output in outputs)}
    (ROOT / "runs/vllm_benchmark.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
