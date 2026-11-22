#!/usr/bin/env bash
set -euo pipefail
cd /workspace/bioreason-wsp
venv/bin/python - <<'PY'
import inspect
from vllm.config.compilation import CUDAGraphMode
from vllm.engine.arg_utils import EngineArgs
from vllm.v1.worker.gpu_model_runner import GPUModelRunner
from vllm.v1.worker.gpu_input_batch import InputBatch
from vllm.model_executor.models.qwen3 import Qwen3DecoderLayer
print('GRAPH MODES',list(CUDAGraphMode))
print('EXTENSION ARG', 'worker_extension_cls' in EngineArgs.__dataclass_fields__)
for cls,method in [(GPUModelRunner,'_prepare_inputs'),(GPUModelRunner,'execute_model'),(InputBatch,'__init__')]:
    print(cls.__name__,method)
    lines=inspect.getsource(getattr(cls,method)).splitlines()
    for i,line in enumerate(lines):
        if any(term in line for term in ['num_prompt_tokens','query_start_loc','num_computed_tokens','num_scheduled_tokens','req_ids','seq_lens']):
            print('\n'.join(lines[max(0,i-1):i+2]))
print(inspect.getsource(Qwen3DecoderLayer.forward))
PY
