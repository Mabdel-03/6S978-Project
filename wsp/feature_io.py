"""Explicit binary wire format for generic vLLM RPC return values."""
import numpy as np


def decode_prompt_features(payloads):
    result = {}
    for request_id, payload in payloads.items():
        shape = tuple(payload["shape"])
        if len(shape) != 2 or shape[1] != 2048:
            raise ValueError("Unexpected prompt-feature shape.")
        result[request_id] = np.frombuffer(payload["data"], dtype=payload["dtype"]).reshape(shape)
    return result
