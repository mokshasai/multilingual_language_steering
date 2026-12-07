"""Builds every LLM(...) with the flags the hooks rely on: eager mode (torch.compile would bypass the
forward hooks), no prefix caching (a cached unsteered prefix would leak into steered runs), bf16."""

import os

REQUIRED = dict(enforce_eager=True, enable_prefix_caching=False, dtype="bfloat16",
                enable_chunked_prefill=False)


def make_llm(model: str, max_model_len: int = 4096, gpu_memory_utilization: float = 0.90,
             tensor_parallel_size: int = 1, seed: int = 0):
    if os.environ.get("VLLM_USE_V1") != "0":
        raise RuntimeError("export VLLM_USE_V1=0 before running (hooks need the V0 engine)")
    from vllm import LLM

    return LLM(model=model, max_model_len=max_model_len, seed=seed,
               gpu_memory_utilization=gpu_memory_utilization,
               tensor_parallel_size=tensor_parallel_size, trust_remote_code=True, **REQUIRED)


def short_name(model: str) -> str:
    return model.rstrip("/").split("/")[-1]
