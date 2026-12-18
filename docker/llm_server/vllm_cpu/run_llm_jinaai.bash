#!/bin/bash
set -euo pipefail

export CUDA_VISIBLE_DEVICES=""
export TRITON_DEFAULT_BACKEND=cpu
export VLLM_TARGET_DEVICE="cpu"
export VLLM_CPU_KVCACHE_SPACE=4
export VLLM_CPU_OMP_THREADS_BIND="4"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=600

python3  -m vllm.entrypoints.openai.api_server \
         --model jinaai/jina-embeddings-v3     \
         --host 0.0.0.0 --port 8001 --max-model-len 8192 --api-key alex_llm_qwen \
         --runner pooling --convert embed --trust-remote-code \
         --compilation-config '{"cudagraph_mode":"NONE"}'

