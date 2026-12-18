#!/bin/bash
set -euo pipefail

export CUDA_VISIBLE_DEVICES=""
export TRITON_DEFAULT_BACKEND=cpu
export VLLM_TARGET_DEVICE="cpu"
export VLLM_CPU_KVCACHE_SPACE=4
export VLLM_CPU_OMP_THREADS_BIND="0-3"
export OMP_NUM_THREADS=4
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=600

MODEL_ID="${VLLM_MODEL_ID:-Qwen/Qwen3.5-4B}"

python3 -m vllm.entrypoints.openai.api_server \
        --model "$MODEL_ID" \
        --host 0.0.0.0 \
        --port 8002 \
        --api-key alex_llm_qwen \
        --dtype bfloat16 \
        --max-model-len 32768 \
        --max-num-seqs 1 \
        --max-num-batched-tokens 8192 \
        --tensor-parallel-size 1 \
        --enable-auto-tool-choice \
        --tool-call-parser qwen3_xml \
        --enable-prefix-caching \
        --reasoning-parser qwen3 \
        --trust-remote-code \
        --enable-chunked-prefill \
        --limit-mm-per-prompt '{"image": 0, "video": 0, "audio": 0}' \
        --compilation-config '{"cudagraph_mode":"NONE"}'
