#!/bin/bash
set -euo pipefail

: "${VIRTUAL_ENV:?Activate your Python 3.12 venv first}"

PYTHON="python3.12"
PIP=("${PYTHON}" -m pip)
JOBS="${MAX_JOBS:-6}"
WORKDIR="${PWD}"

"${PYTHON}" -c 'import sys; assert sys.version_info[:2] == (3, 12), sys.version'

"${PIP[@]}" install --upgrade pip wheel setuptools

# 1. Server & array dependencies for llama_perplexity_server.py
"${PIP[@]}" install --upgrade-strategy only-if-needed \
  fastapi \
  uvicorn \
  "numpy==2.4.2" \
  pydantic

# 2. CPU llama-cpp-python build (pin/verify gcc-14; add CMAKE_ARGS if you want BLAS/AVX)
CC=gcc-14 CXX=g++-14 MAX_JOBS="${JOBS}" \
  "${PIP[@]}" install --no-build-isolation --upgrade-strategy only-if-needed llama-cpp-python || \
CC=gcc-14 CXX=g++-14 MAX_JOBS="${JOBS}" \
  "${PIP[@]}" install llama-cpp-python

# 3. Quick import check
"${PYTHON}" - <<'EOF'
import fastapi, uvicorn, numpy, pydantic, llama_cpp
print("numpy:", numpy.__version__)
print("llama_cpp:", getattr(llama_cpp, "__version__", "installed"))
EOF

