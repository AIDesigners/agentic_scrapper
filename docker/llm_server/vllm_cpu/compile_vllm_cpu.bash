#!/bin/bash
set -euo pipefail

: "${VIRTUAL_ENV:?Activate your Python 3.12 venv first}"

PYTHON="python3.12"
PIP=("${PYTHON}" -m pip)
JOBS="${MAX_JOBS:-6}"
WORKDIR="${PWD}"

VLLM_VER="v0.35.0"
TORCH_VER="2.14.0+cpu"
TORCHVISION_VER="0.29.2+cpu"
TRITON_REF="v3.8.0"

"${PYTHON}" -c 'import sys; assert sys.version_info[:2] == (3, 12), sys.version'

"${PIP[@]}" install --no-deps 'setuptools>=40.8.0'

# 1. Build and install triton-cpu from source
if [ ! -d "${WORKDIR}/triton-cpu" ]; then
  git clone --recursive --branch "${TRITON_REF}" https://github.com/triton-lang/triton-cpu.git "${WORKDIR}/triton-cpu"
fi
pushd "${WORKDIR}/triton-cpu" >/dev/null

"${PIP[@]}" install --no-deps \
  "cmake>=3.20,<4.0" \
  "ninja>=1.11.1" \
  "nanobind==2.10.2" \
  "pybind11" \
  "wheel"

if [ -f "python/pyproject.toml" ] || [ -f "python/setup.py" ]; then
  MAX_JOBS="${JOBS}" "${PIP[@]}" install --no-build-isolation --no-deps ./python
else
  MAX_JOBS="${JOBS}" "${PIP[@]}" install --no-build-isolation --no-deps .
fi
popd >/dev/null

# 2. vLLM v0.35.0 build deps + compile (keeping source-built triton intact)
if [ ! -d "${WORKDIR}/vllm_cpu_src" ]; then
  git clone --depth 1 --branch "${VLLM_VER}" https://github.com/vllm-project/vllm.git "${WORKDIR}/vllm_cpu_src"
fi
pushd "${WORKDIR}/vllm_cpu_src" >/dev/null

"${PIP[@]}" install --no-deps \
  -r requirements/build/cpu.txt \
  --extra-index-url https://download.pytorch.org/whl/cpu

"${PIP[@]}" install --no-deps \
  "typing_extensions" \
  "semantic_version" \
  "vcs-versioning" \
  "numpy==2.4.2" \
  "filelock" \
  "pillow"

VLLM_TARGET_DEVICE=cpu MAX_JOBS="${JOBS}" \
  "${PIP[@]}" install --no-build-isolation --no-deps .

popd >/dev/null

# 3. Verify core compiled versions
"${PYTHON}" - <<'EOF'
import sys, torch, triton, vllm, numpy
print("python:", sys.version.split()[0])
print("torch:", torch.__version__)
print("triton:", triton.__version__, triton.__file__)
print("vllm:", vllm.__version__)
print("numpy:", numpy.__version__)
EOF

# Post installation of dependencies
"${PYTHON}" -m pip install --upgrade-strategy only-if-needed \
  starlette \
  pydantic \
  psutil \
  msgspec \
  py-cpuinfo \
  setproctitle \
  pyyaml \
  jsonschema \
  cloudpickle \
  filelock \
  pybase64 \
  orjson \
  cbor2 \
  ijson \
  partial-json-parser \
  blake3 \
  cachetools \
  certifi \
  requests \
  multidict \
  aiohttp \
  watchfiles \
  pyzmq \
  "transformers>=5.16.1,<5.26.0" \
  markupsafe \
  sympy \
  networkx \
  prometheus_client \
  uvloop \
  llguidance \
  xgrammar \
  "fastapi[standard]>=0.133.0,<0.137.0" \
  "openai>=2.25.0" \
  openai-harmony \
  einops \
  compressed-tensors==0.20.1 \
  "mistral_common[image]>=1.13.1" \
  prometheus-fastapi-instrumentator \
  model-hosting-container-standards

"${PYTHON}" -m pip install --upgrade-strategy only-if-needed \
  --index-url https://download.pytorch.org/whl/cpu torchvision==0.29.0+cpu

