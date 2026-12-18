#!/bin/bash
set -euo pipefail

# In vllm_cpu environment:
#git clone --branch v0.36.0 --depth 1 https://github.com/vllm-project/vllm.git vllm_cpu_src
#cd vllm_cpu_src
git clone https://github.com/vllm-project/vllm.git vllm_cpu_src
cd vllm_cpu_src
git checkout 28813522c

pip3 install --no-deps --index-url https://download.pytorch.org/whl/cpu torch==2.14.0+cpu
pip3 install -r requirements/build/cpu.txt --extra-index-url https://download.pytorch.org/whl/cpu
pip3 install --no-cache-dir --no-deps --index-url https://download.pytorch.org/whl/cpu torchvision==0.29.2+cpu torchaudio
VLLM_TARGET_DEVICE=cpu pip3 install . --no-build-isolation
