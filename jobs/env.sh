# Shared job settings. Usage: source jobs/env.sh (from the project directory)
# If the compute nodes reach the internet through a proxy, set http_proxy, https_proxy and no_proxy here
module purge
module load utils/python/3.12.2
# llama.cpp needs the CUDA module's libraries; keep them away from Python
LLAMA_LD=$(module load cuda/12.6 >/dev/null 2>&1; echo "${LD_LIBRARY_PATH:-}")
export LLAMA_LD LLAMA_BIN="$PWD/tools/llama.cpp/build/bin"
# Isolated environment: never mix in ~/.local
unset PYTHONPATH
export PYTHONNOUSERSITE=1 PY="$PWD/envs/distill/bin/python"
export HF_HOME="$HOME/.cache/huggingface" HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_XET=1
export PYTORCH_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false USE_HUB_KERNELS=NO
