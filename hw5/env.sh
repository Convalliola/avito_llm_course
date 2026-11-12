# общие переменные окружения, source env.sh GPU
export CUDA_VISIBLE_DEVICES=${1:-0}
W=$HOME/radilkhanova_hw5
export HF_HOME=$W/hf VLLM_CACHE_ROOT=$W/cache/vllm TRITON_CACHE_DIR=$W/cache/triton FLASHINFER_WORKSPACE_BASE=$W/cache
export TORCHINDUCTOR_CACHE_DIR=$W/cache/inductor
# на сервере нет nvcc, а сэмплер FlashInfer собирается JIT, при temperature=0 это ни на что не влияет
export VLLM_USE_FLASHINFER_SAMPLER=0
export TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
source $W/venv/bin/activate
# свой порт рандеву на каждую GPU, иначе два одновременных запуска берут один и тот же свободный порт
export MASTER_ADDR=127.0.0.1 MASTER_PORT=$((39417 + ${1:-0}))
