#!/usr/bin/env bash
set -euo pipefail

# Включаем API очистки кеша
export VLLM_SERVER_DEV_MODE=1

args=()
config="${CONFIG:-baseline}"
if [[ "$config" == fp8-repeat || "$config" == fp8-flashinfer-repeat ]]; then
  export VLLM_HTTP_TIMEOUT_KEEP_ALIVE=310
  config="${config%-repeat}"
fi
case "$config" in
  baseline) ;;
  chunk1024) args=(--max-num-batched-tokens 1024) ;;
  chunk4096) args=(--max-num-batched-tokens 4096) ;;
  seq32) args=(--max-num-seqs 32) ;;
  flashinfer) args=(--attention-backend FLASHINFER) ;;
  fp8) args=(--quantization fp8_per_tensor) ;;
  fp8-flashinfer) args=(--quantization fp8_per_tensor --attention-backend FLASHINFER) ;;
  runner-v1) export VLLM_USE_V2_MODEL_RUNNER=0 ;;
  runner-v1-sync) export VLLM_USE_V2_MODEL_RUNNER=0; args=(--no-async-scheduling) ;;
  ngram) args=(--speculative-config '{"method":"ngram_gpu","num_speculative_tokens":5,"prompt_lookup_min":2,"prompt_lookup_max":5}') ;;
  suffix)
    export PYTHONPATH="/opt/arctic${PYTHONPATH:+:$PYTHONPATH}"
    args=(--speculative-config '{"method":"suffix","num_speculative_tokens":8,"suffix_decoding_max_cached_requests":0}')
    ;;
  *) printf 'Неизвестная конфигурация %s\n' "$CONFIG" >&2; exit 2 ;;
esac

exec vllm serve Qwen/Qwen3-8B "${args[@]}" "$@"
