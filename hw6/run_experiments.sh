#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

mode="${1:?Укажите tune, spec или load}"
shift

if [[ "$mode" == inside ]]; then
  phase="$1"
  export CONFIG="$2" URL=http://127.0.0.1:8000
  shift 2
  directory="runs/$phase/$CONFIG"
  mkdir -p "$directory"
  nvidia-smi --query-gpu=uuid,name,driver_version,memory.total --format=csv > "$directory/gpu.csv"
  bash serve.sh --host 127.0.0.1 >> "$directory/server.log" 2>&1 &
  pid=$!
  trap 'kill "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true' EXIT

  deadline=$((SECONDS + 720))
  until curl -fsS "$URL/health" >/dev/null 2>&1; do
    if ! kill -0 "$pid" 2>/dev/null || (( SECONDS > deadline )); then
      tail -n 45 "$directory/server.log" >&2
      exit 1
    fi
    sleep 3
  done

  profile() {
    local rpm="$1" output="$directory/$1"
    mkdir "$output"
    printf '%s %s %s RPM\n' "$phase" "$CONFIG" "$rpm"
    curl -fsS "$URL/metrics" > "$output/metrics_before.prom"
    if [[ "$phase" == load ]]; then
      bash load_test.sh "$rpm" "$output/benchmark" > "$output/aiperf.log" 2>&1
    else
      if [[ "$phase" == spec ]]; then
        export REQUEST_COUNT="${SPEC_REQUEST_COUNT:-180}"
      fi
      RPM="$rpm" bash benchmark.sh "$output/benchmark" > "$output/aiperf.log" 2>&1
    fi
    curl -fsS "$URL/metrics" > "$output/metrics_after.prom"
    touch "$output/done"
  }

  if [[ "$phase" == load && "$1" == auto ]]; then
    while true; do
      rpm="$(python3 summarize.py --next-load "$CONFIG")"
      if [[ -z "$rpm" ]]; then break; fi
      profile "$rpm"
    done
  else
    for rpm in "$@"; do profile "$rpm"; done
  fi
  exit
fi

image="${IMAGE:-radilkhanova-hw6:0.22.0}"
gpu="${GPU:-0}"
uuid="$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)"
mkdir -p .cache runs

run() {
  local phase="$1" config="$2" apps
  shift 2
  apps="$(nvidia-smi -i "$uuid" --query-compute-apps=pid --format=csv,noheader)"
  if [[ -n "$apps" ]]; then
    printf 'GPU %s занят процессами %s\n' "$gpu" "$apps" >&2
    return 1
  fi

  sudo -n docker run --rm --gpus "device=$uuid" --shm-size=2g \
    --name "radilkhanova-hw6-gpu${gpu}" --user "$(id -u):$(id -g)" \
    --env CUDA_VISIBLE_DEVICES=0 --env HOME=/homework/.cache --env USER="$(id -un)" \
    --env HF_HOME=/homework/.cache/huggingface \
    --env SPEC_REQUEST_COUNT="${SPEC_REQUEST_COUNT:-180}" \
    --volume "$PWD:/homework" --workdir /homework "$image" \
    bash run_experiments.sh inside "$phase" "$config" "$@"
}

case "$mode" in
  tune)
    if (( $# == 0 )); then
      set -- baseline chunk1024 chunk4096 seq32 flashinfer fp8 ngram runner-v1 \
        fp8-flashinfer fp8-repeat fp8-flashinfer-repeat suffix
    fi
    for config in "$@"; do
      if ! run tune "$config" 120; then
        printf 'Прогон %s завершился с ошибкой\n' "$config" >&2
        if [[ "$config" == baseline ]]; then exit 1; fi
      fi
    done
    ;;
  spec|load)
    config="${1:?Укажите конфигурацию}"
    shift
    if (( $# == 0 )); then
      printf 'Укажите значения RPM\n' >&2
      exit 2
    fi
    run "$mode" "$config" "$@"
    ;;
  *) printf 'Неизвестный режим %s\n' "$mode" >&2; exit 2 ;;
esac
