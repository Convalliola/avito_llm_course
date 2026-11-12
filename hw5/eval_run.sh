#!/bin/bash
# ./eval_run.sh GPU ЗАПУСК, оценивает все сохраненные чекпоинты запуска
cd "$(dirname "$0")"
args=()
for d in $(ls -d runs/$2/checkpoints/step_* | sort -V); do args+=("$d:evals/$2/$(basename $d)"); done
./eval_list.sh $1 "${args[@]}"
