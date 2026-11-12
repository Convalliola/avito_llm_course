#!/bin/bash
# ./final_eval.sh GPU ЗАПУСК [ЗАПУСК ...], официальный evaluate.py на выбранном шаге (report/selected_steps.json)
cd "$(dirname "$0")"
source env.sh $1
shift
for run in "$@"; do
    step=$(python3 -c "import json; print(json.load(open('report/selected_steps.json'))['$run'])")
    python3 evaluate.py runs/$run/checkpoints/step_$step --output results/$run > logs/final_$run.log 2>&1
    status=$?
    echo "$(date +%H:%M) results/$run step_$step exit $status" >> logs/final_queue.log
done
