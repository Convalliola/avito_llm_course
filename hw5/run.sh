#!/bin/bash
# ./run.sh GPU ИМЯ [ИМЯ ...], эксперименты идут друг за другом на одной GPU
cd "$(dirname "$0")"
source env.sh $1
shift
mkdir -p logs
for name in "$@"; do
    python3 train.py "$name" > "logs/train_$name.log" 2>&1
    status=$?
    echo "$(date +%H:%M) $name exit $status" >> logs/queue.log
done
