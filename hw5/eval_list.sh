#!/bin/bash
# ./eval_list.sh GPU МОДЕЛЬ:ПАПКА [МОДЕЛЬ:ПАПКА ...]
cd "$(dirname "$0")"
source env.sh $1
shift
for pair in "$@"; do
    m=${pair%%:*}; o=${pair#*:}
    log="logs/eval_$(echo $o | tr / _).log"
    python3 eval_ckpt.py "$m" "$o" > "$log" 2>&1
    status=$?
    echo "$(date +%H:%M) $o exit $status $(grep BFCL "$log")" >> logs/eval_queue.log
done
