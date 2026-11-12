#!/bin/bash
# ./chain.sh GPU ЖДАТЬ_ЗАПУСК СЛЕДУЮЩИЙ_ЗАПУСК, после обучения оценка чекпоинтов, потом следующее обучение и его оценка
cd "$(dirname "$0")"
until grep -q "$2 exit" logs/queue.log; do sleep 30; done
./eval_run.sh $1 $2
./run.sh $1 $3
./eval_run.sh $1 $3
