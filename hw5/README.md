# hw5. RL для вызова функций (Qwen3.5-2B, ToolACE, BFCL)

Отчет с таблицами, графиками и ответами на вопросы лежит в `report/report.pdf` (исходник `report/report.md`).

| Запуск | Что меняется относительно RL-1 | Шаг | Overall | Simple | Multiple | Parallel | Parallel + Multiple | Irrel. |
|---|---|:-:|---:|---:|---:|---:|---:|---:|
| Baseline | | | 0,689 | 0,680 | 0,787 | 0,560 | 0,800 | 0,620 |
| RL-1 `rl1_grpo_exact` | GRPO, награда exact, фильтр сложности | 20 | 0,788 | 0,800 | 0,760 | 0,800 | 0,840 | 0,740 |
| RL-2 `rl2_grpo_partial` | награда partial | 40 | 0,813 | 0,860 | 0,807 | 0,760 | 0,860 | 0,780 |
| RL-3 `rl3_dapo_exact` | loss DAPO | 60 | 0,821 | 0,840 | 0,787 | 0,860 | 0,840 | 0,780 |
| RL-4 `rl4_grpo_exact_nofilter` | без фильтра сложности | 100 | 0,751 | 0,760 | 0,733 | 0,740 | 0,740 | 0,780 |

Шаг выбран по жадному exact на валидации ToolACE (`report/selected_steps.json`), числа посчитаны неизмененным
`evaluate.py`.

## Версии

- Модель `Qwen/Qwen3.5-2B`, ревизия `15852e8c16360a2fea060d615a32b45270f8a8fc` (та же, что в `evaluate.py`).
- Данные `Team-ACE/ToolACE`, файл `data.json`, ревизия `6bda777c88d21e5a204703c1ee45597a8fa4f734`.
- Сид 42 везде (разбиение, порядок данных, обучение, vLLM).
- Пакеты те же, что в `Dockerfile` (vllm 0.22.0, trl 1.16.0, transformers 5.9.0, peft 0.18.1, datasets 4.7.0,
  accelerate 1.10.1, flash-linear-attention 0.4.1, bfcl-eval 2026.3.23), но в сборках под CUDA 12.9.

## Окружение

Окружение собрано в venv по `requirements.txt`. Отличия от образа
- torch 2.11.0+cu129 и колесо vllm 0.22.0+cu129, потому что колеса с PyPI собраны под CUDA 13, а драйвер 570
  ее не поддерживает;
- нет causal-conv1d (нет готовой сборки под torch 2.11, а nvcc на сервере нет), transformers берет для свертки
  torch-реализацию, ядра gated delta rule при этом из flash-linear-attention;
- `VLLM_USE_FLASHINFER_SAMPLER=0`, иначе FlashInfer пытается JIT-собрать сэмплер без nvcc. При temperature=0 в оценке не должно влиять.

```bash
uv venv --python 3.12 venv
uv pip install --python venv/bin/python --index-strategy unsafe-best-match --override overrides.txt -r requirements.txt
source env.sh 0   # GPU 0, кэши HF и vLLM в папке проекта
```

## Воспроизведение

```bash
python3 evaluate.py Qwen/Qwen3.5-2B --output results/base   # бейзлайн
python3 prepare_data.py          # EDA, data/train.jsonl, data/val.jsonl, data/eda.json, report/figs/eda_*.png
python3 reward_examples.py       # примеры работы награды, report/reward_examples.json
python3 sample_difficulty.py     # доля верных ответов исходной модели на промптах train, data/difficulty.jsonl
./run.sh 0 rl1_grpo_exact        # обучение на GPU 0, конфигурации в train.py (EXPERIMENTS)
./eval_run.sh 0 rl1_grpo_exact   # BFCL и жадный exact на val для всех чекпоинтов запуска, evals/rl1_grpo_exact/step_N
python3 make_report.py rl1_grpo_exact rl2_grpo_partial rl3_dapo_exact rl4_grpo_exact_nofilter
                                 # графики report/figs, таблица чекпоинтов, выбранные шаги report/selected_steps.json
./final_eval.sh 0 rl1_grpo_exact rl3_dapo_exact   # evaluate.py на выбранном шаге, results/<запуск>
python3 analyze_errors.py results/base results/rl3_dapo_exact   # типы ошибок по predictions.jsonl, report/errors.json
cd report && pandoc report.md --mathml --embed-resources --standalone --css style.css --metadata pagetitle="ДЗ 5" -o report.html
```

Как шли запуски. На двух A100 80GB (сервер курса edu-01) по два запуска параллельно, каждый на своей GPU.
`chain.sh GPU ЗАПУСК СЛЕДУЮЩИЙ` ждет конца обучения, оценивает его чекпоинты и запускает следующее обучение.
Одно обучение на 100 шагов занимает 78–105 минут, оценка одного чекпоинта около 2,5 минут. PDF напечатан из
`report.html` в Chrome (`--headless --print-to-pdf`).

## Файлы

- `common.py` разбор ToolACE, перевод схем, разбор ответа модели тем же `Qwen3CoderToolParser`, что в
  `evaluate.py`, сравнение вызовов.
- `prepare_data.py` EDA, раскрутка диалогов в примеры, фильтрация, разбиение по диалогам.
- `rewards.py` награды `exact` и `partial`.
- `sample_difficulty.py` офлайн-фильтр сложности.
- `train.py` GRPO в TRL, все конфигурации и экспорт полного bf16-чекпоинта.
- `eval_ckpt.py`, `eval_list.sh`, `eval_run.sh` оценка чекпоинтов (BFCL кодом `evaluate.py` и жадная валидация
  на ToolACE).
- `run.sh`, `chain.sh`, `final_eval.sh`, `env.sh` запуск на сервере.
- `make_report.py` графики и таблица чекпоинтов, `analyze_errors.py` разбор ошибок на BFCL.
- `results/<запуск>/metrics.json`, `predictions.jsonl` итоговые оценки `evaluate.py` для бейзлайна и четырех
  запусков. `results/rl3_dapo_exact_repeat` повторный прогон `evaluate.py` на том же чекпоинте RL-3 (0,825 вместо
  0,821, жадная генерация vLLM не полностью детерминирована, подробнее в отчете).
- `runs/<запуск>/config.json`, `log_history.json`, `train_time.json` конфигурации и логи обучения
  (`smoke` и `speed` это пробные запуски).
- `evals/<запуск>/step_N/` оценки всех чекпоинтов (`metrics.json`, `predictions.jsonl` на BFCL, `val_metrics.json`,
  `val_predictions.jsonl` на валидации ToolACE).
- `logs/` логи обучения и оценок.
- `data/eda.json` статистика EDA, `data/difficulty.jsonl` доля верных ответов исходной модели на каждом промпте
  train (из нее строится фильтр). `data/train.jsonl` и `data/val.jsonl` собираются `prepare_data.py`.
- Веса чекпоинтов в репозиторий не входят.
