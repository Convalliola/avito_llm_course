# Оценка чекпоинта на BFCL кодом evaluate.py и жадная валидация на ToolACE тем же движком vLLM
# python eval_ckpt.py ПУТЬ_К_МОДЕЛИ ПАПКА_РЕЗУЛЬТАТОВ
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

from transformers import AutoTokenizer
from vllm import SamplingParams
from vllm.tool_parsers.qwen3coder_tool_parser import Qwen3CoderToolParser

import evaluate as ev
from common import BASE_MODEL_ID, BASE_REVISION, OutputParser
from rewards import score_response


def main():
    model, out = sys.argv[1], Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(BASE_MODEL_ID, revision=BASE_REVISION)

    # BFCL ровно как в evaluate.py, запоминаем созданный движок
    engines = []
    llm_cls = ev.LLM

    def keep_engine(*a, **k):
        engines.append(llm_cls(*a, **k))
        return engines[-1]

    ev.LLM = keep_engine
    examples = [json.loads(line) for line in ev.BENCHMARK_PATH.read_text().splitlines()]
    requests, responses = ev.generate_responses(model, examples, tok)
    bfcl = ev.score_and_save_predictions(examples, requests, responses, Qwen3CoderToolParser(tok),
                                         out / "predictions.jsonl")
    (out / "metrics.json").write_text(json.dumps({**bfcl, "model": model}, ensure_ascii=False, indent=2) + "\n")

    # валидация ToolACE с теми же параметрами генерации
    rows = [json.loads(l) for l in open("data/val.jsonl")]
    prompts = [{"prompt_token_ids": tok(r["prompt"], add_special_tokens=False)["input_ids"]} for r in rows]
    outs = engines[0].generate(prompts, SamplingParams(temperature=0, max_tokens=ev.MAX_NEW_TOKENS,
                                                       skip_special_tokens=False))
    parser = OutputParser(tok)
    by_cat = defaultdict(list)
    agg = defaultdict(list)
    with open(out / "val_predictions.jsonl", "w") as f:
        for r, o in zip(rows, outs):
            c = o.outputs[0]
            s = score_response(parser, c.text, c.finish_reason == "length", r["tools"], r["ground_truth"])
            by_cat[r["category"]].append(s["exact"])
            for k in ("exact", "partial", "valid"):
                agg[k].append(float(s[k]))
            agg["false_call" if r["kind"] == "no_call" else "missed_call"].append(
                float(s["called"] if r["kind"] == "no_call" else not s["called"]))
            f.write(json.dumps({"id": r["id"], "category": r["category"], "response": c.text, **s},
                               ensure_ascii=False) + "\n")
    val = {k: mean(v) for k, v in agg.items()}
    val["by_category"] = {k: mean(v) for k, v in by_cat.items()}
    val["macro_exact"] = mean(val["by_category"].values())
    (out / "val_metrics.json").write_text(json.dumps(val, indent=2) + "\n")
    print(f"BFCL overall {bfcl['overall']:.4f}  val exact {val['exact']:.4f}  val macro {val['macro_exact']:.4f}")


if __name__ == "__main__":
    main()
