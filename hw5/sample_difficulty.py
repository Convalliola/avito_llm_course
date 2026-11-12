# Доля верных ответов исходной модели на каждом промпте train, python sample_difficulty.py
# Нужна для офлайн-фильтра групп с одинаковой наградой (аналог dynamic sampling из DAPO)
import json
from statistics import mean

from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

from common import BASE_MODEL_ID, BASE_REVISION, SEED, OutputParser
from common import TRAIN_MAX_ANSWER_TOKENS as MAX_ANSWER_TOKENS
from common import TRAIN_MAX_PROMPT_TOKENS as MAX_PROMPT_TOKENS
from rewards import score_response

N_SAMPLES = 4
MAX_TOKENS = 384


def main():
    rows = [json.loads(l) for l in open("data/train.jsonl")]
    rows = [r for r in rows if r["prompt_tokens"] <= MAX_PROMPT_TOKENS and r["answer_tokens"] <= MAX_ANSWER_TOKENS]
    tok = AutoTokenizer.from_pretrained(BASE_MODEL_ID, revision=BASE_REVISION)
    llm = LLM(model=BASE_MODEL_ID, revision=BASE_REVISION, tokenizer=BASE_MODEL_ID, tokenizer_revision=BASE_REVISION,
              generation_config="vllm", dtype="bfloat16", language_model_only=True, max_model_len=2048,
              max_num_seqs=256, gpu_memory_utilization=0.85, seed=SEED)
    prompts = [{"prompt_token_ids": tok(r["prompt"], add_special_tokens=False)["input_ids"]} for r in rows]
    outs = llm.generate(prompts, SamplingParams(n=N_SAMPLES, temperature=1.0, max_tokens=MAX_TOKENS,
                                                skip_special_tokens=False, seed=SEED))
    parser = OutputParser(tok)
    with open("data/difficulty.jsonl", "w") as f:
        for r, o in zip(rows, outs):
            scores = [score_response(parser, c.text, c.finish_reason == "length", r["tools"], r["ground_truth"])
                      for c in o.outputs]
            f.write(json.dumps({"id": r["id"], "category": r["category"],
                                "pass_rate": mean(s["exact"] for s in scores),
                                "valid_rate": mean(s["valid"] for s in scores)}) + "\n")


if __name__ == "__main__":
    main()
