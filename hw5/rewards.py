import json
from collections import defaultdict

from common import OutputParser, match_calls

# во сколько раз частичная награда меньше полной, чтобы точный ответ всегда был лучше почти точного
PARTIAL_SCALE = 0.8


def score_response(parser, text, truncated, tools_json, gt_json):
    """Все компоненты награды для одного ответа."""
    valid, calls = parser(text, tools_json, truncated)
    gt = json.loads(gt_json)
    out = {"valid": valid, "called": bool(calls), "need_call": bool(gt), "exact": 0.0, "partial": 0.0,
           "name_f1": 0.0}
    if not valid:
        return out
    if not gt:
        out["exact"] = out["partial"] = out["name_f1"] = float(not calls)
        return out
    if not calls:
        return out
    m = match_calls(calls, gt, json.loads(tools_json))
    out["exact"] = float(m["exact"])
    out["partial"] = 1.0 if m["exact"] else PARTIAL_SCALE * m["partial"]
    out["name_f1"] = m["name_f1"]
    return out


class ToolCallReward:
    """exact это 1 за полное совпадение набора вызовов (или за отсутствие вызова, когда он не нужен), иначе 0.
    partial дает частичную награду за верные имена функций и долю верных аргументов."""

    def __init__(self, tokenizer, mode, max_completion_length):
        self.__name__ = f"reward_{mode}"
        self.mode = mode
        self.tok = tokenizer
        self.parser = OutputParser(tokenizer)
        self.eos = {tokenizer.convert_tokens_to_ids("<|im_end|>"), tokenizer.convert_tokens_to_ids("<|endoftext|>")}
        self.max_len = max_completion_length

    def __call__(self, prompts, completions, completion_ids, tools, ground_truth, kind, category, log_metric=None,
                 **kwargs):
        rewards = []
        stats = defaultdict(list)
        for ids, t, gt, k, cat in zip(completion_ids, tools, ground_truth, kind, category):
            ids = list(ids)
            finished = any(i in self.eos for i in ids)
            truncated = not finished and len(ids) >= self.max_len
            while ids and ids[-1] in self.eos:
                ids.pop()
            text = self.tok.decode(ids, skip_special_tokens=False)
            s = score_response(self.parser, text, truncated, t, gt)
            rewards.append(s[self.mode])
            for key in ("valid", "called", "exact", "partial", "name_f1"):
                stats[key].append(float(s[key]))
            stats["truncated"].append(float(truncated))
            stats[f"exact_{cat}"].append(s["exact"])
            if k == "no_call":
                stats["false_call"].append(float(s["called"]))
            else:
                stats["missed_call"].append(float(not s["called"]))
        if log_metric is not None:
            for key, vals in stats.items():
                log_metric(f"rw/{key}", sum(vals) / len(vals))
        return rewards
