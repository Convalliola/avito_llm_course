# Разбор ошибок на BFCL по predictions.jsonl, python analyze_errors.py ПАПКА_РЕЗУЛЬТАТОВ [ПАПКА ...]
# Первая папка считается опорной (обычно results/base), для остальных считается, что исправлено и что сломалось
import collections
import json
import sys
from pathlib import Path

GROUP = {"simple": "simple", "multiple": "multiple", "live_multiple": "multiple", "parallel": "parallel",
         "parallel_multiple": "parallel_multiple", "irrelevance": "irrelevance", "live_irrelevance": "irrelevance"}
BUCKETS = ["формат", "лишний вызов", "нет вызова", "не та функция", "число вызовов", "вызов не сопоставился",
           "значение аргумента", "пропущен аргумент", "лишний аргумент", "тип аргумента", "другое"]


def bucket(p):
    ch = p["check"]
    if ch["valid"]:
        return None
    err = ch.get("error")
    if err == "Пустой, обрезанный или некорректно размеченный ответ.":
        return "формат"
    if err == "Вызов инструмента не требовался.":
        return "лишний вызов"
    if err == "Ожидался вызов инструмента.":
        return "нет вызова"
    et = ch.get("error_type", "")
    if "wrong_func_name" in et:
        return "не та функция"
    if "wrong_count" in et:
        return "число вызовов"
    if "cannot_find_match" in et:
        return "вызов не сопоставился"
    if et.startswith("value_error"):
        return "значение аргумента"
    if "missing" in et:
        return "пропущен аргумент"
    if "unexpected" in et:
        return "лишний аргумент"
    if et.startswith("type_error"):
        return "тип аргумента"
    return "другое"


def load(d):
    return {p["id"]: p for p in map(json.loads, open(Path(d) / "predictions.jsonl"))}


def main():
    dirs = sys.argv[1:]
    bench = {b["id"]: b for b in map(json.loads, open("bfcl.jsonl"))}
    preds = {d: load(d) for d in dirs}
    out = {}
    for d in dirs:
        counts = collections.Counter()
        by_group = collections.defaultdict(collections.Counter)
        examples = collections.defaultdict(list)
        for i, p in preds[d].items():
            b = bucket(p)
            if b is None:
                continue
            counts[b] += 1
            by_group[GROUP[p["category"]]][b] += 1
            ex = bench[i]
            examples[b].append({"id": i, "category": p["category"], "question": ex["question"][-1]["content"],
                                "functions": [f["name"] for f in ex["function"]],
                                "ground_truth": ex["ground_truth"], "calls": p["calls"],
                                "error_type": p["check"].get("error_type"), "error": p["check"].get("error"),
                                "response": p["response"]})
        res = {"errors": sum(counts.values()), "by_bucket": {k: counts[k] for k in BUCKETS if counts[k]},
               "by_group": {g: dict(c) for g, c in by_group.items()}, "examples": examples}
        if d != dirs[0]:
            ref = preds[dirs[0]]
            res["fixed"] = sorted(i for i in ref if not ref[i]["check"]["valid"] and preds[d][i]["check"]["valid"])
            res["broken"] = sorted(i for i in ref if ref[i]["check"]["valid"] and not preds[d][i]["check"]["valid"])
        out[d] = res

    print("| Ошибка | " + " | ".join(dirs) + " |")
    print("|---|" + "---:|" * len(dirs))
    for k in BUCKETS:
        if any(out[d]["by_bucket"].get(k) for d in dirs):
            print(f"| {k} | " + " | ".join(str(out[d]["by_bucket"].get(k, 0)) for d in dirs) + " |")
    print("| всего | " + " | ".join(str(out[d]["errors"]) for d in dirs) + " |")
    for d in dirs[1:]:
        print(f"{d}: исправлено {len(out[d]['fixed'])}, сломано {len(out[d]['broken'])}")
    Path("report").mkdir(exist_ok=True)
    (Path("report") / "errors.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")


if __name__ == "__main__":
    main()
