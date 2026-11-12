# Подготовка ToolACE для RL и EDA, python prepare_data.py
import collections
import json
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

from common import (BASE_MODEL_ID, BASE_REVISION, SEED, TOOLACE_REVISION, TRAIN_MAX_ANSWER_TOKENS,
                    TRAIN_MAX_PROMPT_TOKENS, extract_tools, parse_toolace_calls, render_calls_xml, to_chat_tool)

OUT = Path("data")
FIGS = Path("report/figs")
MAX_PROMPT_TOKENS = 2560
VAL_DIALOGS = 600


def category(calls, n_tools):
    if not calls:
        return "no_call"
    if len(calls) == 1:
        return "simple" if n_tools == 1 else "multiple"
    names = {next(iter(c)) for c in calls}
    return "parallel" if len(names) == 1 else "parallel_multiple"


def check_calls(calls, tools_by_name):
    """Причина отбраковки эталона или None."""
    for c in calls:
        (name, args), = c.items()
        if name not in tools_by_name:
            return "unknown_function"
        props = tools_by_name[name]["parameters"]["properties"]
        if any(a not in props for a in args):
            return "unknown_argument"
        required = tools_by_name[name]["parameters"].get("required") or []
        if isinstance(required, list) and any(r not in args for r in required if r in props):
            return "missing_required"
    return None


def main():
    path = hf_hub_download("Team-ACE/ToolACE", "data.json", repo_type="dataset", revision=TOOLACE_REVISION)
    raw = json.load(open(path))
    tok = AutoTokenizer.from_pretrained(BASE_MODEL_ID, revision=BASE_REVISION)
    stats = collections.Counter()
    drops = collections.Counter()
    eda = {"dialogs": len(raw), "turns_per_dialog": collections.Counter(), "tools_per_dialog": [],
           "tool_names_with_space": 0, "tool_names": collections.Counter(), "param_types": collections.Counter()}
    examples = []

    for d_id, d in enumerate(raw):
        conv = d["conversations"]
        eda["turns_per_dialog"][len(conv)] += 1
        raw_tools = extract_tools(d["system"])
        if raw_tools is None:
            drops["no_tools_json"] += 1
            continue
        tools = [to_chat_tool(t) for t in raw_tools]
        by_name = {t["function"]["name"]: t["function"] for t in tools}
        eda["tools_per_dialog"].append(len(tools))
        for t in tools:
            eda["tool_names"][t["function"]["name"]] += 1
            eda["tool_names_with_space"] += " " in t["function"]["name"]
            for p in t["function"]["parameters"]["properties"].values():
                eda["param_types"][str(p.get("type")) if isinstance(p, dict) else "?"] += 1
        tools_json = json.dumps(tools, ensure_ascii=False)

        history = []
        for k, m in enumerate(conv):
            role, value = m["from"], m["value"]
            if role == "user":
                history.append({"role": "user", "content": value})
                continue
            if role == "tool":
                history.append({"role": "tool", "content": value})
                continue
            # ответ ассистента
            v = value.strip()
            calls = parse_toolace_calls(v) if v.startswith("[") else []
            prev = conv[k - 1]["from"] if k else None
            if calls is None:
                drops["unparsable_call"] += 1
                break  # историю дальше восстановить нельзя
            if calls:
                stats["assistant_call"] += 1
                stats["calls_total"] += len(calls)
            else:
                stats["assistant_text_after_" + str(prev)] += 1
            kind = "call" if calls else ("no_call" if prev == "user" else "summary")
            reason = check_calls(calls, by_name) if calls else None
            if reason:
                drops[reason] += 1
            elif kind == "summary":
                drops["summary_after_tool"] += 1  # пересказ ответа инструмента, в BFCL такого нет
            elif not v:
                drops["empty_answer"] += 1
            else:
                prompt = tok.apply_chat_template(history, tools=tools, tokenize=False, add_generation_prompt=True,
                                                 enable_thinking=False)
                examples.append({
                    "id": f"toolace_{d_id}_{k}", "dialog_id": d_id, "turn": k, "kind": kind,
                    "category": category(calls, len(tools)), "n_tools": len(tools), "n_prev_messages": len(history),
                    "prompt": prompt, "tools": tools_json, "ground_truth": json.dumps(calls, ensure_ascii=False),
                    "reference": v, "user": history[-1]["content"] if history[-1]["role"] == "user" else "",
                })
            if calls:
                history.append({"role": "assistant", "content": "", "tool_calls": [
                    {"type": "function", "function": {"name": n, "arguments": a}} for c in calls for n, a in c.items()]})
            else:
                history.append({"role": "assistant", "content": value})

    # длины в токенах
    plens = [len(x) for x in tok([e["prompt"] for e in examples], add_special_tokens=False)["input_ids"]]
    answers = [render_calls_xml(json.loads(e["ground_truth"])) if e["kind"] == "call" else e["reference"]
               for e in examples]
    alens = [len(x) for x in tok(answers, add_special_tokens=False)["input_ids"]]
    for e, p, a in zip(examples, plens, alens):
        e["prompt_tokens"], e["answer_tokens"] = p, a

    # дедупликация одинаковых промптов с одинаковым эталоном
    seen, uniq = set(), []
    for e in examples:
        key = (e["prompt"], e["ground_truth"] if e["kind"] == "call" else "no_call")
        if key in seen:
            drops["duplicate"] += 1
            continue
        seen.add(key)
        uniq.append(e)
    long = [e for e in uniq if e["prompt_tokens"] > MAX_PROMPT_TOKENS]
    drops["prompt_too_long"] = len(long)
    kept = [e for e in uniq if e["prompt_tokens"] <= MAX_PROMPT_TOKENS]

    # пересечение с бенчмарком по тексту запроса
    bfcl = [json.loads(l) for l in open("bfcl.jsonl")]
    bfcl_q = {b["question"][-1]["content"].strip().lower() for b in bfcl}
    bfcl_f = {f["name"] for b in bfcl for f in b["function"]}
    overlap_q = sum(e["user"].strip().lower() in bfcl_q for e in kept)
    overlap_f = len(bfcl_f & set(eda["tool_names"]))

    # разбиение по диалогам
    dialog_ids = sorted({e["dialog_id"] for e in kept})
    rng = random.Random(SEED)
    rng.shuffle(dialog_ids)
    val_ids = set(dialog_ids[:VAL_DIALOGS])
    train = [e for e in kept if e["dialog_id"] not in val_ids]
    val = [e for e in kept if e["dialog_id"] in val_ids]
    assert not ({e["dialog_id"] for e in train} & {e["dialog_id"] for e in val})

    OUT.mkdir(exist_ok=True)
    for name, rows in [("train", train), ("val", val)]:
        with open(OUT / f"{name}.jsonl", "w") as f:
            for e in rows:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")

    def dist(rows, key):
        return dict(collections.Counter(e[key] for e in rows).most_common())

    def q(xs):
        return {p: int(np.percentile(xs, p)) for p in (50, 90, 99, 100)}

    report = {
        "toolace_revision": TOOLACE_REVISION,
        "dialogs": len(raw),
        "turns_per_dialog": dict(sorted(eda["turns_per_dialog"].items())),
        "roles": dict(collections.Counter(m["from"] for d in raw for m in d["conversations"])),
        "assistant_turns": dict(stats),
        "tools_per_dialog": q(eda["tools_per_dialog"]),
        "unique_tool_names": len(eda["tool_names"]),
        "tool_names_with_space_share": round(eda["tool_names_with_space"] / sum(eda["tool_names"].values()), 3),
        "param_types": dict(eda["param_types"].most_common(12)),
        "drops": dict(drops),
        "examples_before_filter": len(examples),
        "examples_kept": len(kept),
        "prompt_tokens": q([e["prompt_tokens"] for e in kept]),
        "answer_tokens_call": q([e["answer_tokens"] for e in kept if e["kind"] == "call"]),
        "answer_tokens_no_call": q([e["answer_tokens"] for e in kept if e["kind"] == "no_call"]),
        "category_all": dist(kept, "category"),
        "multi_turn_share": round(sum(e["n_prev_messages"] > 1 for e in kept) / len(kept), 3),
        "train": {"examples": len(train), "dialogs": len({e["dialog_id"] for e in train}),
                  "category": dist(train, "category")},
        "val": {"examples": len(val), "dialogs": len(val_ids), "category": dist(val, "category")},
        "bfcl_overlap": {"same_user_query": overlap_q, "same_function_names": overlap_f},
    }
    (OUT / "eda.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))

    FIGS.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
    ax[0].hist([e["prompt_tokens"] for e in uniq], bins=60, color="#4C72B0")
    ax[0].axvline(MAX_PROMPT_TOKENS, color="r", ls="--", label=f"отбор {MAX_PROMPT_TOKENS}")
    ax[0].axvline(TRAIN_MAX_PROMPT_TOKENS, color="k", ls=":", label=f"обучение {TRAIN_MAX_PROMPT_TOKENS}")
    ax[0].set(title="Длина промпта (токены)", yscale="log")
    ax[0].legend()
    for kind, color in [("call", "#55A868"), ("no_call", "#C44E52")]:
        ax[1].hist([e["answer_tokens"] for e in kept if e["kind"] == kind], bins=60, alpha=0.6, label=kind,
                   color=color, range=(0, 600))
    ax[1].axvline(TRAIN_MAX_ANSWER_TOKENS, color="k", ls=":", label=f"обучение {TRAIN_MAX_ANSWER_TOKENS}")
    ax[1].set(title="Длина эталонного ответа (токены)")
    ax[1].legend()
    ax[2].hist(eda["tools_per_dialog"], bins=range(1, 12), color="#8172B2", align="left")
    ax[2].set(title="Число инструментов в диалоге")
    plt.tight_layout()
    plt.savefig(FIGS / "eda_lengths.png", dpi=120)

    fig, ax = plt.subplots(figsize=(6, 3.5))
    cats = report["category_all"]
    ax.bar(list(cats), list(cats.values()), color="#4C72B0")
    ax.set(title="Тип примера после фильтрации")
    plt.xticks(rotation=20)
    plt.tight_layout()
    plt.savefig(FIGS / "eda_categories.png", dpi=120)


if __name__ == "__main__":
    main()
