# Графики и таблицы для отчета, python make_report.py ИМЯ_ЗАПУСКА [ИМЯ_ЗАПУСКА ...]
import collections
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

FIGS = Path("report/figs")
GROUPS = ["simple", "multiple", "parallel", "parallel_multiple", "irrelevance"]
COMMA = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))


def commas(ax):
    for a in np.atleast_1d(ax).flat:
        a.yaxis.set_major_formatter(COMMA)
        a.xaxis.set_major_formatter(COMMA)


def fmt(x, d=3):
    return f"{x:.{d}f}".replace(".", ",")


def smooth(y, k=9):
    y = np.asarray(y, dtype=float)
    if len(y) < k:
        return y
    pad = np.pad(y, (k // 2, k - 1 - k // 2), mode="edge")
    return np.convolve(pad, np.ones(k) / k, mode="valid")


def load_logs(run):
    hist = json.loads((Path("runs") / run / "log_history.json").read_text())
    train = [h for h in hist if "loss" in h and "eval_loss" not in h]
    ev = [h for h in hist if "eval_reward" in h]
    return train, ev


def ckpt_evals(run):
    out = []
    for d in sorted(Path("evals", run).glob("step_*"), key=lambda p: int(p.name.split("_")[1])):
        if (d / "val_metrics.json").exists():
            out.append((int(d.name.split("_")[1]), json.loads((d / "metrics.json").read_text()),
                        json.loads((d / "val_metrics.json").read_text())))
    return out


def best_step(run):
    """Шаг с лучшим жадным exact на валидации ToolACE, при равенстве более ранний."""
    ce = ckpt_evals(run)
    return max(ce, key=lambda c: (round(c[2]["exact"], 6), -c[0]))[0] if ce else None


def series(rows, key):
    pts = [(r["step"], float(r[key])) for r in rows if key in r]
    return [p[0] for p in pts], [p[1] for p in pts]


def plot_run(run, reward_key):
    train, ev = load_logs(run)
    fig, ax = plt.subplots(2, 3, figsize=(16, 8))
    x, y = series(train, "loss")
    ax[0, 0].plot(x, y, alpha=0.3, color="C0")
    ax[0, 0].plot(x, smooth(y), color="C0")
    ax[0, 0].set_title("loss")
    curves = [(reward_key, "C1", f"награда {reward_key[3:]} (train)")]
    if reward_key != "rw/exact":
        curves.append(("rw/exact", "C2", "exact (train)"))
    for key, c, label in curves:
        x, y = series(train, key)
        ax[0, 1].plot(x, y, alpha=0.25, color=c)
        ax[0, 1].plot(x, smooth(y), color=c, label=label)
    x, y = series(ev, "eval_reward")
    ax[0, 1].plot(x, y, "o-", color="C3", label="награда (val, сэмплирование)")
    ax[0, 1].set_title("награда")
    ax[0, 1].legend()
    x, y = series(train, "frac_reward_zero_std")
    ax[0, 2].plot(x, y, alpha=0.3, color="C4")
    ax[0, 2].plot(x, smooth(y), color="C4")
    ax[0, 2].set_title("доля групп с нулевым std награды")
    x, y = series(train, "completions/mean_length")
    ax[1, 0].plot(x, smooth(y), label="средняя длина ответа")
    ax[1, 0].set_title("длина ответа (токены)")
    ax2 = ax[1, 0].twinx()
    x, y = series(train, "completions/clipped_ratio")
    ax2.plot(x, smooth(y), color="C3", label="доля обрезанных")
    ax2.yaxis.set_major_formatter(COMMA)
    ax[1, 0].legend(loc="upper left")
    ax2.legend(loc="upper right")
    for key, label in [("rw/false_call", "лишний вызов (no_call)"), ("rw/missed_call", "нет вызова (call)"),
                       ("rw/valid", "валидный формат")]:
        x, y = series(train, key)
        ax[1, 1].plot(x, smooth(y), label=label)
    ax[1, 1].set_title("компоненты на train")
    ax[1, 1].legend()
    x, y = series(train, "entropy")
    ax[1, 2].plot(x, smooth(y), color="C5")
    ax[1, 2].set_title("энтропия")
    for a in ax.flat:
        a.set_xlabel("шаг")
        a.grid(alpha=0.3)
    commas(ax)
    fig.suptitle(run)
    plt.tight_layout()
    plt.savefig(FIGS / f"train_{run}.png", dpi=110)
    plt.close(fig)


def plot_compare(runs, base):
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.5))
    for i, run in enumerate(runs):
        train, _ = load_logs(run)
        x, y = series(train, "rw/exact")
        ax[0].plot(x, smooth(y, 15), color=f"C{i}", label=run)
        ce = ckpt_evals(run)
        if ce:
            steps = [0] + [c[0] for c in ce]
            ax[1].plot(steps, [base[1]["exact"]] + [c[2]["exact"] for c in ce], "o-", color=f"C{i}", label=run)
            ax[2].plot(steps, [base[0]["overall"]] + [c[1]["overall"] for c in ce], "o-", color=f"C{i}", label=run)
    ax[0].set_title("exact на train (сглажено)")
    ax[1].set_title("exact на val ToolACE (жадно)")
    ax[2].set_title("BFCL overall")
    for a in ax:
        a.set_xlabel("шаг")
        a.grid(alpha=0.3)
        a.legend(fontsize=8)
    commas(ax)
    plt.tight_layout()
    plt.savefig(FIGS / "compare_runs.png", dpi=110)
    plt.close(fig)


def plot_groups(runs, base):
    fig, ax = plt.subplots(1, len(GROUPS), figsize=(18, 3.6), sharey=True)
    for g, a in zip(GROUPS, ax):
        for i, run in enumerate(runs):
            ce = ckpt_evals(run)
            a.plot([0] + [c[0] for c in ce], [base[0]["groups"][g]] + [c[1]["groups"][g] for c in ce], "o-",
                   color=f"C{i}", label=run, ms=3)
        a.set_title(g)
        a.set_xlabel("шаг")
        a.grid(alpha=0.3)
    ax[0].legend(fontsize=7)
    commas(ax)
    plt.tight_layout()
    plt.savefig(FIGS / "bfcl_groups_by_step.png", dpi=110)
    plt.close(fig)


def plot_difficulty():
    d = [json.loads(l) for l in open("data/difficulty.jsonl")]
    cats = ["simple", "multiple", "parallel", "parallel_multiple", "no_call"]
    levels = [0.0, 0.25, 0.5, 0.75, 1.0]
    cnt = {c: collections.Counter(x["pass_rate"] for x in d if x["category"] == c) for c in cats}
    fig, ax = plt.subplots(figsize=(8, 3.8))
    bottom = np.zeros(len(cats))
    colors = ["#C44E52", "#DD8452", "#CCB974", "#8DBF6A", "#55A868"]
    for lv, col in zip(levels, colors):
        vals = np.array([cnt[c][lv] / sum(cnt[c].values()) for c in cats])
        ax.bar(cats, vals, bottom=bottom, color=col, label=f"{int(lv * 4)} из 4")
        bottom += vals
    ax.set_title("Сколько из 4 ответов исходной модели верны (train)")
    ax.legend(bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=8)
    commas(ax)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FixedFormatter(cats))
    plt.tight_layout()
    plt.savefig(FIGS / "difficulty.png", dpi=120)
    plt.close(fig)


def main():
    runs = sys.argv[1:]
    FIGS.mkdir(parents=True, exist_ok=True)
    base = (json.loads(Path("evals/base/metrics.json").read_text()),
            json.loads(Path("evals/base/val_metrics.json").read_text()))
    plot_difficulty()
    for run in runs:
        cfg = json.loads((Path("runs") / run / "config.json").read_text())
        plot_run(run, f"rw/{cfg['reward']}")
    plot_compare(runs, base)
    plot_groups(runs, base)

    lines = ["| Запуск | Шаг | val exact | val no_call | BFCL overall | " + " | ".join(GROUPS) + " |",
             "|" + "---|" * (5 + len(GROUPS))]
    lines.append(f"| base | 0 | {fmt(base[1]['exact'])} | {fmt(base[1]['by_category']['no_call'])} | "
                 f"{fmt(base[0]['overall'], 4)} | " + " | ".join(fmt(base[0]['groups'][g]) for g in GROUPS) + " |")
    for run in runs:
        b = best_step(run)
        for step, m, v in ckpt_evals(run):
            mark = " (выбран)" if step == b else ""
            lines.append(f"| {run} | {step}{mark} | {fmt(v['exact'])} | {fmt(v['by_category']['no_call'])} | "
                         f"{fmt(m['overall'], 4)} | " + " | ".join(fmt(m['groups'][g]) for g in GROUPS) + " |")
    Path("report/checkpoints_table.md").write_text("\n".join(lines) + "\n")
    (Path("report") / "selected_steps.json").write_text(json.dumps({r: best_step(r) for r in runs}) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
