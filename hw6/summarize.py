import argparse
import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path


SLA_SECONDS = 15
LOAD_STEP_RPM = 5
SECONDS_PER_UNIT = {"ns": 1e-9, "us": 1e-6, "ms": 1e-3, "s": 1.0}
SPEC_CONFIGS = ("ngram", "suffix")


@dataclass
class Measurement:
    config: str
    rpm: int
    requests: int
    errors: int
    mean_s: float
    p90_s: float
    ttft_p90_s: float
    itl_mean_s: float
    output_tokens_mean: float
    completed_rpm: float
    acceptance_pct: float | None
    accepted_per_draft: float | None
    speedup: float | None = None
    sla: bool | None = None


def counter(path, name):
    prefix = f"vllm:{name}_total{{"
    if not path.exists():
        return 0
    with path.open() as stream:
        return sum(float(line.split()[-1]) for line in stream if line.startswith(prefix))


def read_measurement(directory, phase):
    config = directory.parent.name
    rpm = int(directory.name)
    path = directory / "benchmark/profile/profile_export_aiperf.json"
    profile = json.loads(path.read_text())
    latency = profile["request_latency"]
    ttft = profile["time_to_first_token"]
    itl = profile["inter_token_latency"]
    requests = int(profile["request_count"]["avg"])
    errors = int(profile.get("error_request_count", {}).get("avg", 0))
    p90_s = latency["p90"] * SECONDS_PER_UNIT[latency["unit"]]

    before = directory / "metrics_before.prom"
    after = directory / "metrics_after.prom"
    spec = {}
    for name in ("num_drafts", "num_draft_tokens", "num_accepted_tokens"):
        key = "spec_decode_" + name
        spec[name] = counter(after, key) - counter(before, key)
    accepted = spec["num_accepted_tokens"]
    proposed = spec["num_draft_tokens"]
    drafts = spec["num_drafts"]

    return Measurement(
        config=config,
        rpm=rpm,
        requests=requests,
        errors=errors,
        mean_s=latency["avg"] * SECONDS_PER_UNIT[latency["unit"]],
        p90_s=p90_s,
        ttft_p90_s=ttft["p90"] * SECONDS_PER_UNIT[ttft["unit"]],
        itl_mean_s=itl["avg"] * SECONDS_PER_UNIT[itl["unit"]],
        output_tokens_mean=profile["usage_completion_tokens"]["avg"],
        completed_rpm=60 * profile["request_throughput"]["avg"],
        acceptance_pct=100 * accepted / proposed if proposed else None,
        accepted_per_draft=accepted / drafts if drafts else None,
        sla=(errors == 0 and requests >= 5 * rpm - 1 and p90_s < SLA_SECONDS)
        if phase == "load" else None,
    )


def load_phase(root, phase):
    rows = []
    for directory in (root / phase).glob("*/*"):
        if (directory / "done").is_file():
            rows.append(read_measurement(directory, phase))
    rows.sort(key=lambda row: (row.rpm, row.config))

    if phase == "tune" and rows:
        baseline = next(row for row in rows if row.config == "baseline")
        for row in rows:
            row.speedup = baseline.mean_s / row.mean_s
    return rows


def write_table(rows, path):
    records = [asdict(row) for row in rows]
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)


def next_load(rows):
    measured = {row.rpm for row in rows}
    for rpm in (120, 360):
        if rpm not in measured:
            return rpm

    passing = max((row.rpm for row in rows if row.sla), default=0)
    failing = min((row.rpm for row in rows if not row.sla and row.rpm > passing), default=None)
    if failing is None:
        return passing + 240
    if failing - passing > LOAD_STEP_RPM:
        midpoint = (passing + failing) // 2
        rounded = midpoint - midpoint % LOAD_STEP_RPM
        next_grid_point = passing - passing % LOAD_STEP_RPM + LOAD_STEP_RPM
        return max(rounded, next_grid_point)
    return None


def plot(rows, phase, output):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    if phase == "spec":
        fig, (ax, speed_ax) = plt.subplots(
            2, 1, sharex=True, height_ratios=(2, 1), figsize=(8, 6), layout="constrained"
        )
    else:
        fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
        ax.set_xlabel("Заданная нагрузка, RPM")

    decimal_comma = FuncFormatter(lambda value, _: f"{value:g}".replace(".", ","))
    ax.set_ylabel("P90 E2E, с")
    ax.yaxis.set_major_formatter(decimal_comma)
    ax.grid(alpha=0.25)
    ax.set_xticks(sorted({row.rpm for row in rows}))

    if phase == "spec":
        styles = {
            "baseline": ("vLLM по умолчанию", "o--", "#27618c"),
            "runner-v1": ("Model Runner V1", "s--", "#517368"),
            "runner-v1-sync": ("Model Runner V1, синхронный", "s--", "#517368"),
            "ngram": ("N-gram GPU", "D-", "#a34c36"),
            "suffix": ("Suffix decoding", "D-", "#a34c36"),
        }
        for config, (label, marker, color) in styles.items():
            values = [row for row in rows if row.config == config]
            if values:
                ax.plot([row.rpm for row in values], [row.p90_s for row in values], marker, color=color, label=label)

        spec_latency = {row.rpm: row.p90_s for row in rows if row.config in SPEC_CONFIGS}
        for config in ("baseline", "runner-v1", "runner-v1-sync"):
            values = [row for row in rows if row.config == config and row.rpm in spec_latency]
            if values:
                label, marker, color = styles[config]
                speed_ax.plot([row.rpm for row in values],
                              [row.p90_s / spec_latency[row.rpm] for row in values],
                              marker, color=color, label=label)

        speed_ax.axhline(1, linestyle=":", color="#555555")
        speed_ax.set_xlabel("Заданная нагрузка, RPM")
        speed_ax.set_ylabel("Ускорение по P90")
        speed_ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}×".replace(".", ",")))
        speed_ax.grid(alpha=0.25)
        if spec_latency:
            speed_ax.legend(frameon=False, fontsize=9)
    else:
        ax.tick_params(axis="x", labelrotation=45, labelsize=9)
        ax.plot([row.rpm for row in rows], [row.p90_s for row in rows], "o-", color="#27618c")
        ax.axhline(SLA_SECONDS, color="#555555", linestyle="--", label="SLA 15 с")
        passing = [row for row in rows if row.sla]
        limit = max(passing, key=lambda row: row.rpm, default=None)
        failing = [row for row in rows if not row.sla and (limit is None or row.rpm > limit.rpm)]
        first_failure = min(failing, key=lambda row: row.rpm, default=None)
        markers = [(limit, "Максимум в SLA", "#12734e", "o"),
                   (first_failure, "Первый выход из SLA", "#a33939", "D")]
        for row, label, color, marker in markers:
            if row:
                latency = f"{row.p90_s:.2f}".replace(".", ",")
                ax.scatter(row.rpm, row.p90_s, s=70, color=color, marker=marker, zorder=4,
                           label=f"{label}, {row.rpm} RPM ({latency} с)")

    ax.legend(frameon=False)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=Path("runs"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    operation = parser.add_mutually_exclusive_group()
    operation.add_argument("--select", choices=("best", "spec"))
    operation.add_argument("--next-load", metavar="CONFIG")
    args = parser.parse_args()

    if args.next_load:
        rows = [row for row in load_phase(args.source, "load") if row.config == args.next_load]
        rpm = next_load(rows)
        if rpm is not None:
            print(rpm)
        return

    if args.select:
        rows = [row for row in load_phase(args.source, "tune") if row.requests == 640 and not row.errors]
        if args.select == "spec":
            rows = [row for row in rows if row.config in SPEC_CONFIGS]
        print(min(rows, key=lambda row: row.mean_s).config)
        return

    args.output.mkdir(parents=True, exist_ok=True)
    for phase in ("tune", "spec", "load"):
        rows = load_phase(args.source, phase)
        if rows:
            write_table(rows, args.output / f"{phase}.csv")
            if phase != "tune":
                plot(rows, phase, args.output / f"{phase}.png")


if __name__ == "__main__":
    main()
