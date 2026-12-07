"""Pareto frontier of test 2AFC (higher is better) against a cost (lower is better), SPEC §8.4.

    python scripts/pareto.py --timing results/timing_gpu.csv --cost median_ms --precision fp16 --batch 64
    python scripts/pareto.py --timing results/timing_cpu.csv --cost median_ms --precision fp32 --batch 1
    python scripts/pareto.py --timing results/timing_gpu.csv --cost gflops
"""

import argparse
import csv
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COST_LABEL = {"median_ms": "latency (ms, median)", "gflops": "GFLOPs per image"}
FAMILY = {"M": ("Meta", "#257de0", "o"), "P": ("Pyra", "#f47230", "s"), "H": ("MoH", "#00b894", "D")}
BASELINE = ("baseline", "#7a7a7a", "^")


def dominates(a, b):
    """a = (quality, cost) is at least as good as b on both axes and strictly better on one."""
    return a[0] >= b[0] and a[1] <= b[1] and (a[0] > b[0] or a[1] < b[1])


def pareto_front(points):
    """Boolean list: True where no other point dominates."""
    return [not any(dominates(q, p) for j, q in enumerate(points) if j != i) for i, p in enumerate(points)]


def model_of(run_id):
    """(label, timing config) for a runs.csv id; None for ids that are not comparison models."""
    if run_id.startswith("B-rel"):
        return None
    if run_id.startswith("B1-s") and run_id[4:].isdigit():
        return "B1", "none"
    if run_id == "B0":
        return "B0", "none"
    return run_id, run_id


def load_quality(runs_csv):
    """{label: (mean test_2afc over its runs, timing config, n runs)}, latest row per run_id."""
    latest = {}
    with open(runs_csv, newline="") as f:
        for r in csv.DictReader(f):
            if r["test_2afc"] and model_of(r["run_id"]):
                latest[r["run_id"]] = float(r["test_2afc"])
    grouped = defaultdict(list)
    for run_id, acc in latest.items():
        label, config = model_of(run_id)
        grouped[(label, config)].append(acc)
    return {label: (statistics.mean(v), config, len(v)) for (label, config), v in grouped.items()}


def load_cost(timing_csv, cost, res, precision=None, batch=None):
    """{config: median of `cost` over matching rows}; FLOPs ignore precision and batch."""
    values = defaultdict(list)
    with open(timing_csv, newline="") as f:
        for r in csv.DictReader(f):
            if int(r["res"]) != res or not r[cost]:
                continue
            if cost != "gflops" and (r["precision"] != precision or int(r["batch"]) != batch):
                continue
            values[r["config"]].append(float(r[cost]))
    return {config: statistics.median(v) for config, v in values.items()}


def table(quality, costs):
    rows = []
    for label, (acc, config, n) in sorted(quality.items()):
        if config in costs:
            rows.append({"model": label, "config": config, "test_2afc": acc, "cost": costs[config], "n_runs": n})
        else:
            print(f"  no timing for {label} (config {config}); left out", file=sys.stderr)
    for row, front in zip(rows, pareto_front([(r["test_2afc"], r["cost"]) for r in rows])):
        row["pareto"] = front
    return rows


def plot(rows, cost_label, out, title):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.4, 4.4), dpi=150)
    seen = set()
    for r in rows:
        name, color, marker = FAMILY.get(r["model"][:1], BASELINE) if r["config"] != "none" else BASELINE
        ax.scatter(r["cost"], 100 * r["test_2afc"], s=48, color=color, marker=marker, edgecolors="white",
                   linewidths=1.5, zorder=3, label=None if name in seen else name)
        seen.add(name)
        ax.annotate(r["model"], (r["cost"], 100 * r["test_2afc"]), xytext=(5, 4), textcoords="offset points",
                    fontsize=8, color="#191919", bbox={"boxstyle": "round,pad=0.1", "fc": "white", "ec": "none",
                                                       "alpha": 0.8})
    front = sorted((r for r in rows if r["pareto"]), key=lambda r: r["cost"])
    if front:
        ax.step([r["cost"] for r in front], [100 * r["test_2afc"] for r in front], where="post", color="#3d3d3d",
                linewidth=1.5, zorder=2, label="Pareto frontier")
    ax.set_xlabel(cost_label, color="#191919")
    ax.set_ylabel("test 2AFC (%)", color="#191919")
    ax.set_title(title, fontsize=10, color="#191919")
    ax.grid(color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    order = [BASELINE[0]] + [f[0] for f in FAMILY.values()] + ["Pareto frontier"]
    handles = dict(zip(*reversed(ax.get_legend_handles_labels())))
    ax.legend([handles[k] for k in order if k in handles], [k for k in order if k in handles], frameon=False,
              fontsize=8)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, default=ROOT / "results" / "runs.csv")
    ap.add_argument("--timing", type=Path, required=True)
    ap.add_argument("--cost", choices=sorted(COST_LABEL), default="median_ms")
    ap.add_argument("--res", type=int, default=224)
    ap.add_argument("--precision", default="fp16")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--out", type=Path, help="plot path; default results/pareto_<timing stem>_<cost>.png")
    ap.add_argument("--csv-out", type=Path)
    a = ap.parse_args(argv)

    costs = load_cost(a.timing, a.cost, a.res, a.precision, a.batch)
    rows = table(load_quality(a.runs), costs)
    if not rows:
        sys.exit("no model has both a test 2AFC and a timing row")
    print(f"| model | test 2AFC | {a.cost} | Pareto |\n|---|---|---|---|")
    for r in rows:
        print(f"| {r['model']} | {100 * r['test_2afc']:.2f} | {r['cost']:.3f} | {'yes' if r['pareto'] else ''} |")
    if a.csv_out:
        with open(a.csv_out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    setting = f"{a.res} px" if a.cost == "gflops" else f"{a.res} px, {a.precision}, batch {a.batch}"
    out = a.out or ROOT / "results" / f"pareto_{a.timing.stem}_{a.cost}.png"
    plot(rows, COST_LABEL[a.cost], out, f"2AFC vs {COST_LABEL[a.cost]} ({setting})")
    print(f"wrote {out}")
    return rows


if __name__ == "__main__":
    main()
