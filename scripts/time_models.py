"""Time encoders per SPEC §8.2 and write one fresh CSV per session.

    python scripts/time_models.py --device cpu                       # -> results/timing_cpu.csv
    python scripts/time_models.py --device cuda --tier-c             # every tier_c_timing config x resolution (Colab)
    python scripts/time_models.py --device cuda --tier-c --res 672   # one resolution per session
    python scripts/time_models.py --flops-only --tier-c --res 224    # FLOP check against flop_model.py, no timing

Models are built at 224 px and resized with timm's set_input_size, which interpolates the position embedding.
Mixers are untrained: latency does not depend on trained weights.
"""

import argparse
import csv
import datetime
import random
import subprocess
import sys
from itertools import product
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from effsim.backbone import MODEL_NAME, block_indices, embed, replace_mixers  # noqa: E402
from effsim.timing import count_gflops, env_info, n_params, sdpa_op, time_cpu, time_gpu  # noqa: E402
from flop_model import encoder_gflops  # noqa: E402

FIELDS = ["date", "device", "on_ac", "torch", "timm", "fused_attn", "sdpa_op", "config", "res", "precision",
          "batch", "threads", "median_ms", "iqr_ms", "peak_mem_mb", "gflops", "flop_model_gflops",
          "flop_diff_pct", "params_m", "commit", "note"]
FLOP_MODEL_MIXER = {"meta": "meta", "pyra": "pyra", "moh": "moh_dense"}  # MoH runs dense: every head is computed


def load_cfg():
    return (yaml.safe_load(open(ROOT / "configs" / "base.yaml")),
            yaml.safe_load(open(ROOT / "configs" / "experiments.yaml")))


def experiment(config, experiments):
    for tier in ("tier_a", "tier_a_plus"):
        if config in experiments.get(tier, {}):
            return experiments[tier][config]
    raise KeyError(f"{config} is not a tier_a / tier_a_plus id in configs/experiments.yaml")


def mixer_cfg(exp, base):
    return {**base["mixers"][exp["mixer"]], **({"top_k": exp["top_k"]} if "top_k" in exp else {})}


def build(config, res, base, experiments, pretrained=False):
    import timm

    vit = timm.create_model(MODEL_NAME, pretrained=pretrained).eval()
    if tuple(vit.patch_embed.img_size) != (res, res):
        vit.set_input_size(img_size=(res, res))
    if config != "none":
        exp = experiment(config, experiments)
        if exp["mixer"] == "none":
            raise ValueError(f"{config} has no mixer to time")
        replace_mixers(vit, exp["mixer"], exp["blocks"], mixer_cfg(exp, base))
    return vit.eval()


def expected_gflops(config, res, base, experiments):
    if config == "none":
        return encoder_gflops(res, "mha", set())
    exp = experiment(config, experiments)
    layers = set(block_indices(exp["blocks"], 12))
    return encoder_gflops(res, FLOP_MODEL_MIXER[exp["mixer"]], layers, r=base["mixers"]["pyra"]["reduction"])


def session_order(configs, device):
    """GPU: random order, baseline timed first and last (drift check). CPU: as given."""
    order = list(configs)
    if device == "cuda":
        random.shuffle(order)
        if len(order) > 1:
            order = ["none"] + [c for c in order if c != "none"] + ["none"]
    return order


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    ap.add_argument("--tier-c", action="store_true", help="configs, resolutions and protocol from tier_c_timing")
    ap.add_argument("--res", type=int, nargs="+", help="default 224, or tier_c resolutions with --tier-c")
    ap.add_argument("--configs", nargs="+", help="default none, or tier_c configs with --tier-c")
    ap.add_argument("--pretrained", action="store_true", help="pretrained backbone weights (download)")
    ap.add_argument("--flops-only", action="store_true", help="count FLOPs and compare, no timing, no CSV")
    ap.add_argument("--warmup", type=int)
    ap.add_argument("--iters", type=int)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    base, experiments = load_cfg()
    tc = experiments["tier_c_timing"]
    resolutions = a.res or (tc["resolutions"] if a.tier_c else [224])
    configs = a.configs or (tc["configs"] if a.tier_c else ["none"])
    if a.device == "cuda":
        proto = tc["gpu"]
        runs = list(product(proto["precision"], proto["batch"])) if a.tier_c else \
            [("fp16", 1), ("fp32", 1), ("fp16", 64), ("fp32", 64)]
    else:
        proto = tc["cpu"]
        runs = [("fp32", proto["batch"])]
    warmup, iters = a.warmup or proto["warmup"], a.iters or proto["iters"]
    out = None if a.flops_only and a.out is None else a.out or ROOT / "results" / f"timing_{a.device}.csv"
    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=FIELDS).writeheader()

    worst = 0.0
    for res in resolutions:
        for config in session_order(configs, a.device):
            model = build(config, res, base, experiments, a.pretrained).to(a.device)
            fn = lambda x: embed(model, x)  # noqa: E731
            gflops = count_gflops(fn, torch.randn(1, 3, res, res, device=a.device))
            expected = expected_gflops(config, res, base, experiments)
            diff = 100 * (gflops / expected - 1)
            worst = max(worst, abs(diff)) if res == 224 else worst
            flag = "  <-- differs from scripts/flop_model.py by > 2%" if abs(diff) > 2 else ""
            print(f"{config} {res}px: {gflops:.3f} GFLOPs vs model {expected:.3f} ({diff:+.2f}%){flag}")
            if a.flops_only:
                continue
            common = {"date": datetime.date.today().isoformat(), **env_info(model, a.device),
                      "sdpa_op": sdpa_op(fn, torch.randn(1, 3, res, res, device=a.device)), "config": config,
                      "res": res, "gflops": round(gflops, 3), "flop_model_gflops": round(expected, 3),
                      "flop_diff_pct": round(diff, 2), "params_m": round(n_params(model) / 1e6, 3), "commit": commit}
            for precision, batch in runs:
                x = torch.randn(batch, 3, res, res)
                note = None
                try:
                    if a.device == "cpu":
                        t = {**time_cpu(fn, x, warmup, iters, threads=proto["threads"]), "peak_mem_mb": None}
                    else:
                        t = time_gpu(fn, x, precision, warmup, iters)
                except torch.cuda.OutOfMemoryError:
                    t, note = {}, "oom"
                    torch.cuda.empty_cache()
                row = {**common, "precision": precision, "batch": batch,
                       "threads": proto["threads"] if a.device == "cpu" else None, **t, "note": note}
                with open(out, "a", newline="") as f:
                    csv.DictWriter(f, fieldnames=FIELDS).writerow({k: row.get(k) for k in FIELDS})
                print(f"  {precision} b{batch}: " + (f"{t['median_ms']:.1f} ms (IQR {t['iqr_ms']:.1f})" if t else note))
            del model
            if a.device == "cuda":
                torch.cuda.empty_cache()
    if 224 in resolutions:
        print(f"largest FLOP gap at 224 px: {worst:.2f}%")
    if out is not None:
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
