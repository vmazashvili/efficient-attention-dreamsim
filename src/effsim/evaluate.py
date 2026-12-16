"""2AFC scoring with DreamSim's convention, embedding export, run log."""

import csv
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def distance(a, b):
    return 1 - F.cosine_similarity(a, b, dim=-1)


def decide(d0, d1, target):
    """DreamSim training/train.py: decision = d1 < d0 (right closer); correct = (target >= 0.5) == decision."""
    return (target >= 0.5) == (d1 < d0)


@torch.inference_mode()
def score_2afc(embed_fn, loader, device, keep_embeddings=False):
    out = {"correct": [], "d0": [], "d1": [], "ids": [], "emb": []}
    for ref, left, right, target, ids in loader:
        n = ref.shape[0]
        e = embed_fn(torch.cat([ref, left, right]).to(device)).float()
        e_ref, e_left, e_right = e[:n], e[n:2 * n], e[2 * n:]
        d0, d1 = distance(e_ref, e_left).cpu(), distance(e_ref, e_right).cpu()
        out["correct"].append(decide(d0, d1, target))
        out["d0"].append(d0)
        out["d1"].append(d1)
        out["ids"].append(ids)
        if keep_embeddings:
            out["emb"].append(torch.stack([e_ref, e_left, e_right], dim=1).cpu().half())
    return {k: torch.cat(v) for k, v in out.items() if v}


@torch.inference_mode()
def probe_features(features_fn, loader, device):
    """features_fn (B, ...) per image batch, concatenated in loader order as fp16 numpy."""
    return torch.cat([features_fn(x.to(device)).half().cpu() for x in loader]).numpy()


def summarise(result, is_imagenet):
    c = result["correct"].float()
    return {
        "all": c.mean().item(),
        "imagenet": c[is_imagenet].mean().item(),
        "no_imagenet": c[~is_imagenet].mean().item(),
        "n": len(c),
    }


def save_embeddings(path, result):
    """Writes <path>.npy (N, 3, D) fp16 as ref/left/right, and <path>_ids.npy."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path.with_suffix(".npy"), result["emb"].numpy())
    np.save(path.with_name(path.stem + "_ids.npy"), result["ids"].numpy())


G1_TARGETS = {"B0": (0.901, 0.005), "B-rel": (0.946, 0.003), "B1-s1234": (0.946, 0.010)}  # PLAN.md G1


def g1_status(csv_path, targets=G1_TARGETS):
    """(passed, {run_id: latest test_2afc}) for the G1 runs logged in results/runs.csv."""
    latest = {}
    with open(csv_path, newline="") as f:
        for r in csv.DictReader(f):
            if r["run_id"] in targets and r["test_2afc"]:
                latest[r["run_id"]] = float(r["test_2afc"])
    passed = all(rid in latest and abs(latest[rid] - t) <= tol + 1e-9 for rid, (t, tol) in targets.items())
    return passed, latest


def append_run(csv_path, **row):
    """Appends one row; never rewrites existing rows."""
    with open(csv_path, newline="") as f:
        header = next(csv.reader(f))
    unknown = set(row) - set(header)
    if unknown:
        raise KeyError(f"not in {csv_path} header: {sorted(unknown)}")
    with open(csv_path, "rb") as f:
        f.seek(-1, 2)
        ends_with_newline = f.read(1) == b"\n"
    with open(csv_path, "a", newline="") as f:
        if not ends_with_newline:
            f.write("\n")
        csv.DictWriter(f, fieldnames=header, lineterminator="\n").writerow(row)


def logged_runs(csv_path):
    """{run_id: latest row} from the run log."""
    with open(csv_path, newline="") as f:
        return {r["run_id"]: r for r in csv.DictReader(f)}
