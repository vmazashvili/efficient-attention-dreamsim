"""Colab run queue (RUNS.md): every step resumes from Drive, every run is tested once and logged once.

Queue steps: "<run_id>", "probe:<run_id>", "pytest", "timing:<res>". A run_id is B1-s<seed> or a tier_a /
tier_a_plus id from configs/experiments.yaml, optionally suffixed -smoke or -dev.
"""

import csv
import datetime
import gc
import json
import math
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from effsim.backbone import MODEL_NAME, block_features, embed, load_dino, replace_mixers
from effsim.data import ImageDataset, TripletDataset, load_triplets, train_images
from effsim.evaluate import (append_run, g1_status, logged_runs, probe_features, save_embeddings, score_2afc,
                             summarise)
from effsim.heal import build_student, heal
from effsim.train import build_b1, build_stage_b, load_checkpoint, train_stage_b, vit_of

SUBSETS = ("smoke", "dev")
G2_SMOKES = {"meta": "M-L4-smoke", "pyra": "P-L4-smoke", "moh": "H-L4-smoke"}


class GateError(RuntimeError):
    pass


@dataclass
class Session:
    root: Path
    data_root: Path
    out: Path
    runs_csv: Path
    cfg: dict
    experiments: dict
    device: str
    gpu: str = ""
    commit: str = ""
    batch: int = 64
    num_workers: int = 2
    grad_checkpoint: bool = False
    require_g1: bool = True
    require_g2: bool = True
    g2_timing_res: tuple = (224,)
    model_name: str = MODEL_NAME
    pretrained: bool = True
    log: object = print


def parse_run(run_id, experiments, seed):
    base, subset = run_id, None
    for s in SUBSETS:
        if run_id.endswith(f"-{s}"):
            base, subset = run_id[:-len(s) - 1], s
    if base.startswith("B1-s") and base[4:].isdigit():
        return {"run_id": run_id, "exp_id": "B1", "exp": {"mixer": "none"}, "seed": int(base[4:]), "subset": subset}
    for tier in ("tier_a", "tier_a_plus"):
        if base in experiments.get(tier, {}):
            return {"run_id": run_id, "exp_id": base, "exp": experiments[tier][base], "seed": seed, "subset": subset}
    raise ValueError(f"unknown run {run_id!r}: not B1-s<seed> or a tier_a / tier_a_plus id")


def parse_step(step, experiments, seed):
    kind, _, arg = step.partition(":")
    if step == "pytest":
        return {"kind": "pytest"}
    if kind == "timing":
        res = int(arg)
        if res not in experiments["tier_c_timing"]["resolutions"]:
            raise ValueError(f"{step}: {res} px is not a tier_c_timing resolution")
        return {"kind": "timing", "res": res}
    if kind == "probe":
        return {"kind": "probe", **parse_run(arg, experiments, seed)}
    return {"kind": "run", **parse_run(step, experiments, seed)}


def validate_queue(queue, experiments, seed):
    """Parses every step before any GPU work, so a typo fails at once."""
    if len(set(queue)) != len(queue):
        raise ValueError("queue has duplicate steps")
    return [parse_step(step, experiments, seed) for step in queue]


def _finite(x):
    try:
        return math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def _smoke_problems(run_id, s, logged):
    row = logged.get(run_id)
    if row is None:
        return [f"{run_id} has not finished"]
    cfg_path = s.out / "configs" / f"{run_id}.yaml"
    if not cfg_path.exists():
        return [f"{run_id}: {cfg_path} missing"]
    cfg = yaml.safe_load(cfg_path.read_text())
    problems = []
    values = [row["val_2afc"]] + [v for h in cfg["history"] for k, v in h.items() if k != "head_usage" and k != "epoch"]
    heal_hist = cfg.get("heal_history") or []
    values += [v for h in heal_hist for k, v in h.items() if k != "epoch"]
    if not all(_finite(v) for v in values):
        problems.append(f"{run_id}: non-finite loss or val 2AFC")
    if not heal_hist:
        problems.append(f"{run_id}: no healing history")
    elif not heal_hist[-1]["loss"] < heal_hist[0]["first_loss"]:
        problems.append(f"{run_id}: healing loss did not fall ({heal_hist[0]['first_loss']:.4f} -> "
                        f"{heal_hist[-1]['loss']:.4f})")
    return problems


def _pytest_record(s):
    return s.out / "env" / f"pytest-{s.commit}.txt"


def _timing_file(s, res):
    return s.out / "timing" / f"t4-tierc-{res}.csv"


def _timing_problems(s, res):
    path = _timing_file(s, res)
    if not path.exists():
        return [f"no Tier C timing table at {res} px ({path.name})"]
    with open(path, newline="") as f:
        seen = {r["config"] for r in csv.DictReader(f) if int(r["res"]) == res}
    missing = set(s.experiments["tier_c_timing"]["configs"]) - seen
    return [f"{path.name} lacks {sorted(missing)}"] if missing else []


def g2_status(s):
    """PLAN.md G2 as {"shared": problems, mixer: problems}; a mixer passes when both lists are empty."""
    shared = []
    rec = _pytest_record(s)
    if not (rec.exists() and rec.read_text().startswith("passed")):
        shared.append(f"unit tests have not passed at commit {s.commit or '?'}")
    for res in s.g2_timing_res:
        shared += _timing_problems(s, res)
    logged = logged_runs(s.runs_csv)
    return {"shared": shared, **{m: _smoke_problems(rid, s, logged) for m, rid in G2_SMOKES.items()}}


def check_gates(spec, s):
    """True if the run may start; False if G2 failed for its mechanism only (PLAN.md: run the rest)."""
    if spec["exp_id"] != "B1" and s.require_g1:
        ok, scores = g1_status(s.runs_csv)
        if not ok:
            raise GateError(f"G1 has not passed: {scores}")
    if spec["subset"] is not None or not s.require_g2:
        return True
    status = g2_status(s)
    if status["shared"]:
        raise GateError(f"{spec['run_id']} waits for G2: " + "; ".join(status["shared"]))
    mixer = spec["exp"]["mixer"]
    if mixer != "none" and status[mixer]:
        s.log(f"SKIPPED {spec['run_id']}: G2 failed for {mixer}: " + "; ".join(status[mixer]))
        return False
    return True


def _rows(spec, s, split):
    ids = s.root / "data" / "splits" / f"{spec['subset']}_{split}.csv" if spec["subset"] else None
    return load_triplets(s.data_root / "data.csv", split, ids)


def _mixer_cfg(spec, s):
    exp = spec["exp"]
    return {**s.cfg["mixers"].get(exp["mixer"], {}), **{k: exp[k] for k in ("top_k",) if k in exp}}


def _train_cfg(spec, s):
    cfg = {**s.cfg["train"], "grad_checkpoint": s.grad_checkpoint}
    if spec["exp_id"] != "B1":
        cfg["load_balance_weight"] = s.cfg["mixers"]["moh"]["load_balance_weight"]
    return cfg


def _run_dir(spec, s):
    return s.out / "runs" / spec["run_id"]


def _stage_b_dir(spec, s):
    return _run_dir(spec, s) if spec["exp_id"] == "B1" else _run_dir(spec, s) / "stage_b"


def _load(s):
    return load_dino(s.pretrained, s.model_name)


def build_model(spec, s, heal_images=None):
    """Stage B model for a run; healed first when heal_images is given. Returns (model, heal history)."""
    exp, train_cfg = spec["exp"], _train_cfg(spec, s)
    if spec["exp_id"] == "B1":
        return build_b1(train_cfg, spec["seed"], s.pretrained, s.model_name), None
    history = None
    if heal_images is not None:
        teacher = _load(s)
        student = build_student(teacher, exp["mixer"], exp.get("blocks"), _mixer_cfg(spec, s))
        s.log(f"{spec['run_id']}: healing on {len(heal_images)} train images")
        history = heal(student, teacher, heal_images, _run_dir(spec, s) / "heal", s.cfg["heal"], spec["seed"],
                       s.device, num_workers=s.num_workers, log=s.log)
        del teacher
        _free(s)
    else:
        student = replace_mixers(_load(s), exp["mixer"], exp.get("blocks"), _mixer_cfg(spec, s))
    return build_stage_b(student, train_cfg, spec["seed"], unfreeze=exp.get("unfreeze_blocks", ())), history


def load_finished(spec, s):
    """The selected (best val) model of a finished run, rebuilt from its Stage B best.pt."""
    model, _ = build_model(spec, s)
    load_checkpoint(_stage_b_dir(spec, s) / "best.pt", model)
    return model.to(s.device).eval()


def _free(s):
    gc.collect()
    if s.device == "cuda":
        torch.cuda.empty_cache()


def _stage_b(spec, s, model, train_cfg, train_ds, val_dl):
    """Stage B; on CUDA OOM it resumes from the epoch checkpoint with gradient checkpointing (same step, slower)."""
    def go(cfg):
        return train_stage_b(model, train_ds, val_dl, _stage_b_dir(spec, s), cfg, spec["seed"], s.device,
                             num_workers=s.num_workers, log=s.log)
    try:
        return go(train_cfg), train_cfg
    except torch.cuda.OutOfMemoryError:
        if train_cfg["grad_checkpoint"]:
            raise
    s.log(f"{spec['run_id']}: out of GPU memory, resuming with gradient checkpointing")
    model.zero_grad(set_to_none=True)
    _free(s)
    train_cfg = {**train_cfg, "grad_checkpoint": True}
    return go(train_cfg), train_cfg


def _atomic_write(path, write):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        write(f)
    os.replace(tmp, path)


def score_test_once(spec, s, model):
    """Full test 2AFC with embeddings saved; cached in runs/<id>/test.json so a model is never re-tested."""
    path = _run_dir(spec, s) / "test.json"
    if path.exists():
        s.log(f"{spec['run_id']}: test already scored, using {path.name}")
        return json.loads(path.read_text())
    ds = TripletDataset(s.data_root, load_triplets(s.data_root / "data.csv", "test"))
    model.eval()
    res = score_2afc(lambda x: embed(vit_of(model), x), DataLoader(ds, batch_size=s.batch, num_workers=s.num_workers),
                     s.device, keep_embeddings=True)
    test = summarise(res, ds.is_imagenet)
    save_embeddings(s.out / "embeddings" / f"{spec['run_id']}_test", res)
    _atomic_write(path, lambda f: f.write(json.dumps(test).encode()))
    return test


def probe_path(spec, s):
    return s.out / "features" / f"{spec['run_id']}_probe.npy"


def save_probe(spec, s, model):
    """(1000, blocks, 2, D) fp16 CLS and mean-patch features per block, rows in data/splits/probe.csv order."""
    path = probe_path(spec, s)
    if path.exists():
        return
    with open(s.root / "data" / "splits" / "probe.csv", newline="") as f:
        paths = [r["path"] for r in csv.DictReader(f)]
    dl = DataLoader(ImageDataset(s.data_root, paths), batch_size=s.batch, num_workers=s.num_workers)
    model.eval()
    feats = probe_features(lambda x: block_features(vit_of(model), x), dl, s.device)
    _atomic_write(path, lambda f: np.save(f, feats))


def run(spec, s):
    """Heal, Stage B, config, test + embeddings + probe features (full data only), then exactly one runs.csv row."""
    run_id, exp, subset = spec["run_id"], spec["exp"], spec["subset"]
    if run_id in logged_runs(s.runs_csv):
        s.log(f"{run_id}: already in {s.runs_csv.name}, skipped")
        return None
    if not check_gates(spec, s):
        return None
    rows = {split: _rows(spec, s, split) for split in ("train", "val")}
    s.log(f"{run_id}: {exp} {({k: len(v) for k, v in rows.items()})}")
    heal_images = ImageDataset(s.data_root, train_images(rows["train"])) if exp.get("heal") else None
    model, heal_history = build_model(spec, s, heal_images)
    train_cfg = _train_cfg(spec, s)
    val_dl = DataLoader(TripletDataset(s.data_root, rows["val"]), batch_size=s.batch, num_workers=s.num_workers)
    summary, train_cfg = _stage_b(spec, s, model, train_cfg, TripletDataset(s.data_root, rows["train"]), val_dl)
    s.log(f"{run_id}: best val {summary['best_val']:.4f} at epoch {summary['best_epoch']}, "
          f"{summary['min_per_epoch']:.1f} min/epoch")

    run_cfg = {"run_id": run_id, "experiment": spec["exp_id"], "mixer": exp["mixer"], "blocks": exp.get("blocks"),
               "unfreeze_blocks": exp.get("unfreeze_blocks"),
               "mixer_cfg": _mixer_cfg(spec, s) if exp["mixer"] != "none" else None, "seed": spec["seed"],
               "subset": subset or "full", "backbone": s.cfg["backbone"],
               "heal_cfg": s.cfg["heal"] if exp.get("heal") else None, "heal_history": heal_history,
               "train": train_cfg, "epochs": len(summary["history"]) - 1, "best_epoch": summary["best_epoch"],
               "best_val": summary["best_val"], "gpu": s.gpu, "commit": s.commit, "history": summary["history"]}
    _atomic_write(s.out / "configs" / f"{run_id}.yaml",
                  lambda f: f.write(yaml.safe_dump(run_cfg, sort_keys=False).encode()))

    test = None
    if subset is None:
        test = score_test_once(spec, s, model)
        s.log(f"{run_id}: test {test}")
        save_probe(spec, s, model)
    stage = "B" if spec["exp_id"] == "B1" else ("A+B" if exp.get("heal") else "B")
    append_run(s.runs_csv, run_id=run_id, stage=stage, seed=spec["seed"], epochs=run_cfg["epochs"],
               val_2afc=summary["best_val"], test_2afc=test and test["all"],
               test_2afc_imagenet=test and test["imagenet"], test_2afc_no_imagenet=test and test["no_imagenet"],
               gpu=s.gpu, min_per_epoch=summary["min_per_epoch"], commit=s.commit,
               date=datetime.date.today().isoformat())
    s.log(f"{run_id}: logged in {s.runs_csv}")
    return summary


def probe_step(spec, s):
    """Probe features of an earlier, logged run; a missing checkpoint is reported, not fatal."""
    if probe_path(spec, s).exists():
        s.log(f"{spec['run_id']}: probe features exist, skipped")
        return
    if spec["run_id"] not in logged_runs(s.runs_csv):
        raise RuntimeError(f"probe:{spec['run_id']} needs a finished, logged run")
    best = _stage_b_dir(spec, s) / "best.pt"
    if not best.exists():
        s.log(f"WARNING probe:{spec['run_id']}: {best} not found, no features written")
        return
    save_probe(spec, s, load_finished(spec, s))
    s.log(f"{spec['run_id']}: wrote {probe_path(spec, s)}")


def _stream(cmd, s):
    """Runs cmd in the repo, echoing its output line by line (Colab shows no child output otherwise)."""
    lines = []
    with subprocess.Popen(cmd, cwd=s.root, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as p:
        for line in p.stdout:
            lines.append(line.rstrip())
            s.log(lines[-1])
    return p.returncode, "\n".join(lines)


def pytest_step(s):
    rec = _pytest_record(s)
    if rec.exists() and rec.read_text().startswith("passed"):
        s.log(f"unit tests already passed at {s.commit}")
        return
    code, out = _stream([sys.executable, "-u", "-m", "pytest", "-q", "tests"], s)
    _atomic_write(rec, lambda f: f.write(f"{'failed' if code else 'passed'}\n{out[-6000:]}\n".encode()))
    if code:
        raise RuntimeError(f"unit tests failed, see {rec}")


def timing_step(res, s):
    """Tier C sweep at one resolution in a fresh process; written to a .partial file, renamed when complete."""
    final = _timing_file(s, res)
    if final.exists():
        s.log(f"{final.name} exists, skipped")
        return
    if s.device != "cuda" or "T4" not in s.gpu:
        raise RuntimeError(f"timing:{res} needs a T4 (SPEC §8.2), this session has {s.gpu or s.device}")
    partial = final.with_name(final.name + ".partial")
    partial.parent.mkdir(parents=True, exist_ok=True)
    _free(s)
    code, _ = _stream([sys.executable, "-u", str(s.root / "scripts" / "time_models.py"), "--device", "cuda",
                       "--tier-c", "--res", str(res), "--out", str(partial)], s)
    if code:
        raise RuntimeError(f"timing:{res} failed; {partial.name} is incomplete and will be redone")
    os.replace(partial, final)
    s.log(f"wrote {final}")


def run_queue(queue, s):
    specs = validate_queue(queue, s.experiments, s.cfg["seed"])
    for step, spec in zip(queue, specs):
        s.log(f"=== {step}")
        if spec["kind"] == "run":
            run(spec, s)
        elif spec["kind"] == "probe":
            probe_step(spec, s)
        elif spec["kind"] == "pytest":
            pytest_step(s)
        else:
            timing_step(spec["res"], s)
        _free(s)
