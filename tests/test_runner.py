import csv
import json
import math
import sys

import numpy as np
import pytest
import torch
import yaml
from PIL import Image

from effsim import runner
from effsim.backbone import block_features, embed, load_dino
from effsim.evaluate import append_run, logged_runs
from effsim.runner import GateError, Session, check_gates, g2_status, parse_step, run_queue, validate_queue

from conftest import ROOT

BASE = yaml.safe_load(open(ROOT / "configs" / "base.yaml"))
EXPERIMENTS = yaml.safe_load(open(ROOT / "configs" / "experiments.yaml"))
HEADER = (ROOT / "results" / "runs.csv").read_text().splitlines()[0]
G1_ROWS = [dict(run_id="B0", test_2afc=0.9013), dict(run_id="B-rel", test_2afc=0.9479),
           dict(run_id="B1-s1234", test_2afc=0.9463)]
RUNS_MD_QUEUE = ["M-L4-smoke", "P-L4-smoke", "H-L4-smoke", "pytest", "probe:B1-s1234", "timing:224",
                 "M-L4", "M-A12", "P-L4", "P-A12", "H-L4", "H-A12", "C1", "M-L4-nh", "M-F4"]


def test_runs_md_queue_is_valid():
    specs = validate_queue(RUNS_MD_QUEUE, EXPERIMENTS, 1234)
    runs = {s["run_id"]: s for s in specs if s["kind"] == "run"}
    assert runs["M-L4-smoke"]["subset"] == "smoke" and runs["M-L4-smoke"]["exp_id"] == "M-L4"
    assert runs["M-L4-nh"]["exp"]["heal"] is False and runs["C1"]["exp"]["mixer"] == "none"
    assert set(EXPERIMENTS["tier_a"]) | set(EXPERIMENTS["tier_a_plus"]) <= set(runs)
    assert parse_step("probe:B1-s1234", EXPERIMENTS, 1234)["seed"] == 1234


@pytest.mark.parametrize("bad", [["M-L5"], ["timing:336"], ["probe:X"], ["M-L4", "M-L4"]])
def test_queue_rejects_bad_steps(bad):
    with pytest.raises(ValueError):
        validate_queue(bad, EXPERIMENTS, 1234)


@torch.no_grad()
def test_block_features_match_embed():
    model = load_dino(pretrained=False)
    x = torch.randn(2, 3, 224, 224)
    f = block_features(model, x)
    assert f.shape == (2, 12, 2, 768)
    assert torch.allclose(f[:, -1, 0], embed(model, x)) and torch.allclose(f[:, :, 0], embed(model, x, all_blocks=True))


def test_append_run_only_appends(tmp_path):
    p = tmp_path / "runs.csv"
    p.write_text(HEADER + "\nB0,zero-shot,,0,0.9,0.9,,,T4,,abc,2026-12-09")  # no trailing newline
    before = p.read_bytes()
    append_run(p, run_id="M-L4", stage="A+B", val_2afc=0.93)
    assert p.read_bytes().startswith(before)
    rows = list(csv.DictReader(open(p)))
    assert [r["run_id"] for r in rows] == ["B0", "M-L4"] and rows[1]["val_2afc"] == "0.93"


def _png(path, rng):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rng.integers(0, 256, (224, 224, 3), dtype=np.uint8)).save(path)


@pytest.fixture
def session(tmp_path):
    """A repo root with split files, a data root with data.csv and random 224 px images, Drive output, ViT-Tiny."""
    rng = np.random.default_rng(0)
    root, data, out = tmp_path / "repo", tmp_path / "nights224", tmp_path / "drive"
    rows = []
    for split, n in (("train", 6), ("val", 4), ("test", 4)):
        for _ in range(n):
            i = len(rows)
            paths = {c: f"{split}/{i}_{c}.png" for c in ("ref", "left", "right")}
            for p in paths.values():
                _png(data / p, rng)
            rows.append({"id": i, "left_vote": i % 2, "right_vote": 1 - i % 2, "votes": 6,
                         "ref_path": paths["ref"], "left_path": paths["left"], "right_path": paths["right"],
                         "split": split, "is_imagenet": "TRUE" if i % 2 else "FALSE", "prompt": "p"})
    with open(data / "data.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    splits = root / "data" / "splits"
    splits.mkdir(parents=True)
    for split, ids in (("train", [0, 1, 2, 3]), ("val", [6, 7])):
        (splits / f"smoke_{split}.csv").write_text("id\n" + "".join(f"{i}\n" for i in ids))
    (splits / "probe.csv").write_text("path\n" + "".join(f"{r['ref_path']}\n" for r in rows if r["split"] == "test"))
    out.mkdir()
    runs_csv = out / "runs.csv"
    runs_csv.write_text(HEADER + "\n")
    for row in G1_ROWS:
        append_run(runs_csv, **row)
    cfg = {**BASE, "train": {**BASE["train"], "epochs": 1, "batch_size": 4},
           "heal": {**BASE["heal"], "epochs": 1, "batch_size": 4}}
    return Session(root=root, data_root=data, out=out, runs_csv=runs_csv, cfg=cfg, experiments=EXPERIMENTS,
                   device="cpu", gpu="cpu", commit="abc1234", batch=4, num_workers=0, require_g2=False,
                   model_name="vit_tiny_patch16_224", pretrained=False, log=lambda *_: None)


def test_queue_runs_once_and_logs_once(session):
    run_queue(["M-L4-smoke", "M-L4"], session)
    logged = logged_runs(session.runs_csv)
    smoke, full = logged["M-L4-smoke"], logged["M-L4"]
    assert smoke["stage"] == "A+B" and smoke["test_2afc"] == "" and 0 <= float(smoke["val_2afc"]) <= 1
    assert 0 <= float(full["test_2afc"]) <= 1 and full["commit"] == "abc1234"
    out = session.out
    assert not (out / "runs" / "M-L4-smoke" / "test.json").exists()
    assert json.loads((out / "runs" / "M-L4" / "test.json").read_text())["n"] == 4
    assert np.load(out / "embeddings" / "M-L4_test.npy").shape == (4, 3, 192)
    assert np.load(out / "features" / "M-L4_probe.npy").shape == (4, 12, 2, 192)
    cfg = yaml.safe_load((out / "configs" / "M-L4.yaml").read_text())
    assert cfg["heal_history"][0]["epoch"] == 1 and cfg["blocks"] == [9, 10, 11, 12]
    assert all((out / "runs" / "M-L4" / stage / "best.pt").exists() for stage in ("heal", "stage_b"))

    before = session.runs_csv.read_bytes()
    run_queue(["M-L4-smoke", "M-L4"], session)
    assert session.runs_csv.read_bytes() == before


def test_crash_before_logging_reuses_the_test_score(session, monkeypatch):
    real_append = runner.append_run

    def crash(*a, **k):
        raise RuntimeError("VM gone")

    monkeypatch.setattr(runner, "append_run", crash)
    with pytest.raises(RuntimeError, match="VM gone"):
        run_queue(["M-L4-nh"], session)
    first = json.loads((session.out / "runs" / "M-L4-nh" / "test.json").read_text())

    monkeypatch.setattr(runner, "append_run", real_append)
    monkeypatch.setattr(runner, "score_2afc", lambda *a, **k: pytest.fail("test split scored twice"))
    run_queue(["M-L4-nh"], session)
    assert float(logged_runs(session.runs_csv)["M-L4-nh"]["test_2afc"]) == pytest.approx(first["all"])


def test_g1_blocks_mechanism_runs(session):
    session.runs_csv.write_text(HEADER + "\n")
    with pytest.raises(GateError, match="G1"):
        run_queue(["M-L4-smoke"], session)


def _fake_smoke(s, run_id, heal_loss=(1.0, 0.5), val=0.8):
    append_run(s.runs_csv, run_id=run_id, stage="A+B", val_2afc=val)
    cfg = {"history": [{"epoch": 0, "val_2afc": val}, {"epoch": 1, "train_loss": 0.04, "minutes": 0.1,
                                                        "val_2afc": val, "head_usage": {"x": [0.4] * 10}}],
           "heal_history": [{"epoch": 1, "minutes": 0.1, "first_loss": heal_loss[0], "loss": heal_loss[1],
                             "mse": 0.3, "cos": 0.1}]}
    (s.out / "configs").mkdir(exist_ok=True)
    (s.out / "configs" / f"{run_id}.yaml").write_text(yaml.safe_dump(cfg))


def _fake_timing(s, res, configs):
    (s.out / "timing").mkdir(exist_ok=True)
    with open(s.out / "timing" / f"t4-tierc-{res}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["config", "res"])
        w.writeheader()
        w.writerows({"config": c, "res": res} for c in configs)


def test_g2_gate(session):
    session.require_g2 = True
    specs = {s["run_id"]: s for s in validate_queue(["M-L4", "P-L4", "H-L4", "C1", "M-L4-smoke"], EXPERIMENTS, 1234)}
    with pytest.raises(GateError, match="unit tests"):
        check_gates(specs["M-L4"], session)
    assert check_gates(specs["M-L4-smoke"], session)

    (session.out / "env").mkdir()
    (session.out / "env" / "pytest-abc1234.txt").write_text("passed\n")
    _fake_timing(session, 224, EXPERIMENTS["tier_c_timing"]["configs"][:-1])
    with pytest.raises(GateError, match="lacks"):
        check_gates(specs["C1"], session)
    _fake_timing(session, 224, EXPERIMENTS["tier_c_timing"]["configs"])

    _fake_smoke(session, "M-L4-smoke", heal_loss=(1.0, 1.2))
    _fake_smoke(session, "P-L4-smoke")
    _fake_smoke(session, "H-L4-smoke", val=math.nan)
    status = g2_status(session)
    assert status["shared"] == [] and status["pyra"] == []
    assert "did not fall" in status["meta"][0] and "non-finite" in status["moh"][0]
    assert [check_gates(specs[r], session) for r in ("M-L4", "P-L4", "H-L4", "C1")] == [False, True, False, True]


def test_probe_of_logged_run_without_checkpoint_warns(session):
    logs = []
    session.log = logs.append
    run_queue(["probe:B1-s1234"], session)
    assert any(m.startswith("WARNING probe:B1-s1234") for m in logs)
    assert not (session.out / "features").exists()


def test_stage_b_oom_resumes_with_grad_checkpointing(session, monkeypatch):
    calls = []

    def fake(model, train_ds, val_dl, ckpt_dir, cfg, *a, **k):
        calls.append(cfg["grad_checkpoint"])
        if not cfg["grad_checkpoint"]:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory")
        return {"best_val": 0.5, "best_epoch": 0, "history": [{"epoch": 0, "val_2afc": 0.5}], "min_per_epoch": 0.0}

    monkeypatch.setattr(runner, "train_stage_b", fake)
    run_queue(["C1"], session)
    assert calls == [False, True]
    assert yaml.safe_load((session.out / "configs" / "C1.yaml").read_text())["train"]["grad_checkpoint"] is True


def test_timing_step_needs_a_t4_and_renames_only_complete_tables(session, monkeypatch):
    with pytest.raises(RuntimeError, match="T4"):
        run_queue(["timing:224"], session)
    session.device, session.gpu = "cuda", "Tesla T4"
    final = session.out / "timing" / "t4-tierc-224.csv"

    def sweep(cmd, s, code=0):
        open(cmd[cmd.index("--out") + 1], "w").write("config,res\nnone,224\n")
        return code, ""

    monkeypatch.setattr(runner, "_stream", lambda cmd, s: sweep(cmd, s, code=1))
    with pytest.raises(RuntimeError, match="incomplete"):
        run_queue(["timing:224"], session)
    assert not final.exists()
    monkeypatch.setattr(runner, "_stream", sweep)
    run_queue(["timing:224"], session)
    assert final.read_text() == "config,res\nnone,224\n" and not final.with_name(final.name + ".partial").exists()


def test_stream_echoes_child_output(session):
    logs = []
    session.log = logs.append
    code, out = runner._stream([sys.executable, "-c", "print('a'); print('b')"], session)
    assert code == 0 and out == "a\nb" and logs == ["a", "b"]
