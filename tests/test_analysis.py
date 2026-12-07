import csv
import sys

import numpy as np
import pytest
from scipy.stats import binom, ortho_group

from effsim.dispersion import (dispersion, effective_rank, gaussian_entropy, kl_entropy, l2_normalize, ledoit_wolf_cov,
                               linear_cka, pca)
from effsim.stats import bootstrap_ci, holm, mcnemar_exact, mcnemar_p

from conftest import ROOT

sys.path.insert(0, str(ROOT / "scripts"))
import pareto  # noqa: E402

COV = np.array([[2.0, 0.6, 0.0], [0.6, 1.0, 0.3], [0.0, 0.3, 0.5]])


def closed_form(cov):
    d = cov.shape[0]
    return 0.5 * d * (1 + np.log(2 * np.pi)) + 0.5 * np.log(np.linalg.det(cov))


def test_gaussian_entropy_closed_form():
    assert gaussian_entropy(COV) == pytest.approx(closed_form(COV), rel=1e-12)
    assert gaussian_entropy(np.eye(1)) == pytest.approx(0.5 * np.log(2 * np.pi * np.e))
    with pytest.raises(ValueError):
        gaussian_entropy(np.diag([1.0, 0.0]))


def test_entropy_estimators_on_gaussian_samples():
    z = np.random.default_rng(0).multivariate_normal(np.zeros(3), COV, size=20_000)
    h = closed_form(COV)
    assert gaussian_entropy(ledoit_wolf_cov(z)) == pytest.approx(h, abs=0.02)
    assert kl_entropy(z, k=5) == pytest.approx(h, abs=0.05)


def test_kl_entropy_scales_with_log_det():
    z = np.random.default_rng(1).standard_normal((5000, 4))
    assert kl_entropy(3 * z) - kl_entropy(z) == pytest.approx(4 * np.log(3), abs=1e-9)
    kl_entropy(np.vstack([z, z[:1]]))  # one duplicate leaves the 5th-neighbour distance non-zero
    with pytest.raises(ValueError):
        kl_entropy(np.vstack([z] + [z[:1]] * 5))


def test_effective_rank_known_spectra():
    assert effective_rank(np.eye(5)) == pytest.approx(5)
    assert effective_rank(np.diag([1.0, 1.0, 0.0, 0.0])) == pytest.approx(2)
    v = np.ones((4, 1))
    assert effective_rank(v @ v.T) == pytest.approx(1)


def test_cka_identity_orthogonal_and_scale_invariant():
    rng = np.random.default_rng(2)
    x = rng.standard_normal((300, 20))
    q = ortho_group.rvs(20, random_state=3)
    assert linear_cka(x, x) == pytest.approx(1.0)
    assert linear_cka(x, x @ q) == pytest.approx(1.0)
    assert linear_cka(x, 2.5 * x @ q + 7.0) == pytest.approx(1.0)
    y = rng.standard_normal((300, 20))
    assert linear_cka(x, y) < 0.2
    assert linear_cka(x, y) == pytest.approx(linear_cka(y, x))


def test_l2_normalize_and_pca():
    rng = np.random.default_rng(4)
    x = rng.standard_normal((200, 10)) * np.arange(1, 11)
    assert np.allclose(np.linalg.norm(l2_normalize(x), axis=1), 1)
    z = pca(x, 3)
    assert z.shape == (200, 3) and np.allclose(z.mean(0), 0)
    var = z.var(0)
    assert np.all(np.diff(var) <= 0) and np.allclose(np.cov(z, rowvar=False), np.diag(np.diag(np.cov(z, rowvar=False))))


def test_dispersion_pipeline_is_scale_free():
    emb = np.random.default_rng(5).standard_normal((600, 96))
    a, b = dispersion(emb, dim=16), dispersion(10 * emb, dim=16)
    assert a["dim"] == 16 and a["n"] == 600
    assert all(a[k] == pytest.approx(b[k]) for k in ("gaussian_entropy", "kl_entropy", "effective_rank"))


def test_mcnemar_hand_made_table():
    # A right / B wrong: 1, A wrong / B right: 9 -> p = 2 * P(X <= 1), X ~ Bin(10, 1/2) = 2 * 11 / 1024
    a = np.array([1] * 5 + [1] + [0] * 9 + [0] * 3, dtype=bool)
    b = np.array([1] * 5 + [0] + [1] * 9 + [0] * 3, dtype=bool)
    r = mcnemar_exact(a, b)
    assert (r["b"], r["c"]) == (1, 9)
    assert r["p"] == pytest.approx(22 / 1024, rel=1e-12)
    assert mcnemar_exact(b, a)["p"] == r["p"]
    assert mcnemar_p(4, 4) == 1.0 and mcnemar_p(0, 0) == 1.0
    assert mcnemar_p(0, 5) == pytest.approx(2 / 32)


def test_holm_hand_example():
    adjusted, reject = holm([0.01, 0.04, 0.03, 0.005])
    # sorted 0.005*4 = 0.02, 0.01*3 = 0.03, 0.03*2 = 0.06, 0.04*1 -> max(0.06, 0.04) = 0.06
    assert np.allclose(adjusted, [0.03, 0.06, 0.06, 0.02])
    assert reject.tolist() == [True, False, False, True]
    assert np.allclose(holm([0.2, 0.3])[0], [0.4, 0.4])  # monotone: 0.3 * 1 is raised to 0.2 * 2
    assert np.allclose(holm([0.9, 0.5])[0], [1.0, 1.0])


def test_bootstrap_ci_matches_binomial_quantiles():
    n, k = 1824, 1716
    correct = np.r_[np.ones(k), np.zeros(n - k)]
    mean, low, high = bootstrap_ci(correct, n_resamples=10_000, seed=1234)
    # resampling a 0/1 vector: the resampled count is Bin(n, k / n), so the CI is its quantiles / n
    assert mean == pytest.approx(k / n)
    assert low == pytest.approx(binom.ppf(0.025, n, k / n) / n, abs=1.5 / n)
    assert high == pytest.approx(binom.ppf(0.975, n, k / n) / n, abs=1.5 / n)
    assert bootstrap_ci(correct, seed=1234) == (mean, low, high)
    assert bootstrap_ci(np.ones(50)) == (1.0, 1.0, 1.0)


def test_pareto_front_hand_made():
    pts = [(0.946, 10.0), (0.93, 6.0), (0.92, 7.0), (0.90, 3.0), (0.946, 12.0), (0.93, 6.0), (0.95, 10.0)]
    # (0.92, 7) is dominated by (0.93, 6); (0.946, 10/12) by (0.95, 10); ties (0.93, 6) dominate neither each other
    assert pareto.pareto_front(pts) == [False, True, False, True, False, True, True]
    assert pareto.pareto_front([(0.9, 1.0)]) == [True]


def _write(path, header, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=header)
        w.writeheader()
        w.writerows(rows)


def test_pareto_cli_joins_runs_and_timing(tmp_path, capsys):
    runs, timing = tmp_path / "runs.csv", tmp_path / "timing.csv"
    run_header = ["run_id", "stage", "test_2afc"]
    _write(runs, run_header, [
        {"run_id": "B0", "test_2afc": "0.90"}, {"run_id": "B-rel", "test_2afc": "0.946"},
        {"run_id": "B1-s1234", "test_2afc": "0.94"}, {"run_id": "B1-s1235", "test_2afc": "0.95"},
        {"run_id": "M-L4", "test_2afc": "0.92"}, {"run_id": "P-L4", "test_2afc": "0.80"},
        {"run_id": "P-L4", "test_2afc": "0.944"}, {"run_id": "H-L4-smoke", "test_2afc": ""},
        {"run_id": "H-L4", "test_2afc": "0.95"}])
    t_header = ["config", "res", "precision", "batch", "median_ms", "gflops"]
    t = lambda c, ms, g, p="fp16", b=64, res=224: {"config": c, "res": res, "precision": p, "batch": b,  # noqa: E731
                                                   "median_ms": ms, "gflops": g}
    _write(timing, t_header, [t("none", 100, 35.1), t("none", 104, 35.1), t("none", 9, 35.1, "fp32", 1),
                              t("M-L4", 80, 31.0), t("P-L4", 99, 34.3), t("H-L4", 101, 35.1),
                              t("M-L4", 1, 1, res=448)])
    rows = pareto.main(["--runs", str(runs), "--timing", str(timing), "--out", str(tmp_path / "p.png"),
                        "--csv-out", str(tmp_path / "p.csv")])
    got = {r["model"]: (r["test_2afc"], r["cost"], r["pareto"]) for r in rows}
    assert set(got) == {"B0", "B1", "M-L4", "P-L4", "H-L4"}
    assert got["B1"] == (pytest.approx(0.945), 102, False)  # mean of seeds, median of start/end baseline timing
    assert got["P-L4"][0] == 0.944  # latest row wins
    assert {m for m, v in got.items() if v[2]} == {"M-L4", "P-L4", "H-L4"}
    assert (tmp_path / "p.png").stat().st_size > 0 and (tmp_path / "p.csv").exists()
    flops = pareto.main(["--runs", str(runs), "--timing", str(timing), "--cost", "gflops",
                         "--out", str(tmp_path / "f.png")])
    assert {r["model"]: r["cost"] for r in flops}["B1"] == 35.1
