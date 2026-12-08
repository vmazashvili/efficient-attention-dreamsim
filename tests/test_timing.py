import pytest
import timm
import torch

from effsim.backbone import embed
from effsim.timing import count_gflops, env_info, sdpa_op, time_cpu, time_gpu


def tiny():
    return timm.create_model("vit_tiny_patch16_224", pretrained=False).eval()


def test_count_gflops_linear():
    lin = torch.nn.Linear(100, 50)
    assert count_gflops(lin, torch.randn(8, 100)) == pytest.approx(2 * 100 * 50 / 1e9)


def test_time_cpu_restores_threads():
    m = tiny()
    before = torch.get_num_threads()
    t = time_cpu(lambda x: embed(m, x), torch.randn(1, 3, 224, 224), warmup=1, iters=4)
    assert t["median_ms"] > 0 and t["iqr_ms"] >= 0
    assert torch.get_num_threads() == before


def test_env_info_and_sdpa_op():
    m = tiny()
    info = env_info(m, "cpu")
    assert set(info) == {"device", "on_ac", "torch", "timm", "fused_attn"} and info["device"]
    assert "scaled_dot_product" in sdpa_op(lambda x: embed(m, x), torch.randn(1, 3, 224, 224))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_time_gpu():
    m = tiny().cuda()
    t = time_gpu(lambda x: embed(m, x), torch.randn(2, 3, 224, 224), "fp16", warmup=2, iters=5)
    assert t["median_ms"] > 0 and t["peak_mem_mb"] > 0


def _time_models():
    import sys

    from conftest import ROOT

    sys.path.insert(0, str(ROOT / "scripts"))
    import time_models

    return time_models


@pytest.mark.parametrize("config", ["none", "M-L4", "M-A12", "P-L4", "P-A12", "H-L4", "H-A12", "H75-L4"])
def test_flops_match_flop_model_at_224(config):
    tm = _time_models()
    base, experiments = tm.load_cfg()
    model = tm.build(config, 224, base, experiments)
    gflops = count_gflops(lambda x: embed(model, x), torch.randn(1, 3, 224, 224))
    assert gflops == pytest.approx(tm.expected_gflops(config, 224, base, experiments), rel=0.02)


def test_build_interpolates_position_embedding():
    tm = _time_models()
    base, experiments = tm.load_cfg()
    model = tm.build("P-L4", 448, base, experiments)
    assert model.pos_embed.shape == (1, 28 * 28 + 1, 768) and tuple(model.patch_embed.grid_size) == (28, 28)
    with torch.inference_mode():
        assert embed(model, torch.randn(1, 3, 448, 448)).shape == (1, 768)
    assert set(experiments["tier_c_timing"]["configs"]) <= {"none"} | set(experiments["tier_a"])


def test_sdpa_op_reports_none_without_attention():
    from effsim.backbone import replace_mixers

    m = replace_mixers(timm.create_model("vit_tiny_patch16_224", pretrained=False, num_heads=12).eval(), "meta", "all")
    assert sdpa_op(lambda x: embed(m, x), torch.randn(1, 3, 224, 224)) == "none"
    assert env_info(m, "cpu")["fused_attn"] is None
