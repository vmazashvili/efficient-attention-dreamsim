import copy

import pytest
import timm
import torch
from peft import LoraConfig, get_peft_model

from effsim.backbone import MODEL_NAME, embed, load_dino, replace_mixers, replaced_blocks
from effsim.mixers import MetaMixer, MoHMixer, PyraMixer, balance_loss, head_usage

CFG = {"meta": {"pool_size": 3}, "pyra": {"reduction": 2},
       "moh": {"shared_heads": 2, "routed_heads": 10, "top_k": 4}}


@pytest.fixture(scope="module")
def vit():
    torch.manual_seed(0)
    return load_dino(pretrained=False)


def tokens(n=197, b=2, seed=1):
    return torch.randn(b, n, 768, generator=torch.Generator().manual_seed(seed))


def replaced(vit, mechanism, blocks, **override):
    return replace_mixers(copy.deepcopy(vit), mechanism, blocks, {**CFG[mechanism], **override})


@torch.no_grad()
def test_pyra_r1_equals_timm_attention(vit):
    x = tokens()
    v = replaced(vit, "pyra", [5], reduction=1)
    assert isinstance(v.blocks[4].attn, PyraMixer) and v.blocks[4].attn.sr is None
    assert torch.allclose(v.blocks[4].attn(x), vit.blocks[4].attn(x), atol=1e-5)
    img = torch.randn(1, 3, 224, 224)
    assert torch.allclose(embed(replaced(vit, "pyra", "all", reduction=1), img), embed(vit, img), atol=1e-5)


@torch.no_grad()
def test_pyra_r2_init_is_window_mean_with_norm1_affine(vit):
    v = replaced(vit, "pyra", [5])
    m, blk = v.blocks[4].attn, vit.blocks[4]
    patches = tokens()[:, 1:]
    grid = patches.transpose(1, 2).reshape(2, 768, 14, 14)
    window_mean = torch.nn.functional.avg_pool2d(grid, 2).flatten(2).transpose(1, 2)
    assert torch.allclose(m.sr(grid).flatten(2).transpose(1, 2), window_mean, atol=1e-5)
    assert torch.equal(m.sr_norm.weight, blk.norm1.weight) and torch.equal(m.sr_norm.bias, blk.norm1.bias)
    assert m.sr_norm.eps == blk.norm1.eps


@torch.no_grad()
def test_moh_all_heads_equals_timm_attention(vit):
    x = tokens()
    v = replaced(vit, "moh", [5], top_k=10)
    m = v.blocks[4].attn
    assert all(torch.count_nonzero(r.weight) == 0 for r in (m.ws, m.wr, m.wh))
    assert torch.equal(m.gates(x)[0], torch.ones(2, 197, 12))
    assert torch.allclose(m(x), vit.blocks[4].attn(x), atol=1e-5)
    img = torch.randn(1, 3, 224, 224)
    assert torch.allclose(embed(replaced(vit, "moh", "all", top_k=10), img), embed(vit, img), atol=1e-5)


@torch.no_grad()
def test_moh_top4_starts_with_six_heads_at_weight_one(vit):
    g = replaced(vit, "moh", [5]).blocks[4].attn.gates(tokens())[0]
    assert torch.equal((g > 0).sum(-1), torch.full((2, 197), 6))
    assert torch.equal(g[g > 0], torch.ones(2 * 197 * 6)) and torch.equal(g[..., :2], torch.ones(2, 197, 2))


def test_moh_balance_loss_and_router_gradient(vit):
    v = replaced(vit, "moh", [11, 12])
    v.train()
    embed(v, torch.randn(2, 3, 224, 224))
    lb = balance_loss(v)
    # zero routers: P_i = 1/10 for every routed head and sum_i f_i = k, so L_b = k / 10
    assert lb.item() == pytest.approx(0.4, abs=1e-6)
    lb.backward()
    assert v.blocks[11].attn.wr.weight.grad.abs().sum() > 0
    usage = head_usage(v)
    assert len(usage) == 2 and all(u.shape == (10,) and u.sum().item() == pytest.approx(4) for u in usage.values())


@torch.no_grad()
def test_moh_gates_are_fp32_for_half_inputs():
    torch.manual_seed(0)
    m = MoHMixer(48, 12).half()
    for r in (m.ws, m.wr, m.wh):
        r.weight.normal_()
    x = torch.randn(2, 17, 48).half()
    g, _, _ = m.gates(x)
    assert g.dtype == torch.float32 and torch.isfinite(g).all()
    assert m(x).dtype == torch.float16


def test_moh_rejects_bad_head_split(vit):
    with pytest.raises(ValueError):
        replaced(vit, "moh", [1], shared_heads=2, routed_heads=9)


@torch.no_grad()
def test_meta_cls_sees_patches_and_has_no_parameters(vit):
    v = replaced(vit, "meta", [12])
    m = v.blocks[11].attn
    assert isinstance(m, MetaMixer) and sum(p.numel() for p in m.parameters()) == 0
    x = tokens(b=1)
    y = x.clone()
    y[0, 1 + 7 * 14 + 7] += 1.0  # patch (7, 7)
    a, b = m(x), m(y)
    assert not torch.allclose(a[0, 0], b[0, 0])
    assert torch.equal(a[0, 1], b[0, 1])  # patch (0, 0) is outside the 3x3 window
    assert torch.allclose(a[0, 0], x[0, 1:].mean(0) - x[0, 0], atol=1e-6)


@pytest.mark.parametrize("mechanism", ["meta", "pyra", "moh"])
@pytest.mark.parametrize("res", [224, 448])
@torch.no_grad()
def test_shapes(mechanism, res):
    torch.manual_seed(0)
    v = replace_mixers(timm.create_model(MODEL_NAME, pretrained=False, img_size=res).eval(), mechanism, [1, 12],
                       CFG[mechanism])
    n = (res // 16) ** 2 + 1
    assert v.blocks[0].attn(tokens(n, b=1)).shape == (1, n, 768)
    assert embed(v, torch.randn(1, 3, res, res)).shape == (1, 768)
    assert replaced_blocks(v) == [0, 11]


def test_pyra_rejects_r2_on_21x21_grid():
    torch.manual_seed(0)
    v336 = timm.create_model(MODEL_NAME, pretrained=False, img_size=336).eval()
    with pytest.raises(ValueError, match="divide"):
        replace_mixers(v336, "pyra", [1], CFG["pyra"])
    m = PyraMixer(768, 12, reduction=2)
    with pytest.raises(ValueError, match="divide"):
        m(tokens(21 * 21 + 1, b=1))


def test_replace_validates_blocks(vit):
    for bad in ([0], [13], [3, 3]):
        with pytest.raises(ValueError):
            replaced(vit, "meta", bad)


@pytest.mark.parametrize("mechanism", ["meta", "pyra", "moh"])
def test_lora_skips_replaced_blocks(vit, mechanism):
    v = replaced(vit, mechanism, [9, 10, 11, 12])
    assert not any(name.endswith("qkv") for name, _ in v.blocks[8].named_modules())
    model = get_peft_model(v, LoraConfig(r=4, lora_alpha=8, target_modules=["qkv"]))
    lora_blocks = {int(name.split("blocks.")[1].split(".")[0]) for name, _ in model.named_modules()
                   if "lora_" in name}
    assert lora_blocks == set(range(8))
