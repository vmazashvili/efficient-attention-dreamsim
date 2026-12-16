import copy

import pytest
import timm
import torch
from torch.utils.data import DataLoader, Dataset, TensorDataset

from effsim.backbone import replaced_blocks
from effsim.data import train_images
from effsim.heal import build_student, heal, heal_loss, heal_step, make_heal_optimizer
from effsim.mixers import balance_loss
from effsim.train import (build_b1, build_stage_b, load_checkpoint, make_optimizer, save_checkpoint, train_stage_b,
                          train_step, vit_of)

from conftest import Crash, crash_after_epoch_1

RES = 128  # 8x8 patch grid: Pyra R=2 divides it
MIXER_CFG = {"meta": {"pool_size": 3}, "pyra": {"reduction": 2},
             "moh": {"shared_heads": 2, "routed_heads": 10, "top_k": 4}}
HEAL_CFG = {"epochs": 2, "lr": 1e-4, "weight_decay": 0.01, "batch_size": 4, "amp": True, "load_balance_weight": 0.01}
TRAIN_CFG = {"lr": 3e-4, "replaced_block_lr": 1e-4, "betas": [0.5, 0.999], "weight_decay": 0.0, "batch_size": 4,
             "epochs": 1, "margin": 0.05, "amp": True, "load_balance_weight": 0.01,
             "lora": {"target_modules": ["qkv"], "r": 16, "alpha": 32, "dropout": 0.2}}
L4 = [9, 10, 11, 12]


def tiny(seed=0):
    torch.manual_seed(seed)  # ViT-Tiny layout with 12 heads, so MoH's 2 + 10 split applies
    return timm.create_model("vit_tiny_patch16_224", pretrained=False, num_heads=12, img_size=RES).eval()


class Images(Dataset):
    def __init__(self, n, seed=0):
        self.x = torch.randn(n, 3, RES, RES, generator=torch.Generator().manual_seed(seed))

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return self.x[i]


def triplets(n, seed=0):
    g = torch.Generator().manual_seed(seed)
    imgs = torch.randn(3, n, 3, RES, RES, generator=g)
    return TensorDataset(imgs[0], imgs[1], imgs[2], (torch.arange(n) % 2).float(), torch.arange(n))


def params_of(vit, blocks):
    return {id(p) for i in blocks for p in vit.blocks[i].parameters()}


@pytest.mark.parametrize("mechanism", ["meta", "pyra", "moh"])
def test_heal_steps_reduce_loss(mechanism):
    teacher = tiny()
    before = copy.deepcopy(teacher.state_dict())
    student = build_student(teacher, mechanism, L4, MIXER_CFG[mechanism])
    opt = make_heal_optimizer(student, HEAL_CFG)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    x = Images(4)[:]
    student.train()
    steps = [heal_step(student, teacher, x, opt, scaler, amp=False, balance_weight=0.01) for _ in range(12)]
    distill = [s["mse"] + s["cos"] for s in steps]  # the MoH balance term is bounded below by k / routed
    assert distill[0] > 0 and sum(distill[-3:]) / 3 < 0.95 * distill[0]
    assert all(torch.equal(v, teacher.state_dict()[k]) for k, v in before.items())
    for k, v in student.state_dict().items():
        if not k.startswith("blocks.") or int(k.split(".")[1]) < 8:
            assert torch.equal(v, before[k]), k


def test_heal_loss_is_zero_when_nothing_changes():
    teacher = tiny()
    student = build_student(teacher, "pyra", [5, 12], {"reduction": 1})
    with torch.no_grad():
        mse, cos = heal_loss(student, teacher, Images(2)[:])
    assert float(mse) < 1e-10 and cos.item() < 1e-6


def test_heal_trains_replaced_blocks_only():
    student = build_student(tiny(), "moh", L4, MIXER_CFG["moh"])
    opt = make_heal_optimizer(student, HEAL_CFG)
    trainable = {id(p) for p in student.parameters() if p.requires_grad}
    assert trainable == params_of(student, range(8, 12))
    assert {id(p) for g in opt.param_groups for p in g["params"]} == trainable
    assert isinstance(opt, torch.optim.AdamW) and opt.param_groups[0]["lr"] == HEAL_CFG["lr"]


def test_heal_resumes_and_reloads(tmp_path):
    ds = Images(8)
    teacher = tiny()
    quiet = dict(num_workers=0, log=lambda *_: None)
    with pytest.raises(Crash):
        heal(build_student(teacher, "pyra", L4, MIXER_CFG["pyra"]), teacher, ds, tmp_path, HEAL_CFG, 0, "cpu",
             num_workers=0, log=crash_after_epoch_1)
    h1 = torch.load(tmp_path / "last.pt", weights_only=False)["history"]
    student = build_student(teacher, "pyra", L4, MIXER_CFG["pyra"])
    h2 = heal(student, teacher, ds, tmp_path, HEAL_CFG, 0, "cpu", **quiet)
    assert [h["epoch"] for h in h1] == [1] and [h["epoch"] for h in h2] == [1, 2]
    assert h2[0] == h1[0]
    assert not (tmp_path / "last.pt").exists()
    fresh = build_student(teacher, "pyra", L4, MIXER_CFG["pyra"])
    assert heal(fresh, teacher, ds, tmp_path, HEAL_CFG, 0, "cpu", **quiet) == h2  # loaded, not healed again
    assert all(torch.equal(v, student.state_dict()[k]) for k, v in fresh.state_dict().items())


def test_heal_rejects_student_that_differs_before_first_replaced_block(tmp_path):
    teacher = tiny()
    student = build_student(teacher, "meta", L4, MIXER_CFG["meta"])
    with torch.no_grad():
        student.blocks[0].mlp.fc1.weight.add_(1.0)
    with pytest.raises(ValueError, match="differ"):
        heal(student, teacher, Images(4), tmp_path, HEAL_CFG, 0, "cpu", epochs=1, num_workers=0)


def test_heal_grad_checkpoint_matches():
    teacher = tiny()
    grads = []
    for flag in (False, True):
        student = build_student(teacher, "moh", [3, 12], MIXER_CFG["moh"])
        make_heal_optimizer(student, HEAL_CFG)
        student.train()
        mse, cos = heal_loss(student, teacher, Images(2)[:], grad_checkpoint=flag)
        (mse + cos + balance_loss(student)).backward()
        grads.append({k: p.grad.clone() for k, p in student.named_parameters() if p.requires_grad})
    assert all(torch.allclose(grads[0][k], grads[1][k], atol=1e-6) for k in grads[0])


def test_train_images_unique_and_train_only():
    rows = [{"split": "train", "ref_path": "r1", "left_path": "a", "right_path": "b"},
            {"split": "train", "ref_path": "r2", "left_path": "a", "right_path": "c"}]
    assert train_images(rows) == ["r1", "a", "b", "r2", "c"]
    with pytest.raises(ValueError):
        train_images(rows + [{"split": "val", "ref_path": "v", "left_path": "x", "right_path": "y"}])


@pytest.mark.parametrize("mechanism", ["meta", "pyra", "moh"])
def test_stage_b_param_groups_l4(mechanism):
    model = build_stage_b(build_student(tiny(), mechanism, L4, MIXER_CFG[mechanism]), TRAIN_CFG, seed=0)
    vit = vit_of(model)
    groups = {g["name"]: g for g in make_optimizer(model, TRAIN_CFG).param_groups}
    assert set(groups) == {"lora", "replaced"}
    names = {id(p): k for k, p in model.named_parameters()}
    lora = [names[id(p)] for p in groups["lora"]["params"]]
    assert lora and all("lora_" in k and ".attn.qkv." in k for k in lora)
    assert {int(k.split("blocks.")[1].split(".")[0]) for k in lora} == set(range(8))
    assert groups["lora"]["lr"] == TRAIN_CFG["lr"]
    assert {id(p) for p in groups["replaced"]["params"]} == params_of(vit, range(8, 12))
    assert groups["replaced"]["lr"] == TRAIN_CFG["replaced_block_lr"]
    trainable = {id(p) for p in model.parameters() if p.requires_grad}
    assert trainable == {id(p) for g in groups.values() for p in g["params"]}


def test_stage_b_all_blocks_replaced_has_no_lora():
    model = build_stage_b(build_student(tiny(), "meta", "all", MIXER_CFG["meta"]), TRAIN_CFG, seed=0)
    groups = {g["name"]: g for g in make_optimizer(model, TRAIN_CFG).param_groups}
    assert set(groups) == {"replaced"} and vit_of(model) is model
    assert {id(p) for p in model.parameters() if p.requires_grad} == params_of(model, range(12))


def test_c1_trains_last4_in_full_and_lora_on_qkv_elsewhere():
    model = build_stage_b(tiny(), TRAIN_CFG, seed=0, unfreeze=L4)
    trainable = {k: p for k, p in model.named_parameters() if p.requires_grad}
    lora = [k for k in trainable if "lora_" in k]
    assert lora and all(".attn.qkv." in k for k in lora)
    assert {int(k.split("blocks.")[1].split(".")[0]) for k in lora} == set(range(8))
    assert {id(p) for k, p in trainable.items() if "lora_" not in k} == params_of(vit_of(model), range(8, 12))


def test_b1_has_only_a_lora_group():
    groups = make_optimizer(build_b1(TRAIN_CFG, 0, pretrained=False, name="vit_tiny_patch16_224"),
                            TRAIN_CFG).param_groups
    assert [g["name"] for g in groups] == ["lora"]


def test_stage_b_adds_moh_balance_loss():
    batch = next(iter(DataLoader(triplets(4), batch_size=4)))
    losses = []
    for w in (0.0, 1.0):
        model = build_stage_b(build_student(tiny(), "moh", L4, MIXER_CFG["moh"]), TRAIN_CFG, seed=0)
        model.train()
        opt = make_optimizer(model, TRAIN_CFG)
        torch.manual_seed(123)
        losses.append(train_step(model, batch, opt, torch.amp.GradScaler("cuda", enabled=False), 0.05, "cpu",
                                 amp=False, balance_weight=w))
    assert losses[1] - losses[0] == pytest.approx(0.4, abs=1e-5)  # L_b = k / routed at zero routers


def test_stage_b_checkpoint_round_trip(tmp_path):
    batch = next(iter(DataLoader(triplets(4), batch_size=4)))
    model = build_stage_b(build_student(tiny(), "pyra", L4, MIXER_CFG["pyra"]), TRAIN_CFG, seed=0)
    model.train()
    opt = make_optimizer(model, TRAIN_CFG)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    train_step(model, batch, opt, scaler, 0.05, "cpu", amp=False)
    save_checkpoint(tmp_path / "last.pt", model, opt, scaler, epoch=1)

    fresh = build_stage_b(build_student(tiny(), "pyra", L4, MIXER_CFG["pyra"]), TRAIN_CFG, seed=1)
    load_checkpoint(tmp_path / "last.pt", fresh, make_optimizer(fresh, TRAIN_CFG), scaler)
    trained = dict(model.named_parameters())
    assert all(torch.equal(p, trained[k]) for k, p in fresh.named_parameters())
    assert replaced_blocks(vit_of(fresh)) == list(range(8, 12))
    with pytest.raises(ValueError, match="does not match"):
        load_checkpoint(tmp_path / "last.pt", build_b1(TRAIN_CFG, 0, pretrained=False, name="vit_tiny_patch16_224"))


def test_train_stage_b_moh_logs_head_usage(tmp_path):
    model = build_stage_b(build_student(tiny(), "moh", L4, MIXER_CFG["moh"]), TRAIN_CFG, seed=0)
    r = train_stage_b(model, triplets(8), DataLoader(triplets(4, seed=1), batch_size=4), tmp_path, TRAIN_CFG, 0,
                      "cpu", num_workers=0, log=lambda *_: None)
    last = r["history"][-1]
    assert last["epoch"] == 1 and last["balance_loss"] > 0
    assert len(last["head_usage"]) == 4
    assert all(sum(u) == pytest.approx(4, abs=1e-3) for u in last["head_usage"].values())
