"""Stage A label-free distillation from the frozen backbone (SPEC §5.3)."""

import copy
import os
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DataLoader

from effsim.backbone import load_replaced_state_dict, replace_mixers, replaced_blocks, replaced_state_dict
from effsim.mixers import balance_loss


def build_student(teacher, mechanism, blocks, mixer_cfg):
    """Frozen teacher in eval mode, and a copy of it with mixers in `blocks` (1-indexed)."""
    teacher.eval().requires_grad_(False)
    return replace_mixers(copy.deepcopy(teacher), mechanism, blocks, mixer_cfg)


def set_trainable(vit):
    """Only the replaced blocks (mixer, norms, MLP, layer scales) train; returns their parameters."""
    vit.requires_grad_(False)
    params = [p for i in replaced_blocks(vit) for p in vit.blocks[i].parameters()]
    for p in params:
        p.requires_grad_(True)
    return params


def _check_shared_prefix(student, teacher, start):
    """Everything before the first replaced block must be identical, since the student starts from there."""
    later = tuple(f"blocks.{i}." for i in range(start, len(student.blocks))) + ("norm.", "fc_norm.", "head")
    t = teacher.state_dict()
    for k, v in student.state_dict().items():
        if not k.startswith(later) and not torch.equal(v, t[k]):
            raise ValueError(f"student and teacher differ at {k}, before the first replaced block")


def _tokens(vit, x):
    return vit.norm_pre(vit.patch_drop(vit._pos_embed(vit.patch_embed(x))))


@torch.no_grad()
def teacher_states(teacher, x, start, keep):
    """Input to block `start`, outputs of blocks in `keep`, and the final CLS (block-12 output, pre-norm)."""
    h = _tokens(teacher, x)
    states = {}
    for i, blk in enumerate(teacher.blocks):
        if i == start:
            states["input"] = h
        h = blk(h)
        if i in keep:
            states[i] = h
    return states, h[:, 0]


def nmse(hs, ht):
    """||h_s - h_t||^2 / ||h_t||^2 per image over all tokens and channels, averaged over the batch."""
    hs, ht = hs.float(), ht.float()
    return ((hs - ht) ** 2).sum(dim=(1, 2)).div(ht.pow(2).sum(dim=(1, 2))).mean()


def heal_loss(student, teacher, x, grad_checkpoint=False):
    keep = replaced_blocks(student)
    start = keep[0]
    states, cls_t = teacher_states(teacher, x, start, set(keep))
    h = states["input"]
    ckpt = grad_checkpoint and torch.is_grad_enabled()
    mse = 0.0
    for i in range(start, len(student.blocks)):
        blk = student.blocks[i]
        h = checkpoint(blk, h, use_reentrant=False) if ckpt else blk(h)
        if i in states:
            mse = mse + nmse(h, states[i])
    cos = (1 - F.cosine_similarity(h[:, 0].float(), cls_t.float(), dim=-1)).mean()
    return mse, cos


def heal_step(student, teacher, x, opt, scaler, amp, balance_weight=0.0, grad_checkpoint=False):
    with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
        mse, cos = heal_loss(student, teacher, x, grad_checkpoint)
    loss = mse + cos
    lb = balance_loss(student) if balance_weight else None
    if lb is not None:
        loss = loss + balance_weight * lb
    opt.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()
    scaler.step(opt)
    scaler.update()
    return {"loss": loss.item(), "mse": mse.item(), "cos": cos.item(), "balance": None if lb is None else lb.item()}


def make_heal_optimizer(student, heal_cfg):
    return torch.optim.AdamW(set_trainable(student), lr=heal_cfg["lr"], weight_decay=heal_cfg["weight_decay"])


def _save(path, student, opt, scaler, **state):
    tmp = path.with_suffix(".tmp")
    torch.save({"replaced": replaced_state_dict(student), "optimizer": opt.state_dict(),
                "scaler": scaler.state_dict(), **state}, tmp)
    os.replace(tmp, path)


def load_healed(student, path):
    """Loads healed replaced-block weights into a student built with the same mechanism and blocks."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    load_replaced_state_dict(student, ck["replaced"])
    return ck


def heal(student, teacher, image_ds, ckpt_dir, heal_cfg, seed, device, epochs=None, num_workers=2, log=print):
    """Distils the replaced blocks from the teacher; resumes from ckpt_dir/last.pt; returns the history.

    A finished run renames last.pt to best.pt; later calls load best.pt instead of healing again.
    """
    epochs = epochs or heal_cfg["epochs"]
    amp = bool(heal_cfg.get("amp", True)) and device == "cuda"
    grad_checkpoint = bool(heal_cfg.get("grad_checkpoint", False))
    balance_weight = float(heal_cfg.get("load_balance_weight", 0.0))
    keep = replaced_blocks(student)
    if not keep:
        raise ValueError("student has no replaced blocks")
    _check_shared_prefix(student, teacher, keep[0])
    ckpt_dir = Path(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    last, best = ckpt_dir / "last.pt", ckpt_dir / "best.pt"
    student.to(device)
    if best.exists():
        log(f"healing already finished, loading {best}")
        return load_healed(student.eval(), best)["history"]
    teacher.to(device).eval()
    opt = make_heal_optimizer(student, heal_cfg)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    history, start = [], 1
    if last.exists():
        ck = torch.load(last, map_location="cpu", weights_only=False)
        load_replaced_state_dict(student, ck["replaced"])
        opt.load_state_dict(ck["optimizer"])
        scaler.load_state_dict(ck["scaler"])
        history, start = ck["history"], ck["epoch"] + 1
        log(f"resumed healing after epoch {ck['epoch']}")

    for epoch in range(start, epochs + 1):
        t0 = time.time()
        student.train()
        loader = DataLoader(image_ds, batch_size=heal_cfg["batch_size"], shuffle=True, num_workers=num_workers,
                            pin_memory=device == "cuda", generator=torch.Generator().manual_seed(seed + epoch))
        steps = [heal_step(student, teacher, x.to(device, non_blocking=True), opt, scaler, amp, balance_weight,
                           grad_checkpoint) for x in loader]
        entry = {"epoch": epoch, "minutes": (time.time() - t0) / 60, "first_loss": steps[0]["loss"],
                 **{k: sum(s[k] for s in steps) / len(steps) for k in ("loss", "mse", "cos")}}
        if steps[0]["balance"] is not None:
            entry["balance"] = sum(s["balance"] for s in steps) / len(steps)
        history.append(entry)
        _save(last, student, opt, scaler, epoch=epoch, history=history, blocks=[i + 1 for i in keep])
        log(" ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}" for k, v in entry.items()))

    os.replace(last, best)
    student.eval()
    return history
