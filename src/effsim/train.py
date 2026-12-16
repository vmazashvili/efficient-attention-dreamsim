"""Stage B: DreamSim hinge-loss training with LoRA on qkv, plus fully trainable replaced blocks (SPEC §5.1, §5.3)."""

import os
import time
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
from torch.utils.data import DataLoader

from effsim.backbone import MODEL_NAME, block_indices, embed, load_dino, replaced_blocks
from effsim.evaluate import distance, score_2afc
from effsim.mixers import balance_loss, head_usage


def lora_config(train_cfg, targets=None):
    lora = train_cfg["lora"]
    return LoraConfig(r=lora["r"], lora_alpha=lora["alpha"], lora_dropout=lora["dropout"], bias="none",
                      target_modules=list(targets or lora["target_modules"]))


def build_b1(train_cfg, seed, pretrained=True, name=MODEL_NAME):
    torch.manual_seed(seed)
    return get_peft_model(load_dino(pretrained, name), lora_config(train_cfg))


def build_stage_b(vit, train_cfg, seed, unfreeze=()):
    """Replaced blocks and the 1-indexed `unfreeze` blocks (C1) fully trainable, LoRA on the qkv layers elsewhere.

    With no target module left (every block replaced) the ViT is returned without a LoRA wrapper.
    """
    torch.manual_seed(seed)
    full = sorted(set(replaced_blocks(vit)) | set(block_indices(unfreeze, len(vit.blocks))))
    skip = tuple(f"blocks.{i}." for i in full)
    suffixes = set(train_cfg["lora"]["target_modules"])
    targets = [n for n, _ in vit.named_modules() if n.rsplit(".", 1)[-1] in suffixes and not n.startswith(skip)]
    model = get_peft_model(vit, lora_config(train_cfg, targets)) if targets else vit.requires_grad_(False)
    for i in full:
        vit.blocks[i].requires_grad_(True)
    return model


def vit_of(model):
    return model.base_model.model if isinstance(model, PeftModel) else model


def full_blocks(vit):
    """0-indexed blocks whose every parameter trains: replaced blocks, or C1's unfrozen ones."""
    return [i for i, blk in enumerate(vit.blocks) if all(p.requires_grad for p in blk.parameters())]


def hinge_loss(d0, d1, target, margin):
    """DreamSim HingeLoss on logit = d0 - d1, summed, divided by batch size."""
    y = 2 * torch.round(target) - 1
    return torch.clamp(margin - (d0 - d1) * y, min=0).sum() / target.shape[0]


def make_optimizer(model, train_cfg):
    """Param group "lora" at lr, group "replaced" (full blocks) at replaced_block_lr; empty groups dropped."""
    vit = vit_of(model)
    full = {id(p) for i in full_blocks(vit) for p in vit.blocks[i].parameters()}
    trainable = [p for p in model.parameters() if p.requires_grad]
    groups = [{"name": "lora", "params": [p for p in trainable if id(p) not in full], "lr": train_cfg["lr"]}]
    if full:
        groups.append({"name": "replaced", "params": [p for p in trainable if id(p) in full],
                       "lr": train_cfg["replaced_block_lr"]})
    return torch.optim.Adam([g for g in groups if g["params"]], lr=train_cfg["lr"], betas=tuple(train_cfg["betas"]),
                            weight_decay=train_cfg["weight_decay"])


def train_step(model, batch, opt, scaler, margin, device, amp, grad_checkpoint=False, balance_weight=0.0):
    ref, left, right, target, _ = (t.to(device, non_blocking=True) for t in batch)
    b = ref.shape[0]
    # ref is embedded twice, as in DreamSim's two forward calls, so it gets independent LoRA dropout
    with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
        e = embed(vit_of(model), torch.cat([ref, left, ref, right]), grad_checkpoint=grad_checkpoint)
    e = e.float()
    loss = hinge_loss(distance(e[:b], e[b:2 * b]), distance(e[2 * b:3 * b], e[3 * b:]), target, margin)
    lb = balance_loss(model) if balance_weight else None
    if lb is not None:
        loss = loss + balance_weight * lb
    opt.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()
    scaler.step(opt)
    scaler.update()
    return loss.item()


def _atomic_save(payload, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def save_checkpoint(path, model, opt, scaler, **state):
    payload = {"optimizer": opt.state_dict(), "scaler": scaler.state_dict(), **state}
    if isinstance(model, PeftModel):
        payload["lora"] = get_peft_model_state_dict(model)
    vit = vit_of(model)
    if full_blocks(vit):
        payload["full"] = {i: vit.blocks[i].state_dict() for i in full_blocks(vit)}
    _atomic_save(payload, path)


def load_checkpoint(path, model, opt=None, scaler=None):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    vit = vit_of(model)
    if isinstance(model, PeftModel) != ("lora" in ck) or sorted(ck.get("full", {})) != full_blocks(vit):
        raise ValueError(f"{path}: checkpoint does not match the model (LoRA / fully trained blocks)")
    if "lora" in ck:
        set_peft_model_state_dict(model, ck["lora"])
    for i, sd in ck.get("full", {}).items():
        vit.blocks[i].load_state_dict(sd)
    if opt is not None:
        opt.load_state_dict(ck["optimizer"])
    if scaler is not None:
        scaler.load_state_dict(ck["scaler"])
    return ck


def val_2afc(model, loader, device):
    model.eval()
    return score_2afc(lambda x: embed(vit_of(model), x), loader, device)["correct"].float().mean().item()


def train_stage_b(model, train_ds, val_loader, ckpt_dir, train_cfg, seed, device, epochs=None,
                  train_eval_loader=None, num_workers=2, log=print):
    """Trains, scoring val each epoch; resumes from ckpt_dir/last.pt; returns with the best weights loaded.

    A finished run stores its summary in best.pt and deletes last.pt; later calls load best.pt and return that
    summary instead of training again.

    train_cfg["load_balance_weight"] adds the MoH balance loss when the model has MoH blocks.
    """
    epochs = epochs or train_cfg["epochs"]
    amp = bool(train_cfg["amp"]) and device == "cuda"
    margin = train_cfg["margin"]
    grad_checkpoint = bool(train_cfg.get("grad_checkpoint", False))
    balance_weight = float(train_cfg.get("load_balance_weight", 0.0))
    ckpt_dir = Path(ckpt_dir)
    last, best = ckpt_dir / "last.pt", ckpt_dir / "best.pt"
    model.to(device)
    if not last.exists() and best.exists():
        ck = torch.load(best, map_location="cpu", weights_only=False)
        if "history" in ck:
            log("training already finished, loading best.pt")
            load_checkpoint(best, model)
            model.eval()
            return _summary(ck["history"], ck["best_val"], ck["best_epoch"])
    opt = make_optimizer(model, train_cfg)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    if last.exists():
        ck = load_checkpoint(last, model, opt, scaler)
        history, best_val, best_epoch = ck["history"], ck["best_val"], ck["best_epoch"]
        log(f"resumed after epoch {ck['epoch']} (best val {best_val:.4f} at epoch {best_epoch})")
        start = ck["epoch"] + 1
    else:
        v = val_2afc(model, val_loader, device)
        history, best_val, best_epoch = [{"epoch": 0, "val_2afc": v}], v, 0
        save_checkpoint(best, model, opt, scaler, epoch=0)
        save_checkpoint(last, model, opt, scaler, epoch=0, history=history, best_val=v, best_epoch=0)
        log(f"epoch 0: val {v:.4f}")
        start = 1

    for epoch in range(start, epochs + 1):
        t0 = time.time()
        model.train()
        loader = DataLoader(train_ds, batch_size=train_cfg["batch_size"], shuffle=True, num_workers=num_workers,
                            pin_memory=device == "cuda", generator=torch.Generator().manual_seed(seed + epoch))
        losses, balance, usage = [], [], {}
        for batch in loader:
            losses.append(train_step(model, batch, opt, scaler, margin, device, amp, grad_checkpoint, balance_weight))
            lb = balance_loss(model)
            if lb is not None:
                balance.append(lb.item())
            for name, u in head_usage(model).items():
                usage[name] = usage.get(name, 0) + u
        minutes = (time.time() - t0) / 60
        entry = {"epoch": epoch, "train_loss": sum(losses) / len(losses), "minutes": minutes,
                 "val_2afc": val_2afc(model, val_loader, device)}
        if balance:
            entry["balance_loss"] = sum(balance) / len(balance)
            entry["head_usage"] = {name: [round(x, 4) for x in (u / len(losses)).tolist()] for name, u in usage.items()}
        if train_eval_loader is not None:
            entry["train_2afc"] = val_2afc(model, train_eval_loader, device)
        history.append(entry)
        if entry["val_2afc"] > best_val:
            best_val, best_epoch = entry["val_2afc"], epoch
            save_checkpoint(best, model, opt, scaler, epoch=epoch)
        save_checkpoint(last, model, opt, scaler, epoch=epoch, history=history, best_val=best_val,
                        best_epoch=best_epoch)
        log(" ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}" for k, v in entry.items()
                     if k != "head_usage"))

    ck = load_checkpoint(best, model)
    _atomic_save({**ck, "history": history, "best_val": best_val, "best_epoch": best_epoch}, best)
    last.unlink()
    model.eval()
    return _summary(history, best_val, best_epoch)


def _summary(history, best_val, best_epoch):
    timed = [h["minutes"] for h in history if "minutes" in h]
    return {"best_val": best_val, "best_epoch": best_epoch, "history": history,
            "min_per_epoch": sum(timed) / len(timed) if timed else None}


train_b1 = train_stage_b
