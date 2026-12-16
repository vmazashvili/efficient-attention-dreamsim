"""DINO ViT-B/16 loading and CLS embedding (SPEC §5.1)."""

import timm
import torch
from torch.utils.checkpoint import checkpoint

MODEL_NAME = "vit_base_patch16_224.dino"


def load_dino(pretrained=True, name=MODEL_NAME):
    return timm.create_model(name, pretrained=pretrained).eval()


def block_indices(blocks, depth):
    """1-indexed block list (or "all") -> sorted 0-indexed list."""
    if blocks == "all":
        return list(range(depth))
    idx = sorted({int(b) for b in blocks})
    if len(idx) != len(blocks) or not all(1 <= b <= depth for b in idx):
        raise ValueError(f"blocks must be distinct, 1-indexed, within 1..{depth}: {blocks}")
    return [b - 1 for b in idx]


def replace_mixers(vit, mechanism, blocks, cfg=None):
    """Replaces blk.attn in the given 1-indexed blocks with a mixer, in place; norms, MLP, layer scales kept.

    cfg is the mechanism's entry under `mixers` in configs/base.yaml, plus any run-level override.
    """
    from effsim.mixers import MetaMixer, MoHMixer, PyraMixer

    if mechanism in (None, "none"):
        return vit
    cfg = dict(cfg or {})
    if getattr(vit, "num_prefix_tokens", 1) != 1:
        raise ValueError("mixers assume exactly one prefix (CLS) token")
    grid = tuple(vit.patch_embed.grid_size)
    for i in block_indices(blocks, len(vit.blocks)):
        blk = vit.blocks[i]
        if mechanism == "meta":
            new = MetaMixer(cfg.get("pool_size", 3))
        elif mechanism == "pyra":
            r = cfg.get("reduction", 2)
            if grid[0] != grid[1] or grid[0] % r:
                raise ValueError(f"Pyra reduction {r} does not divide the {grid[0]}x{grid[1]} patch grid")
            new = PyraMixer.from_attention(blk.attn, r, blk.norm1)
        elif mechanism == "moh":
            new = MoHMixer.from_attention(blk.attn, cfg.get("shared_heads", 2), cfg.get("routed_heads", 10),
                                          cfg.get("top_k", 4))
        else:
            raise ValueError(f"unknown mechanism {mechanism!r}")
        blk.attn = new.train(blk.attn.training)
    return vit


def replaced_blocks(vit):
    """0-indexed blocks whose attention is a mixer."""
    from effsim.mixers import is_mixer

    return [i for i, blk in enumerate(vit.blocks) if is_mixer(blk.attn)]


def replaced_state_dict(vit):
    """{0-indexed block: full block state} for every replaced block."""
    return {i: {k: v.detach().clone() for k, v in vit.blocks[i].state_dict().items()} for i in replaced_blocks(vit)}


def load_replaced_state_dict(vit, state):
    if sorted(state) != replaced_blocks(vit):
        raise ValueError(f"checkpoint has blocks {sorted(state)}, model replaced {replaced_blocks(vit)}")
    for i, sd in state.items():
        vit.blocks[i].load_state_dict(sd)


def tokens(model, x):
    """(B, 1 + patches, D) input to the first block."""
    return model.norm_pre(model.patch_drop(model._pos_embed(model.patch_embed(x))))


def embed(model, x, all_blocks=False, grad_checkpoint=False):
    """CLS token after the last block, before the final norm. all_blocks=True: (B, n_blocks, D).

    grad_checkpoint recomputes each block's activations in backward to save memory.
    """
    x = tokens(model, x)
    ckpt = grad_checkpoint and torch.is_grad_enabled()
    cls = []
    for blk in model.blocks:
        x = checkpoint(blk, x, use_reentrant=False) if ckpt else blk(x)
        if all_blocks:
            cls.append(x[:, 0])
    return torch.stack(cls, dim=1) if all_blocks else x[:, 0]


def block_features(model, x):
    """(B, n_blocks, 2, D): each block's output CLS token and mean patch token (SPEC §8.3)."""
    x = tokens(model, x)
    out = []
    for blk in model.blocks:
        x = blk(x)
        out.append(torch.stack([x[:, 0], x[:, 1:].mean(1)], dim=1))
    return torch.stack(out, dim=1)
