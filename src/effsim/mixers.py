"""Meta, Pyra and MoH token mixers with CLS rules and pretrained initialisation (SPEC §5.2).

Each mixer replaces a timm Attention as blk.attn and takes (B, N, D) tokens with the CLS token first.
No mixer has a submodule named "qkv", so LoRA targeting "qkv" skips replaced blocks.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def grid_side(n_patches):
    g = math.isqrt(n_patches)
    if g * g != n_patches:
        raise ValueError(f"{n_patches} patch tokens do not form a square grid")
    return g


def _to_grid(patches):
    b, p, d = patches.shape
    g = grid_side(p)
    return patches.transpose(1, 2).reshape(b, d, g, g)


def _no_mask(name, attn_mask, is_causal):
    if attn_mask is not None or is_causal:
        raise NotImplementedError(f"{name} does not support attention masks")


def _check_plain(attn):
    for name in ("q_norm", "k_norm", "norm"):
        if not isinstance(getattr(attn, name, nn.Identity()), nn.Identity):
            raise ValueError(f"source attention has a non-identity {name}; cannot copy it into a mixer")
    if getattr(attn, "gate", None) is not None:
        raise ValueError("source attention is gated; cannot copy it into a mixer")


def _copy_linear(dst, weight, bias):
    with torch.no_grad():
        dst.weight.copy_(weight)
        if dst.bias is not None:
            dst.bias.copy_(bias)


def _copy_attention(m, attn):
    """q/k/v and proj weights, dropout rates, dtype and device from a timm Attention."""
    d = attn.attn_dim
    w, b = attn.qkv.weight, attn.qkv.bias
    m.to(dtype=w.dtype, device=w.device)
    if hasattr(m, "in_proj"):
        _copy_linear(m.in_proj, w, b)
    else:
        _copy_linear(m.q, w[:d], None if b is None else b[:d])
        _copy_linear(m.kv, w[d:], None if b is None else b[d:])
    _copy_linear(m.proj, attn.proj.weight, attn.proj.bias)
    m.attn_drop, m.proj_drop.p = attn.attn_drop.p, attn.proj_drop.p
    return m


class MetaMixer(nn.Module):
    """PoolFormer mixer pool(x) - x on the patch grid; CLS mixer = mean(patches) - cls."""

    def __init__(self, pool_size=3):
        super().__init__()
        self.pool = nn.AvgPool2d(pool_size, stride=1, padding=pool_size // 2, count_include_pad=False)

    def forward(self, x, attn_mask=None, is_causal=False, **kwargs):
        _no_mask("MetaMixer", attn_mask, is_causal)
        cls, patches = x[:, :1], x[:, 1:]
        grid = _to_grid(patches)
        mixed = (self.pool(grid) - grid).flatten(2).transpose(1, 2)
        return torch.cat([patches.mean(1, keepdim=True) - cls, mixed], dim=1)


class PyraMixer(nn.Module):
    """PVT spatial-reduction attention; the CLS token joins the reduced keys/values unreduced."""

    def __init__(self, dim, num_heads, reduction, qkv_bias=True, proj_bias=True, eps=1e-6):
        super().__init__()
        self.num_heads, self.head_dim, self.reduction = num_heads, dim // num_heads, reduction
        self.q = nn.Linear(dim, dim, bias=qkv_bias)
        self.kv = nn.Linear(dim, 2 * dim, bias=qkv_bias)
        if reduction > 1:
            self.sr = nn.Conv2d(dim, dim, kernel_size=reduction, stride=reduction)
            self.sr_norm = nn.LayerNorm(dim, eps=eps)
        else:
            self.sr = self.sr_norm = None
        self.attn_drop = 0.0
        self.proj = nn.Linear(dim, dim, bias=proj_bias)
        self.proj_drop = nn.Dropout(0.0)

    @classmethod
    def from_attention(cls, attn, reduction, norm1):
        _check_plain(attn)
        m = cls(attn.attn_dim, attn.num_heads, reduction, qkv_bias=attn.qkv.bias is not None,
                proj_bias=attn.proj.bias is not None, eps=getattr(norm1, "eps", 1e-6))
        _copy_attention(m, attn)
        if m.sr is not None:
            d = attn.attn_dim
            with torch.no_grad():
                m.sr.weight.zero_()
                m.sr.weight[torch.arange(d), torch.arange(d)] = 1.0 / reduction ** 2
                m.sr.bias.zero_()
                m.sr_norm.weight.copy_(norm1.weight)
                m.sr_norm.bias.copy_(norm1.bias)
        return m

    def forward(self, x, attn_mask=None, is_causal=False, **kwargs):
        _no_mask("PyraMixer", attn_mask, is_causal)
        b, n, d = x.shape
        q = self.q(x).reshape(b, n, self.num_heads, self.head_dim).transpose(1, 2)
        if self.sr is not None:
            grid = _to_grid(x[:, 1:])
            if grid.shape[-1] % self.reduction:
                raise ValueError(f"reduction {self.reduction} does not divide the {grid.shape[-1]}x"
                                 f"{grid.shape[-1]} patch grid")
            reduced = self.sr_norm(self.sr(grid).flatten(2).transpose(1, 2))
            x = torch.cat([x[:, :1], reduced], dim=1)
        k, v = self.kv(x).reshape(b, x.shape[1], 2, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=self.attn_drop if self.training else 0.0)
        return self.proj_drop(self.proj(out.transpose(1, 2).reshape(b, n, d)))


class MoHMixer(nn.Module):
    """Mixture-of-Head attention: shared heads always on, top-k routed heads per token, weighted head outputs.

    Dense: all heads are computed with one SDPA call, then masked and weighted. In training mode the
    forward stores the MoH load-balancing loss in .balance_loss and per-head routing frequency in .usage.
    """

    def __init__(self, dim, num_heads, shared_heads=2, routed_heads=10, top_k=4, qkv_bias=True, proj_bias=True):
        super().__init__()
        if shared_heads + routed_heads != num_heads:
            raise ValueError(f"shared {shared_heads} + routed {routed_heads} != {num_heads} heads")
        if not 1 <= top_k <= routed_heads:
            raise ValueError(f"top_k {top_k} not in [1, {routed_heads}]")
        self.num_heads, self.head_dim = num_heads, dim // num_heads
        self.shared_heads, self.routed_heads, self.top_k = shared_heads, routed_heads, top_k
        self.in_proj = nn.Linear(dim, 3 * dim, bias=qkv_bias)
        self.ws = nn.Linear(dim, shared_heads, bias=False)
        self.wr = nn.Linear(dim, routed_heads, bias=False)
        self.wh = nn.Linear(dim, 2, bias=False)
        for router in (self.ws, self.wr, self.wh):
            nn.init.zeros_(router.weight)
        self.attn_drop = 0.0
        self.proj = nn.Linear(dim, dim, bias=proj_bias)
        self.proj_drop = nn.Dropout(0.0)
        self.balance_loss = None
        self.usage = None

    @classmethod
    def from_attention(cls, attn, shared_heads=2, routed_heads=10, top_k=4):
        _check_plain(attn)
        m = cls(attn.attn_dim, attn.num_heads, shared_heads, routed_heads, top_k,
                qkv_bias=attn.qkv.bias is not None, proj_bias=attn.proj.bias is not None)
        return _copy_attention(m, attn)

    def gates(self, x):
        """(B, N, heads) fp32 weights, zero for unselected routed heads, and the routed logits.

        Softmaxes are taken in fp32 explicitly: CUDA autocast upcasts softmax but not the logits.
        """
        alpha = self.wh(x).float().softmax(-1)
        shared = 2 * alpha[..., :1] * self.shared_heads * self.ws(x).float().softmax(-1)
        logits = self.wr(x)
        top, idx = logits.topk(self.top_k, dim=-1)
        routed = torch.zeros(logits.shape, dtype=torch.float32, device=logits.device)
        routed = routed.scatter(-1, idx, top.float().softmax(-1))
        routed = 2 * alpha[..., 1:] * self.top_k * routed
        return torch.cat([shared, routed], dim=-1), logits, idx

    def forward(self, x, attn_mask=None, is_causal=False, **kwargs):
        b, n, d = x.shape
        q, k, v = self.in_proj(x).reshape(b, n, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        heads = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=is_causal,
                                               dropout_p=self.attn_drop if self.training else 0.0)
        g, logits, idx = self.gates(x)
        out = heads.transpose(1, 2) * g.unsqueeze(-1).to(heads.dtype)
        if self.training:
            self._balance(logits, idx)
        return self.proj_drop(self.proj(out.reshape(b, n, d)))

    def _balance(self, logits, idx):
        """MoH Eq. 7: sum over routed heads of P_i * f_i, both averaged over all tokens in the batch."""
        p = logits.float().softmax(-1).reshape(-1, self.routed_heads).mean(0)
        chosen = torch.zeros_like(logits, dtype=torch.float32).scatter(-1, idx, 1.0)
        f = chosen.reshape(-1, self.routed_heads).mean(0)
        self.balance_loss = (p * f).sum()
        self.usage = f.detach()


MIXERS = {"meta": MetaMixer, "pyra": PyraMixer, "moh": MoHMixer}


def is_mixer(module):
    return isinstance(module, tuple(MIXERS.values()))


def balance_loss(model):
    """Mean MoH load-balancing loss over MoH blocks from the last training forward; None if there are none."""
    losses = [m.balance_loss for m in model.modules() if isinstance(m, MoHMixer) and m.balance_loss is not None]
    return torch.stack(losses).mean() if losses else None


def head_usage(model):
    """{module name: routed-head selection frequency} from the last training forward."""
    return {name: m.usage.cpu() for name, m in model.named_modules() if isinstance(m, MoHMixer) and m.usage is not None}
