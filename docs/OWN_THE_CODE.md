# Own the code: `mixers.py` and `train.py`

Study notes for the oral exam. This is not a deliverable; the README and slides are yours to write.

**Notation.** B = batch, N = 197 tokens at 224 px (1 CLS + P = 196 patches on a g × g = 14 × 14 grid),
D = 768, H = 12 heads of d_h = 64. In `mixers.py` B counts images. In `train.py` it counts triplets.

**Where the two files sit.** An image (B, 3, 224, 224) goes through `patch_embed` (a 16×16 stride-16 conv),
giving (B, 196, 768). The CLS token and position embeddings take it to (B, 197, 768). Each of the 12 timm blocks
then computes

```
x = x + attn(norm1(x))      # token mixer: the only thing mixers.py replaces
x = x + mlp(norm2(x))       # kept, with its pretrained weights
```

The embedding is the CLS token after block 12, before the final LayerNorm: (B, 768). `mixers.py` swaps `attn`
in chosen blocks. `train.py` trains the result on 2AFC triplets. Two facts used throughout: every mixer
**receives `norm1(x)`, not `x`**, and its output is **added to the residual stream**.

---

## `mixers.py`

### Helpers

| Function | What it does | Why |
|---|---|---|
| `grid_side(n_patches)` | `isqrt`, raises unless the patches form a square (196 → 14) | Meta and Pyra reshape tokens onto a grid; that only makes sense if one exists |
| `_to_grid(patches)` | (B, P, D) → transpose → (B, D, P) → reshape (B, D, g, g) | `AvgPool2d` and `Conv2d` want channels first. It is the exact inverse of timm's `flatten(2).transpose(1, 2)` in `PatchEmbed` (row-major), so token `r·14 + c` lands at row r, column c |
| `_no_mask` | Meta and Pyra refuse attention masks | Meta has no attention matrix to mask. Pyra's keys are a reduced sequence, so a mask over the N original tokens means nothing. Failing loudly beats ignoring a mask silently. A ViT never passes one anyway |
| `_check_plain(attn)` | Refuses a source attention with a non-identity `q_norm`, `k_norm`, `norm` or a `gate` | The mixers copy only `qkv` and `proj`. Copying from a timm variant with extra norms would silently change the function. DINO ViT-B has none |
| `_copy_linear` | Copies weight and bias under `no_grad` | |
| `_copy_attention(m, attn)` | Moves the mixer to the source dtype and device, then copies `qkv` into `in_proj` (MoH) or splits it into `q` = rows [0, D) and `kv` = rows [D, 3D) (Pyra). Also copies `proj` and the two dropout rates | timm reshapes the `qkv` output as (B, N, **3**, H, d_h), so the output features are ordered q (all heads), then k, then v. Pyra's `kv` output is reshaped as (B, N', **2**, H, d_h), which keeps k-then-v. That is why a plain row split reproduces the pretrained projections exactly |

### `MetaMixer` (PoolFormer)

```
x (B,197,768) ── cls (B,1,768) ─────────────── patches.mean(1) − cls ──────────┐
              └─ patches (B,196,768) → grid (B,768,14,14)                       ├─ cat → (B,197,768)
                   → AvgPool3x3(grid) − grid → flatten/transpose (B,196,768) ───┘
```

- **No parameters.** A Meta block's whole trainable capacity is `norm1`, `norm2` and the MLP. It also removes the
  `qkv` and `proj` matmuls (4·N·D² multiply-adds per block) along with the N² attention term. That is why Meta is
  the only mechanism with a large FLOP cut at 224 px (−11.9% last-4, −35.8% all-12, SPEC §4).
- **`pool(x) − x`, not `pool(x)`.** The block adds the mixer output to the residual, so the update is
  "local average minus self": a smoothing step that moves each token toward its 3×3 neighbourhood. Plain
  `pool(x)` would add a second, smoothed copy of the normalised input to the stream. This is PoolFormer's form;
  Schiavella et al. write `Pooling_k(x)`, which is a declared deviation.
- **`count_include_pad=False`.** Border tokens average only over real neighbours. Counting the zero padding
  would pull every border token toward 0, an artefact of where the image ends.
- **Stride 1, padding 1.** Keeps the 14×14 grid, so the token count and the CLS-first layout stay unchanged.
- **The CLS rule, `mean(patches) − cls`.** The 1×1 analogue of the pool: global average pooling. Without it the
  CLS token gets no patch information in any Meta block. With blocks 9–12 replaced, the embedding would then only
  ever see its own MLP updates after block 8. `test_meta_cls_sees_patches_and_has_no_parameters` checks that
  perturbing one patch changes the CLS output and leaves a far-away patch untouched.

### `PyraMixer` (PVT spatial-reduction attention), R = 2

```
q  = q(x)                         (B,197,768) → (B,197,12,64) → (B,12,197,64)
grid = _to_grid(x[:,1:])          (B,768,14,14)
sr(grid)                          (B,768,7,7)  conv kernel = stride = R
→ flatten/transpose → sr_norm     (B,49,768)
cat CLS                           (B,50,768)
kv(...)                           (B,50,1536) → (B,50,2,12,64) → k, v each (B,12,50,64)
SDPA(q, k, v)                     (B,12,197,64)   attention matrix 197 × 50 instead of 197 × 197
→ (B,197,768) → proj
```

- **Separate `q` and `kv`.** Queries come from all 197 tokens, keys and values from the 50 reduced ones, so one
  fused `qkv` matmul can't produce both.
- **SR initialised to a window mean.** The weight is zero except `w[c, c, :, :] = 1/R²`: each channel averages its
  own R×R window, a depthwise mean written as a dense conv. Training can still learn the cross-channel mixing PVT
  allows. Bias 0.
- **`sr_norm` takes `norm1`'s affine and eps.** The mixer input is already `norm1(x)`. Averaging four normalised
  tokens shrinks their norm unless the four are equal, which pushes the reduced tokens off the scale the pretrained
  K/V projections were fitted to. Re-normalising with the same affine restores that scale. Cost: LayerNorm is
  nonlinear, so step 0 is attention over *re-normalised* window means, not exactly over averaged keys and values
  (SPEC §5.2). PVT trains this LN from scratch; copying `norm1` is a declared choice.
- **CLS unreduced, appended to K/V.** CLS is not on the grid, and pooling it with patches would destroy it. Since
  it is a key, every query, CLS included, can still attend to the global summary token.
- **R = 1.** No SR module: K/V come from all tokens and the mixer is exactly timm's attention.
  `test_pyra_r1_equals_timm_attention` checks that the q/kv split, the reshape and the SDPA call are right.
- **R must divide the grid.** 14/2 = 7. At 336 px the grid is 21×21, which R = 2 can't halve; the mixer raises,
  and that is why the timing sweep uses 224/448/672.
- **Parameters go up while FLOPs go down.** The SR conv has D·D·R² = 2.36 M weights, so a Pyra mixer holds 4.72 M
  parameters against timm attention's 2.36 M; P-A12 trains 113 M parameters. In multiply-adds per block (units of
  D²): q 197 + SR 196 + kv 2·50 + proj 197 = 690, against 788 for qkv + proj. The N² term shrinks 4×, but at
  224 px it is only 4.1% of a block. Hence H1: −2.3% / −7.0%.
- **Same fused kernel as the baseline.** `F.scaled_dot_product_attention`: kernel fairness (SPEC §5.2).

### `MoHMixer` (Mixture-of-Head attention), 2 shared + top-4 of 10 routed

Parameters: `in_proj` Linear(D, 3D), fused and laid out like timm's `qkv`; routers `ws` Linear(D, 2), `wr`
Linear(D, 10), `wh` Linear(D, 2), bias-free and **zero-initialised**; `proj`. That is 10.7 k router weights on
top of the attention.

**`gates(x)`** for x of shape (B, 197, 768):

```
alpha  = softmax(wh x)                          (B,197,2)  fp32
shared = 2·alpha[...,0]·2·softmax(ws x)          (B,197,2)
logits = wr x                                    (B,197,10)
top, idx = logits.topk(4)                        (B,197,4)
routed = zeros(B,197,10).scatter(idx, softmax(top))  ·  2·alpha[...,1]·4
g = cat(shared, routed)                          (B,197,12)  zero for the 6 unselected routed heads
```

**`forward`.** `in_proj(x)` gives (B, 197, 2304), reshaped to (B, 197, 3, 12, 64) and permuted to q, k, v of
shape (B, 12, 197, 64). One SDPA call computes **all 12 heads**, (B, 12, 197, 64). The heads are transposed to
(B, 197, 12, 64), multiplied by `g` unsqueezed to (B, 197, 12, 1), reshaped to (B, 197, 768) and passed through
`proj`.

- **Why `2·h_s` and `2·k`.** In the paper, the weights sum to 1 over the active heads, which shrinks every head's
  output about 6×, so a converted pretrained layer would start far from the original. At zero routers,
  α = (½, ½). A shared head then gets 2·½·2·½ = 1, and a selected routed head gets 2·½·4·¼ = 1. So step 0 is
  exactly the pretrained attention with 6 heads switched off. With `top_k = 10`, every head has weight 1 and the
  layer *is* the original attention (`test_moh_all_heads_equals_timm_attention`).
- **Why zero routers.** They make `g` exactly 1 for every input at step 0; any random init would perturb the
  pretrained function. The price: all 10 routed logits tie at 0, so `topk`'s tie-breaking picks the same 4 heads
  for every token at step 0. Which 4 is implementation-defined: on CPU it is routed 8, 6, 7, 5 (model heads 10, 8,
  9, 7), and CUDA may differ. The routers separate after the first updates, because `logits = wr·x` gets a
  gradient that depends on x. That gradient arrives through the softmax over the selected logits and through the
  balance loss.
- **Softmax over the selected k, not all 10.** The paper leaves this open (deviation 2). Taking it over the k
  winners makes the routed weights sum to 2·α2·k exactly.
- **Gates in fp32.** Under CUDA autocast the router Linears return fp16. `softmax` is autocast to fp32, but the
  logits it receives would still be fp16, so they are upcast explicitly. The gates are cast to the heads' dtype
  only for the multiply (`test_moh_gates_are_fp32_for_half_inputs`).
- **Dense compute, so no speed-up.** All heads are computed and the unselected ones multiplied by 0. That is the
  "MoH dense" column (±0% FLOPs) and the reason for H4. Real savings need a per-token head gather, which plain
  PyTorch can't fuse.
- **`_balance` (MoH Eq. 7).** p = softmax over all 10 routed logits, averaged over every token in the batch:
  shape (10,). f = the fraction of tokens selecting each head: shape (10,), with Σf = k = 4. L_b = Σ p_i·f_i. f is
  an indicator and has no gradient; the loss trains the router through p. At zero routers p_i = 0.1, so
  L_b = 0.4. It exists because routing on 13,900 triplets can collapse onto a few heads (R13). Its weight is
  β = 0.01.
- **Why the loss is stored on the module.** timm's Block expects `attn(...)` to return one tensor. So `forward`
  stores `balance_loss` and `usage` (in training mode only), and the training step collects them afterwards
  with `balance_loss(model)`.

### Registry

`MIXERS`, `is_mixer(module)`; `balance_loss(model)` is the mean over MoH blocks from the last training forward,
or `None` without MoH; `head_usage(model)` is {module name: (10,) selection frequency}. **No mixer has a submodule
named `qkv`** (Pyra has `q`/`kv`, MoH has `in_proj`). LoRA, which targets `qkv` by name, therefore never lands in
a replaced block. `build_stage_b` also excludes those blocks explicitly.

---

## `train.py`

Pipeline: build (LoRA and/or full blocks) → optimizer with two learning rates → per epoch: seeded shuffle,
hinge-loss steps, val 2AFC, checkpoint → return the best-val weights. Test is never touched here.

| Function | What it does, with shapes | Why |
|---|---|---|
| `lora_config(train_cfg, targets)` | peft `LoraConfig`: r 16, α 32, dropout 0.2, no bias, targets `["qkv"]` or an explicit module list | DreamSim's repo config (`train_single_model_lora.yaml`). On a `qkv` of (2304 × 768): A is (16 × 768) and B is (2304 × 16), so 49,152 parameters per block and 0.59 M in all. B starts at 0, so step 0 is the pretrained model. The paper's α 0.5 / dropout 0.3 differ, a declared discrepancy |
| `build_b1(cfg, seed, ...)` | Seeds, loads DINO, wraps it with LoRA | Seeding *before* the model is built makes the LoRA init a function of the seed alone (B1 seeds 1234/1235/1236) |
| `build_stage_b(vit, cfg, seed, unfreeze)` | `full` = replaced blocks ∪ the 1-indexed `unfreeze` blocks. LoRA targets = every module ending in `qkv` outside `full`. With no target left (all 12 replaced) there is no PeftModel and everything is frozen. Then the `full` blocks are set trainable | SPEC §5.3: DreamSim's LoRA on whatever pretrained attention is left, and the replaced blocks trained fully, because their new modules have no `qkv` and aren't pretrained. The explicit list matters for C1, whose blocks 9–12 still *have* `qkv` but are trained fully, so LoRA there would double up. Unfreezing comes after `get_peft_model`, which freezes the whole base model |
| `vit_of(model)` | Unwraps the PeftModel to the timm ViT | peft injects the LoRA layers into the ViT's own modules, so `embed(vit_of(model), x)` runs with LoRA active |
| `full_blocks(vit)` | 0-indexed blocks whose every parameter trains | Read from the model's state, not the config, so replaced blocks (Stage B) and C1's unfrozen blocks are handled the same way by the optimizer and the checkpoint |
| `hinge_loss(d0, d1, target, margin)` | (B,), (B,), (B,) → scalar: `Σ max(0, m − (d0 − d1)·y) / B` with y = 2·round(t) − 1 | DreamSim's `HingeLoss` on logit d0 − d1. t = `right_vote`: t = 1 means humans picked the right image, so we want d1 < d0 by at least m = 0.05. Summed, then divided by B, as in DreamSim |
| `make_optimizer(model, cfg)` | Adam, betas (0.5, 0.999), weight decay 0. Group `lora` at 3e-4, group `replaced` (full blocks) at 1e-4; empty groups dropped (B1: LoRA only; A12: replaced only) | Betas from DreamSim's `train.py`. The lower rate protects the pretrained MLP and norm weights inside full blocks; LoRA starts at a zero delta and can take the larger rate |
| `train_step(...)` | Batch: ref/left/right (B, 3, 224, 224), target (B,), id (B,). One fp16-autocast forward on `cat([ref, left, ref, right])` (4B, 3, 224, 224) gives e (4B, 768), upcast to fp32. Then d0 = D(e_ref, e_left), d1 = D(e_ref′, e_right), the loss, + β·L_b if MoH, and a GradScaler backward/step/update | **Ref is embedded twice**, as in DreamSim's two forward calls, so it gets two independent LoRA-dropout masks. One 4B batch keeps the GPU busy. Distances and loss are computed in fp32 because the decisions hinge on small d0 − d1 differences. The GradScaler stops fp16 gradients underflowing and skips steps with inf/NaN gradients |
| `_atomic_save(payload, path)` | `torch.save` to `.tmp`, then `os.replace` | The rename is atomic, so a Colab disconnect mid-write can't leave a truncated `last.pt` |
| `save_checkpoint` | Saves the optimizer, scaler, peft's adapter-only LoRA state and `full` = {block: state_dict} for the full blocks, plus extra state (epoch, history, ...) | Only what trains is saved; the frozen backbone comes back from the pretrained weights. Small, fast saves to Drive |
| `load_checkpoint` | Refuses unless (PeftModel ⇔ LoRA in checkpoint) and the full-block indices match; then restores, plus optimizer and scaler if given | A B1 checkpoint can't load silently into M-L4 (`test_stage_b_checkpoint_round_trip`) |
| `val_2afc(model, loader, device)` | eval mode (dropout off), fp32, `score_2afc` → fraction correct | Same decision rule as the test evaluation |
| `train_stage_b(...)` | See below | |
| `_summary`, `train_b1` | best val/epoch, history, mean minutes per epoch; `train_b1` is an alias | B1 is Stage B with nothing replaced |

**`train_stage_b` step by step.**

1. *Already finished?* If there is no `last.pt` but `best.pt` holds a `history`, it loads the weights and returns
   the stored summary. A re-run never retrains.
2. Builds the optimizer and GradScaler (enabled only with AMP on CUDA).
3. *Resume or start.* With `last.pt` it restores weights, optimizer, scaler and history and continues at
   `epoch + 1`. Otherwise it scores val on the **starting model as epoch 0** and saves it as both `best.pt` and
   `last.pt`.
4. *Each epoch.* A fresh DataLoader whose shuffle generator is seeded with `seed + epoch`, so an epoch has the
   same order whether or not the run was resumed. Then the steps; the mean train loss; minutes for the training
   loop only (val excluded, which is how B1's 5.8 min/epoch was measured); val. With MoH it also records the
   mean balance loss and head usage. `best.pt` is written when val *strictly* improves (ties keep the earlier
   epoch), and `last.pt` every epoch.
5. *End.* Loads `best.pt`, writes the history into it, deletes `last.pt` and returns in eval mode.

Epoch 0 being a candidate means that if Stage B only hurts val, the run returns the starting (for variants,
healed) model. Selection is on val with the "no training" option included, and test is scored later, once, by
`runner.score_test_once`.

---

## Ten questions an examiner could ask

1. **Why does Meta need a CLS rule, and why `mean(patches) − cls`?**
   DreamSim's embedding is the CLS token. PoolFormer has no CLS, so in a Meta block the CLS would get no patch
   information, and with blocks 9–12 replaced the embedding would stop seeing the image after block 8. Global
   average pooling is the 1×1 version of the 3×3 pool, and the `− cls` keeps PoolFormer's "pool minus identity"
   form inside the residual.

2. **Why does only Meta save much compute at 224 px?**
   With 197 tokens, a block's cost is dominated by its linear layers (qkv, proj, MLP); the N² attention term is
   4.1% of it. Pyra and MoH only shrink that term, while Meta deletes the qkv and proj matmuls too: −35.8% for
   all-12 against −7.0% for Pyra. The gap closes with resolution, since the N² share is 27.7% at 672 px.

3. **Your MoH computes every head. Where is the speed-up?**
   There is none: the implementation is dense, so FLOPs and latency match the baseline (H4). MoH's saving needs a
   per-token head gather and a kernel that skips unselected heads. I report the ideal FLOPs and the measured
   latency separately and explain the gap.

4. **What are the factors `2·h_s` and `2·k` in the MoH gates?**
   They make the converted layer start as the pretrained one. With zero routers α = (½, ½), each shared head gets
   2·½·2·½ = 1 and each selected routed head 2·½·4·¼ = 1. The paper's weights sum to 1 and would shrink every
   head about 6×. With `top_k = 10` the layer equals the original attention exactly, and a unit test checks it.

5. **With zero-initialised routers every routed logit is 0. Isn't top-k degenerate?**
   At step 0, yes: the tie-break selects the same 4 routed heads for every token, and which 4 is
   implementation-defined. That is the cost of starting exactly at the pretrained function. It resolves quickly:
   the logits are `wr·x`, the gradient through the selected-logit softmax depends on x, and the balance loss
   pushes probability toward under-used heads. After the first updates, routing is per token.

6. **Why does Pyra re-normalise the reduced tokens with `norm1`'s parameters, and why keep CLS unreduced?**
   The mixer input is already `norm1(x)`. Averaging 2×2 windows shrinks those vectors, and the pretrained K/V
   projections expect `norm1`'s scale, so the LayerNorm with copied affine restores it. CLS isn't on the grid and
   would be destroyed by pooling, so it joins the 49 reduced tokens as a 50th key and value.

7. **How do you know the mixers are implemented correctly?**
   Equivalence tests: Pyra with R = 1 and MoH with all heads active both reproduce timm's attention to 1e-5, per
   block and through the whole encoder. Meta's CLS reacts to a patch while a far patch outside the 3×3 window
   doesn't. Shapes hold at 224 and 448 px, and R = 2 refuses a 21×21 grid. LoRA never lands in a replaced block.
   The FLOPs counted on each built model match the analytic model within 2%.

8. **Replaced blocks train fully, the rest only with LoRA. Isn't that a confound?**
   Yes, which is why C1 exists: the baseline with blocks 9–12 fully trainable (at the same 1e-4) and LoRA on 1–8,
   no mechanism. X-L4 against C1 separates the mechanism from the extra trainable capacity. The full blocks get a
   lower learning rate than LoRA because they start from pretrained weights, whereas LoRA starts at a zero delta.

9. **Walk me through one training step. Why is the reference embedded twice?**
   One forward on [ref, left, ref, right] gives d0 = D(ref, left) and d1 = D(ref, right), and the hinge is
   max(0, 0.05 − (d0 − d1)·y) with y = +1 when humans chose the right image. DreamSim makes two forward calls, so
   the reference gets two independent LoRA-dropout masks; repeating it inside one batch keeps that and fills the
   GPU. The forward runs in fp16 autocast, the distances and loss in fp32, and a GradScaler guards the fp16
   gradients.

10. **How do you pick the model and keep test clean, given that Colab can die at any time?**
    Selection is best val over epochs 0–8, where epoch 0 is the starting model. Healing uses train images only.
    Test is scored once per model, after selection; the result goes to `test.json` before the `runs.csv` row is
    appended, so a resumed run reuses it instead of scoring again. Checkpoints are written atomically every epoch,
    each epoch's order is seeded by `seed + epoch`, and the run log is append-only with one row per finished run.
