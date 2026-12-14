# TensorFold's native-CUDA Inkling 2 vision encoder as a capy-flash porting baseline

Evaluated at TensorFold commit `dc2ca8a1` (the `tensorfold-native` engine of PR ashhart/TensorFold#4441)
**plus consumer patch `0016-mini-vision.patch`** from `MiaAI-Lab/Inkling-2-Mini-RTX-PRO-6000-TensorFold`
(recipe v3.5, patches `0001`–`0050`, `sm_120`). The vision tower is **not** upstream: `dc2ca8a1` ships no
inkling2 vision code; patch 0016 adds `zig/src/families/inkling2/mini_vision.zig` (462 lines),
`mini_image.zig` (190 lines), four small CUDA kernels in `zig/kernels/cuda/inkling2/ops.cu`, and a
`vision_kernel<64, 8>` instantiation. Cross-checked against `01-vllm.md` and `02-freetoken.md`; the
pinned facts there (axial RoPE θ^(−j/16), θ=10000, pairs 0–15→x+1 / 16–31→y+1, interleaved full-64,
one BF16 round; align_corners=False 4-tap posemb rounded once; CLS = class+cls_pos at (0,0); LayerScale
chain `bf16(res + bf16(γ·update))`; exact-erf GELU; merger 4×1024 → 4096→4096→GELU→4096→2304, no
biases; normalization one-rounded `RN32((v−127.5)/127.5)`) were re-verified against this code.

## 1. What TensorFold is, and license

TensorFold (`ashhart/TensorFold`) is a Zig inference engine with hand-written CUDA kernels
(`mma.sync`, `cp.async`, FP4/FP8 paths) orchestrated through a kernel-image contract registry; the
Inkling 2 Mini text engine (`zig/src/families/inkling2/`) is Jürgen Schmied's PR #4441. The MiaAI-Lab
repos are deployment recipes: the pinned base commit plus 50 consumer `.patch` files. **TensorFold's
LICENSE at `dc2ca8a1` is Apache-2.0, and the recipe repo declares its scripts and patches Apache-2.0**
— compatible with capy-flash's Apache-2.0 (§6). The PR #4640 follow-up is stream-budget/text-engine
work, not vision.

What patch 0016 covers: full decode/preprocessing (PNG/JPEG/WebP, EXIF, alpha, fit, pack), the whole
23-layer tower, the 2×2 merge projector, and per-image splicing into the LM's embedded rows. Weights:
`model.visual.*` BF16 only (rejects other dtypes); `0.59 GiB` matches the pinned 318.3M BF16 params.
Config keys are the checkpoint's own (`native_patch_size=20`, `adapter_merge_size=2`,
`posemb_grid_size`, `projection_hidden_dim`, `projector_bias` **asserted false**,
`text_hidden_size`); head_dim must be 64. Text path is FP4/MXFP8/fp8-configurable; the vision tower is
plain BF16. No CUDA-graph capture of the tower; encoding runs eagerly on the engine stream, one image
at a time, before each prompt pass (resume-aware: images already covered by a prefix are skipped);
per-slot feature buffers (`--vision-image-tokens` default 4096, `--vision-max-images` ≤ 100) keyed by
an identity hash for multi-turn prefix reuse.

## 2. Stage-by-stage walk-through, fp32/BF16 sites, agreement/divergence

Conventions: one image per forward; sequence `[CLS, patches]` with patches packed **host-side in
merge-block order** `(block_row, block_col, my, mx)` — legal because every stage below is rowwise or
permutation-equivariant (posemb and RoPE derive `(r,c)` from the index, attention is unordered over
keys), and it makes the merger's unshuffle free: 4 consecutive rows are one `[T,4096]` view. Attention
fully bidirectional, scale exactly 1/8, GELU exact erf, LN eps 1e-5, all linears fp32-accum.

| Stage | TensorFold realization | vs oracle / 01 / 02 |
|---|---|---|
| Decode & alpha | own Zig PNG/JPEG/WebP decoders, EXIF 1–8; RGBA over the 8×8 checkerboard **204/153** with integer `(v·α + bg·(255−α) + 127)/255` | checkerboard and padding match the pinned processor; integer composite form plausibly equals the HF processor's (FreeToken 942 proved its own composite bitwise-equal to HF) — not bitwise-checked for TF here |
| Fit to token budget | binary-search aspect-preserving shrink when `ceil(h/40)·ceil(w/40) > max_tokens`, Pillow-semantics resize | serving policy, not oracle math; same category as FreeToken's bicubic downscale that 02 says capy must not copy silently |
| Pad & pack | `-1.0` pad on the 0–255 scale, tiles ceil to 40×40, `[P,1200]` f32 in `(my,mx,py,px,ch)` order | matches pinned padding and HF feature order `(py,px,c)` within a patch |
| **Normalization** | `RN32(f32(v)·RN32(2/255) − 1.0)` host-side, then one f32→BF16 `cast` kernel | **structurally the pinned family** (2v/255−1 = (v−127.5)/127.5), *not* vLLM's CLIP BF16 round-trip — the right answer to 01's open question. But the realization is multiply-then-subtract with `RN32(2/255)`: my exact IEEE enumeration (pure Python, same method as 02 §2.7) finds **1 of the 257 input levels (v=127) lands on the neighbouring BF16** (`−0.00390625` vs the oracle's `−0.003936767578125`); an FMA form would match all 257. Pad value `−1.0078431…` → BF16 `−1.0078125` equals the oracle ✓ |
| Patchify | cuBLASLt BF16 `Linear(1200→1024)` no bias, fp32 accum, single BF16 out | same as oracle modulo accumulation order (cuBLASLt algo-dependent; 01's `linear_k_groups` is the bitwise-exact alternative) |
| Posemb + CLS | `tf_ink2_vis_embed`: `src=(i+0.5)·grid/gh−0.5`, floor+1 taps clamped to `[0,grid−1]`, fp32 outer-product weights, 4-tap fp32 dot (left-assoc), **one BF16 round**, then `bf16(patch + pos)`; row 0 `bf16(cls_emb + cls_pos)` | **matches the pinned chain exactly**, including torch's border-clamped tap behaviour; only the dot's association differs from torch's two-stage lerp (≤1-ulp fp32, can flip BF16 at ties). CLS bitwise-equal to oracle |
| ln_pre | `tf_vit_layer_norm`: two-pass fp32 mean/var about the mean, `1/√(var+eps)` by **exact** IEEE `sqrt`+`div`, affine in fp32, one BF16 round | same semantics as torch LayerNorm (fixed warp-butterfly reduction order); then a redundant D2D copy of the result back over x |
| QKV + RoPE | three bias-fused cuBLASLt GEMMs (`bf16(xW+b)`), then `tf_ink2_vis_pack_qkv_rope`: pairs `(2j,2j+1)`, j<16 → `pos_w=col+1`, j≥16 → `pos_h=row+1`, CLS `(0,0)`, `inv_f = powf(θ, −2j/32) = θ^(−j/16)`, `__sincosf(angle)`, fp32 rotate, **one BF16 round** into a packed `[S,3H]` qkv | formula, positions, interleaving and rounding site **agree with every pinned fact**; deviation is only the *approximation* of the trig (`__sincosf` + `powf`, ~1e-6 even at pos ≤ 40) vs torch's fp32 sincos — normally absorbed by the BF16 round, but not bitwise-equal to the oracle |
| Attention | `vision_kernel<64,8>` (an existing upstream framework kernel, shared with SigLIP2/RADIO/MOSS towers): bf16 `mma.sync m16n8k16` QK^T with fp32 accum, K/V double-buffered by `cp.async` (64-key tiles, odd-padded rows, one barrier per tile), scores scaled in fp32 by `__fmul_rn`, online max/sum softmax with `ex2.approx.f32` exp and `div.full.f32` renorm, P packed to BF16 for the P·V mma, output BF16; 128 rows × one head per block, grid `(⌈S/128⌉, 16)`, no mask | same structure and rounding sites as the oracle (fp32 scores/softmax, BF16 P, fp32 accum); approximations (`ex2.approx`, `div.full`, ~2 ulp) vs torch's exact `expf`/div; order-independent so the permuted sequence is fine; bidirectional incl. CLS row ✓; matches vLLM/FreeToken conventions (scale 0.125, CLS in segment) |
| out_proj + LayerScale | bias-fused GEMM, then `tf_ink2_vis_ls_add`: `bf16(x + γ·y)` in fp32 — nvcc's default FMA contraction makes this **one rounding** | **divergence**: the pinned/HF chain is `bf16(res + bf16(γ·update))` (01/02 both pin the double rounding). TF skips the intermediate rounding (and computes the product unfused-in-register); ≤1 ulp per site, 46 sites per image |
| MLP | bias-fused `c_fc(1024→4096)` → BF16 → `pointwise` exact-erf GELU on the BF16 value → BF16; `c_proj(4096→1024)` + bias; LayerScale again | GELU site and roundings **match the oracle exactly** (two rounds: linear out, gelu out); `erff` is the CUDA libm exact form, not tanh |
| Merger | drop row 0; block-packed rows viewed `[T,4096]` → `proj_in 4096→4096` (no bias) → pointwise erf GELU → `proj_out 4096→2304` (no bias), all BF16 with fp32 accum | **matches the pinned merger exactly**, incl. no biases (`projector_bias` asserted false at config parse) and cell-major pooling order made free by the packing |
| Splice | per-slot `[image_tokens, 2304]` BF16 buffer; host-built `map[rows]` row-index; `tf_ink2_vis_splice` row copy over the prompt chunk | same semantics as FreeToken's `index_copy_` and the vLLM prefill-scatter pattern |

FP32↔BF16 summary: inputs f32→BF16 once; every Linear is fp32-accum single-round; LN, posemb-add, RoPE,
softmax P, LayerScale and GELU all keep fp32 math with BF16 storage; the three approximation departures
from the oracle are the `mul-sub` normalization (one bad input level), the single-round LayerScale, and
the SFU intrinsics (`__sincosf`, `ex2.approx`, `div.full`) in rope/softmax. The BF16 P rounding site
was subsequently confirmed against the pinned oracle: the golden's CPU SDPA selects its flash backend,
which rounds the unnormalized exponentials to BF16 (measured: 9.9e-4 from that form vs 2.3e-3 from
FP32 probabilities), so TensorFold's BF16 P matches the oracle's rounding site, not only its math. TensorFold is therefore
**closer to the pinned oracle than vLLM** (no CLIP round-trip) and **closer than FreeToken-as-engine**
(it is native), but it is not bitwise-equal to the oracle at every site.

## 3. Vision fixes in patches 0001–0050

Searched all 50 patches: **only 0016 introduces the vision path, and no later patch changes its
math.** 0017 raises the server's `--vision-max-images` cap 64→100 (plus unrelated grammar/dashboard/
auth fixes); patches 0018/0029/0033/0042 touch vision files only as context (import lists, chunk width
4096→8192 in `mini_model.zig`). The "later fixes" corpus is entirely text-engine (drafting, verify,
MoE tiles, FP8 attention). So there is no post-0016 bug-fix history to mine — 0016 is the whole
vision record, and it carries one unit test (checkerboard 204/153 at (0,0)/(0,8), pad value,
4-patch order) but **no oracle test against transformers**: TF's validation is end-to-end prompt
behaviour (`exact.py`, "vision PASS"), not per-stage numerics.

## 4. Portability verdict

**(b) Math and kernel-strategy reference — the only native CUDA implementation among the three, so
the only one whose *execution structure* is directly comparable to capy; not a code port, and its
three intrinsic-level deviations (above) must not be reproduced.**

- What is worth taking: `vision_kernel<64,8>` as an independent witness that a hand-written
  tensor-core attention at D=64 (bf16 mma, fp32 accum, online softmax, BF16 P) is fast and stable at
  these sizes (it is the same body already running SigLIP/RADIO/MOSS upstream) — a strategy
  cross-check for capy's `packed_softmax_attention` D=64 registration, though capy's own op remains
  the implementation. The four kernels in `ops.cu` are simple `extern "C"` CUDA C with the exact
  rounding chains of §2 (posemb, rope pack, splice) and map one-to-one onto capy's planned ops.
  The cuBLASLt-with-bias-epilogue fusion granularity (bias in the GEMM when the algo supports it,
  else f32 accumulator + separate bias kernel) is a sound pattern for capy's `ops::linear` family.
- The cleverest idea to steal: **pack patches host-side in merge-block order** so the 2×2 merge is a
  contiguous `[T,4096]` view and no device unshuffle exists anywhere — exact by permutation
  equivariance, with posemb/RoPE indexing carrying `(r,c)` through the permuted sequence.
- **Zig does not matter**: every numerical site is in `.cu` files; Zig only orchestrates launches,
  weight binding and preprocessing. The Zig preprocessing (`mini_image.zig`) is a readable spec
  (checkerboard integer composite, binary-search fit, pack order, hash identity) with nothing that
  cannot be re-expressed in C++.
- Not portable / not wanted: the consumer-patch base-commit workflow; the approximation intrinsics;
  eager per-image launches without graphs (vLLM's graph design in 01 remains the engineering model).

## 5. Suggestions for capy-flash and combined recommendation

Stage-by-stage (op mapping unchanged from 01 §5; TF only confirms or adds):

| Stage | guidance |
|---|---|
| Pixel norm | one-rounded `RN32((v−127.5)/127.5)` (02's resolved oracle) — **not** TF's mul-sub form (flips v=127 in BF16), not vLLM's CLIP round-trip; pad `−1` pre-scale is confirmed by TF too |
| Processor | TF's checkerboard integer composite, EXIF, `-1` pad and pack order are a third agreement with the HF processor; keep the HF `pixel_values` contract |
| Patchify | `ops::linear {1024,1200}` registration (cuBLASLt class like TF, or the bitwise `linear_k_groups` order from 01 if e2e bitwise is wanted) |
| Posemb | `ops::vision_pos_embed_add` D=1024 path: TF's `vis_embed` confirms the coordinate form, tap clamping and single-round-before-add semantics capy should emit |
| CLS/ln_pre | `bf16(cls+cls_pos)` + `ops::layer_norm` (exact IEEE div/sqrt in TF is the safe choice; capy should not use `rsqrtf`) |
| RoPE | D=64 `ops::rope` vision profile per 01 §5; compute cos/sin in exact fp32 — TF's `__sincosf` shows what *not* to do under an oracle contract |
| Attention | D=64 `packed_softmax_attention` registration, per-image launches (02's per-image-vs-packed proof + TF's per-image native kernel both validate this); FP64 block-diagonal oracle |
| LayerScale | new op with the **double-rounded** pinned chain — do not copy TF's single rounding even though it is one kernel |
| MLP / merger | `ops::gelu(Exact)` at the confirmed sites; adopt TF's host-side merge-block packing so pooling is a contiguous view; `{4096,4096}`, `{2304,4096}` registrations, no biases |
| Splice | row-scatter per TF/FreeToken/vLLM — all three agree |

Oracle plan (per `docs/maintainer/op-development.md`, weights `gatilin/inkling-2-mini-vision-encoder`):
per-op FP64 oracles as in 01 §5 with the pinned rounding chains; tower end-to-end vs
`transformers.Inkling2VisionModel` at BF16 same-precision-different-bits with 02's acceptance
criterion. TensorFold itself can serve only as a *third cross-check at the tolerance level*, never a
bitwise reference (SFU intrinsics + cuBLASLt order); its value is independent confirmation that
01/02's pinned facts are implementable natively and that the normalization family is reciprocal, not
CLIP. New host unit test worth having: the 257-input normalization enumeration (02 §2.7 method) — it
is what exposes both vLLM's and TF's realization slips.

**Combined recommendation:** 01-vllm governs engineering structure (packing metadata, CUDA-graph
fixed shapes, TP replication); 02-freetoken governs exact numerical semantics (the normalization
constant, rounding sites, double-rounded LayerScale, per-image equality, acceptance criterion);
03-TensorFold governs native kernel strategy (mma attention at D=64, bias-epilogue GEMM fusion, the
merge-block packing trick) and independently corroborates both. Where they conflict, the
transformers oracle governs and TF's three deviations (norm realization, single-round LayerScale,
approximation intrinsics) are documented and dropped.

## 6. License and CONTRIBUTING posture

Apache-2.0 on both TensorFold and the consumer patches — no license conflict with capy's Apache-2.0.
As in 01/02, take structure and math (not copyrightable expression); nothing here needs transcription.
If the `ops.cu` kernels were ever transcribed closely, keep SPDX/copyright headers and mark derived
(Apache-2.0 §4); using TensorFold only as behaviour/tolerance reference, like transformers as oracle,
needs only a source reference in the test. `CONTRIBUTING.md`'s "one fast path" still says: one
LayerScale op, one RoPE profile, one attention geometry — TF's separate-q/k/v + pack kernel is a
launch layout, not an extra capy path.

## Summary verdict

TensorFold's `inkling2_vision` (patch 0016 only; untouched by fixes 0017–0050) is the only native
CUDA baseline: a per-image eager pipeline with a real tensor-core attention (`vision_kernel<64,8>`)
and plain CUDA-C glue kernels that reproduce the pinned oracle semantics at almost every stage
(reciprocal-family normalization, align_corners=False single-round posemb, θ=10000 axial pairwise
RoPE with the pinned pair/axis split, exact-erf GELU, bias-free merger in the pinned order), and it
validates per-image launches and BF16 mma attention natively. Its three deviations from the oracle —
the `·(2/255)−1` realization that flips input level v=127 in BF16, the single-rounded LayerScale, and
`__sincosf`/`ex2.approx` intrinsics — are exactly the sites capy must implement per 02's pinned
chains instead. Verdict: math + kernel-strategy reference, Zig irrelevant, no code port; the combined
authority is 01 for structure, 02 for exact numerics, 03 for native kernel strategy, transformers for
everything.
