# vLLM's Inkling 2 vision encoder as a capy-flash porting baseline

Evaluated at vllm commit `94e09ea83` (PR vllm-project/vllm#67325, head `f12c7422`).
Numerical authority: huggingface/transformers `main` — `models/inkling2/modeling_inkling2.py`
(`Inkling2VisionModel` and friends) and `vision_utils.py`. Config facts cross-checked against the
architecture brief (hidden 1024, 23 layers, 16 heads × D 64, MLP 4096, posemb 32×32, native patch
20, merge 2, merger 4096→4096→2304, no projector bias, 318.3M BF16).

## 1. What the vLLM implementation covers

Encoder plus its own preprocessing; no HF processor reuse; no TP sharding; CUDA-graph support.

| File (vllm/models/inkling2/) | Content |
|---|---|
| `nvidia/vision.py` (285 lines) | `Inkling2VisionEncoder` module tree mirroring checkpoint names (`model.visual.*`; q/k/v fused into `qkv_proj` by `load_weights`), `VisionMetadata` (meta `[T,4]` y/x/h/w with `y=x=-1` on CLS rows, `patch_rows`, `pixel_offsets`, `pool_rows`, `cu_seqlens`), host metadata builder in numpy packed into one pinned H2D copy, `encode()` = gather→patchify→embed→23 layers→pool→proj |
| `nvidia/ops/vision.py` (347 lines) | Triton kernels: `gather_patches` (raw uint8-scale pixels → CLIP norm → [-1,1] remap), `embed_tokens` (bilinear posemb + CLS + ln_pre + ln_1 fused), `apply_rotary_qk_` (in-place interleaved 2-D RoPE on qkv), `scaled_residual_norm_` (layerscale residual + next-layer LN fused) |
| `nvidia/ops/linear.py` | `linear_k_groups`: Triton bf16 GEMM with fp32 accumulation in ordered 1024-wide K groups, chosen on SM120 to reproduce the *torch eager reference* accumulation order bit-for-bit instead of cuBLAS |
| `processing.py` (257 lines) | Own decoder: PIL/bytes → RGB (RGBA composited on an 8×8 checkerboard, JPEG EOF repair), pad to the ceil(h/40)×ceil(w/40) grid with **-1 on the 0–255 scale**, emit BF16 raw `[Σh·w,40,40,3]` + `vision_grid_thw`; prompt update expands `<|content_image|>` + h·w pad tokens |
| `nvidia/model.py` | Encoder replicated on every TP rank (no all-reduce in the vision path); `SupportsEncoderCudaGraph`: one graph per output-token budget (64 … max), fixed-shape per-row kernels, padded rows are dead zero-length sequences never pooled; `max_seqlen = meta.rows` at replay |
| `configs.py`, `tests/models/inkling2/test_vision.py` | vision_config keys (`native_patch_size`, `adapter_merge_size`, `projection_hidden_dim`, `projector_bias`, `posemb_grid_size`); tests: packed multi-image == per-image eager (atol/rtol 2e-2), `gather_patches` **bitwise** == CPU processor reference, CUDA-graph replay **bitwise** == eager |

Not covered: vision-weight quantization (all BF16), video (asserts t==1, ignores `temporal_patch_size=2`
because stills' frames are equal), windowed attention (none exists), any end-to-end bitwise test
against the HF model.

## 2. Stage-by-stage math, oracle match, and fp32/BF16 boundaries

Conventions shared by both implementations: packed rows per image = [CLS, patches];
`cu_seqlens` segments include the CLS (`h·w + 1`, int32); attention fully bidirectional per image;
scale exactly `64^-0.5 = 0.125`; GELU is exact erf (`F.gelu` default), matching `hidden_act="gelu"`.

**Pixel normalization (vLLM-only fusion).** `gather_patches`: per channel
`out = bf16(2 * (bf16((v/255 − clip_mean)/proc_std) * std + clip_mean) − 1)`, every step fp32 with
`enable_fp_fusion=False`, two explicit BF16 round points (after CLIP divide, and on store); feature
order `(py, px, c)` in the 1200-vector, matching the HF processor's
`reshape(-1,m,20,m,20,3).transpose(2,3)`. HF does not do this remap inside the model: its
torchvision processor (class defaults mean/std 0.5) emits `(v/255−0.5)/0.5 = 2v/255−1` directly.
The two agree in value to <1 BF16 ulp but can differ in bits (~bf16 quantization of the round-trip
plus float32-rounded `_PROCESSOR_CLIP_STD` ≠ float64 `_CLIP_STD` on 2 of 3 channels). **The gatilin
repos are gated (401), so the checkpoint's `preprocessor_config.json` could not be checked on the
Hub — capy must verify locally which normalization the reference processor performs.**

**Patchify.** `Linear(1200→1024, no bias)`, BF16 in/out, fp32 accumulation; on SM120 via
`linear_k_groups` (fp32 per 1024-wide K group, summed in order, bias added in fp32, one BF16
rounding). Oracle: identical linear; match modulo accumulation order.

**Posemb interpolation.** Both resample the 32×32 table with align_corners=False bilinear:
HF `get_vision_interpolation_indices_and_weights` → per-axis `src = (i+0.5)·32/size − 0.5`, taps
`floor/floor+1` clamped to [0,31] (border padding), weights `(1−|src−floor−off|).clamp(min=0)`,
outer-product 4 taps, `(BF16 rows × FP32 weights).sum` in FP32, **rounded to BF16 once**, then BF16
add onto the patch embedding. vLLM `_embed_kernel` clamps `coord` to [0,31] first and does a
separable two-stage `_lerp` with `tl.fma` in FP32 — mathematically identical (border-clamped taps +
zero weights reproduce the clamp), BF16-rounded once before the same FP32 add. Match except ≤1-ulp
FP32 differences near grid borders.

**CLS row.** `class_embedding + cls_position_embedding`: vLLM FP32 add then BF16; HF BF16 tensor add
(fp32 per-element arithmetic) — bit-identical.

**ln_pre / per-layer LNs.** FP32 mean/var/affine, BF16 storage — torch `LayerNorm` opmath vs vLLM
`_layer_norm` (sum/D, `rsqrt(Σdiff²/D + eps)`, `fma(w, diff·rstd, b)`); same math, differing FP32
reduction order; eps all `layer_norm_eps` (1e-5/1e-6 per checkpoint; vLLM asserts ln_pre.eps ==
ln_1.eps). vLLM additionally fuses the *next* layer's `ln_1` into the preceding fused kernel —
no semantic change.

**RoPE construction (exact formula).** Per head, 32 interleaved channel pairs `p`; 16 frequencies
`f[j] = θ^(−j/16)`, θ=10000 (HF: `1/(θ^(arange(0,32,2)/32))` in FP32 = same 16 exponents j/16;
vLLM: Python float64 `10000.0**(−dim/64)`, dim=0,4,…,60, rounded to FP32 — potential 1-ulp
constant differences). Pairs **0..15 use the native x (width) coordinate, pairs 16..31 the native y**
(HF: `cat([freq_w, freq_h]).repeat_interleave(2)` after `cos/sin` in FP32; vLLM: `axis = pair < 16`).
Angle = `(index + 1) · f` — patches 1-indexed, **CLS sits at 0** (cos 1, sin 0, q/k unchanged);
rotation `(e,o) → (e·cos − o·sin, o·cos + e·sin)` over the full 64 dims, no partial rotation.
Boundaries: vLLM loads BF16 q/k from the fused qkv, rotates in FP32, stores back to BF16 (one
rounding); HF casts BF16→FP32, `(q·cos)+(rot(q)·sin)` with separate FP32 roundings, back to BF16.
Same math, ≤1-ulp FP32 drift before the shared BF16 boundary. cos/sin via `tldevice` (CUDA libdevice)
vs torch may add a few ulps in FP32 — inside oracle tolerance.

**Attention.** q/k/v/out projections with biases (fused qkv in vLLM), then FA varlen
(`flash_attn_varlen_func`, FA2 on SM120 / FA3 on SM90 / tml FA4 on SM100): BF16 q/k/v, FP32 online
softmax, scale 1/8, causal=False, one segment per image including CLS. The HF eager path softmaxes
in FP32 **then casts probabilities to BF16 before @V** — an extra rounding that FA (vLLM, and HF's
own FA path) does not have. Semantics identical; accumulation order differs from any reference.

**LayerScale + residual.** HF: `residual + lambda·attn` with BF16 tensors, i.e.
`bf16(res + bf16(γ·update))` (per-element fp32 arithmetic, two roundings). vLLM's
`scaled_residual_norm_` reproduces that chain exactly: `_bf16(hidden + _bf16(update·γ))` in FP32,
then optional next-LN. **Bit-identical rounding chain to the oracle** — the one stage worth
reproducing op-for-op.

**MLP.** `c_fc 1024→4096 (+bias)` → exact-GELU (BF16 storage, fp32 opmath inside torch/Triton) →
`c_proj 4096→1024 (+bias)`. Identical in both; matches `ACT2FN["gelu"]`.

**Merger.** Gather patch rows in merge-block order `[(0,0),(0,1),(1,0),(1,1)]` per LM token, view as
4096, `proj_in 4096→4096 (no bias)` → exact GELU → `proj_out 4096→2304 (no bias)`. vLLM's `pool_rows`
gather equals HF's `hidden[patch_index].reshape(−1, 4096)` because HF stores patches in merge-block
order and vLLM gathers them back from native raster order. Match (pure gather + two linears).

**Token-order note (not a difference).** vLLM packs patches in native raster (y,x) order; HF packs in
merge-block order. Attention is fully bidirectional per image and both attach posemb/RoPE by absolute
coordinate, so intermediate order is irrelevant and the merged output order is the same.

## 3. Differences / quirks vs the transformers oracle

1. **Preprocessing pipeline split.** vLLM ships raw uint8-scale BF16 pixels with **-1 raw padding**
   and normalizes in-kernel as the "former CPU CLIP step" (fp32 divide by float32-rounded std, BF16
   round, remap with float64-rounded std). HF's processor pads raw with -1 then emits `2v/255−1`
   (mean/std 0.5 defaults). Padded cells land at ≈−1.008 in both; interior pixels differ by ≤1 BF16
   ulp. Whether HF's shipped `preprocessor_config.json` overrides 0.5 with CLIP constants is
   **unverified (gated repo)**; vLLM itself never tests bitwise against HF `Inkling2VisionModel`
   (its per-image test uses 2e-2 tolerance; its bitwise test uses its own CPU reference).
2. **Bilinear borders**: coord clamp vs border-tap clamping + weight clamping — equal values, ≤1 ulp.
3. **Eager-attention prob→BF16 rounding** exists only in HF eager, not in vLLM/FA; capy's oracle is
   the naive FP32/FP64 formula per `op-development.md`, so neither boundary is binding.
4. **`inv_freq` constant derivation** FP32-pow (HF) vs FP64-literal (vLLM): possible 1-ulp constants.
5. **`max_seqlen` quirk**: eager uses `max(257, total_patches+1)`, not the true max segment; legal
   (FA bound only); graph replay uses `meta.rows` to bound every padded packing.
6. **SM120 `linear_k_groups`** exists to reproduce torch-eager accumulation *bits* on RTX-50-class
   hardware (16×32×32 mma tiling, ordered 1024-K groups, `mov.b32` barriers against folding); it is
   evidence about what vLLM considers "reference bits", not something capy must copy — capy qualifies
   against the mathematical oracle, not cuBLAS order.
7. No approximations: exact erf GELU, no TF32, fp-fusion disabled where rounding points matter.
8. vLLM asserts t==1 (stills only) and BF16 pixels; qkv bias load requires all 3 shards.

## 4. Portability verdict

**(b) Math reference with an (a)-quality structure port — not a code port.**

- Direct code port is impossible/pointless: Triton + Python + FlashAttention + vLLM plumbing inside
  vLLM's scheduler/CUDA-graph/processor framework; capy owns C++/CUDA ops with its own contracts, and
  the family-separation rule means the Inkling spine lives in `src/models/inkling2/` regardless.
- The **math is oracle-faithful and its rounding boundaries are documented in one place**, including
  the two boundaries the transformers file only implies (layerscale double rounding; posemb
  single-round-then-add). Use it as the specification skeleton.
- The **structural design transfers well**: host-built row-indexed metadata in one pinned copy,
  CLS-inside-segment packing, in-place RoPE on a fused QKV buffer, next-LN fused into the residual
  kernel, pool-row gather, dead padded rows for fixed-shape CUDA-graph capture, and a TP-replicated
  encoder (capy's Inkling2 runs `--tp 2`: replicate the 636 MB BF16 tower on both boards rather than
  sharding it — vLLM shows this needs no collective).
- Residual gaps are exactly the audit facts: attention D=64 registration (plus unequal-segment
  handling), RoPE D=64 vision profile, no LayerScale op, posemb D=1024 path, per-shape linear
  registrations. vLLM's design choices give a credible answer to each (below), not code.

## 5. Concrete implementation suggestions for capy-flash

Stage → op mapping (`src/models/inkling2/` owns the spine):

| Stage | capy op / new work |
|---|---|
| Processor/metadata | Host-side builder (numpy-equivalent C++): native `(y,x,h,w)` meta, patch_rows, pixel_offsets, pool_rows, cu_seqlens; extend `vision_pos_embed` host weights to align_corners=False bilinear (`src=(i+0.5)·32/size−0.5`, 4 corner taps+FP32 weights — capy's op takes exactly `indices[4,P]`+`weights[4,P]`) |
| Pixel gather+norm | Do it on the host per the HF processor (emit BF16 `2v/255−1`, pad −1) **after** checking the local checkpoint's `preprocessor_config.json`; keep the tower input contract = HF `pixel_values`. A device kernel reproducing vLLM's exact CLIP-bf16 round-trip is an optional later optimization, not needed for oracle qualification |
| Patchify 1200→1024 | `ops::linear` + new `ShapeEntry{1024,1200}` registration; then `ops::add_bias`? — no bias: none. Rows = native patches |
| Posemb | `ops::vision_pos_embed_add` on patch rows only (CLS rows written separately); add a D=1024 warp/CTA fast path next to the existing D=1152 ones |
| CLS rows + ln_pre | `ops::scatter`/`copy_rows` to place CLS (`class+cls_pos`, one BF16 rounding) and patch rows; `ops::layer_norm` (affine, eps) for ln_pre |
| QKV | `ops::linear` (`{3072,1024}`) + `add_bias`; out_proj `{1024,1024}`+bias |
| RoPE | New registered vision profile on `ops::rope`: head_dim=rotary_dim=64, pairs 0..15 → axis W, 16..31 → axis H, `θ^(−2j/32)`, positions I32 `[T,2]` = `(y+1,x+1)` with CLS (0,0). The existing D=72/18+18 contract extends naturally |
| Attention | `packed_softmax_attention` is *semantically* right (bidirectional block-diagonal) but needs (i) a `D=64,H=16,scale=1/8` geometry registration and (ii) a strategy for unequal per-image lengths: launch per image (segments ≤ 257 rows; ≤16 concurrent requests × images is cheap) or bucket equal-size images — avoid varlen kernel work unless profiling says the per-launch overhead matters. Qualify against the naive FP64 block-diagonal softmax oracle |
| LayerScale/residual | **New small op** `layerscale_residual_add(res, update, γ) -> bf16(res + bf16(γ·update))`, optionally fused with the following `layer_norm` exactly as vLLM's `scaled_residual_norm_` does (defer next ln_1 into the kernel) |
| MLP | `ops::linear` `{4096,1024}` + bias → `ops::gelu(Exact)` → `ops::linear` `{1024,4096}` + bias; new registrations |
| Merger | Gather pooled rows in merge-block order (`embed_gather`/`copy_rows`; 4 consecutive rows per output token → view 4096) → `{4096,4096}` → `gelu(Exact)` → `{2304,4096}`; then the family's existing prefill-scatter pattern into text embeddings |

FP32 boundaries to reproduce (qualification anchors): LN stats+affine FP32→BF16; posemb FP32 weighted
sum rounded to BF16 **before** the residual add, which then rounds once more (two boundaries; the
fused single-round form this note originally accepted is a different rounding form, not a free
optimisation — it changes 8.8e-4 of the embedding on the real `val6x6` inputs and is rejected by the
Op's cancellation fixture, so `vision_pos_embed_add` implements both boundaries); RoPE FP32
angles/cos/sin/rotation, one BF16 rounding;
attention FP32 scores+softmax, exact 0.125 scale; LayerScale double rounding; erf GELU with FP32
opmath on BF16; linear FP32 accumulation with FP32 bias before the single output rounding.

Test plan (tower-only weights: `gatilin/inkling-2-mini-vision-encoder`):

1. Per-op oracles per `docs/maintainer/op-development.md`: new LayerScale op, RoPE D=64 profile
   (naive FP64 rotation formula, incl. CLS position 0), D=64 packed attention (FP64 per-segment
   softmax incl. the CLS row), posemb D=1024 (4-corner FP64), gelu exact, linears at new shapes.
2. Tower end-to-end against `transformers.Inkling2VisionModel` (BF16, eager per-image SDPA path)
   on HF-processed `pixel_values` + `image_grid_thw`: grids covering non-square, `w ≡ 2 (mod 4)`
   (merge alignment), 1×1 tokens, padded borders, multi-image packed batches, and the packed-vs-
   per-image identity test (vLLM's test is a good template). Criterion: cosine/max-abs at BF16
   same-precision-different-bits level; per-layer intermediate comparison at the rounding anchors.
3. Preprocessing bitwise test only once the local `preprocessor_config.json` pins the reference
   (HF 0.5-norm vs vLLM's CLIP round-trip); until then treat pixel prep as an open question.
4. Metadata builder: host unit test vs the numpy logic (offsets, pool order, cu_seqlens with CLS).

## 6. License and CONTRIBUTING posture

vLLM is Apache-2.0 (each file above carries `SPDX-License-Identifier: Apache-2.0`); capy-flash's
LICENSE is also Apache-2.0, so there is no license conflict in taking code — but `CONTRIBUTING.md`
("one fast path", issues-first, and the maintainer may "preserve the report or core idea and
implement it independently within the current architecture") favors taking **structure and math**,
which are not copyrightable expression. Recommendation: reimplement the stages as capy-idiomatic
CUDA/C++ from the specifications in §2–§3; where a kernel is transcribed closely from the Triton
files (e.g. the fused embed/scaled-residual rounding chain), keep the original SPDX copyright lines
and mark the file as derived/modified, per Apache-2.0 §4. The transformers oracle (Apache-2.0) is
used only as a test oracle, which needs no attribution beyond a reference in the test source.

## Summary verdict

vLLM's encoder is the best available engineering reference: it matches the transformers oracle at
every semantic stage and makes every BF16 rounding boundary explicit, and its packing/graph/TP design
maps cleanly onto capy's Inkling2 family spine. It is not directly portable code; the porting work
is five concrete capy gaps (D=64 attention geometry, unequal segments, D=64 RoPE, a LayerScale op,
D=1024 posemb path, plus linear shape registrations), and one open question that must be settled
locally: which pixel normalization (HF 0.5-norm vs vLLM's CLIP bf16 round-trip) the gatilin reference
processor actually performs.
