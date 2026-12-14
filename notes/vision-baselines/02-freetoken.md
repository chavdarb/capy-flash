# FreeToken's Inkling 2 vision tower as a capy-flash porting baseline

Evaluated at FreeToken PR **#942** (`feat(inkling2_loop): add inkling-2-mini support`, branch commit
`30ca54f8`, PR head `3daae391`, closed unmerged → `python/freetoken/models/inkling2_loop/vision.py`,
246/247 lines) and PR **#957** (`feat(inkling2): serve inkling 2 mini`, head `3e5017b8`, **merged
2026-11-27** → `python/freetoken/models/inkling2/vision.py`, 142 lines, the code actually in `main`).
Both files, their base classes (`layers/base.py`, `layers/linear.py`, `layers/norm.py`,
`layers/quantization/linear/unquantized.py`, `models/weight_stream.py`), the processors, the weight
loaders, `engine/engine.py::_run_mm_encoder`, `mm/encoder_cache.py`, the tests, plus
transformers `main` (`modeling_inkling2.py`, `vision_utils.py`, `image_processing_inkling2.py`,
`image_processing_backends.py`, `configuration_inkling2.py`) and the shipped HF checkpoints were read.
Cross-checked against `notes/vision-baselines/01-vllm.md`. Nothing was executed here: the pixel-value
enumerations in §2.7 are my own exact IEEE FP32/BF16 emulation in pure Python, not a torch run.

## 1. What FreeToken is, and what its implementation covers

FreeToken (FlashML-org, 18k stars, arXiv 2608.16157) is an **edge-native MoE serving engine written in
Python on PyTorch 2.14**: ops are `torch`/`torch.nn.functional`, Triton kernels
(`kernel/triton/*`, incl. an 810-line `inkling2.py` for the text tower), CUDA C++ extensions
(`kernel/csrc/cpu_moe`), with optional FlashInfer / `sgl_kernel` / `flashlib` / `fla` backends.
`pyproject.toml`: `license = "Apache-2.0"`, `Environment :: GPU :: NVIDIA CUDA`, Linux + RTX 30/40/50
(ROCm gfx1201 mentioned in comments). **No Metal backend, no C++ engine, no CUDA-graph capture of the
encoder.** `transformers>=5.18,<5.19` is a hard dependency, so its oracle is available in tests.

| Area | File | Content |
|---|---|---|
| Tower (942, unmerged) | `models/inkling2_loop/vision.py` (246) | `VisionConfig`+`parse_vision_config`, `patch_grid`, `_bilinear_taps`/`position_taps`, `Inkling2VisionEmbeddings/Attention/MLP/Layer/Backbone/Model`, `place_weights("gpu"/"host")`; attribute paths = checkpoint names under `model.visual` so tensors load by name |
| Tower (957, in `main`) | `models/inkling2/vision.py` (141) | rewritten: fused `qkv`, `F.interpolate` posemb, packed multi-image with per-image `torch.split` SDPA, boolean CLS-drop, FreeToken names (`lambda_1`, `layernorm_before`) + `weight.py` renames |
| Processor | `mm/processors/inkling2.py` | PIL → RGB with an 8-pixel 204/153 checkerboard alpha composite, pad bottom/right with `-1` on the 0–255 scale, normalize, cut into `[rows*cols, 40, 40, 3]` cells; `MMItem(feature=bf16, model_specific_data={"grid_thw":[1,rows,cols]})`, content hash, prompt expansion of `<\|unused_200054\|>` into `rows*cols` tokens. 957 adds `--mm-image-max-tokens` (bicubic downscale) |
| Weights | `models/inkling2/weight.py` | `model.visual.*` → FreeToken names (`_VISION_TOP`, `_VISION_LAYER_LEAVES`: `ln_1→layernorm_before`, `mlp.c_fc→fc1`, `ls_1.gamma→lambda_1`, `proj_in→merger_in`); **`iter_weights` raises for `tp_size > 1`** → Inkling 2 is TP=1 only |
| Serving | `engine/engine.py`, `mm/encoder_cache.py`, `models/inkling2/model.py` | `Inkling2LoopForConditionalGeneration.place_encoder_weights(mode)` → `visual.place_weights(mode)`; `encode(item)` = `visual.forward(item.feature, [item.grid_thw])` **one image at a time**; `EncoderCache` keyed by content hash (pinned-CPU or GPU), `mm_gather_plan` → `torch.cat` → `batch.mm_embeds` → `index_copy_(0, batch.mm_rows, …)`; `_warmup_encoders` with dummy items |
| Streaming | `models/weight_stream.py` | `BlockWeightStreamer`: pinned host bank of all 23 blocks + **two device staging buffers**, double-buffered H2D on a copy stream with events; `--mm-encoder-weights host` keeps the 636 MB BF16 tower out of VRAM |
| Tests | PR 942 `tests/models/inkling2_loop/test_inkling2_vision.py` (224) | processor **bitwise** vs `Inkling2ImageProcessor` over 7 image modes/sizes; tower vs HF `Inkling2VisionModel` (`sdpa`) at **rtol=atol=1e-5 in FP32**, random weights, two grids, **per-image forwards vs the reference's packed batch**, `placement` gpu *and* host; on the checkpoint: BF16 tower vs the reference's own BF16-vs-FP32 error (`rel(got) ≤ 1.25·rel(want16)`) |

Not covered: vision-weight quantization (all BF16), video (`t == 1` asserted, `temporal_patch_size=2`
ignored), TP sharding of the tower (all linears are `LinearReplicated`), CUDA-graph capture, and —
in `main` — **any oracle test of the tower**: PR 957 ships `tests/models/inkling2/{test_kernels,
test_prefix_cache,test_weight}.py` and a processor unit test that asserts against its own formula, not
against transformers. The oracle-tested artifact is PR 942's branch, not `main`.

## 2. Stage-by-stage math, and is "the math follows transformers … including where it computes in fp32" true?

True — and stronger than the wording suggests: every primitive is the *same torch op* the reference
uses, so FreeToken is op-for-op equal to `Inkling2VisionModel`, not merely semantically equal.
`LinearReplicated` without a quant config is `F.linear(x, w, b)`; `LayerNorm` is `F.layer_norm`;
activation is `F.gelu` (default exact erf, matching `hidden_act="gelu"`); attention is
`F.scaled_dot_product_attention`; LayerScale is plain `x + gamma * update` on BF16 tensors.

| Stage | transformers oracle | FreeToken 942 / 957 | FP32↔BF16 boundary |
|---|---|---|---|
| Pixels in | `pixel_values.to(self.dtype)` (model forward), input `(N,40,40,3)` cells | `pixel_values.to(weight.device, weight.dtype)` | one BF16 round; processor already emits BF16 (957 hashes the BF16 buffer, "the tower casts pixels to its own dtype first") |
| Patchify | `patches.reshape(-1,m,p,m,p,C).transpose(2,3).reshape(-1,1200)` → `Linear(1200→1024, bias=False)` | **same reshape/transpose expression**, same `F.linear` | FP32 accumulate, one BF16 out; inner order `(py, px, c)` = vLLM's |
| Posemb | `get_vision_interpolation_indices_and_weights(mode="bilinear", align_corners=False, spatial_merge_size=2)`; `(table[idx] * w[:,:,None]).sum(1)` FP32 → `.to(bf16)` → BF16 add | 942: line-for-line reimplementation (`src=(i+0.5)*side/size−0.5`, taps `floor+{0,1}` clamped, `w=(1−|src−floor−off|).clamp(min=0)`, outer product → `[P,4]`+`[P,4]`), then **the same `(table[idx]*w).sum(1)`** → 957: `F.interpolate(table.float(), …, align_corners=False)` on the FP32-upcast table, then one `.to(dtype)` | identical real value; 942 matches HF's 4-tap FP32 sum, 957 is FP32-separable so ≤1 FP32 ulp from it; both **one BF16 round before the BF16 add** |
| CLS row | `(class_embedding + cls_position_embedding).to(dtype)`, broadcast to every image start | identical | BF16 tensors, per-element FP32 add, one round |
| `ln_pre` / `ln_1` / `ln_2` | `nn.LayerNorm(eps=layer_norm_eps=1e-5)` | `F.layer_norm(x, (H,), w, b, eps)` | same aten kernel ⇒ bit-identical (FP32 opmath, BF16 store) |
| Q/K/V + out | 4 × `nn.Linear(1024→1024)` **with bias** | 942: same 4; 957: one fused `qkv` `[S,3H]` + `out_proj` | `F.linear`: FP32 accumulate, bias in FP32, one BF16 round (fused-vs-separate GEMM can drift ≤1 ulp) |
| RoPE | `inv_freq = 1/(θ^(arange(0,32,2)/32))` FP32 (`θ=10000`, from the mixin default — the checkpoint's `vision_config` carries no `rope_parameters`); `freqs = pos[...,None].float()*inv_freq`; `cos/sin` in FP32; `cat([freq_w, freq_h]).repeat_interleave(2)`; `(q*cos)+(rot_pairwise(q)*sin)` in FP32 → `.to(bf16)` | **byte-for-byte the same expressions** (`_rope`/`_rope_tables`, `_rotate_pairwise`/`_rope`); 942-head builds `inv_freq` on CPU like the reference | same: FP32 angles/cos/sin/rotation, **one BF16 round** |
| Positions | `get_vision_position_ids(patch_grid_thw, merge)` block-major, `+1` on patch rows, CLS rows `(0,0)` | `patch_grid(rows,cols,m)` / `_patch_positions` `rc`, `+1`, CLS `(0,0)` | integer, exact |
| Attention | per-segment `F.sdpa` (non-FA path splits `cu_seqlens`), `scale = head_dim**-0.5 = 0.125`, `is_causal=False`, segment = `4·h·w+1` incl. CLS (P_sub = 4·h·w sub-patches) | 942: whole-sequence SDPA (one image); 957: the **same per-image `torch.split` loop** | BF16 q/k/v; the pinned CPU flash backend rounds the **unnormalized exponentials** to BF16 before P·V with an FP32 denominator (measured on torch 2.15.0: bit-equal to `FLASH_ATTENTION`, 2.3e-3 rel from FP32 probabilities, 9.9e-4 from the BF16-exponential form); HF eager instead rounds normalized probabilities (a third form). The oracle and both copies share the flash form |
| LayerScale | `residual + lambda_1 * attn`, BF16 | `x + self.lambda_1 * …` (942: `ls_1.gamma`) | **`bf16(res + bf16(γ·update))`** — same two-rounding chain, because it is literally the same expression |
| MLP | `fc1(1024→4096)`+bias → `ACT2FN["gelu"]` → `fc2(4096→1024)`+bias | `c_fc`/`c_proj` (942) `fc1`/`fc2` (957) → `F.gelu` | FP32 opmath on BF16 for GELU; linears as above |
| Merger | `hidden[patch_index].reshape(-1, merge²·1024)` → `Linear(4096→4096, bias=projector_bias=False)` → gelu → `Linear(4096→2304, no bias)` | 942 `x[1:].reshape(rows*cols,-1)`; 957 boolean `keep` mask then reshape → `proj_in`/`merger_in` → gelu → `proj_out` | pure gather + two bias-free linears; identical pooling order (cells raster, inner 2×2 raster) |

**Pixel normalization — the question left open by 01-vllm.md, now settled.**
`thinkingmachines/Inkling-2-Mini/processor_config.json` (and the tower-only mirror's copy) is
`do_rescale: true, rescale_factor: 0.00392156862745098, image_mean = image_std = [0.5,0.5,0.5],
do_normalize: true, do_convert_rgb: true, size 40×40` — **no CLIP constants anywhere**.
`Inkling2ImageProcessor._preprocess` pads with `-1.0` on the 0–255 scale, then calls
`rescale_and_normalize`, and `TorchvisionBackend._fuse_mean_std_and_rescale_factor` **fuses the
rescale into mean/std**: `mean = std = 0.5 · (1/(1/255)) = 127.5` (FP32), rescale skipped. So the
reference is exactly `RN32((v − 127.5)/127.5)` = `2v/255 − 1` with **one** FP32 rounding, cast to BF16
by the model. FreeToken 942 documents and implements precisely this folded form — which is why its
`torch.equal(tiles, want["pixel_values"])` test really is bitwise. FreeToken 957 uses the unfused
`RN32((RN32(v/255) − 0.5)/0.5)`; enumerating every padded byte `v ∈ {−1} ∪ [0,255]`: **128/257 differ
from the reference in FP32 by 1 FP32 ulp, and 0/257 differ after the BF16 cast.** So both are correct
at the precision the tower consumes; vLLM's CLIP round-trip is an unnecessary perturbation, and capy
can compute `bf16(RN32((v − 127.5)/127.5))` on the host (pad cell → `−1.0078125` BF16, `v=0` → `−1.0`,
`v=255` → `+1.0`; all 257 inputs give distinct BF16 values).

## 3. Agreement / divergence

| Pinned fact (from 01-vllm.md, verified in transformers `main`) | FreeToken |
|---|---|
| 16 freqs `θ^(−j/16)`, θ=10000; pairs 0–15 use `(x+1)`, 16–31 use `(y+1)`; interleaved full-64 rotation | **AGREES** — same `inv_freq` formula, `cat([f[:,1], f[:,0]])`, `repeat_interleave(2)`, `rotate_pairwise` |
| FP32 RoPE with one BF16 round | **AGREES** (942 comment says it explicitly) |
| CLS at rope position `(0,0)`, patches 1-indexed | **AGREES** in both PRs |
| `align_corners=False` bilinear posemb, 4 corner taps, FP32 weights, one BF16 round before the add | **AGREES (942 exactly, tap-for-tap)**; 957 equal in real value via `F.interpolate`, differing only in FP32 accumulation order |
| LayerScale chain `bf16(res + bf16(γ·update))` | **AGREES** — same torch expression as the oracle, no fusion to break it |
| exact-erf GELU | **AGREES** (`F.gelu` default; `parse_vision_config` rejects any other `hidden_act`) |
| merger pooling order = cell-major, inner 2×2 raster; `4096→4096→2304`, no bias | **AGREES** (957 additionally raises on `projector_bias=True`) |
| packed per-image bidirectional attention, `cu_seqlens` incl. CLS | 942 **sidesteps it** (one image per forward); 957 reproduces HF's split loop but keeps `lengths` instead of `cu_seqlens`, and drops CLS with a mask |
| pixel normalization is HF 0.5/0.5 (open in 01-vllm.md) | **RESOLVED — FreeToken 942 is bitwise-equal to the reference processor**; the shipped `processor_config.json` confirms mean/std 0.5, rescale 1/255 |
| TP replication of the encoder (vLLM: replicated, no collective) | **DIFFERS** — FreeToken's loader refuses `tp_size > 1`, so it never exercises the two-board case |
| CUDA-graph-capable encoder with fixed-shape capture and dead padded rows (vLLM) | **DIFFERS** — the tower is eager, run once per image right before the LM forward |
| vLLM's host-built row-indexed metadata packed into one pinned H2D copy | **DIFFERS** — FreeToken rebuilds taps/positions/keep-mask **on device per forward, per image** (allocation-heavy; fine for Python, not for capy) |
| eager-vs-FA prob→BF16 rounding (HF eager only) | neither 942 nor 957 has it; both use SDPA backends like the oracle path they test |

FreeToken quirks worth knowing: `_LayerScale` is a weight-holder `BaseOP` with `forward = None`
(the multiply happens in the layer); `BaseOP` is a hand-rolled `state_dict`/`load_state_dict` over
plain attributes (no `nn.Module`), which is why the tower loads by checkpoint name; PR 942's
`place_weights("host")` rebinds tensor attributes to staging-buffer views inside the layer loop —
correct but only because nothing else reads them concurrently.

## 4. Portability verdict

**(b) Math reference — with a handful of structural ideas worth taking; not a code port, and a
slightly *weaker* engineering reference than vLLM's.**

- Nothing is portable as code: Python + torch ops + SDPA backends inside FreeToken's
  `BaseOP`/`quant_method`/`MMProcessor` framework. The oracle facts it encodes are the same facts
  01-vllm.md extracted, so it cannot beat vLLM as a kernel-design source (no D=64 kernel, no
  LayerScale op, no packing metadata, no graph strategy).
- What it **adds** beyond vLLM, and this is the real value:
  1. **Independent confirmation that every rounding site is exactly HF's**, because it uses the same
     torch ops instead of reimplementing them — the cheapest possible cross-check of 01-vllm.md's
     §2, and it flags one vLLM-specific deviation (the CLIP pixel round-trip) as unnecessary.
  2. **The normalization answer** (§2.7): reference = one-rounded `(v−127.5)/127.5`; both FreeToken
     variants are BF16-identical to it; the shipped `processor_config.json` confirms the constants.
  3. **A validated per-image strategy**: PR 942 tests *per-image forwards concatenated* against the
     reference's *packed batch* at 1e-5, in FP32, with non-square and 1-column grids — direct
     evidence for capy's "launch attention per image instead of varlen" decision.
  4. **`position_taps` as a host-computable contract** — `[P,4]` indices + `[P,4]` FP32 weights, i.e.
     exactly capy's `vision_pos_embed_add` interface, transcribed from `vision_utils`.
  5. **Vision-weight host streaming** (`BlockWeightStreamer`, `--mm-encoder-weights host`,
     documented in `docs/models.md`): precedent for keeping a 636 MB BF16 tower in pinned RAM with two
     staging buffers — directly relevant to two 16 GB boards, and close to what capy already does for
     NVFP4 experts.
  6. **A naming/validation authority**: `gatilin/component.py::convert_name` and
     `models/inkling2/weight.py` give the checkpoint→HF name mapping (`ls_1.gamma→lambda_1`,
     `ln_1→layernorm_before`, `mlp.c_proj→fc2`, `proj_in→merger.linear_1`,
     `embeddings.position_embedding→embeddings.weight`).
- Where it is *behind* vLLM: `main` dropped the tower's oracle tests; no TP; no graphs; per-forward
  metadata rebuild on device; the `--mm-image-max-tokens` bicubic downscale is a policy deviation from
  the no-resize reference that capy should not copy silently.

## 5. Concrete suggestions for capy-flash

`src/models/inkling2/` owns the tower (families share no model-level vision code). Reuse and gaps
match 01-vllm.md exactly; FreeToken changes two of the recommendations:

| Stage | capy implementation |
|---|---|
| Pixel prep (host) | uint8 → BF16 cells `(N,40,40,3)` with **one rounding**: `bf16(RN32((v − 127.5f)/127.5f))`, pad `−1` likewise (→ `−1.0078125`); do **not** reproduce vLLM's CLIP round-trip. Checkerboard alpha composite per `image_processing_inkling2.py` (`((rgb·α + board·(255−α)) + 127) // 255`, 8-px 204/153, light at origin) |
| Metadata (host, one pinned copy) | patch rows, per-image `cu_seqlens` = `4·h·w+1` incl. CLS (P_sub = 4·h·w), pool rows (cell-major, inner `(0,0)(0,1)(1,0)(1,1)`), and posemb `indices[4,P]`/`weights[4,P]` from the `_interpolation_axis_taps_weights` formulas (`src=(i+0.5)·32/size−0.5`, clamped taps, `clamp(min=0)` weights, outer product) — FreeToken 942's `position_taps` is the reference transcription |
| Patchify 1200→1024 | `ops::linear` `{1024,1200}` (no bias) + rows in cell-major inner-raster order |
| Posemb | `ops::vision_pos_embed_add` with a new **D=1024** fast path; host weights; CLS rows written separately (`class+cls_pos`, one BF16 round) |
| `ln_pre` | `ops::layer_norm` (affine, eps 1e-5) over all rows including CLS |
| QKV / out | stored q/k/v separate, each a fused-bias `ops::linear` (bias in the FP32 accumulator, one BF16 cast; a separate `add_bias` rounds twice — 2.9e-3 measured on the pinned torch); fusing qkv changes summation order only (≤1 ulp), which is allowed
| RoPE | new `ops::rope` vision profile: head_dim = rotary_dim = 64, 16 freqs `θ^(−j/16)`, pairs 0–15 → W, 16–31 → H, interleaved full-64, positions I32 `[T,2] = (y+1, x+1)`, CLS `(0,0)`; FP32 `cos/sin`, one BF16 round |
| Attention | `packed_softmax_attention` with a `D=64, H=16, scale=0.125` registration; **per-image launches** for unequal segments (≤ 1 + 4·h·w rows/image; 16,385 at the accepted maximum) — FreeToken 942's test proves per-image == packed at 1e-5, so no varlen kernel is needed unless profiling says otherwise |
| LayerScale | new op `layerscale_residual_add(res, update, γ) = bf16(res + bf16(γ·update))`; optionally fused with the next `layer_norm` (vLLM's idea, not FreeToken's) |
| MLP | `{4096,1024}`+bias → `ops::gelu(Exact)` → `{1024,4096}`+bias |
| Merger | pool-row gather → `{4096,4096}` → `gelu(Exact)` → `{2304,4096}` → the family's existing prefill scatter into text embeddings (`index_copy_` at image-token rows, as FreeToken/vLLM both do) |
| Optional later | tower weight streaming from pinned host RAM (2 staging buffers of ~25 MB, the 23 blocks; the 57 MB of embeddings/projector stay resident) mirroring `BlockWeightStreamer`, if replicating 636 MB ×2 competes with the KV pools |

FP32 boundaries to reproduce (qualification anchors): patchify/QKV/out/MLP/merger FP32 accumulation
with FP32 bias then one BF16 output round; posemb FP32 4-tap sum, **one** BF16 round, then BF16 add;
CLS add one round; LN FP32 stats+affine → BF16 (eps 1e-5); RoPE FP32 angles/cos/sin/rotation, one BF16
round; attention BF16 q/k/v, FP32 scores+softmax, exact 0.125 scale, **no** prob→BF16 round;
LayerScale **two** rounds; erf GELU with FP32 opmath on BF16; pixels one FP32 rounding then BF16.
This is a "same precision, different bits" change (no precision reduction), so the model-level check
is the light paired GSM8K/MMLU-Pro comparison per `AGENTS.md`.

Oracle test plan — the tower-only artifact **is reachable** (01-vllm.md could not check the gated
repos; this mirror is public):
`gatilin/inkling-2-mini-vision-encoder` — `model.safetensors` 636,563,616 bytes,
SHA-256 `4e8e71842b9de5cc1ba55bdccdb6ea2a1afcf8e844b34c6107d4febe0611391d`, 422 BF16 tensors,
318,256,128 params, original `model.visual.*` names (`backbone.embeddings.patch_embedding.weight
[1024,1200]`, `position_embedding [1024,1024]`, `backbone.layers.{0..22}.self_attn.{q,k,v,out}_proj.{weight[1024,1024],bias[1024]}`,
`ls_{1,2}.gamma[1024]`, `mlp.c_fc.weight[4096,1024]`+bias, `mlp.c_proj.weight[1024,4096]`+bias,
`proj_in.weight[4096,4096]`, `proj_out.weight[2304,4096]`), `processor_config.json`, `config.json`
(`vision_config`: hidden 1024, 23 layers, 16 heads, `mlp_ratio` 4 → 4096, `posemb_grid_size` 32,
`layer_norm_eps` 1e-5, `projection_hidden_dim` 4096, `projector_bias` false, `text_hidden_size` 2304,
`native_patch_size` 20, `adapter_merge_size` 2; **no `rope_parameters` → θ=10000 from the HF mixin**),
and `validation.json` (CPU FP32 reference run: 6×6 grid → 145 states incl. CLS, 36 tokens × 2304,
explicit-softmax-vs-SDPA ≤6.2e-6, CLS key mass 0.73 at layer 0 → the CLS really is an attended key).

1. Per-op oracles per `docs/maintainer/op-development.md`: new LayerScale op (naive FP64 chain
   including the double rounding), RoPE D=64 profile (FP64 rotation, CLS at 0), D=64 per-image
   attention (FP64 per-segment softmax incl. CLS, incl. unequal segments and multi-image batches),
   `vision_pos_embed_add` D=1024 (FP64 4-corner), `gelu(Exact)`, linears at the new shapes.
2. Tower end-to-end vs `transformers.Inkling2VisionModel` (`sdpa`) on these weights, BF16, judged
   against the reference's own BF16-vs-FP32 error — FreeToken's `rel(got) ≤ 1.25·rel(want16)` is a
   sound criterion worth adopting, and its grid list should be widened to non-square, 1×1 tokens,
   `w ≢ 0 (mod 2)` cell grids, padded borders and multi-image packs.
3. Packed-vs-per-image identity test (both baselines agree it must hold; atol/rtol ~1e-5 in FP32).
4. Pixel prep: bitwise test of capy's host normalizer against the FP32 reference `RN32((v−127.5)/127.5)`
   over all 257 byte values **after** the BF16 cast, plus the checkerboard/padding cases (01-vllm.md's
   open item is closed — no CLIP round-trip to reproduce).

## 6. License and CONTRIBUTING posture

FreeToken is **Apache-2.0** (repo LICENSE, `pyproject.toml` SPDX), so code reuse is compatible with
capy-flash's Apache-2.0 — but the relevant constraint is capy's own rule that project-owned code
prefers clean-room reimplementation of structure and math over transcription, plus "one fast path".
Everything valuable here is specification, not expression: the stage list, the rounding sites, the
per-image packing, the tap/weight contract, the host-streaming shape. The one file whose *expression*
is close to the oracle is PR 942's `position_taps` (itself a transcription of transformers'
`vision_utils`, also Apache-2.0); capy should implement that from the formulas, as `01-vllm.md`
already plans. If any FreeToken file were ever transcribed closely, keep its SPDX/copyright and mark
the file derived per Apache-2.0 §4; using transformers or the `gatilin` mirror purely as a test oracle
needs only a reference in the test source.

## Summary verdict

FreeToken's Inkling 2 tower is the **oracle-mirroring** counterpart to vLLM's oracle-reproducing one:
it is Python, TP=1-only, eager and untested in `main`, so it is not a code or kernel source — but as a
math reference it confirms every pinned fact in `01-vllm.md` (RoPE formula and constants, CLS at
position 0, single-round posemb, the double-rounded LayerScale chain, exact-erf GELU, merger order) and
it **closes the open pixel-normalization question**: the reference is `RN32((v−127.5)/127.5)` (rescale
1/255 fused with mean=std=0.5 by HF's `rescale_and_normalize`, pad −1 on the 0–255 scale), FreeToken's
folded form is bitwise-equal to it, and even its unfused variant is BF16-identical for all 257 inputs.
Its distinctive contributions for capy are the PR 942 test suite (bitwise processor parity; per-image
forwards matching the reference's packed batch at 1e-5 in FP32, on both weight placements — direct
support for per-image attention launches instead of varlen), the `position_taps` host contract that
maps one-to-one onto `ops::vision_pos_embed_add`, and `--mm-encoder-weights host` block streaming of
the 636 MB BF16 tower through pinned RAM with two staging buffers. The remaining porting work is
unchanged from `01-vllm.md`: D=64 attention geometry plus unequal segments, a D=64 RoPE vision
profile, a LayerScale op, a D=1024 posemb path, and linear shape registrations — now with a verified,
public tower-only weight artifact (422 BF16 tensors, SHA-256 `4e8e7184…`) and a concrete acceptance
criterion (`rel(got) ≤ 1.25·rel(bf16 reference vs fp32 reference)`) for the end-to-end check.
