# Inkling 2 Mini vision — golden harness (milestone M0)

`golden.py` generates the committed CPU goldens in [`tests/fixtures/inkling2_vision/`](../../tests/fixtures/inkling2_vision/)
that pin the exact numerics of the Inkling 2 Mini vision tower before any CUDA implementation exists.
Oracle: the installed `transformers` `models/inkling2` implementation over the pinned public tower-only
checkpoint [`gatilin/inkling-2-mini-vision-encoder`](https://huggingface.co/gatilin/inkling-2-mini-vision-encoder)
at commit `32f7207b19236bdcbdb69d424a654cd202bd06a8` (422 BF16 `model.visual.*` tensors, SHA-256
`4e8e71842b9de5cc1ba55bdccdb6ea2a1afcf8e844b34c6107d4febe0611391d`), loaded through the artifact's own
`component.py` name mapping. CPU only, `torch.set_grad_enabled(False)`, SDPA attention.

## Regenerating and verifying

```sh
# generate (writes every golden + manifest.json)
OMP_NUM_THREADS=4 python tools/inkling2_vision/golden.py \
    --fixture-dir /data/models/inkling-2-mini-vision-encoder --out tests/fixtures/inkling2_vision

# verify: regenerate into a temp dir and SHA-256-compare every committed file against manifest.json
OMP_NUM_THREADS=4 python tools/inkling2_vision/golden.py ... --verify   # nonzero exit on any mismatch

# the C++ test header: embed the table/payload/norm arrays of these fixtures for
# tests/models/inkling2/test_inkling2_vision_control_tables.cpp (the committed npz files stay the
# authority; the test rehashes them and refuses a header that drifted)
python3 tools/inkling2_vision/embed_golden_header.py \
    | clang-format --assume-filename=inkling2_vision_golden.h \
    > tests/fixtures/inkling2_vision/inkling2_vision_golden.h
```

Bit-reproducibility requires the versions recorded in the manifest header (`transformers` 5.27.1,
torch 2.15.0+cpu, numpy 2.5.4, pillow 13.0.0) and the recorded `torch_threads` (4) — CPU matmul
reductions are thread-order dependent. The npz entries are deterministic bytes (fixed zip timestamps,
fixed entry order), so the files themselves hash stably. Every committed file is under 1000 KiB
(largest: `val6x6_merged_f64.npz`, 828 KiB); the tool fails loudly instead of writing an oversized file.
BF16 tensors are stored as `uint16` IEEE bit patterns (numpy has no bf16); decode with
`torch.tensor(u16).view(torch.bfloat16)`.

Fixtures (fixed-seed uniform RGB noise, also committed as raw `uint8`):

| fixture | images (W×H) | tile grid | P_sub | seq (CLS incl.) | merged |
|---|---|---|---|---|---|
| `img_small` | 40×40 | 1×1 | 4 | 5 | 1 |
| `img_rect` | 320×240 | 6×8 | 192 | 193 | 48 |
| `img_odd` | 129×61 | 4×2 | 32 | 33 | 8 |
| `img_pair` | 40×40 + 120×80 | 1×1 + 2×3 | 28 | 30 | 7 |
| `val6x6` | 240×240 | 6×6 | 144 | 145 | 36 |

`val6x6` mirrors the COCO images used by gatilin's `validation.json` (6×6 tile grid → 145 tower states,
36×2304 pooler); `val6x6_b` is an FP32 control image on the same grid for the "different image changes
the output" invariant. Per fixture: `*_image.npz` (raw bytes), `*_pixels.npz` (processor FP32
`pixel_values`, its BF16 model-input form, `image_grid_thw`), `*_tables.npz` (host control tables:
posemb 4-tap indices/weights, rope position ids incl. CLS rows, `patch_index`, `cu_seqlens`),
`*_embed_bf16` / `*_layer00_bf16` / `*_layer22_bf16` / `*_merger_fc1_bf16` / `*_merged_bf16`
(BF16 stages, forward-hook captured), `*_merged_f32` / `*_merged_f64` (reference runs in FP32/FP64
models). All line citations below are transformers 5.27.1.

## Answers to the plan's open questions (§4 items 1–3)

All citations are `transformers/models/inkling2/modeling_inkling2.py` unless stated.

**a) Splice point — embed → *norm* → scatter (the plan's §0 diagram order is inverted).**
`Inkling2LoopModel.forward` (`models/inkling2_loop/modeling_inkling2_loop.py:1791`) computes
`inputs_embeds = self.get_input_embeddings()(input_ids)` and only then
`inputs_embeds = inputs_embeds.masked_scatter(special_image_mask, image_embeds)`
(`:1804`). The embedding module is `Inkling2LoopNormedEmbedding`, whose forward applies the
`embed_norm` RMSNorm *inside* the embedding (`:1346–1352`; resolved via `EmbeddingAccessMixin`,
`modeling_utils.py:970`), so the visual embeddings written by `masked_scatter` **bypass the embedding
norm** and are consumed directly by the decoder. `image_embeds` is the concat of the tower
`pooler_output` cast to the text dtype (`:1799–1800`). The same order holds in `Inkling2Model`
(`modeling_inkling2.py:1822–1836`). capy must therefore splice *after* `embed_norm`, exactly as the
existing `Inkling2LoopNormedEmbedding` path does.

**b) `ln_post` / LayerScale rounding — there is no post-tower norm; LayerScale is a double-rounded BF16 chain.**
The tower has `pre_layernorm` only, applied *after* the embeddings (CLS included) and *before* layer 0
(`:1689`); the final state goes straight into the merger — no `ln_post` exists anywhere in the vision
config or module. Each encoder layer (`:1289–1305`) is
`residual + lambda_1 * attn_update` then `residual + lambda_2 * mlp_update`: two separate BF16
additions, each rounding its own product (`gamma * update` → BF16, then `res + that` → BF16). A capy
kernel that fuses the multiply into the add (FP32 `res + gamma*update`, one round) changes bits —
the goldens pin the double-rounded form (consistent with notes/vision-baselines/02-freetoken.md §2).

**c) Resize policy — no resize; ceil-to-tile padding with −1.0 fill on the 0–255 scale.**
`Inkling2ImageProcessor._preprocess` (`models/inkling2/image_processing_inkling2.py:72–98`) does **no
interpolation of the image at all**: `size = {40, 40}` is the *tile* size (2 native 20 px patches ×
merge 2), the image is padded (`:87–90`, `math.ceil(h/40) × math.ceil(w/40)` grid, bottom/right pad,
`fill_value=-1.0` before normalization → FP32 `-1.0078431`, BF16 `-1.0078125`), normalized fused
(`:91` → `image_processing_backends.py:329` `_fuse_mean_std_and_rescale_factor` turns mean=std=0.5 with
`do_rescale=False` into one `RN32((v-127.5)/127.5)` FP32 op), and cut into tiles in raster order
`(rows*cols, 40, 40, 3)` with `image_grid_thw = [1, rows, columns]` per image (`:92–96`). Alpha images
are composited onto a checkerboard `((rgba*α + bg*(255-α) + 127)//255)` with bg 204/153 (`:51`, `:69–70`).
So `--resize none` is not a mode: it is the only policy, and padding is part of the golden semantics.

**d) Patchify dtype, first rounding, CLS order.**
`Inkling2VisionModel.forward` rounds the FP32 processor output to the model dtype **once** at
`pixel_values.to(self.dtype)` (`:1687`) — this is the first BF16 rounding of pixels; the patch Linear
then runs in BF16. `Inkling2VisionEmbeddings.forward` (`:1319–1347`): tiles are split
`reshape(-1, merge, patch, merge, patch, C).transpose(2, 3)` and flattened into `patch_embedding`
(a `nn.Linear` on 12288 inputs, `:1327–1328`); the posemb sum `(table[idx] * w[:, :, None]).sum(1)`
runs in **FP32** (BF16 table rows × FP32 weights, `:1340`), is rounded **once** and added to the BF16
patch embeddings (`:1341`); the CLS vector is `bf16(class_embedding + cls_position_embedding)` (one BF16
add, `:1344`); the sequence is built by `cls.repeat(P+n_images)` and scattering patches to
`patch_index` (`:1345–1346`) — i.e. linear → posemb-add → CLS rows, CLS first per image.

**e) 2×2 merge permutation — none needed; the patch sequence is already merge-block ordered.**
Both the posemb taps (`get_vision_interpolation_indices_and_weights(..., spatial_merge_size=2)`,
`vision_utils.py:231`, called at `:1330–1337`) and the rope ids (`get_vision_position_ids`,
`vision_utils.py:81`, called at `:1692`) emit patches in **spatial-merge-block order**
`(block_row, block_col, my, mx)`, and the merger consumes
`hidden_states[patch_index].reshape(-1, 4*1024)` (`:1702–1703`) — the four sub-patch features of one
language token are already the four consecutive rows. So the TensorFold claim (notes/vision-baselines/
03-tensorfold.md §5) holds against the oracle: with capy packing tiles in the same block-major order,
the 2×2 merge is a contiguous `[P_sub, 4096]` view, and `merger_fc1_bf16` goldens pin that layout. No
extra permutation is applied anywhere between patchify and fc1.

**f) CLS in/out of attention — attended in every layer, dropped only before the merger.**
`cu_seqlens = F.pad((patches_per_image + 1).cumsum(0), (1, 0))` (`:1681`) counts the CLS, so every
attention segment spans `P+1` states and the CLS row participates as query and key in all 23 layers
(its rope position is (0,0), `:1693`). It is dropped only after the final layer at
`patch_states = hidden_states[patch_index]` (`:1702`), i.e. the 23rd layer's CLS output influences
nothing further; `last_hidden_state` (145 rows for val6x6) still contains it, the pooler does not
(36 rows). Attention-mass on the CLS key at layers 0/11/22 for the synthetic fixture: 0.13 / 0.27 /
0.55 (recorded COCO reference: 0.73 / 0.22 / 0.61 — same order, image-dependent).

**g) Attention score/softmax dtype in BF16 — the golden path is SDPA: BF16 q/k/v, FP32 score
accumulation and softmax inside the kernel, BF16 output; probs are NOT rounded to BF16.**
The fixture loads with `_attn_implementation='sdpa'`; the non-FA branch splits per `cu_seqlens`
segment (`:1232–1252`) and calls `sdpa_attention_forward`
(`integrations/sdpa_attention.py:95`) → `torch.nn.functional.scaled_dot_product_attention` (`:183`)
with BF16 inputs and `scale=0.125` (`head_dim 64`), `is_causal=False`: no explicit probability
materialization, FP32 accumulation/softmax internally, BF16 output. The `eager` path instead rounds
softmax to FP32 then back to BF16 before P·V (`modeling_inkling2.py:640`), and that is an observably
different function: on `val6x6` eager-vs-sdpa BF16 merged outputs differ by max_abs 3.1e-2 /
rel_l2 7.8e-3 — 76% of the whole bf16-vs-fp64 budget. capy must implement the SDPA semantics
(FP32 softmax probs into an FP32-accumulated P·V), not the eager BF16-prob form; the fp32 explicit
softmax-vs-SDPA check (manifest `validation_reproduction.attention_check_synthetic`) agrees with SDPA
to ≤ 2.4e-6 max abs at layers 0/11/22, same order as gatilin's recorded 6.2e-6/3.1e-6/2.6e-6.

## Normalization bit-exactness (`norm_table.npz`)

Enumeration of all 257 norm inputs (uint8 levels 0–255 + the −1 pad, run through the actual
`Inkling2ImageProcessor`) against the fused reference `RN32((v-127.5)/127.5)` in FP32 (the method of
notes/vision-baselines/02-freetoken.md §2.7):

- processor FP32 output is **bit-exact for 257/257 inputs** (0 disagreements); the one BF16 round
  agrees for all 257; all 257 BF16 values are distinct; pad → FP32 `-1.0078431`, BF16 `-1.0078125`.
- `v*RN32(2/255) - 1` (TensorFold form, notes 03 §2) deviates in **FP32 at 207 levels (48–254)** and
  flips the BF16 round at exactly **level 127** (−0.0039215… vs −0.0039215…, different RN32 inputs).
  A capy int8/`2/255` kernel must keep the fused `(v-127.5)*(1/127.5)`-form rounding or document this.
- unfused `(v/255 − 0.5)/0.5` (FreeToken-style two-step, notes 02) deviates in FP32 at 128 levels but
  never after the BF16 round — harmless for BF16 goldens, visible in FP32 references.

## gatilin `validation.json` reproduction

Reproduced end-to-end on the synthetic `val6x6`/`val6x6_b` pair (manifest
`validation_reproduction`): strict `load_state_dict` of all 422 tensors into `Inkling2VisionModel`
(23 layers, rebuilt non-persistent `rotary_emb.inv_freq` after `assign=True` — required, mirroring
`component.load_model`), shapes `[145,1024]` patch states / `[36,2304]` pooler, finiteness, exact
repeat determinism (max_abs 0.0), the different-image sensitivity invariant (synthetic pair mean_abs
0.557 vs recorded COCO 0.134 — both ≫ 0, image-dependent magnitude), and the explicit-softmax
attention check above (same order as recorded).

**Not reproducible offline:** the recorded per-image numbers themselves (`output_rms`
0.15855270624160767 / 0.1396312713623047). `validation.json` ran two COCO128 ONGs
(`000000000009.png`, `000000000030.png`) that the fixture repo does **not** ship — only their SHA-256
is recorded — and network downloads are out of scope; those values are input-dependent. The synthetic
`output_rms` (0.718, uniform noise) is therefore recorded as a fixture property, not as a match to the
reference. Everything the recorded numbers test *structurally* is reproduced.

## Acceptance-criterion baseline (manifest `error_stats`)

Merged [merged,2304] outputs; FP64 model in FP64 is the mathematical oracle, FP32 model confirms it
(fp32-vs-fp64 rel_l2 ≤ 7e-7):

| fixture | bf16 vs fp64 max_abs | bf16 vs fp64 rel_l2 | 1.25× bound |
|---|---|---|---|
| img_small | 0.0263 | 1.0250e-02 | 1.2813e-02 |
| img_rect | 0.0345 | 1.0293e-02 | 1.2867e-02 |
| img_odd | 0.0324 | 1.0892e-02 | 1.3615e-02 |
| img_pair | 0.0323 | 1.1190e-02 | 1.3988e-02 |
| val6x6 | 0.0357 | 1.0241e-02 | 1.2801e-02 |

A capy tower implementation passes M0–M6 numerics when its own rel(got vs FP64) stays at or below the
1.25× column (criterion of notes/vision-baselines/02-freetoken.md §5.2: the same-precision
sum-order/platform budget, `rel(got) ≤ 1.25 · rel(bf16 oracle vs reference)`).

## Oracle provenance: installed vs `native_source`

The fixture ships a `native_source/` transformers **v5.23.0** snapshot. The harness uses the installed
**5.27.1** because the vision paths are mathematically identical (verified by block diff, recorded in
manifest `header.modeling_source`): `Inkling2VisionAttention`, `Inkling2VisionMLP`,
`Inkling2VisionEmbeddings`, `Inkling2VisionMerger` byte-identical; `image_processing_inkling2.py`
byte-identical; `Inkling2VisionRotaryEmbedding` differs only in the `inv_freq` device argument, a
removed `@torch.no_grad` and comment wording; `Inkling2VisionModel` differs only in an added
`_init_weights` (checkpoint-load-only) and `pixel_values.to(self.dtype)` replacing
`pixel_values.to(embeddings.patch_embedding.weight.dtype)` — same value for a whole-model load. No
forward-math difference, so the goldens are valid for either version.

## Memory discipline

The generator is built to run next to a 63 GB pinned serving process (~3 GB headroom): one process,
weights streamed from `model.safetensors` directly into the target dtype one tensor at a time
(`build_model`), never two precision copies live at once, each dtype pass loads → runs all fixtures →
writes its files → frees, `gc.collect()` between passes and fixtures; every file is flushed to disk as
produced. Peak RSS is the FP64 pass (~1.2 GB).
