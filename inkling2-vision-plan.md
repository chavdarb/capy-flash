# Inkling 2 Mini Vision — implementation plan

Design + step plan for [`inkling2-vision-issue.md`](inkling2-vision-issue.md). Working document for
the `inkling2-vision` branch; per AGENTS.md it is temporary and is removed when the work lands or is
abandoned. The coarse milestone list stays in [`TODO.md`](TODO.md); this file owns the architecture,
code structure, APIs, and the per-step verification.

Numerical authority: Transformers `models/inkling2` (`Inkling2VisionModel`) + `vision_utils`;
pinned rounding chains and the acceptance criterion in
[`notes/vision-baselines/`](notes/vision-baselines/) (02 = numerics, 01 = structure, 03 = kernel
strategy). Every step below ends in a committed, named test; no step ships on an unverified claim.

## 0. Architecture of the change

```
 request (OpenAI/Anthropic image part)
   └─ serve ── media_acquire::acquire_bytes ──────────────────────────── (existing, model-agnostic)
       └─ Engine::prepare(PromptInput)
           └─ inkling2 frontend                          NEW: frontend/processor.{h,cpp}
               decode (src/media) ── 40-px tile grid (no resize; ceil grid, −1-level pad)
                                      ── fused norm RN32((v−127.5)/127.5)
               → host BF16 patches [P_sub, 1200], TILE-MAJOR, sub-patch order (00,01,10,11)
               → merged_count = t·h·w placeholder run of <|unused_200054|> expands in prompt_layout
       └─ Program admission                                NEW: program/vision_control.{h,cpp}
           plan_vision_control (geometry) · build_vision_control (per-item tables:
           posemb 4-taps, rope positions, segment_length = 1 + P_sub = 1 + 4·h·w)
       └─ prefill chunks                                   NEW: program/vision_prefill.h (session)
           chunk capped at item boundaries · encode item once, lazily, on the encoder rank
           └─ NEW: execution/vision.{h,cpp} VisionEncoder (device, tower-owned by the family)
               patchify Linear(1200→1024) + posemb add + CLS prepend
               23× pre-LN blocks: three Q/K/V linears, each bias fused in the FP32 accumulator
               (one BF16 round), axial 2-D RoPE (D64), packed bidirectional
               attention (per-image launch), out+bias, LayerScale ls_1; LN, fc1, exact-GELU, fc2,
               LayerScale ls_2          (LayerScale = NEW op ops::scaled_residual_add)
               merger: zero-copy [4096, tiles] view → Linear 4096→4096 → GELU → Linear 4096→2304
           → merged [2304, merged_count] into the workspace handoff; TP2 peer memcpy (pattern)
       └─ text forward                                     EXTEND: execution/forward/visit.h
           embed(ids, x): ops::embedding → rmsnorm(embedding_norm) → ops::scatter(merged, indices, x)
           (RESOLVED from upstream: norm runs inside the embedding and the visual scatter happens
            AFTER it — image embeds bypass embedding_norm; M0 goldens pin it, README answer (a))
```

### Decisions (each is Issue question ↔ resolution; maintainer may override)

- **D1 — spine ownership (Q4/ownership):** duplicate the architecture-neutral prefill spine
  (session/use-spans/handoff/scatter) into `src/models/inkling2/` rather than lifting it to a shared
  layer. Family separation is an existing rule; a shared layer would be a new generic abstraction
  AGENTS.md discourages. The two copies may drift; the ops layer is the shared truth.
- **D2 — placement:** tower whole on `vision_rank` (`--vision-device`), peer ranks receive merged
  output by device-to-device copy — the existing qwen TP2 handoff pattern, not vLLM's full
  replication (VRAM: one 0.64 GB copy at tp 2).
- **D3 — storage (Q2):** converter imports the tower BF16 verbatim first (exact oracle possible);
  Q8 assignment is added as a recipe variant and adopted only if it passes its own oracle and the
  VRAM win is measured. Single default per artifact; no runtime switch.
- **D4 — attention geometry (from 01/03):** extend `packed_softmax_attention` with a D=64/H=16
  registration, **one launch per image** (uniform `segment_length = 1 + P_sub = 1 + 4·h·w`,
  CLS first), scale 1/√64, and the pinned SDPA rounding form (§2.6: BF16-rounded unnormalized
  exponentials, FP32 denominator). TensorFold's `vision_kernel<64,8>` validates the shape route;
  its rounding is not the target.
- **D5 — numerics (from 02):** normalize once with `RN32((v−127.5)/127.5)` (no CLIP round-trip,
  no `v·RN32(2/255)−1` multiplication form); LayerScale double-round `bf16(res + bf16(γ·update))`;
  exact-erf GELU everywhere; posemb FP32 sum fused into the residual add (the Op's FP64-oracle
  contract; the reference's intermediate cast is private staging arithmetic, §2.6); RoPE θ=10000,
  fp32, one BF16 round.
  Acceptance for the tower e2e: `rel(got) ≤ 1.25·rel(bf16 vs fp32)`.
- **D6 — images only:** reject video (`t > 1`) and any `image_grid_thw` t>1 at the processor;
  `temporal_patch_size: 2` stays a parsed constant (D5's single-frame path), refusal stated in docs
  (Q3).
- **D7 — cap:** the model ceiling is **4096 merged tokens** (one merged token = one 40-px tile, so
  the accepted maximum is a 2560×2560 square; a 4096-pixel square would need 10,609 and is refused,
  not resized — FreeToken's downscale deviates from the oracle, 02). Unset `--max-vision-tokens`
  means 4096; an explicit value above 4096 is **refused by name at startup** (no silent clamp); a
  prompt over the effective ceiling is refused at admission with the qwen-style clear error, before
  any decode.
- **D8 — contracts:** no new environment variables; flags, artifact components, and docs change in
  the same PRs as the code; text-only behavior stays **bit-identical** (proved, not assumed).

## 1. Code structure

```
tools/
  convert/inkling2_recipes.py            EDIT   vision component: BF16 verbatim (D3), stacking rules,
                                                processor configs into the artifact
  inkling2_vision/golden.py              NEW    CPU golden generator (transformers oracle,
                                                gatilin tower-only weights; fixture set §M0)
  capy_flash/…synthetic inkling2 artifact EDIT  tiny vision component (own small vision config)

include/ninfer/ops/
  scaled_residual_add.h                  NEW    op D5 (LayerScale)
  rope.h                                 EDIT   new Vision axial 2-D mode (head_dim=rotary=64)
  softmax_attention.h                    EDIT   packed mode contract: D64 registration, out stride

src/ops/
  wrapper|launcher|kernel/scaled_residual_add.*  NEW
  rope/…, softmax_attention/dense/packed/…       EDIT  new geometry registrations
  vision_pos_embed/…                             EDIT  D=1024 fast path (bits == generic path)
  linear/<qtype>/…_dispatch.cpp                  EDIT  shape registrations §2.6

src/models/inkling2/
  config.{h,cpp}                         EDIT   VisionConfig + parse_vision_config; accept `vision`
                                                component in parse_config; keep refusal for video
  instance.cpp                           EDIT   validate_options: drop the --vision refusal
  load/vision.cpp                        NEW    component binding (names §2.2)
  execution/vision.{h,cpp}               NEW    VisionEncoder + VisionWorkspaceLayout
  execution/vision_parameters.{h,cpp}    NEW    device parameter pack (fused qkv, joined bias)
  execution/forward/visit.h              EDIT   embed(): optional visual scatter after embedding-norm
  execution/forward.h / text ctx         EDIT   carry per-chunk {embeddings, indices} into embed()
  program/vision_control.{h,cpp}         NEW    plan_vision_control / build_vision_control
  program/vision_prefill.h               NEW    VisionPrefillPlan / VisionUseSpan / session
  program/planning/*, transactions/*     EDIT   spans at request plan; control at admission;
                                                PrefillWork vision_items/vision_patches filled
  frontend/processor.{h,cpp}             NEW    image → PreparedPatches (host patches, M3)
  frontend/image.{h,cpp}                 NEW    decode gate (PNG/JPEG/WebP), D7 cap-as-reject,
                                                 processor_config cross-check (M5)
  frontend/prompt_layout.cpp             EDIT   placeholder-run expansion of <|unused_200054|>
  frontend/frontend.cpp                  EDIT   max_item_vision_tokens wiring; payload caps
  sources.cmake / *_sources.cmake        EDIT

tests/
  convert/…                              NEW    recipe exactness + config framing
  models/… test_inkling2_vision_config, _processor, _control_tables        cpu label where host-only
  ops/… test_scaled_residual_add, test_rope_vision_axial, test_packed_attention_d64,
        test_vision_pos_embed_1024                                          oracle suites
  models/… test_inkling2_vision_encoder (real tower weights), _splice,
        _prefill_session (synthetic artifact), serve schema image tests     existing labels

docs/  README.md, serving docs, weight-conversion, maintainer/inkling2-model.md (scope table),
       model card; install.sh + launcher + schema tests in the same PRs as behavior (CONTRIBUTING).
```

## 2. APIs

### 2.1 `inkling2::VisionConfig` (`config.h`)
```cpp
struct VisionConfig {                  // every value from vision_config JSON; no defaults except
    std::uint32_t depth;               //   rope_theta when `rope_parameters` is absent
    std::uint32_t hidden_size;         // 1024
    std::uint32_t num_heads;           // 16  → head_dim = 64 (must divide exactly)
    std::uint32_t mlp_ratio;           // 4
    std::uint32_t patch_size;          // 20   (native_patch_size; no spatial_merge alias needed)
    std::uint32_t merge_size;          // 2    (adapter_merge_size)
    std::uint32_t posemb_grid_size;    // 32
    std::uint32_t projection_hidden;   // 4096
    std::uint32_t text_hidden_size;    // 2304 (must equal text hidden_size — checked)
    std::uint32_t temporal_patch_size; // 2, parsed; t>1 input refused (D6)
    float layer_norm_eps;              // 1e-5
    float rope_theta;                  // 10000 default
};
[[nodiscard]] VisionConfig parse_vision_config(const artifact::Json&); // every member read or
                                                                       // checked; unknown = error
```
`parse_config(directory, options)` accepts the `vision` component only when
`options.vision`; an artifact without it + `--vision` fails at startup with a named message
(same policy as the Qwen text-only + `--vision` route).

### 2.2 Artifact weight names (`load/vision.cpp`)
```
vision/patch_embedding                       [1024,1200]  no bias
vision/position_embedding                    [1024, 1024] (32² rows)
vision/class_embedding                       [1024]
vision/cls_position_embedding                [1024]
vision/pre_norm_{weight,bias}                (checkpoint backbone.ln_pre = modeling pre_layernorm:
                                              the input norm after embeddings, before the blocks;
                                              pinned against the M0 stage goldens)
vision/layers/<i>/norm1_{weight,bias}  norm2_{weight,bias}
vision/layers/<i>/attention/{query,key,value,output}{,_bias}   stored separate; three linears,
                                              no load-time fusion (the artifact keeps the checkpoint's
                                              422 names; bind_vision refuses fused qkv)
vision/layers/<i>/layerscale_1, layerscale_2                    [1024] γ
vision/layers/<i>/mlp/{fc1,fc2}{,_bias}                         biases exist (M1 finding)
vision/merger/{fc1,fc2}                        4096→4096, 4096→2304; no bias (checkpoint
                                              proj_in/proj_out; projector_bias=false enforced)
```
Fusion into `VisionLayerParameters { Tensor qkv, qkv_bias, out, out_bias, norm1_w/b, norm2_w/b,
ls1, ls2, fc1, fc2; }` and a `VisionParameters` root follows the qwen
`execution/parameters.cpp:214-248` pattern (joined bias = one contiguous tensor). Tower bound only
on `vision_rank`.

### 2.3 `VisionEncoder` (`execution/vision.h`)
```cpp
struct VisionItemView {           // host payload, already prepared by the processor
    const core::Tensor& patches;  // BF16 [P_sub, 1200] host, tile-major (patch P_sub = t·h·w·4)
    std::uint32_t h, w;           // patch grid in merge-tiles (merged_count = h·w)
};
class VisionEncoder {             // owns nothing persistent; workspace passed in
  public:
    VisionEncoder(const VisionParameters&, const VisionConfig&);
    // One image per call (D4). Control tables §2.4. merged_out: BF16 [text_hidden, h·w] device,
    // written into the handoff region of the caller's workspace.
    void encode(const VisionItemView&, const VisionItemControl&, Tensor& merged_out,
                cudaStream_t) const;
    [[nodiscard]] static VisionWorkspaceLayout workspace(const VisionConfig&,
                                                         std::uint32_t max_patches_per_item);
};
```
Stage order (all device): H2D patches → `ops::linear` patchify (no bias) → `ops::vision_pos_embed_add`
(4 host taps) → prepend CLS row (`class_embedding + cls_position_embedding`, one add, at column 0
of `[1024, 1+P_sub]`) → `layer_norm` pre-block (`vision/pre_norm`, the modeling `pre_layernorm`;
position pinned by the M0 goldens) → 23 × { `layer_norm` → three `linear` q/k/v with bias fused in
the FP32 accumulator (below) → view 3 planes → `ops::rope` (axial-2D D64; CLS row identity) →
`ops::packed_softmax_attention` (segment = 1+P_sub, non-causal) → `linear` out with fused bias →
**`ops::scaled_residual_add`(ls1, x, attn)** → `layer_norm` → `linear` fc1 with fused bias →
`gelu(Exact)` → `linear` fc2 with fused bias →
**`ops::scaled_residual_add`(ls2, x, mlp)** } → drop CLS column → zero-copy view
`[4096, h·w]` (valid by tile-major packing, 03 §5) → `linear` merger fc1 → `gelu(Exact)` →
`linear` fc2 → merged_out. `layer_norm` eps = `layer_norm_eps` (1e-5). There is **no** post-layers
norm (verified in transformers 5.27.1 `Inkling2VisionModel`: embeddings → pre_layernorm → layers →
merger); stage goldens pin everything else.

**Bias fusion (independent-review correction, measured).** The oracle's `F.linear(x, w, b)`
accumulates in FP32, adds the bias in FP32 and rounds to BF16 **once**; `linear`→`add_bias` rounds
twice. On the pinned CPU torch (2.15.0) the two forms differ on 29 % of elements, rel L2 2.9e-3 —
the same order as a whole layer-0 stage's error budget (3.4e-3–4.8e-3), and the Op-level cancellation
fixture separates them exactly (fused 0 versus chain 1.0 on the same operands, §6 A1). Every biased
tower projection (q/k/v, out, fc1, fc2) therefore applies
its bias in the FP32 accumulator before the single output cast, through an optional bias operand on
`ops::linear` (M4 row). `add_bias` stays for operands the oracle itself rounds before the add (the
CLS row's `class_embedding + cls_position_embedding`).

### 2.4 Control tables (`program/vision_control.h`)
```cpp
struct VisionItemControl {           // host-built at admission, uploaded per chunk as needed
    VisionItemPlan plan;                           // patch_begin/count, merged_count, segment
    std::vector<std::int32_t> rope_positions;      // [1+P_sub, 2]; CLS (0,0), patch (row+1, col+1)
    std::vector<std::int32_t> patch_index;         // [P_sub], segment-relative (class token at 0)
    std::vector<std::int32_t> table_indices;       // I32 [P_sub, 4] interleaved taps (CLS row is
    std::vector<float> table_weights;              // FP32 [P_sub, 4]  outside the payload, no taps)
};
```
Note: attention runs over **sub-patches** (P_sub = 4·h·w), so `segment_length = 1 + P_sub`; the
merged count governs placeholders/output columns. The prompt-token scatter positions are NOT in
these tables: the frontend's `image_token_runs` gives each image's placeholder run and the session
derives `token_begin + k` at splice time (M7). Taps reproduce
`vision_utils.get_vision_interpolation_indices_and_weights` (align_corners=False, bilinear) exactly
— the host builder mirrors `qwen3_5/program/vision_control.cpp:161-193` with the 32² grid, in the
interleaved `[P_sub, 4]` order the oracle's reshape and the shipped `vision_pos_embed` kernel use.

### 2.5 Session (`program/vision_prefill.h`)
Mirror the qwen mechanism (D1): `VisionUseSpan` per suffix item; `VisionPrefillSession::
prepare_chunk(begin, len)` caps chunks at item boundaries and encodes each item lazily into the
handoff; the rank that owns the tower records an event and the **other** rank receives the merged
block by device-to-device copy — whichever `--vision-device` placement is configured — with both
sides ordered as in qwen `vision.cpp:617-641`; host patch payloads are freed after encode. Startup
plan (max merged extent from the effective `--max-vision-tokens`, D7) feeds
`VisionWorkspacePlan`-equivalent sizing at inkling2 start.

**Reuse identity (independent-review blocker).** A span may be skipped *without encoding* only when
the covered prefix carries the same image content. Inkling's resident/request identity compares
token IDs only, and different images on the same tile grid produce identical placeholder runs, so a
token-only skip can splice the previous image's cached hidden state into a replaced screenshot.
Until the identity is widened, an image-bearing prompt is **not reuse-eligible**
(`PromptIdentity.reusable = false` — the existing mechanism for inputs whose tokens cannot express
their content, raw token prompts). The proper fix (new M7b row) extends the request and resident
checkpoint identity with the image content digest (decoded bytes), grid and placeholder span,
retains that metadata after the patch payloads are released, refuses reuse frontiers that fall
inside an image run, and re-enables the skip only on a full match.

### 2.6 Ops: new + extended (exact contracts + oracle criteria in the tests)
- **NEW `ops::scaled_residual_add(gamma, x, update, stream)`** — `x[D,T]` BF16 in place,
  `gamma[D]` BF16 broadcast over columns; per element `x ← bf16(f32(x) + f32(bf16(f32(γ)·f32(update))))`
  (D5 double rounding). FP64 naive oracle; unbounded D, T.
- **`rope` new mode (rope.h doc + kernel):** Vision axial 2-D: `head_dim = rotary_dim = 64`,
  positions `[T,2]` = (height, width); **width pairs 0..15, height pairs 16..31** (committed
  `rope.h` contract, oracle `cat([freq_w, freq_h]).repeat_interleave(2)`);
  `φ = pos · θ^(−2·(i%16)/32)`;
  interleaved rotation over the full 64 dims; FP32 math, one BF16 round; CLS row uses position
  (0,0) → identity handled by positions, not a kernel special case. Registered geometry 16 heads.
- **`packed_softmax_attention`:** add D=64/Hq=Hkv=16 registration, scale `1/√64`, equal segments per
  launch (per-image, D4); contiguous in/out; no score-bias inputs (biases pre-applied).
  **Rounding form (independent-review correction, measured, supersedes the earlier "FP32
  probabilities" wording):** the pinned golden's CPU BF16 SDPA dispatches to the FLASH backend
  (bit-equal to an explicit `FLASH_ATTENTION` call, unequal to `MATH`), which rounds the
  **unnormalized exponentials** to BF16 before the P·V multiply and keeps the denominator and the
  accumulation in FP32. At the golden's shape (145 rows, 16 heads, D64) FP32 probabilities differ
  from that form by 2.3e-3 rel at the attention output while the BF16-exponential form is 9.9e-4
  away. The D=64 kernel implements the BF16-exponential form; M4 adds a fixture that separates all
  three candidates (FP32 probabilities / BF16 normalized probabilities / BF16 unnormalized
  exponentials) instead of leaning on the merged accuracy bound, and that fixture (not per-stage
  golden parity) is the semantics discriminator (§6 B).
- **`vision_pos_embed_add`:** keep the [P,4] host-weight contract (interleaved per patch, as M3
  builds them and `kernel/vision_pos_embed.cuh:21` indexes them); add a D=1024 vectorized fast
  path **bit-identical** to the generic path (parity test). **Rounding form (owner's rule,
  `docs/maintainer/op-development.md` §6.1):** the interpolated vector is private arithmetic inside
  the Op — it is not an output — so the contract is the fused `ideal = x + position` with an FP64
  oracle, and the three routes may fuse the residual add. The reference materializes a BF16 cast
  before the add (`modeling_inkling2.py:1341`); reproducing it is not required by this contract,
  and a restore attempt was reverted (`2874d51a`, R10). Measured consequence: the tower's `embed`
  stage differs from the golden by 8.730e-4 while its FP64 distance (2.714e-3) stays below both the
  oracle's own 2.726e-3 and the 3.408e-3 bound.
- **`linear` registrations** (per stored qtype of D3, BF16-direct first):
  `[1024,1200]`, `[1024,1024]`, `[3072,1024]`, `[4096,1024]`, `[1024,4096]`, `[4096,4096]`,
  `[2304,4096]`; extents P_sub ∈ {4,…,4·max_vision_tokens} ∪ {merged V ∈ [1, max_vision_tokens]}.

## 3. Steps — each closes with its test

| # | Deliverable | Files (§1) | Verification (committed, named) | Done means |
|---|---|---|---|---|
| **M0** | Golden harness (CPU, no GPU): fixture set {320×240, 40×40, 129×61 (both sides non-multiple of the 40-px tile: remainders 9 and 21, bottom/right padding, ceil grid 4×2), 2-image batch, near-max 4096 cap test excluded}; dumps: processor `pixel_values` FP32 + post-round BF16 + `image_grid_thw`; posemb taps/weights; rope positions; per-stage BF16 activations {embed+CLS, pre_layernorm, layer-0 boundaries (ln_1/attn/LayerScale/ln_2/mlp), layer 11, after layer 22, rope cos/sin FP32, posemb FP32 pre-round sum, merger fc1 out, merger GELU out, merged final}; FP32/FP64 reference merged outputs. | `tools/inkling2_vision/golden.py` | `check_golden.py` re-runs deterministically; manifest of SHA-256s + recomputed `error_stats`; committed small goldens | goldens reproducible from `transformers` + `gatilin/inkling-2-mini-vision-encoder` (public, SHA-pinned 422 tensors) |
| **M1** | Converter: `vision` component (BF16 verbatim, D3), processor configs stored; synthetic inkling2 artifact gains a tiny vision component (depth 2, hidden 1024, heads 16 × head_dim 64, grid 8) | `inkling2_recipes.py`, synth-artifact tooling | `tests/convert/…`: stored BF16 bytes **exact** vs source tensors; directory framing; configs round-trip; synthetic artifact loads | `--components text,mtp,dflash2,vision` produces loadable v3 artifact; `projector_bias=true` refused, `mlp_ratio` stored as an integer |
| **M2** | `VisionConfig` + `parse_config` accepts the component; video/t>1 refused; `--vision` without component refuses with named error; text-only startup untouched; `mlp_ratio` read as the stored integer (the `validate_options` Engine guard stays until M8) | `config.{h,cpp}` | `tests/models/inkling2/test_inkling2_vision_config.cpp` (`cpu`): full-member parse, unknown-member error, θ default 10000, text_hidden mismatch error, refusal messages | refusals limited to video/missing-component |
| **M3** | Host control/patch math: bilinear taps builder, rope position table (CLS (0,0), +1 offsets), tile-major patch packing order, placeholder-run expansion lengths | `program/vision_control.{h,cpp}`, `frontend/processor.{h,cpp}` (host parts), `prompt_layout.cpp` | `tests/models/test_inkling2_vision_control_tables.cpp` (`cpu`) vs M0 taps/positions **byte-exact**; patch-order property test (merge-view reshape == oracle reshape); run-length cases | every table matches the oracle byte-for-byte |
| **M4** | New/extended Ops: `scaled_residual_add`; axial rope D64; packed attention D=64 (pinned BF16-exponential form, §2.6); posemb add; `linear` **optional bias operand** (bias in the FP32 accumulator, one output round) | §2.6 | `tests/ops/test_scaled_residual_add` FP64 oracle incl. double-round boundary; `test_rope_vision_axial` incl. CLS identity; `test_packed_attention_d64` vs dense reference at segment {5, 1+4, 1+P odd, big, golden 145, accepted maximum 16,385}, incl. per-image batching and a fixture separating FP32 probabilities from BF16 unnormalized exponentials; `test_linear_bias` cancellation case distinguishing one round from two at the real projection shapes; `test_vision_pos_embed_1024` bit-parity vs generic path; linear-shape dispatch registration parity vs reference route | all ops qualified per op-development.md; a fast route is chosen only with a fixture that discriminates its rounding form |
| **M5** | Host image path: decode (house FFmpeg primitive; magic-byte gate PNG/JPEG/WebP, others refused by name) → 40-px tile policy (M0-resolved: NO interpolation resize; ceil grid, bottom/right −1-level pre-norm pad, implemented in M3) → fused norm `RN32((v−127.5)/127.5)` → [P_sub,1200] payload; cap = reject (D7); the stored `processor_config.json` fields (image token, pipeline flags, mean/std/rescale, tile size, emitted patch/merge/temporal equality) are cross-checked against `VisionConfig` here (the converter does not) | `frontend/image.{h,cpp}` (decode gate + caps + config cross-check) on `frontend/processor.{h,cpp}` (M3 payload core) | `tests/models/inkling2/test_inkling2_vision_image.cpp` (`cpu`): PNG/lossless-WebP payloads **bit-exact** vs M0 goldens incl. the odd fixture; cap error; JPEG smoke; processor-config refusals | one-rounded norm matches HF (`rescale_and_normalize` fused); alpha matches HF's own byte route (checkerboard only in the harness route, disclosed) |
| **M6** | Tower forward (device) + splice wired per the resolved fact (M0: embed → norm → scatter; visual embeddings **bypass** `embed_norm`): `Forward::embed` (`visit.h:293`); the loader binds **every** `vision/` binding (name set derived from `VisionConfig`, 422 for the released tower; missing AND unexpected refused); every biased projection routes through the fused-bias `linear` (§2.2), `add_bias` only for the CLS row | `execution/vision.{h,cpp}`, `vision_parameters.{h,cpp}`, `load/vision.cpp`, `forward/visit.h` | `test_inkling2_vision_encoder` vs the M0 references read through the zlib npz reader (cpu-qualified): **accuracy criterion** — every materialized stage and the merged output `rel(candidate, FP64) ≤ 1.25·rel(bf16 oracle, FP64)`, the bases recorded in `stage_acceptance` and re-derived on CPU by `test_inkling2_npz_reader`; per-stage golden parity is a printed diagnostic; attention semantics are gated by the op-level three-way fixture; `test_inkling2_vision_splice` on synthetic: columns at indices exactly the merged block, others bit-identical | committed (`e7b31983` kernels, 2026-12-14): real artifact, tp 2 — 11/11 stages and the merged output pass (merged 1.0180e-2 vs 1.2801e-2; every stage at or below its oracle base), green. The posemb staging cast stays fused per `op-development.md` §6.1 (R10, accepted deviation) |
| **M7** | Program integration: use-spans, admission control build, session lazy encode, TP2 handoff, `PrefillWork{vision_items,vision_patches}` accounting, payload release; image-bearing prompts are not reuse-eligible until M7b | `program/*`, `transactions/materialization.cpp` | synthetic-artifact integration: single request with image; determinism across runs; `--max-concurrency 2..16` with image-bearing prompts (`--no-prefix-reuse`); tp2 handoff test on **both** `--vision-device` placements; production-path run at the accepted maximum (2560×2560, 16,385 attention rows) | scheduler cost features exact; the text route passes `nullptr` exactly; image prompts stay non-reuse-eligible until M7b |
| **M7b** | Image-aware prefix identity: request and resident checkpoint identity carry the image content digest (decoded bytes), grid and placeholder span, retained after payload release; reuse frontiers inside image runs refused; the skip is re-enabled only on a full match (unblocks the M7 optimisation) | checkpoint identity (`runtime` + `frontend/prepared_prompt.*`) and `program/*` | unchanged image hits and equals a cold run; same-grid replacement misses and equals a cold run; text-only identities unchanged (bit-identical) | no token-only match can splice another image; editing/replacing an image in one conversation never reuses its state |
| **M8** | Serving/CLI contract: the `validate_options` --vision guard removed (`instance.cpp`; the config-layer refusal is already gone), OpenAI `image_url` + Anthropic image parts on this model, streaming, multi-image, tools+images, cap/flag errors; `/v1/messages/count_tokens` expands images with the same geometry, limits and placeholder rules as generation; `--max-vision-tokens` > 4096 refused at startup by name (D7); CLI image input | serve/translate, schema tests, docs/serving.md | `test_openai_schema` / `test_anthropic_schema` image cases for `inkling-2-mini`; count_tokens matches Messages input usage on the same multi-image, odd-sized prompt; startup refusal; observable error strings; `ninfer` CLI fixture run | schema tests and serving docs change in the same commit as behavior |
| **M9** | Docs/packaging: README row + drop "text only" sentence, inkling2-model.md scope table (Not-supported row deleted), weight-conversion guide, launcher, install.sh, model card; `tools/check_docs.py` | docs, install.sh | doc links + `git diff --check`; `check_docs`; recipe doc matches converter flags | one authority updated per contract, no parallel docs. **Landed:** README (row, intro, section, images bullet, conversion with `--components text,mtp,vision,dflash2`, 20.97 GB), `docs/serving/capy-flash.md` (table, env, Vision, Images), `docs/cli.md`/`options.md` (Inkling cap exception), `inkling2-model.md` (scope, vision component, Images), `docs/weight-conversion.md`, `install.sh`, launcher `NINFER_VISION=1` (196,608 / 163,840 tokens); `check_docs` and `git diff --check` green. HF model card and the artifact re-upload remain release actions outside the repo |
| **M10** | Gates: text-path **bit-identical** proof with the vision component loaded, `--vision` off **and** on (exact compare + greedy gate `tools/tp2/gate.sh`); **real-checkpoint greedy parity vs pinned Transformers on representative screenshots** (issue requirement); drafter/agent matrix with images (`mtp`, `dflash2`, `auto`, LoopCD, thinking budgets, tools, resumed sessions); tp1 and both tp2 placements; measured: vision prefill ms per size class, per-card VRAM at 1/16 lanes, context capacity delta, decode tok/s ABBA vs baseline | — | recorded per AGENTS.md (target, workload, hardware, summarized result); classification: existing text paths bit-identical, new visual path qualified by M0–M6 evidence and the parity runs. **Landed (2x RTX 5070 Ti, tp 2, CUDA 13.1):** texts 60/60 identical with `--vision` off and on against the merge-base reference, and the driver's logits dumps bit-identical; image parity 12/12 ids on two images (fixture 40x40 and a 320x240 screenshot) against the pinned text+tower composition; `off/mtp/dflash2/auto` identical image ids, both placements; LoopCD, thinking budget, tools and a two-turn reuse (cached 45/56) green; prefill 97 ms at 69 tokens up to 2.5 s at 4117 (16,385-row segment); decode 97.6-97.7 tok/s with vision off/on; VRAM +1.35 GiB per card at 16 lanes; vision costs ~1.0 GiB fixed (262144-token context refused with it). Unverified: broad screenshot corpus and long answers (offline), image decode rate, 16-lane VRAM under load; tp1 only on the synthetic artifact (the real one is tp2-only on 16 GB) | release-ready artifact `--components text,mtp,dflash2,vision`; claims within measured scope; any gate that cannot run is reported unverified, never skipped silently |

Dependency order: M0 → M1 → M2 → (M3, M4 in parallel) → M5 → M6 → M7 → M7b → M8 → M10 → M9.
M8 enables the route in the candidate build (guard removal, serving contract); M10 qualifies it;
M9 publishes the artifact and advertises support only after M10 passes. No public release claim
before M10. M0/M3/M5
host tests run on CPU (register in `tests/cmake/TestLabels.cmake` `cpu`). Each PR maps to the Issue
and to one coherent decision per CONTRIBUTING (M0–M5 is arguably two PRs: converter/config vs
ops/host-math; decide with the maintainer).

## 4. Risks / open items to resolve during implementation

1. **Splice position** (M6-Q) — RESOLVED by M0: upstream order is embed → **norm → scatter**.
   `Inkling2VisionModel`-side text path: `Inkling2LoopModel.forward` embeds at
   `modeling_inkling2_loop.py:1791` and `masked_scatter`s image embeds at `:1804`; `embed_norm` RMSNorm
   runs inside `Inkling2LoopNormedEmbedding::forward` (`:1346–1352`), so visual vectors **bypass** the
   embedding norm. (§0 diagram and the `visit.h` line updated accordingly; splice test pins this order.)
2. **Post-layers norm / ln_pre placement** — RESOLVED by M0: `pre_layernorm` only, applied after the
   embeddings including CLS (`modeling_inkling2.py:1689`); no `ln_post`/post-layers norm exists; the
   final state goes straight to the merger (`:1702–1703`). LayerScale is a double-rounded BF16 chain
   (`:1301`, `:1305`) — pinned by `*_layer00_bf16`/`*_layer22_bf16` goldens (`tools/inkling2_vision/README.md` (b)).
3. **Resize policy** — RESOLVED by M0: no resize at all; `size={40,40}` is the tile size; ceil-grid pad
   to `ceil(h/40)·40 × ceil(w/40)·40` with fill `-1.0` on the 0–255 scale (FP32 `-1.0078431`, BF16
   `-1.0078125`), fused one-round normalization `(v-127.5)/127.5`
   (`image_processing_inkling2.py:87–91`, `image_processing_backends.py:329`). `norm_table.npz` proves
   the fused form is FP32-bit-exact for all 257 inputs and that the `2/255`-multiply form flips BF16 at
   level 127 (README §"Normalization bit-exactness").
4. **Packed-attention D64 kernel**: if the D=72 specialization doesn't generalize cheaply, the
   fallback is a capy kernel following TensorFold's `vision_kernel<64,8>` strategy (03 §4) — same
   test either way. The rounding form is fixed by the pinned golden (§2.6), not by TensorFold's.
5. Maintainer answers to Issue Q1–Q6 (esp. D1 spine duplication and D3 storage) may re-shape M1/M7;
   everything below the model layer (M3/M4/M5) is decision-independent.
6. Evidence gaps to keep visible: no reference implementation was executed during evaluation
   (source-reading + IEEE enumeration only, per `notes/vision-baselines/03` caveats) — M0/M6 are the
   first executed-oracle evidence and are ordered first for that reason.

## 5. Reconciliation with the independent review (2026-12-14)

An independent review of this plan against `inkling2-vision-issue.md`, the delivered code and the
pinned oracle ran in a separate session. Findings and dispositions; each adopted item is reflected
above and, where code changes, in the milestone ledger (§3).

| # | Finding | Verdict (evidence) | Disposition |
|---|---|---|---|
| R1 | The prefix-reuse skip can substitute an old image's cached state: identity compares token IDs, and different images on the same tile grid share the placeholder run | **Confirmed.** `resident_matches`/`checkpoint` digest tokens only (`program_impl.cpp`); M7's `vision_uses` skips any covered span | §2.5 **Reuse identity**: image-bearing prompts are not reuse-eligible until M7b widens identity to digest+grid+span, refuses frontiers inside image runs, and keeps the metadata after payload release |
| R2 | The tower's `linear`→`add_bias` chain rounds twice while the oracle's `F.linear` adds the bias to the FP32 accumulator and rounds once | **Confirmed by measurement** on the pinned CPU torch 2.15.0: 29 % of elements differ, rel L2 2.9e-3; the Op-level cancellation fixture separates the forms exactly (fused 0, chain 1.0) | §2.2 **Bias fusion**; M4 adds a `linear` bias operand + a cancellation fixture; M6 rewires the 8 biased projections |
| R3 | The claim that the SDPA oracle keeps probabilities in FP32 is wrong: the CPU BF16 SDPA rounds unnormalized exponentials before P·V | **Confirmed by measurement**: the pinned CPU SDPA is bit-equal to the `FLASH_ATTENTION` backend and unequal to `MATH`; FP32 probabilities are 2.3e-3 away, the BF16-exponential form 9.9e-4 (shape 145×16×D64). The reviewer's own first statement (FP32 probs) was corrected in the same session | §2.6 **Rounding form**; the D=64 kernel targets the BF16-exponential form; M4 adds a three-way discriminating fixture; op doc, README (g) and the 02 note corrected |
| R4 | Anthropic `count_tokens` would undercount images (docs promise media expansion; the path tokenizes the rendered template only) | **Confirmed** (`anthropic-messages.md`; `frontend.cpp::count_tokens`) | M8 requires count_tokens parity with Messages input usage on the same multi-image prompt |
| R5 | The issue's end-to-end gates are absent from the detailed plan (real-checkpoint greedy parity vs Transformers) | **Confirmed**: issue "Verification planned"; M10 listed only text bit-identity and measurements | M10 now gates real-checkpoint greedy parity on representative screenshots, and reports unverified gates explicitly (the checkpoint is absent on this machine) |
| R6 | No coverage for `mtp`/`dflash2`/`auto`, LoopCD, thinking budgets, tools, `--tp 1` and both TP2 placements; the drafters-only-see-text assumption is contradicted by the prefill feeding target features | **Confirmed** as a coverage gap (prefill feeds the active drafter during the prompt) | M10 matrix; M7 handoff test on both `--vision-device` placements |
| R7 | The image limit is implicit: the branch clamps the flag to 4096 and permits 2560×2560; a 4096-pixel screenshot needs 10,609 merged tokens | **Confirmed** (`vision_item_token_ceiling` clamps) | D7 names 4096 as the model ceiling, unset → 4096, explicit larger values refused by name at startup, cap-as-reject at admission; M7 adds a production-path run at 16,385 attention rows |
| R8 | Contradictions: §0 "resize" vs M5 pad-without-resize; `1+h·w` vs `1+4·h·w`; rank-1-only copy wording | **Confirmed** in the text (the code was already pad/no-resize) | §0 diagram, D4, §2.2, §2.5 corrected; `segment = 1 + P_sub = 1 + 4·h·w` everywhere |
| R9 | M10 should prove text bit identity with vision both off **and** enabled, and the merged-output bound alone cannot gate rounding choices | **Confirmed** | M10 widened; M4/M6 fixtures that discriminate rounding forms |
| R10 | The Op fuses the interpolated position embedding into the residual add, while the reference rounds the position vector to BF16 first | **Measured, then decided:** the cast changes 11,390 of 147,456 `val6x6` embedding values (rel 8.82e-4) and 8.73e-4 of the golden `embed` stage. It is private arithmetic (not an Op output), so `docs/maintainer/op-development.md` §6.1 makes it an implementation choice, and the audit `a10e568f` had already set the fused FP64-oracle contract (the cast was present from `c55a9f5f`, copied into `9bb5b504`/`81e18403`, then removed). A restore (`4f42fe54`) was tried and **reverted in `2874d51a`** | Stay with the fused contract and the author's FP64 oracle. The tower records the reference's staging cast as an accepted deviation: `embed` is 8.730e-4 from the golden and 2.714e-3 from FP64 (the oracle itself is 2.726e-3), and every stage is at or below the oracle's own error. No discriminator fixture at this boundary; the attention form remains contract-gated (its Op header states it) |

Implementation order adopted from the review: correct the reference text (done here) → limit contract
→ attention/bias numerics → D64 tower → prefill/handoffs → image-aware reuse → count_tokens →
drafters/agent features → public gates → packaging. Until the numerics fixes land, the encoder test
stays expected red and the `--vision` startup refusal stays in place.

## 6. GPU window execution plan (GPUs free, root partition free)

**Entering the window:** M0–M6 are committed and reviewed; M7 is committed (`7298e163`+
`7b84e5d6`). The M7 review returned three Critical: **C1** (a text-only Program indexed an unset
`vision_` lane and segfaulted) is fixed and mutation-controlled in `be0e23ad` — the two text
Engine tests now pass on the GPU with the vision-bearing artifact loaded; **C2** (a straddling image
run slices the handoff non-contiguously and `ops::scatter` rejects it) and **C3** (the token-only
reuse skip is still open) are being fixed before any acquisition path exists, together with I1
(configured ceiling at admission) and I5 (the shared loading library no longer depends on the
family frontend). I2 (startup refusal > 4096), I3 (prefill timing excludes the encode) and I4
(vision-aware recovery pricing) stay with M8/M7b. The only code between today and encoder parity is
the two D=64 kernels and the two numerics corrections from §5 (R2 bias fusion, R3 attention form).
Assets are complete; nothing needs downloading.

### 6.1 Assets — use these exact paths, never download

| Asset | Path | Notes |
|---|---|---|
| Real checkpoint (Text + `model.visual.*` + tokenizer + template + `processor_config.json`) | `/data/models/inkling-2-mini-weights/` | 19.5 GB shard; mtp in `mtp.safetensors` |
| Tower-only mirror (oracle fixture, 422 BF16) | `/data/models/inkling-2-mini-vision-encoder/` | plus `native_source/` |
| DFlash2 drafter | `/data/models/inkling-2-mini-dflash2/` | `incoai/Inkling-2-Mini-DFlash2`, 990 MB |
| Real 4-component artifact | `/data/models/artifacts/inkling2-mini-real.ninfer` | 20.97 GB; 422-name vision component verified at manifest level |
| Synthetic image artifact | `out/inkling2-synth-vision.ninfer` | 684 MB; regenerate from `tools/capy_flash/make_test_inkling2_artifact.sh` |
| Oracle venv / goldens | `/data/venvs/inkvision`, `tests/fixtures/inkling2_vision/` | CPU only |

**No model downloads.** The checkpoint, the tower mirror, the DFash2 drafter and both artifacts are
already present; subagents must not call `hf download`, `snapshot_download` or `pip install`, and
must not reconvert unless a manifest check fails — the recorded conversion command is in
`TODO.md` §Assets. Scratch goes to `TMPDIR=/data/tmp`; `/tmp` stays small; artifact selection is by
explicit path only (never glob, mtime or "latest").

### 6.2 Wiring (run once, before any GPU test)

```bash
cmake -S . -B build \
  -DNINFER_TEST_INKLING2_VISION_ARTIFACT=/data/models/artifacts/inkling2-mini-real.ninfer \
  -DNINFER_TEST_INKLING2_VISION_SYNTH_ARTIFACT=$PWD/out/inkling2-synth-vision.ninfer
cmake --build build -j 12          # no model loaded while building
```
GPU tests run serially (`ctest --test-dir build -j1`) and honour `RESOURCE_LOCK
ninfer_gpu_memory`; never run two models or two towers at once. One uninterrupted block: the kernel
loops need continuous access.

### 6.3 Ordered phases

**A. Numerics fixes (host code first, then GPU qualification).**
1. `ops::linear` optional bias operand: bias added to the FP32 accumulator, single output cast;
   independent FP64 oracle + a cancellation fixture that separates one round from two exactly at
   the seven tower shapes (R2: the two-round chain measures 2.9e-3 on random operands and 1.0
   relative on the cancellation operands, where the fused form is exact).
2. `execution/vision.cpp`: the eight biased projections (q/k/v, out, fc1, fc2 per block) use it;
   `add_bias` stays only for the CLS row.
3. Packed attention D=64: implement the pinned form (BF16 unnormalized exponentials, FP32
   denominator and accumulation, BF16 out; §2.6 R3) and remove the throw at
   `src/ops/softmax_attention/dense/packed/packed_softmax_attention.cpp:91`; add the three-way
   discriminating fixture (FP32 probs / BF16 normalized probs / BF16 unnormalized exps).
4. Axial rope D=64: implement and remove the throws at `src/ops/wrapper/rope.cpp:130,151`.
5. Delete the "kernel pending" couplings and expected-red notes in the encoder/session tests.
   Gate: `ctest -R 'ninfer_(rope|softmax_attention|scaled_residual_add|vision_pos_embed|linear_bias)_test'`.

**B. M6 encoder criterion.** Run `ninfer_inkling2_vision_encoder_test` on the real artifact.
**Measured (2026-12-14):** merged vs FP64 **1.0180e-2 passes** the 1.2801e-2 bound, but **7 of 12
stages exceeded the first per-stage gate** (2e-3 golden parity: layer0_attn 2.45e-3, layer0_mlp
2.44e-3, layer11 5.50e-3, layer22 8.30e-3, merger_fc1 8.54e-3, merger_gelu 9.00e-3). The first gate
was wrong, not the tower: an FP64 host model of the golden's *own* layer-0 attention is 1.95e-3 from
the golden and our kernel is 1.48e-3 from that model, i.e. golden parity sits inside the reference's
own BF16 implementation spread; and forcing FP32 probabilities gave attn 2.409e-3 versus the pinned
2.446e-3 (merged 1.0350e-2), so it did not discriminate the rounding form either. **Decision
(2026-12-14): the criterion is the same 1.25×-of-FP64 rule at every stage** — the goldens now carry
per-stage FP64 references (`val6x6_*_ref32.npz`; `*_ref32` stores the FP64 activation as float32,
one rounding ≤ 6e-8) and `stage_acceptance` records each base; `test_inkling2_npz_reader` re-derives
them on CPU. Result on the real artifact: **all 11 stages pass** (ours vs FP64: embed 2.714e-3, attn 3.553e-3,
layer11 9.065e-3, layer22 1.235e-2, merger_gelu 1.274e-2; oracle bases 2.726e-3, 3.557e-3, 9.143e-3,
1.243e-2, 1.280e-2). Every stage is at or below the oracle's own BF16 error, i.e. the candidate is
slightly closer to exact arithmetic than the reference; merged vs FP64 is 1.0180e-2 (bound
1.2801e-2). The posemb staging cast is the one deliberate deviation (R10, private arithmetic under
`op-development.md` §6.1; 8.730e-4 at `embed`). Attention semantics remain gated by the contract's
three-way fixture; the BF16-golden distance is printed as a diagnostic only.

**C. Splice + M7 session end-to-end.** `ninfer_inkling2_vision_splice_test` (synthetic artifact) and
`ninfer_inkling2_vision_session_test` on the real artifact with `--vision-device 1` **and** `0`;
straddling chunk reuse (a partial run must splice through the full handoff with a source row
offset — C2), payload release between chunks, handoff contents equality on both ranks, handoff
peak. The M7 review's test gaps (both placements, contents, release-between-chunks, refusal types)
close here.

**D. M7b — image-aware prefix identity** (before images are Engine-reachable). Request and resident
identity carry the image content digest, grid and placeholder span (retained after payload release);
reuse frontiers inside image runs refused; the skip re-enabled only on a full match. Until then an
image-bearing prompt is not reuse-eligible. Tests: unchanged image hits and equals a cold run;
same-grid replacement misses and equals a cold run; text identities unchanged.

**E. M8 — serving contract.** Remove the `validate_options`/`instance.cpp` `--vision` guard; wire the
decode Policy from request options (`inspect_image` first, `max_decoded_pixels` ≈
(tiles(cap)+1)²·tile²); refuse `--max-vision-tokens` > 4096 at startup by name (D7) instead of
clamping; OpenAI `image_url` + Anthropic image parts, streaming, multi-image, tools+images;
`/v1/messages/count_tokens` expands images with the same geometry and matches Messages input usage;
amend `docs/serving/options.md` ("larger media are resized" → cap-as-reject); schema tests change in
the same commits.

**F. M10 — release gates.**
- Text path **bit-identical** with the vision component loaded, `--vision` off **and** on.
  `tools/tp2/gate.sh` defaults to the Qwen 27B artifacts and profile, so the Inkling run must pass
  explicit inputs: `GATE_ARTIFACT=/data/models/artifacts/inkling2-mini-real.ninfer`,
  `GATE_SERVE_FLAGS='--tp 2 --devices 0,1 --max-concurrency 1'`, `GATE_PROMPTS=<inkling text only
  prompts>`, and a reference recorded with `--record` from the pre-change release build (or the
  merge-base commit built in a worktree; no downloads) against the same artifact. The gate's greedy
  stage compares response texts exactly; add a direct token/logit exact comparison of the same
  prompts with the vision component present (`--vision` off and on) because the gate's text compare
  is not by itself the bit-identity proof.
- Real-checkpoint greedy parity vs pinned Transformers on representative screenshots (short
  answers; the oracle loads `/data/models/inkling-2-mini-weights` on CPU).
- Drafter/agent matrix with images: `mtp`, `dflash2`, `auto`, LoopCD, thinking budgets, tools,
  resumed sessions; `--tp 1` and both TP2 placements.
- Measured: vision prefill ms per size class (320×240 … 2560×2560), per-card VRAM at 1/16 lanes,
  context-capacity delta, decode tok/s ABBA vs baseline; classification per AGENTS.md and the
  report columns (target, hardware, workload, summarized result); any gate that cannot run is
  reported unverified.

**G. M9 — docs/packaging.** README row + drop "text only", `docs/weight-conversion.md` (vision
component, four-component artifact, sizes), `docs/maintainer/inkling2-model.md` scope table,
serving docs, launcher, `install.sh`, model card; `tools/check_docs.py` and `git diff --check`.
