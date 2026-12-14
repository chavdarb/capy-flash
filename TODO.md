# TODO — Inkling 2 Mini Vision support

Working plan for the active effort described in [`inkling2-vision-issue.md`](inkling2-vision-issue.md)

> **Execution order (Dec 2026, this machine):** the resident `ninfer-serve` pins ~63 GB host
> RAM and both cards, so per the maintainer's decision all GPU *execution* (M4 op suites, M6
> encoder parity, M7/M8 integration and serving behavior, M10 gates) and the heavy synthetic
> checkpoint generation run in a final window after serve is free. CPU-verifiable work proceeds
> first: M0 goldens, M1 converter unit tests, M2 config, M3 host tables, M5 processor, M8 schema
> tests, M9 docs — GPU-dependent code may be written earlier but stays *unqualified* until the
> window. No step is reported as verified on unexecuted GPU evidence.
(the Issue draft: scope, checkpoint evidence, ownership model, verification plan, maintainer scope
questions). The detailed architecture, code structure, APIs and test-gated steps are in
[`inkling2-vision-plan.md`](inkling2-vision-plan.md); the evaluated reference baselines are in
[`notes/vision-baselines/`](notes/vision-baselines/). Per `AGENTS.md` these are temporary plans for
active work: keep them current, remove them when the work is completed or abandoned.

Status: **implementation branch.** Committed: M0 goldens (`tools/inkling2_vision`, 114 fixtures
with per-stage coverage, `--verify` bit-exact incl. recomputed acceptance stats), M1 converter +
synthetic tower (120-pass convert suite; stored config = the 13-member contract), M2 config parse
(16×64 geometry pinned; Engine guard still closed), M3 host control tables + patchify payload +
placeholder runs (CPU test byte-exact vs goldens), M5 image path (decode gate PNG/JPEG/WebP, D7
cap-as-reject, processor-config cross-check; PNG/WebP payloads bit-exact vs goldens incl. the odd
fixture), M6 tower forward + name-complete loader binding + splice hook (encoder stage-parity and
splice tests registered behind artifact env gates, 77-skip; a zlib npz reader qualifies all 114
goldens on cpu), M7 program integration (session + admission + prefill splice wiring, both TP2
handoffs, a generated `NINFER_TEST_INKLING2_VISION_SYNTH_ARTIFACT`; committed `7298e163`+`7b84e5d6`,
CPU-verified 88/88; review found C1/C2/C3 — C1 fixed in `be0e23ad`, C2/C3/I1/I5 fixed in
`a14ba330` and verified on the GPU incl. the session test on the real artifact at both tp2
placements), D=64 rope/packed attention + fused-bias linear (`e7b31983`; first real-tower parity:
merged bound passed 1.0180e-2, 7/12 stages failed the original 2e-3 golden-parity gate, which sits
inside the reference's own BF16 spread at attn and does not discriminate the FP32-prob variant — the
criterion was then re-based on per-stage FP64 references: 11/11 stages pass and the tower test is
green) and M4 ops routes (`scaled_residual_add` complete; rope and packed attention register the
D=64 profiles with named kernel-pending throws) plus their qualification suites; each step was
reviewed by a separate reviewer (all Critical/Important findings fixed). A second review session
flagged the position-embedding staging cast (R10 in plan §5): the reference rounds the interpolated
vector to BF16 before the residual add, while the Op fuses it. The owner's rule
(`docs/maintainer/op-development.md` §6.1) makes that cast private arithmetic, so the fused
FP64-oracle contract stays; a restore attempt (`4f42fe54`) was reverted (`2874d51a`) and the tower
records the 8.730e-4 `embed` deviation as accepted — every stage is still at or below the oracle's
own bf16-vs-fp64 error. An **independent review**
(2026-12-14) of the plan against the issue and the code raised two release blockers now reconciled in
plan §5: (a) image-aware prefix identity (token-only identity can splice another image's cached
state; image-bearing prompts are not reuse-eligible until M7b) and (b) two numerics corrections —
fused bias in the FP32 accumulator (`linear`→`add_bias` rounds twice; measured 2.9e-3, and the
Op-level cancellation fixture separates the forms exactly) and the pinned SDPA rounding form (the golden's CPU flash backend rounds unnormalized
exponentials to BF16; measured 2.3e-3 from FP32 probabilities). Remaining: the two D=64 kernels, the
two numerics fixes, M7b identity, M8 serving (incl. `count_tokens`), M9 docs, and every GPU
qualification in the deferred window. The Issue is not filed; per `CONTRIBUTING.md` the direction
and ownership model need maintainer confirmation before this becomes a PR.

## Assets (GPU-window prerequisites)

| Need | Available at | State |
|---|---|---|
| Real Text weights (hidden 2304, vocab 201024, 24 layers, MoE experts, NVFP4/MXFP8 stored) | `/data/models/inkling-2-mini-weights/` (19.5 GB shard, 1244 tensors incl. `model.visual.*`, `mtp.safetensors`, tokenizer, template, `processor_config.json`) | complete |
| Real Vision tower (422 BF16 tensors, depth 23, 16 heads × 64, projection 4096) | inside the shard above; tower-only mirror at `/data/models/inkling-2-mini-vision-encoder/` | complete, oracle-verified mirror |
| MTP (DSpark) drafter | `mtp.safetensors` in the checkpoint | complete |
| DFlash2 drafter | `/data/models/inkling-2-mini-dflash2/` (`incoai/Inkling-2-Mini-DFlash2`, 990 MB; sha256 `217980ab00d1…`) | fetched 2026-12-14 |
| **Real 4-component artifact** | `/data/models/artifacts/inkling2-mini-real.ninfer` (20.97 GB, 1167 objects; report `….conversion.json`) | built 2026-12-14 with the current converter |
| Synthetic image artifact (M7 session test) | `out/inkling2-synth-vision.ninfer` (684 MB, regenerable) | present |
| Goldens / oracle venv / fixtures | `tests/fixtures/inkling2_vision/`, `/data/venvs/inkvision` | complete |

The recovered pre-existing artifact (`inkling2-real-65k.ninfer`, fused `attention/qkv`, 330 vision
bindings — refused by the current 422-name loader) was **deleted**; the rebuilt artifact validates
against the loader's name derivation: exactly 422 `vision/` bindings (no missing/unexpected, no
fused qkv), 13-member vision config (depth 23, hidden 1024, heads 16, projection 4096, text 2304),
54 `mtp/` and 81 `dflash2/` bindings, `processor_config.json` resource, text tokenizer/template
resources. Rebuild command (CPU, 83 s):

```
TMPDIR=/data/tmp /data/venvs/inkvision/bin/python -B -m tools.convert \
  --model /data/models/inkling-2-mini-weights --recipe inkling2_mini \
  --components text,mtp,vision,dflash2 --source dflash2=/data/models/inkling-2-mini-dflash2 \
  --device cpu --name capy-flash-inkling2-mini-real \
  --out /data/models/artifacts/inkling2-mini-real.ninfer
```

GPU-window wiring (not set now, so no `ctest` invocation can accidentally execute device code):

```
cmake -S . -B build -DNINFER_TEST_INKLING2_VISION_ARTIFACT=/data/models/artifacts/inkling2-mini-real.ninfer \
      -DNINFER_TEST_INKLING2_VISION_SYNTH_ARTIFACT=$PWD/out/inkling2-synth-vision.ninfer
```

Nothing above is load- or generation-verified: the artifact was validated at the manifest level only
(both GPUs remain pinned by the resident server). M10's real-checkpoint parity and the drafter
matrix are therefore runnable but unverified.

## GPU window queue (GPUs free, root partition free)

Ordered; plan §6 carries the commands and acceptance criteria. No step below needs a download: the
checkpoint, tower mirror, DFlash2 drafter, real artifact and synthetic artifact are in the Assets
table above and must be used by explicit path.

**Ground rules.** No `hf download`/`snapshot_download`/package installs; no reconversion unless a
manifest check fails. `TMPDIR=/data/tmp`; `/tmp` stays small. Builds `-j 12` only while no model is
loaded; `-j 4` beside a 19.5 GB model. GPU tests run serially (`ctest -j1`, `RESOURCE_LOCK
ninfer_gpu_memory`); one model and one tower at a time; one uninterrupted block.

1. **Numerics fixes**, then their GPU qualification: `linear` bias operand (FP32 accumulator, one
   cast) + cancellation fixture; tower rewire; D=64 packed attention to the pinned BF16-exponential
   form; D=64 axial rope kernel; delete the "kernel pending" couplings. Gates: rope /
   softmax_attention / scaled_residual_add / vision_pos_embed / linear_bias suites. *In flight.*
2. **M6 encoder parity** on the real artifact: every materialized stage and the merged output
   `rel(candidate, FP64) ≤ 1.25·rel(bf16 oracle, FP64)`, with the bases in the manifest's
   `stage_acceptance` (re-derived on CPU from the committed `val6x6_*_ref32.npz` by
   `test_inkling2_npz_reader`).
   *Landed and green:* the session test runs on the real artifact at both tp2 placements, and the
   encoder test passes all 11 stages plus the merged bound (1.0180e-2 vs 1.2801e-2) with the Op's
   fused posemb contract. Every stage is at or below the oracle's own bf16-vs-fp64 error (embed
   2.714e-3 vs 2.726e-3, attn 3.553e-3 vs 3.557e-3, layer22 1.235e-2 vs 1.243e-2, merger_gelu
   1.274e-2 vs 1.280e-2); the `embed` golden distance (8.730e-4) is the reference's staging cast,
   an accepted deviation (R10). The original 2e-3 golden-parity gate
   was rejected by measurement (it sits inside the reference's own BF16 spread and does not
   discriminate FP32 probabilities: 2.409e-3 vs 2.446e-3); the op three-way fixture carries the
   attention semantics. Residual
   risks: tp1 with the real 20.97 GB artifact aborts on cudaMalloc (tp1 is for artifacts that fit;
   the synthetic artifact is the tp1 fixture); a splice payload of arbitrary extreme BF16 values
   can trap the synthetic model's MoE kernels (pre-existing value sensitivity; the test now uses
   pinned moderate magnitudes and the real-tower run does not trap); no end-to-end straddle
   through Program::Execution exists until M8's acquisition path.
3. **Splice + M7 session e2e**: synthetic splice; session on the real artifact at `--vision-device`
   1 and 0 (straddle, payload release, both-rank rows); fold the M7 review findings.
Items 1-3 are complete (item 2's landed note); the executable remainder is 4-7.

4. **M7b - image-aware prefix identity** (done, `bb2e2d56`; mirrors the qwen3_5
   `program/prefix_identity.cpp` + `frontend/digest.*` pattern, family-separated, no shared code).
   Acceptance ran: 88 CPU, synthetic session at both tp 2 placements, splice, real-artifact text
   reuse token-identical at endpoint and anchor. The Engine-level image turn stays unverified until
   M8, because the frontend still rejects images.
   - [x] `VisionItem` gains a 32-byte SHA-256 of the canonical BF16 patch payload (own
     `src/models/inkling2/frontend/digest.*`), computed before the payload is released; grid and
     placeholder span live beside it and survive payload release.
   - [x] `prefix_digests` mixes each image's digest at its run start, so every frontier at or after a
     run depends on the content (placeholder ids alone do not).
   - [x] Resident/checkpoint identity stores the same per-image records; `vision_prefix_admits` accepts
     a Vision base only when token prefix, grid, digest and span all match for every run the base
     covers and no run is split by the frontier; `vision_uses` skips a covered run only then and still
     refuses an inside-run frontier.
   - [x] `reuse_eligible()` drops the `!has_media()` clause once a prompt's image records are complete.
   - [x] Tests: same image on turn 2 hits and equals a cold run bit-identically; same-grid different
     image and a one-pixel change miss and equal a cold run; payload released before the reuse turn
     still matches; text identities unchanged; inside-run frontier still refused.
   - Acceptance: new prefix-reuse/vision tests + admission and session suites, 88 CPU, one GPU run.

5. **M8 - serving contract** (done, `5a63c66c` + the schema-test commit).
   - [x] remove the `--vision` guard (`instance.cpp`, `validate_options`) and enable it in the CLI.
   - [x] request-side decode policy: inspect the image first; `max_decoded_pixels` derived from
     `--max-vision-tokens`; cap-as-reject at admission, never resize.
   - [x] refuse `--max-vision-tokens` > 4096 at startup by name (D7).
   - [x] OpenAI `image_url` + Anthropic image parts: streaming, multi-image, tools+images (the
     protocol layer was already media-generic; the Inkling-family translation is pinned by schema
     cases, and the CLI ran an image prompt end to end).
   - [x] `/v1/messages/count_tokens` expands images with the same geometry and matches Messages usage.
   - [x] review items: I2 startup wording, I3 prefill timing excludes encode, I4 vision-aware
     recovery pricing.
   - [x] `docs/serving/options.md` cap wording; schema tests in the same commits.
   - Acceptance ran: the pinned-reference frontend golden, the Engine image route at tp1 and both
     tp2 placements, 89 CPU, 60-prompt CLI image run. `--vision` on/off text identity is M10.

6. **M10 - release gates** (done on the 2x RTX 5070 Ti, tp 2, CUDA 13.1, real artifact).
   - [x] text bit-identical with the vision component present, `--vision` off and on: the reference
     was recorded with the merge-base worktree build (d3ca9748; 60 prompts, T=0, 128 tokens,
     thinking off, `--tp 2 --devices 0,1 --max-context 8192 --kv-capacity 8192
     --max-concurrency 1`). Branch: `--vision` off 60/60 texts identical, `--vision` on 60/60
     (92 t/s both). Direct proof beyond text: the tfdump driver on 26 text ids writes
     bit-identical `tokens/logits/rows/hidden` dumps from the merge-base and the branch build
     (`logits.npy` sha256 395013f2...; `diff -r` identical) and 24 identical greedy ids.
   - [x] real-checkpoint greedy parity on 2 images with short answers, 12/12 ids each:
     `img_small.png` ("Describe the image in one short sentence.", prompt 28; the text
     `<|message_model|><|content_thinking|>The user wants a one-sentence description of the`) and
     a 320x240 screenshot ("What is in this image?", prompt 72). Reference composition: the
     installed multimodal wrapper expects a converted HF layout that is not present locally, so
     `Inkling2LoopForCausalLM` (BF16; loads the local text weights exactly, verified equal) and
     `Inkling2VisionModel` (tower mirror, BF16 pooler output) are spliced into the normed
     embedding at the M0-pinned boundary. Not the wrapper's own forward; disclosed as such.
   - [x] drafter/agent matrix: `--spec off|mtp|dflash2|auto` produce identical 24 greedy ids on an
     image prompt, including `auto` and `mtp` at `--vision-device 1`; LoopCD hidden on an image
     through serve answers and is deterministic; thinking budget 4 closes thinking with exactly 3
     control tokens; tools+image (85-token prompt) is deterministic; a two-turn image conversation
     reports cached 45 of 56 prompt tokens on turn 2. tp1 with the real artifact is impossible on
     a 16 GB card (20.97 GB); tp1 image routes ran on the synthetic artifact (engine test).
   - [x] measurements (tp2, vision + text prefill): 320x240 69 tokens 14.8+82.1 ms; 640x480 213
     30.5+114 ms; 1280x720 597 89.2+212 ms; 2560x2560 4117 (the 16,385-row segment) 1.2+1.3 s.
     Text decode ABBA 64 tokens: 97.6 / 97.7 / 97.7 / 97.6 tok/s (off/on/on/off). VRAM vision on,
     KV 65536: 1 lane 12252/11182 MiB, 16 lanes 13598/12528 MiB per card. Context capacity auto:
     `--max-context 65536` keeps 65536 tokens with +1.0 GiB planned and 4.68->3.70 GiB free;
     `--max-context 262144` fits text-only (1.68 GiB free) and is refused with vision (6.24 GB
     needed, 5.91 available). D7 on the real artifact: `--max-vision-tokens 8192` refused by name
     at startup, no load.
   - [x] AGENTS classification: text path bit-identical (texts and logits); images a new capability
     qualified by M0-M6 (same precision, different bits; every stage at or below the oracle's own
     BF16 error) and the two-prompt parity above. Unverified: broad screenshot corpus/long answers
     (offline), image decode speed separately, 16-lane VRAM under concurrent load.

7. **M9 - docs/packaging** (done). README: the model row, intro and Inkling section now say text
   and images (`NINFER_VISION=1`), 20.97 GB with the tower and both drafters, the conversion command
   with `--components text,mtp,vision,dflash2`, an Images bullet with the 4096 cap, the refusal
   rule, the launcher's 196,608-token default and the M10 measurements; the "text only" limitation
   is gone. `docs/serving/capy-flash.md`: the model table, launcher env, Vision section and an
   Images bullet (digest reuse, two-turn 45/56, timings). `docs/cli.md` and
   `docs/serving/options.md`: the Inkling cap exception. `docs/maintainer/inkling2-model.md`: the
   scope table (images supported; video/past-cap refused), the vision component and an Images
   section. `docs/weight-conversion.md`: components, sizes and the conversion command.
   `install.sh`: description, sizes, the conversion command and an images line in the ready
   message. `tools/release/capy-serve-inkling2-mini.sh`: `NINFER_VISION=1`, with 196,608 tokens of
   context by default (163,840 with LoopCD and both drafters). The Hugging Face model card and the
   re-upload of the artifact are release actions outside the repository (not performed here; the
   hosted 20.3 GB file predates the vision component). Verified: `tools/check_docs.py`,
   `git diff --check`, `bash -n` on both scripts.

## Milestones

- [x] **0. Reference capture.** Done — three evaluations under
      [`notes/vision-baselines/`](notes/vision-baselines/) (vLLM / FreeToken / TensorFold, in order).
      Combined authority: **transformers `models/inkling2`** governs all conflicts; **02-freetoken**
      for exact numerics (one-rounded fused norm `RN32((v−127.5)/127.5)`, θ=10000 axial RoPE,
      double-rounded LayerScale chain `bf16(res + bf16(γ·update))`, acceptance criterion
      `rel(got) ≤ 1.25·rel(bf16 vs fp32)`); **01-vllm** for structure (per-image packing, TP-replicated
      encoder, graph budgets); **03-tensorfold** for native CUDA kernel strategy (bf16-mma D=64
      attention with cp.async + online softmax) and the host-side merge-block patch packing that makes
      the 2×2 merger a contiguous zero-cost view. Oracle fixture: `gatilin/inkling-2-mini-vision-encoder`
      (public, 422 BF16 tensors, `validation.json`). Do NOT copy TensorFold's three deviations:
      multiplicative norm `v·RN32(2/255)−1` (misses v=127), single-rounded LayerScale, SFU
      `__sincosf`/`ex2.approx` math.
- [x] **1. Conversion.** Done — `vision` component in `tools/convert/inkling2.py`: BF16 verbatim
      (422 tensors byte-exact, Q8 decision stays open, Issue question 2), q/k/v/out never fused,
      stored config whitelisted to the engine's 13-member contract (`mlp_ratio` integer,
      `projector_bias=false` only), `processor_config.json` stored verbatim as a component
      resource; the synthetic generator emits a 16-head×64 tiny tower with a reload check.
      Verify: 120-pass `tests/convert` suite; loading on the synthetic route is a milestone-7 item.
- [ ] **2. Artifact + config.** Config half done: `parse_vision_config` reads the 13-member
      contract (16 heads of 64 pinned, θ default 10000, `text_hidden_size` cross-check) and
      `parse_config` fills `Config::vision` with `--vision` (cpu suite green). Still open: the
      synthetic artifact carries the component end-to-end (`NINFER_TEST_INKLING2_SYNTH_ARTIFACT`,
      milestone 7) and the Engine guard in `validate_options` drops at M8.
- [ ] **3. Tower math (the dominant cost).** New forward in `src/models/inkling2/` (family-separation
      rule: no model code shared with `qwen3_5`): patchify Linear(1200→1024) on 40×40 merged tiles;
      CLS = class_embedding + cls_position_embedding; bilinear posemb interpolation over the 32²
      table; axial 2-D RoPE (shared H/W freqs); pre-LN blocks, attention with biases, bidirectional,
      packed per image (cu_seqlens); LayerScale ls_1/ls_2; exact-GELU MLP; merger 2×2 merge →
      proj_in → GELU → proj_out. Qualify every float Op against the naive oracle per
      `docs/maintainer/op-development.md`; exact oracle for patchify/merge/interpolation indices.
- [ ] **4. Loading + resources.** `load.cpp` / weights for the tower on one rank
      (`vision_rank`, `--vision-device`); resources `vision_items` / `vision_patches`
      ([src/runtime/contract/resources.h](src/runtime/contract/resources.h)); VRAM accounting at 1
      and 16 lanes (Issue: context cost must be measured).
- [ ] **5. Frontend + Program.** Image placeholder splicing: template renders
      `<|content_image|><|unused_200054|><|end_message|>`, expand to per-image merged-token count,
      splice tower embeddings into prefill (VisionPrefill-session pattern of `qwen3_5` as a *pattern
      reference only*); `--max-vision-tokens` cap; CUDA Graph capture interaction.
- [ ] **6. Serving + refusal removal.** Lift refusals in
      [config.cpp:221](src/models/inkling2/config.cpp) and [instance.cpp:63](src/models/inkling2/instance.cpp);
      OpenAI + Anthropic image parts on this model; `/v1/messages/count_tokens` image expansion
      parity; `--max-vision-tokens` > 4096 refused at startup by name (D7); interaction tests:
      `--spec mtp/dflash2/auto`, LoopCD, thinking budgets, tools, both `--vision-device` placements;
      schema tests updated with the docs in the same change.
- [ ] **7. Docs + packaging.** README (drop the "text only: `--vision` is refused" sentence, model
      row), `docs/serving.md`, `docs/capy-flash/serving.md`, launcher flag, `install.sh`
      (`--components text,mtp,dflash2,vision`), the released artifact, model card; the scope table in
      `docs/maintainer/inkling2-model.md` moves Vision from "Not supported" to Supported, refusal text
      removed (no fallback branches left behind).
- [ ] **8. Verification.** Tower parity vs upstream `Inkling2VisionModel` on real image shapes;
      end-to-end greedy image answers vs upstream Transformers on representative screenshots (issue
      requirement; the real checkpoint is now at `/data/models/inkling-2-mini-weights`, so this gate
      is runnable in the GPU window — reconvert first, the recovered artifact's vision component is
      stale);
      text-only path **bit-identical** with Vision off **and** enabled (exact comparison + greedy gate
      `tools/tp2/gate.sh`); production-path run at the accepted maximum (2560×2560, 16,385 attention
      rows); no-GPU tests registered in `tests/cmake/TestLabels.cmake` (`cpu` label); measured vision
      prefill + context capacity.

## Open questions (mirror of the Issue; decide before/while building)

1. Product direction confirmed by the maintainer (file the Issue first!).
2. Tower storage: BF16 verbatim vs Q8; tower in the released artifact vs separate/add-on.
3. Video stays refused? `temporal_patch_size: 2` handling for single images.
4. Exclusions: any of spec decode / prefix reuse / concurrency with images refused initially?
5. In-tree reuse: **resolved by the in-tree map** — the whole architecture-neutral prefill spine
   (`VisionPrefillPlan`/`VisionUseSpan`, per-item lazy encode + handoff + TP2 copy, `ops::scatter`
   splice, `PrefillWork` accounting, `max_vision_tokens`/`vision_device` plumbing) lives inside
   `src/models/qwen3_5/` with nothing model-level shared across families. Open: lift that spine to a
   shared layer vs duplicate it into `src/models/inkling2/` (Issue question 6). Mechanism reuse that
   does survive either way: bilinear 4-tap posemb gather (`ops::vision_pos_embed_add`, host weights,
   same as upstream Inkling's `mode="bilinear"`), 2-D RoPE (new D=64 registration + axial freqs),
   `packed_softmax_attention` (new D=64 / 1/√64 registration, segments `1 + 4·h·w` with CLS),
   affine `layer_norm` (eps is a parameter), `gelu(Exact)`, `linear` with the bias fused in the FP32
   accumulator (`add_bias` only where the oracle rounds before the add), merge-by-patch-order
   + zero-copy `[4·hidden, V]` view into the adapter MLP. New math: a LayerScale op
   (`x += ls ⊙ y`, none exists), CLS prepend/drop in the control, no-bias patch-Linear (1200→1024)
   and adapter (4096→4096→2304), and Linear geometry registrations for all tower shapes at the
   chosen stored qtype. Host-side patchify builder mirrors `frontend/processor.cpp` (patches are
   built on the host; the tower patch-embed is a plain Linear).
