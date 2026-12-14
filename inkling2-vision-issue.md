# Issue draft — Inkling 2 Mini: support the checkpoint's own Vision tower (`inkling2_vision`)

(Locally drafted, not filed. Labels suggestion: enhancement, multimodal, inkling2.)

## Problem and use case

Inkling 2 Mini is the only model capy-flash serves that refuses images. The upstream
checkpoint (`thinkingmachines/Inkling-2-Mini`, Apache-2.0) is natively multimodal: its model card
says "images are encoded via a vision transformer … processed jointly by the decoder", the repo is
tagged `image-text-to-text`, and the card describes intended use by "developers building AI-powered
applications, including agentic and tool-use systems, coding assistants".

This is exactly capy-flash's stated purpose — an engine "built for agents", served to Claude Code,
Codex CLI and OpenCode. The concrete use case is agentic web development: a coding agent iterating
on what it built needs to *look* at the rendered page — screenshots of its own work, design
mockups, reported bug screenshots — and right now the fastest small model on the product is the one
that cannot take them. The other three models (the two 27B editions, Flash-Next via the Vision
artifact, Qwen4-35B-A3B) already serve images through the same Engine, flags, media pipeline and
protocol parts; Inkling 2 Mini is the only remaining per-model refusal. The contribution therefore
completes an existing product contract for the fourth model rather than opening a new product
surface, with one exception the Issue should decide honestly: `inkling2_vision` is a *third* vision
architecture and becomes a third model-owned Vision implementation.

## Evidence: what the checkpoint actually carries

Measured from `config.json`, the safetensors header and the chat template at the current `main`:

- `vision_config`, `model_type: inkling2_vision`:
  - PE-Lang-style ViT backbone (per `transformers/models/inkling2/modeling_inkling2.py`,
    `Inkling2VisionModel`): 23 layers, hidden 1024, 16 heads, mlp_ratio 4, exact GELU MLP
    (`c_fc 4096 → c_proj`), LayerNorm + per-layer LayerScale (`ls_1`, `ls_2`), attention with
    q/k/v/out biases, bidirectional, packed per image (`cu_seqlens`).
  - Embeddings: patchify is `Linear(3·20² → 1024, no bias)` applied per 20 px sub-patch of each
    40×40 merged tile (`pixel_values (N, 40, 40, 3)`, Qwen-style `image_grid_thw` metadata);
    per-image CLS = `class_embedding + cls_position_embedding`; an absolute 2D position table
    (`posemb_grid_size: 32`, 32²=1024 rows) interpolated **bilinearly** per image
    (`get_vision_interpolation_indices_and_weights`), plus **axial 2-D RoPE** on the attention
    (`Inkling2VisionRotaryEmbedding`, same freqs for H and W, `get_vision_position_ids`).
  - Adapter into the text space: 2×2 merge → `proj_in [4096, 4096]` → GELU →
    `proj_out [2304, 4096]` (`projector_bias: false`); text hidden 2304; pooled per-image output.
  - `temporal_patch_size: 2` exists in the config, but the shipped `processor_config.json` is
    image-only (`Inkling2ImageProcessor`, mean/std 0.5, patch-merge tile 40×40 per text token);
    the card supports images from 40 px to 4096 px per dimension.
- Weights: `model.visual.*`, 422 tensors, **318.3 M parameters, BF16, not quantized in the
  checkpoint** (the NVFP4 modelopt quantization covers the text experts only). ~0.64 GB BF16.
- Tokenizer and template are already wired for images: `image_token` is `<|unused_200054|>`,
  `<|content_image|>` is a registered special token, and `chat_template.jinja` renders an image
  part as `<|content_image|><|unused_200054|><|end_message|>` — the block-style layout the Inkling
  frontend already implements for text. One text token covers a 40×40 px tile, so a 4096 px
  screenshot is ~10,300 visual tokens: what `--max-vision-tokens` is for.

No training or adapter work is involved: the tower is an exact import, like every other component.

## Current behavior and the limitation

- `--vision` is stopped at Engine startup by `validate_options`
  (`src/models/inkling2/instance.cpp`); the config layer now parses the `vision` component and
  refuses `--vision` on an artifact without one (reconversion message). README ("Inkling 2 Mini is text
  only: `--vision` is refused at startup") and the scope table in
  `docs/maintainer/inkling2-model.md`.
- `models/registry.h` `registered_vision` knows only `qwen3_5_vision` and `qwen4_exp_vision`; the
  converter's `inkling2_mini` recipe (`tools/convert/inkling2_recipes.py`) assigns only
  `text`, `mtp`, `dflash2`.
- The serving path itself is model-agnostic and already exists: `--vision`, `--vision-device`,
  `--max-vision-tokens` (`src/product/vision_options.h`), the media decode/acquire pipeline
  (`src/media`, `src/product/media_acquire`, `src/product/prompt_input`), the OpenAI and Anthropic
  image content parts, and the Qwen vision prefill pattern
  (`src/models/qwen3_5/execution/vision.cpp`, `program/vision_prefill.h`).

Why this is still a product change, not just a flag removal: by AGENTS.md the current contract is
text-only for this family, the Inkling family intentionally shares no model code with `qwen3_5`
(the tower must be implemented inside the family against a different mathematical architecture),
and the released artifact, install path and scope table all change.

## Desired semantics (proposed scope)

- Images (JPEG/PNG/WebP through the existing media route) on both the OpenAI and Anthropic message
  parts, at `--tp 1` and `--tp 2`; the tower whole on one rank via the existing `--vision-device`.
- A vision component in the `inkling2_mini` conversion recipe, with the upstream
  `Inkling2ImageProcessor` semantics (rescale/normalize 0.5, native patch 20, merge 2, posemb
  interpolation) reproduced exactly from the Transformers reference.
- Works alongside the existing Inkling features unless explicitly narrowed: `--spec mtp/dflash2/auto`,
  prefix reuse at `--max-concurrency 1`, LoopCD, thinking budget, tool calls. (The prefill feeds the
  active drafter the target features of the prompt, image positions included; drafter state/position
  handling with images is a release gate, M10, not an assumption.)
- **Not proposed:** video (despite `temporal_patch_size: 2`), CausalScoring/perplexity on image
  inputs, more than `--max-vision-tokens` per item, retraining or requantizing the tower.

## What the project would acquire (ownership model)

- A third Vision tower implementation under `src/models/inkling2/` (patchify, posemb-grid
  interpolation, layerscale attention, merge + MLP projector) with its Ops, qualified per
  `docs/maintainer/op-development.md`; the family keeps the model-code-separation rule.
- Artifact/converter contract: `inkling2_vision` component naming (`registered_vision` or the
  family's equivalent resolution), processor configs stored with the artifact.
- A regenerated released artifact with the tower, the `install.sh --model inkling2-mini` download,
  the launcher, the README row and the serving docs.
- Tests: the existing Inkling schema and integration routes extended to image requests;
  `NINFER_TEST_INKLING2_SYNTH_ARTIFACT` gains a vision component.
- A reuse decision on the Vision **prefill spine**: `qwen3_5`'s session/use-span/handoff/scatter
  mechanism (`program/vision_prefill.h`, `program/vision_control.cpp`, the `ops::scatter` splice) is
  architecture-neutral but model-family-owned; the family-separation rule means either lifting it to
  a shared layer or duplicating it in the Inkling family — Issue question 6. Mechanism that survives
  either choice: bilinear posemb gather, 2-D RoPE (new D=64 geometry), packed bidirectional
  attention (new D=64 registration), LayerNorm/GELU/Linear+bias, merge-by-patch-order adapter pattern.
  Genuinely new Ops: LayerScale, and the CLS-token row in the control geometry.

## Cost

- VRAM: ~0.64 GB (BF16) or ~0.32 GB (Q8, if chosen) on one card plus prefill workspace, taken from
  the context pool — the same class of cost as the 0.45 GiB Flash-Next tower and the 27B towers
  ("it takes VRAM from the context"). Needs a measured context-budget figure at `--max-concurrency
  16`, which is an advertised configuration.
- Effort: conversion + loader + tower math and its oracle qualification + frontend splicing +
  Program prefill/graph integration + serving/docs/tests. The tower qualification is the dominant
  cost.

## Verification planned

- Exact oracles for patchify, merge and the posemb interpolation against the upstream processor;
  naive FP32 oracle for every new float Op at real shapes.
- End-to-end parity: images through capy-flash vs the upstream Transformers implementation
  (greedy, short answers) at representative screenshot sizes.
- Text-only behavior stays **bit-identical** (exact comparison against current builds on the
  text-only artifact and the greedy gate), so no GSM8K/MMLU-Pro campaign; a same-precision check is
  only needed if any text-path arithmetic moves.
- Serving schema tests, a synthetic-artifact integration test, and an end-to-end measurement of
  vision prefill and of decode context capacity at 1 and 16 lanes.

## Scope questions for the maintainer

1. Is the direction accepted (product change: Inkling 2 Mini gains images)?
2. Tower storage precision in the artifact: BF16 verbatim, or Q8 like the Qwen recipes? Does the
   released artifact carry the tower by default, or as a separate download / `add_vision.py`-style
   add-on?
3. Is the refusal for video kept and stated, and does `temporal_patch_size: 2` constrain the image
   path (single-frame duplication)?
4. Any interaction you want excluded up front: spec decode with images, prefix reuse of
   image-bearing prompts beyond the current endpoint-only rule, concurrency limits?
5. The implementation belongs inside `src/models/inkling2/` per the family-separation rule —
   confirmed as the ownership model?

## Reproduction / reference

- Checkpoint: `thinkingmachines/Inkling-2-Mini` @ `5703cc2` (config quoted above).
- **Numerical authority for the tower:** `transformers/models/inkling2/` —
  `modeling_inkling2.py` (`Inkling2VisionModel` and the embedding/rope/merger classes),
  `image_processing_inkling2.py`, `processing_inkling2.py`, and the shared helpers
  `vision_utils.get_vision_interpolation_indices_and_weights` / `get_vision_position_ids`. The
  loop backbone module `models/inkling2_loop` reuses this tower via `AutoModel`.
- Production reference ports to consult (all reimplement the same tower, checkpoint-name aligned):
  vLLM `vllm/models/inkling2/nvidia/vision.py` (PR vllm-project/vllm#67325, fused QKV, TP-replicated);
  FreeToken `models/inkling2/vision.py` (FlashML-org/FreeToken#942, "the math follows transformers'
  Inkling2VisionModel, including where it computes in fp32"); TensorFold's native CUDA vision
  (Jürgen Schmied, PR #4441, commit `dc2ca8a1`); a llama.cpp-based C++ encoder in
  alesha-pro/maya-inkling-mini (`tools/vision`, ~1.3 GiB GPU). Tower-only extractions with parity
  harnesses: `gatilin/inkling-2-mini-vision-encoder`, `immanuelpeter/Inkling-2-Mini-Vision`,
  `immanuel-peter/vision-tower-bench`.
- Current refusal: build current `main`, run `capy-serve-inkling2-mini.sh <artifact> --vision`
  → "Inkling 2 is text only: start without --vision".

Contributor intends to implement, AI assistance will be disclosed per CONTRIBUTING.md.
