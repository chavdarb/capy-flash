---
last_mapped_commit: ea332f8443e0bf64430860b51492d29686ccd9ab
last_mapped_at: 2026-12-25
---
# Codebase Structure

**Analysis Date:** 2026-12-25

## Directory Layout

```text
capy-flash/
├── include/ninfer/         # Public in-tree Engine API and semantic Op contract headers
├── src/                    # C++/CUDA engine, model families, runtime, artifact, ops, product, serve
│   ├── core/               # Device primitives, tensors/weights, arenas, layouts, KV storage, graphs, tp2
│   ├── artifact/           # `.ninfer` v3 framing, reader, binder, materializer, layouts, formats
│   ├── text/               # Tokenizers, Jinja, grammars, JSON schema, UTF-8/Unicode
│   ├── media/              # FFmpeg media decode from owned bytes
│   ├── ops/                # Semantic Op wrappers, launchers, kernels, shared CuTe/CUDA utilities
│   ├── runtime/            # Public Engine internals, contracts, scheduler, resource policy
│   ├── models/             # Model families + shared context/lanes/frontend/vision support
│   ├── product/            # Prompt input, media acquisition, logging, shared options
│   └── serve/              # HTTP Gateway, OpenAI/Anthropic adapters, request/stream handling
├── apps/                   # C++ executables: ninfer, ninfer-serve, ninfer-perplexity
├── app/                    # Python desktop app (stdlib only) and browser UI
├── tools/                  # Conversion, artifact tooling, references, tuning, release launchers, ratchets
├── tests/                  # C++ and Python tests registered with CTest/pytest
├── bench/                  # Op/model/context-cost benchmarks and end-to-end agentic A/B harness
├── eval/                   # Capability evaluation coordinator (EvalScope/mock backends)
├── docs/                   # User guides, serving docs, maintainer authorities, reports
├── examples/               # CLI request examples, serving unit/llama-swap examples
├── model-cards/            # Published artifact provenance cards and checksums
├── cmake/                  # Dependency discovery and shared target/link helpers
├── docker/                 # Release container helper file
├── third_party/            # Bundled headers/libraries (httplib, json, spdlog, utf8proc, xgrammar, etc.)
├── .github/                # Issue/PR templates and lint workflow
├── .planning/              # GSD planning/codebase documents
├── CMakeLists.txt          # Top-level options, CUDA arch check, subdirectories
├── CMakePresets.json       # `release` and `dev` configure presets
├── AGENTS.md               # Repository engineering rules and navigation table
├── CONTRIBUTING.md         # Contribution and quality rules
├── README.md               # Product overview, model table, quick start, benchmarks
├── install.sh              # User installer for engine release and model artifacts
└── Dockerfile              # Build/runtime container image
```

## Directory Purposes

**`include/ninfer/`:**
- Purpose: Public in-tree API and semantic Op contracts.
- Contains: `engine.h` (opaque Engine, `PreparedPrompt`, `GenerationHandle`), `types.h` (owning host values/options/results), `output_constraint.h`, and `ops/*.h` contract headers including `ops/tp2/*.h`.
- Key files: `include/ninfer/engine.h`, `include/ninfer/types.h`, `include/ninfer/ops/linear.h`, `include/ninfer/ops/softmax_attention.h`, `include/ninfer/ops/tp2/linear.h`.

**`src/core/`:**
- Purpose: Model-independent physical primitives and raw transfers.
- Contains: `device.*`, `arena.*`, `elastic_arena.*`, `tensor.*`, `weight.h`, `weight_view.*`, `layout.*`, `paged_kv_cache.*`, `paged_kv_storage.h`, `cyclic_kv_cache.*`, `host_kv_arena.*`, `disk_kv_cache.*`, `decode_graph.*`, `host_worker_pool.*`, `expert_cache*`, `host_sampler.*`, `suffix_drafter.*`, `uva_copy.*`, `tp2/`.
- Key files: `src/core/device.h`, `src/core/tensor.h`, `src/core/weight_view.h`, `src/core/paged_kv_cache.h`.

**`src/artifact/`:**
- Purpose: Generic `.ninfer` v3 container and materialization.
- Contains: `framing.h`, `schema.*`, `reader.*`, `binder.*`, `materializer.*`, `formats.*`, `layouts.*`, `slices.*`, `views.*`, `host_residency.*`, `shard_projection.*`, `file_io.*`.
- Key files: `src/artifact/reader.h`, `src/artifact/binder.h`, `src/artifact/materializer.h`, `src/artifact/layouts.h`.

**`src/ops/`:**
- Purpose: Semantic Op implementations with one explicit source manifest per family/format/shape group.
- Contains: `wrapper/` (Op entry points), `launcher/` (host launchers), `kernel/` (shared/simple CUDA kernels), `common/` (MMA/memory/peer/moe utilities), and semantic directories (`linear/`, `linear_add/`, `linear_swiglu/`, `softmax_attention/`, `moe_*`, `kv_cache/`, `glimmer/`, `dsa/`, `attn_input_proj/`, etc.).
- Key files: `src/ops/weight_input.cpp`, `src/ops/CMakeLists.txt`, `src/ops/basic_sources.cmake`, `src/ops/kernel/`, `src/ops/common/`.

**`src/runtime/`:**
- Purpose: Public Engine implementation and family-independent contracts/policy.
- Contains: `contract/` (`execution.h`, `prepared_context.h`, `program_handles.h`, `program_values.h`, `request.h`, `resources.h`, `row_constraint.h`, `sampling.*`, `timing.h`), `engine/` (`engine.cpp`, `engine_core.h`, `engine_family.h`, `family_engine.h`, `causal_score_core.h`, `scheduler.h`, `request_record.h`, `model_startup.*`, `context_cache/`).
- Key files: `src/runtime/engine/engine.cpp`, `src/runtime/engine/engine_core.h`, `src/runtime/engine/scheduler.h`, `src/runtime/engine/context_cache/resource_manager.h`.

**`src/models/`:**
- Purpose: Model families and shared model-support rules.
- Contains: `families.{h,cpp}`, `registry.{h,cpp}`, `output_constraint.*`, `load_options.h`; family directories `qwen3_5/`, `inkling2/`, `mistral5/`, `glimmer/`; shared `context/`, `lanes/`, `frontend/`, `vision/`.
- Key files: `src/models/families.cpp`, `src/models/CMakeLists.txt`, `src/models/qwen3_5/instance.cpp`, `src/models/context/context_store.h`, `src/models/lanes/program.h`, `src/models/frontend/chat_frontend.h`.

**Model family subdirectories (`src/models/<family>/`):**
- Purpose: Explicit implementation for one architecture.
- Contains (typical): `config.{h,cpp}`, `weights.h`, `chat_format.h`, `load/`, `load.cpp`, `model.{h,cpp}`, `execution/` (`parameters.*`, `forward.*`, `tp.*`, `vision.*`, drafts), `state/` (KV pages/rings/tails/replay), `program/` (ProgramImpl, planning, decode/graphs/speculative/tp2), `frontend/` (tokenizer, processor, prompt layout, output parser/turn, chat template), `instance.{h,cpp}`, `sources.cmake`.
- Key files: `src/models/qwen3_5/program/`, `src/models/inkling2/draft/`, `src/models/mistral5/program/planning/`, `src/models/glimmer/program/speculative/`.

**`src/models/context/`:**
- Purpose: Shared paged-KV context store used by Qwen3.5 and Mistral 5.
- Contains: `context_store.{h,cpp}`, `program.{h,cpp}`, `planning/` (request plans, pressure, checkpoint recovery), `storage/` (KV/StateImage/Host/disk stores, prefix identity), `transactions/` (materialization, capture, commit, sequence start), `decode_graphs.*`, `grammar_masks.*`, `sequence_state.h`.
- Key files: `src/models/context/context_store.h`, `src/models/context/planning/pressure_planner.h`, `src/models/context/storage/kv_store.h`.

**`src/models/lanes/`:**
- Purpose: Program contract, instance/options helpers for device-only lane families.
- Contains: `program.h`, `program_impl.h`, `instance.h`, `options.{h,cpp}`, `no_shared_prefixes.h`, `root_pressure.h`, `state_images.h`, `logit_columns.*`.
- Key files: `src/models/lanes/program.h`, `src/models/lanes/instance.h`.

**`src/models/frontend/` and `src/models/vision/`:**
- Purpose: Shared chat/output frontend and media/vision preparation.
- Contains: `chat_context.*`, `chat_frontend*`, `output_session*`, `stop_strings.*`, `generation_config.*`, `published_output.h`, `turn_output.h`; vision `media_cache.*`, `media_preparation.*`, `prefill_plan.*`, `prefill_session.*`, `image_resize.*`, `sha256.*`, `weight_stream.*`.
- Key files: `src/models/frontend/chat_frontend_impl.h`, `src/models/frontend/output_session.h`, `src/models/vision/prefill_session.h`.

**`src/text/`:**
- Purpose: Tokenization, templates, grammars, structured output text handling.
- Contains: `bpe.*`, `o200k_tokenizer.*`, `jinja.*`, `grammar.*`, `json_schema.*`, `schema_composition.*`, `json_input.*`, `word_split.*`, `utf8_stream.*`, `unicode.*`, `script_mask.*`, `constraint_limits.*`.
- Key files: `src/text/o200k_tokenizer.h`, `src/text/grammar.h`, `src/text/jinja.h`.

**`src/media/`:**
- Purpose: Decode already-owned media bytes.
- Contains: `decode/decode.{h,cpp}`.
- Key files: `src/media/decode/decode.h`.

**`src/product/`:**
- Purpose: Product-side shared support libraries.
- Contains: `prompt_input/`, `media_acquire/`, `logging/`, `engine_options.h`, `speculative_options.h`, `tensor_parallel_options.h`, `vision_options.h`.
- Key files: `src/product/prompt_input/prompt_input.h`, `src/product/media_acquire/acquire.h`, `src/product/logging/logging.h`.

**`src/serve/`:**
- Purpose: HTTP serving protocol adapters and service layer.
- Contains: `request.h`, `translate.*`, `generation_service.*`, `http_server.*`, `http_transport.*`, `openai_common.*`, `openai_chat*`, `openai_responses*`, `anthropic_messages*`, `request_validation.*`, `serve_options.*`, `serve_profiles.*`, `operational_log.*`, telemetry, live stats, request logs, reasoning retry, prompt overlap.
- Key files: `src/serve/http_server.cpp`, `src/serve/generation_service.cpp`, `src/serve/request.h`, `src/serve/serve_options.h`.

**`apps/`:**
- Purpose: Product C++ executables.
- Contains: `cli/` (`main.cpp`, `options.*`), `serve/main.cpp`, `perplexity/` (`main.cpp`, `corpus.*`, `evaluation.*`, `options.*`).
- Key files: `apps/cli/main.cpp`, `apps/serve/main.cpp`, `apps/perplexity/main.cpp`.

**`app/`:**
- Purpose: Python desktop app and browser UI; starts release launchers, does not embed engine.
- Contains: `capy_app/` (`__main__.py`, `engine.py`, `installer.py`, `downloads.py`, `catalog.py`, `machine.py`, `server.py`, `store.py`, `tuning.py`, etc.), `web/` (HTML/CSS/JS), `launch/capy-app`, `tests/` (Python fake-backend tests).
- Key files: `app/capy_app/__main__.py`, `app/capy_app/engine.py`, `app/launch/capy-app`.

**`tools/`:**
- Purpose: Offline tooling independent of CMake (Python 3.11+), plus release launchers and validator probes.
- Contains: `convert/` (recipes/sources/quantization/pipeline), `artifact/` (Python reader/writer/inspector), `capy_flash/` (synthetic artifacts, vision/MTP tools), `ref_q4/`, `ref_ink/`, `ref_gl/`, `ref_m5/` (reference validators), `golden/`, `tp2/`, `smoke/`, `release/`, `inkling2_tune/`, `chat_templates/`, `ratchets/`, `check_docs.py`, `check_ratchets.py`.
- Key files: `tools/convert/__main__.py`, `tools/artifact/writer.py`, `tools/release/README-release.md`, `tools/README.md`.

**`tests/`:**
- Purpose: Retained behavioral, oracle, protocol, and interoperability tests.
- Contains: `artifact/`, `convert/`, `models/{qwen3_5,inkling2,mistral5,glimmer,frontend,lanes,vision}/`, `ops/`, `text/`, root C++ tests, `cmake/` registration helpers, `fixtures/`.
- Key files: `tests/CMakeLists.txt`, `tests/cmake/NinferTests.cmake`, `tests/models/qwen3_5/tests.cmake`, `tests/ops/tests.cmake`.

**`bench/`:**
- Purpose: Op, model/Engine, context-cost and agentic A/B benchmarks.
- Contains: `ops/`, `inference/` (`ninfer_bench`), `context_cost/`, `models/qwen3_5/`, `capy_flash/`, `agentic_ab/`, `common/`, `fixtures/`, `cmake/`.
- Key files: `bench/README.md`, `bench/inference/ninfer_bench.cpp`, `bench/CMakeLists.txt`.

**`eval/`:**
- Purpose: Repository-local capability evaluation coordinator.
- Contains: `ninfer_eval/`, `configs/`, `corpora/`, `tests/`, `requirements.txt`.
- Key files: `eval/README.md`, `eval/configs/capability-suite.yaml`.

**`docs/`:**
- Purpose: Product and maintainer documentation.
- Contains: user guides (`serving/`, `cli.md`, `serving.md`, `weight-conversion.md`, `perplexity.md`), maintainer authorities (`maintainer/engine-architecture.md`, `adding-a-model.md`, `op-development.md`, model/feature refs), reports (`reports/`), capy-flash notes (`capy-flash/`), logo.
- Key files: `docs/README.md`, `docs/maintainer/engine-architecture.md`, `docs/maintainer/adding-a-model.md`.

**`examples/`:**
- Purpose: Committed CLI inputs and serving deployment samples.
- Contains: `cli/` (messages JSON, media, manifest, README), `serving/` (`capy-flash.service`, `llama-swap.yaml`).

**`model-cards/`:**
- Purpose: Official artifact provenance data.
- Contains: `Qwen3.8-27B-QUASAR-QAT-nvfp4-NInfer/` (`README.md`, `artifact-manifest.json`, `SHA256SUMS`, `quasar_recipe.py`).

**`cmake/`, `third_party/`, `docker/`, `.github/`:**
- Purpose: Build dependency discovery/link helpers (`cmake/Dependencies.cmake`, `cmake/NinferTargets.cmake`), bundled libraries, release Dockerfile, CI lint workflow and issue/PR templates.

## Key File Locations

**Entry Points:**
- `apps/cli/main.cpp`: `ninfer` one-request CLI.
- `apps/serve/main.cpp`: `ninfer-serve` HTTP server process.
- `apps/perplexity/main.cpp`: `ninfer-perplexity` offline scoring.
- `tools/golden/tp1_golden.cpp`: public-Engine golden runner target.
- `app/capy_app/__main__.py`: Python desktop app entry, wrapped by `app/launch/capy-app`.
- `tools/convert/__main__.py`: artifact conversion CLI.

**Configuration:**
- `CMakeLists.txt`: CUDA arch (`sm_120a`) validation, build options, subdirectories.
- `CMakePresets.json`: `release` and `dev` presets.
- `src/CMakeLists.txt`: component subdirectories and `ninfer_shared` test/benchmark library.
- `src/models/CMakeLists.txt`: `NINFER_MODEL_FAMILIES` list and per-family manifests.
- `src/ops/CMakeLists.txt`: `ninfer_ops`/`ninfer_nvfp4_non_rdc` targets and Op source manifests.
- `src/serve/serve_options.{h,cpp}`, `src/serve/serve_profiles.cpp`: server flags/profiles.
- `src/product/engine_options.h`: shared Engine option structs.
- `.clang-format`, `.clangd`, `ruff.toml`, `_typos.toml`, `.pre-commit-config.yaml`: formatting/linting/tooling config.
- `Dockerfile`, `docker/Dockerfile.release`, `install.sh`: packaging/install.

**Core Logic:**
- `include/ninfer/engine.h`, `src/runtime/engine/engine.cpp`: public facade.
- `src/runtime/engine/engine_core.h`, `scheduler.h`, `context_cache/resource_manager.h`: request control plane.
- `src/runtime/engine/engine_family.h`, `family_engine.h`: family interface/common implementation.
- `src/models/families.cpp`: family table.
- `src/models/<family>/instance.cpp`: family startup/load/Program construction.
- `src/models/context/context_store.h`: shared paged-KV context store.
- `src/models/lanes/program.h`: shared lane Program contract.
- `src/artifact/reader.h`, `binder.h`, `materializer.h`: artifact loading.
- `src/ops/wrapper/`, `src/ops/launcher/`, `src/ops/kernel/`: Op implementation layers.
- `src/serve/http_server.cpp`, `generation_service.cpp`: serving gateway.

**Testing:**
- `tests/CMakeLists.txt`: includes all test manifests and GPU memory lock setup.
- `tests/cmake/NinferTests.cmake`: `ninfer_add_test`/`ninfer_add_op_test` helpers.
- `tests/cmake/TestLabels.cmake`: CPU-only label list.
- `tests/ops/op_check.h`, `op_tester.h`, `quantized_weight.h`: shared Op test mechanics/fixtures.
- `tests/models/<family>/tests.cmake`: family model tests.
- `bench/CMakeLists.txt`: benchmark registrations.

## Naming Conventions

**Files:**
- C++ source/headers use `snake_case`: `context_store.h`, `resource_manager.h`, `decode_graphs.cpp`.
- Public headers retain API names: `engine.h`, `types.h`; Op contracts are `<op>.h` under `include/ninfer/ops/`.
- CMake manifests are `CMakeLists.txt` or `sources.cmake`/`*_sources.cmake`.
- Python modules/packages use `snake_case`: `capy_app/`, `tools/convert/qwen4_exp.py`, `test_*.py`.
- Documentation is `kebab-case.md` or lowercase named references: `engine-architecture.md`, `tensor-formats.md`.

**C++ namespaces:**
- Top-level `ninfer` with focused sub-namespaces: `ninfer::runtime`, `ninfer::artifact`, `ninfer::models`, `ninfer::models::qwen3_5`, `ninfer::models::context`, `ninfer::models::lanes`, `ninfer::models::frontend`, `ninfer::models::vision`, `ninfer::ops`, `ninfer::serve`, `ninfer::product`, `ninfer::perplexity`.
- Headers use `#pragma once`; namespace closings carry comments such as `} // namespace ninfer::ops`.

**Types and functions:**
- Types/classes use `PascalCase`: `EngineCore`, `ResourceManager`, `ContextStore`, `ChatFrontend`, `HttpServer`.
- Functions/members use `snake_case`: `construct_model`, `start_engine`, `plan_layout`, `make_program`, `prepare_tokens`.
- Constants use `kPascalCase`: `kMaximumEngineConcurrency`, `kPrefixIdentityTag`.
- Contract/traits concepts use descriptive structs and concepts: `ModelContract`, `ProgramContract`, `FamilyTraits`, `ChatDialect`.

**Tests/targets:**
- CTest executables generally `ninfer_<area>_<subject>_test`: `ninfer_sampling_test`, `ninfer_glimmer_loading_tp1_test`, `ninfer_softmax_attention_nvfp4_test`.
- Op tests are `tests/ops/test_<op>.cpp`; Python tests are `tests/<area>/test_<subject>.py`.
- Benchmark targets are `ninfer_<op>_bench` plus `ninfer_bench`.

## Where to Add New Code

**New model family:**
- Primary code: new directory `src/models/<family>/` with `config.*`, `weights.h`, `load/`, `model.*`, `execution/`, `state/`, `program/`, `frontend/`, `instance.*`, `chat_format.h`, `sources.cmake`.
- Registration: add row to `src/models/families.cpp`, name to `NINFER_MODEL_FAMILIES` in `src/models/CMakeLists.txt`, test manifest include in `tests/CMakeLists.txt`, CPU label entries in `tests/cmake/TestLabels.cmake`, converter branch in `tools/convert/__main__.py`, recipe/docs in `tools/convert/official_recipes.py` and `docs/weight-conversion.md`.
- Follow the full checklist in `docs/maintainer/adding-a-model.md`.

**New feature in an existing family:**
- Math/execution: `src/models/<family>/execution/`.
- State/packed layout: `src/models/<family>/state/`.
- Program flow/graphs/planning: `src/models/<family>/program/`.
- Prompt/tokenizer/output parsing: `src/models/<family>/frontend/`.
- Shared rule needed by multiple families: `src/models/{context,lanes,frontend,vision}/` only when identical.

**New Op:**
- Contract: `include/ninfer/ops/<op>.h` (or `include/ninfer/ops/tp2/<op>.h`).
- Host entry/validation: `src/ops/wrapper/<op>.cpp`.
- Launcher/kernels: `src/ops/launcher/<op>.cu` and `src/ops/kernel/<op>.cuh` (or a semantic directory `src/ops/<op>/` with `sources.cmake` for multi-format/shape families).
- Registration: include the source manifest in `src/ops/CMakeLists.txt` or `src/ops/basic_sources.cmake`.
- Tests/benchmarks: `tests/ops/test_<op>.cpp` registered in `tests/ops/tests.cmake`; `bench/ops/<op>_bench.cu` registered in `bench/ops/benchmarks.cmake`.

**New serving endpoint or protocol behavior:**
- Product layer: `src/serve/` adapter files (`<protocol>_request.cpp`, `<protocol>_response.cpp`, `<protocol>_http.cpp`) implementing/using `GenerationEndpoint` in `http_server.h`.
- Route registration: `src/serve/http_server.cpp`.
- Wire-independent request: `src/serve/request.h`; translation to public input: `src/serve/translate.*`.
- Schema/docs/tests: `docs/serving/`, `tests/cmake/ProductTests.cmake`, and protocol schema tests.

**New artifact format/layout feature:**
- Framing/schema: `src/artifact/schema.*`, `framing.h`.
- Reader/binder/materializer behavior: `src/artifact/{reader,binder,materializer,formats,layouts,slices,views}.*`.
- Python writer mirrors: `tools/artifact/{schema,formats,layouts,reader,writer}.py`.
- Contracts/tests: `docs/maintainer/artifact-container.md`, `tests/artifact/`.

**New shared utility:**
- Physical/GPU primitive: `src/core/`.
- Text/grammar/tokenizer helper: `src/text/`.
- Product input/logging/media acquisition: `src/product/`.
- Avoid adding generic execution abstractions without an explicit ownership boundary.

**New C++ test:**
- Location: matching area `tests/artifact/`, `tests/ops/`, `tests/models/<family>/`, `tests/text/`, or root for runtime/product.
- Register in the area's `tests.cmake` (included from `tests/CMakeLists.txt`); mark CPU-only tests in `tests/cmake/TestLabels.cmake`; use `ninfer_link_engine` via `ninfer_add_test`.

**New Python tool or conversion recipe:**
- Location: `tools/convert/` (recipes/sources/quantization), `tools/artifact/` (container I/O), `tools/ref_<x>/` (reference validation), `tools/<task>/`.
- Entry points: `tools/convert/__main__.py`, `tools/README.md` task index; tests under `tests/convert/` or `tests/artifact/`.

## Special Directories

**`build/`:**
- Purpose: CMake build tree from `CMakePresets.json` (`release`/`dev`).
- Generated: Yes.
- Committed: No (ignored in `.gitignore`).

**`third_party/`:**
- Purpose: Bundled/vendored dependency headers and sources (`cpp-httplib`, `nlohmann`, `spdlog`, `utf8proc`, `xgrammar`, `llama-jinja`, `ggml-iq`).
- Generated: No.
- Committed: Yes.

**`.planning/`:**
- Purpose: GSD planning artifacts and generated codebase maps (`codebase/*.md`).
- Generated: Yes (by GSD commands).
- Committed: Repository-dependent; not listed in `.gitignore`.

**`tools/ratchets/`:**
- Purpose: Allowlists for increments of phased-out patterns (`getenv`, direct includes, comments, stderr).
- Generated: No.
- Committed: Yes; checked by `tools/check_ratchets.py` and pre-commit.

**`.github/`:**
- Purpose: Issue/PR templates and `lint.yml` CI workflow.
- Generated: No.
- Committed: Yes.

**`model-cards/`:**
- Purpose: Provenance/checksum/recipe records for published artifacts.
- Generated: No.
- Committed: Yes.

**`app/web/`:**
- Purpose: Static browser UI assets served by the Python app.
- Generated: No.
- Committed: Yes.

---

*Structure analysis: 2026-12-25*
