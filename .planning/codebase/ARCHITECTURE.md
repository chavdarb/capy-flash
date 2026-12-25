---
last_mapped_commit: ea332f8443e0bf64430860b51492d29686ccd9ab
last_mapped_at: 2026-12-25
---
<!-- refreshed: 2026-12-25 -->
# Architecture

**Analysis Date:** 2026-12-25

## System Overview

```text
┌──────────────────────────────────────────────────────────────────────────────┐
│ Product / Gateway  (HTTP server, CLI, perplexity, Python desktop app)         │
│ `apps/serve/`, `apps/cli/`, `apps/perplexity/`, `src/serve/`, `App` `app/`   │
└───────────────────────────────┬──────────────────────────────────────────────┘
                                │ prompt / request / stream
                                ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ Public Engine facade  (opaque C++ API, Generation + CausalScoring purposes)   │
│ `include/ninfer/engine.h`, `src/runtime/engine/engine.cpp`                   │
└───────────────────────────────┬──────────────────────────────────────────────┘
                                │ per-family virtual calls (`runtime::EngineFamily`)
                                ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ Model families  (config, load, Model, Parameters, Frontend, Program, State)  │
│ `src/models/qwen3_5/`, `inkling2/`, `mistral5/`, `glimmer/`                  │
│ shared: `src/models/{context,lanes,frontend,vision}/`                        │
└──────────────┬────────────────────────────────┬──────────────────────────────┘
               │ closed math calls              │ model state / KV / contracts
               ▼                                ▼
┌──────────────────────────────┐   ┌───────────────────────────────────────────┐
│ Ops  (semantic GPU contracts) │   │ Core  (device, arenas, layouts, KV,     │
│ `src/ops/`, `include/ninfer/  │   │ headers, graphs, transfers, tp2)          │
│ ops/`                         │   │ `src/core/`                               │
└──────────────────────────────┘   └───────────────────────────────────────────┘
               ▲                                ▲
┌──────────────┴───────────────┐  ┌─────────────┴─────────────────────────────┐
│ Artifact (`.ninfer` v3)      │  │ Text / Media                              │
│ `src/artifact/`              │  │ `src/text/`, `src/media/`                 │
└──────────────────────────────┘  └───────────────────────────────────────────┘
```

## Component Responsibilities

| Component | Responsibility | File |
|-----------|----------------|------|
| Public Engine | Opaque API for prepare/submit/generate/score, handle lifetime, options queries | `include/ninfer/engine.h`, `include/ninfer/types.h` |
| Engine facade | Normalizes options, creates rank execution contexts, resolves family table, owns family instance | `src/runtime/engine/engine.cpp`, `src/runtime/engine/engine_family.h` |
| Engine worker core | Request lifecycle, scheduler, resource manager, model/budget/output commit ordering | `src/runtime/engine/engine_core.h`, `src/runtime/engine/request_record.h` |
| Scheduling | FIFO, backfill protection, prefill/decode round membership | `src/runtime/engine/scheduler.h`, `src/runtime/engine/admission_policy.*` |
| Resource management | Logical lanes, checkpoint catalog, retention, materialization/capture policy | `src/runtime/engine/context_cache/resource_manager.h`, `materialization_planner.h` |
| Causal scoring | Offline token scoring through the same Engine route | `src/runtime/engine/causal_score_core.h` |
| Runtime contracts | Handles, values, request/execution/resource types shared by every family | `src/runtime/contract/*.h` |
| Family table / startup | Explicit model-family recognition table and shared startup steps | `src/models/families.cpp`, `src/runtime/engine/model_startup.h` |
| Model families | Config, loading, model math, forward, state, Program, frontend per architecture | `src/models/<family>/` |
| Shared context store | Paged KV, StateImages, Host/disk tiers, pressure planning, transactions | `src/models/context/context_store.h`, `planning/`, `storage/`, `transactions/` |
| Shared lane Programs | Program contract and startup for device-only families | `src/models/lanes/program.h`, `program_impl.h` |
| Shared frontend | Chat prompt preparation, Jinja template, output session/stopping | `src/models/frontend/` |
| Shared vision | Media preparation, cache, prefill plan/session, tower helpers | `src/models/vision/` |
| Ops | Closed semantic CUDA computations behind explicit contracts | `include/ninfer/ops/`, `src/ops/` |
| Core | Device contexts, tensors/weights/views, arenas, layouts, physical KV, graphs, transfers, tp2 | `src/core/` |
| Artifact | `.ninfer` framing, reader, binder, materializer, sharding, layouts, formats | `src/artifact/` |
| Text | BPE/o200k tokenizers, Jinja, grammars, JSON schema, UTF-8 streaming | `src/text/` |
| Media | FFmpeg-backed decode from owned bytes | `src/media/decode/` |
| Product support | Prompt input, media acquisition, logging, startup log | `src/product/` |
| HTTP Gateway | OpenAI/Anthropic wire adapters, streaming, state, auth, telemetry, request logs | `src/serve/`, `apps/serve/main.cpp` |
| CLI / Perplexity | One-request CLI and fixed-corpus causal perplexity | `apps/cli/`, `apps/perplexity/` |
| Python desktop app | Local installer/server/chat/tuning UI, starts release launchers | `app/capy_app/`, `app/web/` |

## Pattern Overview

**Overall:** Explicit per-family implementations connected to one generic Engine core through C++ templates/contracts and a single static family table.

**Key Characteristics:**
- Four execution boundaries: Gateway → Frontend → Engine → Program (`docs/maintainer/engine-architecture.md`).
- Each model family writes its own config, loading, forward, state, Program, and Frontend explicitly; shared code lives only in `src/models/{context,lanes,frontend,vision}/`.
- No plugin discovery or self-registration: Engine asks `models::family_of()` once at construction (`src/models/families.cpp`); the last row (Qwen) takes unrecognized artifacts.
- Engine is compiled once over a family's `ModelInstance` via `runtime::FamilyEngine<Instance>` (`src/runtime/engine/family_engine.h`) and `EngineCore<Instance>` (`src/runtime/engine/engine_core.h`).
- Closed math lives in semantic Ops; state, ordering, transactions, and publication live in Program/Engine.
- Artifact is a generic v3 container; converter recipes choose formats/layouts and the loader validates/uploads stored bytes.

## Layers

**Gateway / Product:**
- Purpose: Protocol parsing, transport, media acquisition, response schemas, errors, product telemetry.
- Location: `src/serve/`, `src/product/`, `apps/cli/`, `apps/serve/`, `apps/perplexity/`, `app/`.
- Contains: HTTP endpoints (`HttpServer`, `GenerationEndpoint`, OpenAI/Anthropic adapters), `GenerationService`, options/profiles, logging, prompt input translation.
- Depends on: public Engine only (`include/ninfer/engine.h`), core options types, product libraries.
- Used by: external clients and launchers; the Python app also starts release launchers rather than embedding the engine.

**Engine / Runtime:**
- Purpose: Request control plane and publication policy; owns request records, queue, active slots, scheduling, resource policy, response events, Engine availability.
- Location: `src/runtime/engine/`, `src/runtime/contract/`.
- Contains: `EngineCore`, `CausalScoreCore`, `Scheduler`, `ResourceManager`, admission policy, context cost/planning, `EngineOptions` normalization, family interface.
- Depends on: contracts, Core device contexts, Program/model instance via templates.
- Used by: public `Engine` and all product entry points.

**Model families:**
- Purpose: Fixed mathematics, config interpretation, logical parameter binding, frontend semantics, state, Program execution.
- Location: `src/models/{qwen3_5,inkling2,mistral5,glimmer}/`.
- Contains: `config.*`, `weights.h`, `load/`, `model.*`, `execution/` (parameters + forward), `state/`, `program/`, `frontend/`, `instance.*`, `chat_format.h`.
- Depends on: Ops, Core, Artifact, Text, Media, shared model directories, runtime contracts.
- Used by: family table and `FamilyEngine`.

**Shared model support:**
- Purpose: Rules shared by multiple families without becoming a generic model graph.
- Location: `src/models/context/`, `src/models/lanes/`, `src/models/frontend/`, `src/models/vision/`.
- Contains: `ContextStore` paged KV/StateImage/Host/disk machinery; lane `ProgramContract` and lane startup; `ChatFrontend`, `OutputSession`, stop strings, generation config; media cache/preparation/prefill sessions.
- Depends on: Core, Ops, Artifact, Text, runtime contracts.
- Used by: `qwen3_5`/`mistral5` (context store), `inkling2`/`glimmer` (lanes), all families for frontend/vision where applicable.

**Ops:**
- Purpose: Host-callable, semantically closed computations with implementation-independent contracts.
- Location: `include/ninfer/ops/*.h` (contracts), `src/ops/wrapper/` (contract implementations), `src/ops/launcher/`, `src/ops/kernel/`, `src/ops/common/`, and per-family/shape directories such as `src/ops/linear/`, `src/ops/softmax_attention/`, `src/ops/glimmer/`.
- Contains: Contract headers, wrappers, host launchers, CUDA kernels, shared kernel utilities, shape-specific dispatch files.
- Depends on: `ninfer_core` primitives, CUDA runtime/driver.
- Used by: model `execution/` and Program code; qualified by `tests/ops/` and `bench/ops/`.

**Core:**
- Purpose: Physical primitives and raw transfers only.
- Location: `src/core/`, `src/core/tp2/`.
- Contains: `DeviceContext`/`ExecutionContext`, tensors, weight views, arenas, checked layouts, paged/cyclic/host/disk KV storage, decode graphs, stub/ephemeral transfer helpers, PDL/NVTX, host worker pools, expert caches/samplers.
- Depends on: CUDA runtime/driver, Threads.
- Used by: Ops, Artifact, runtime, model programs.

**Artifact:**
- Purpose: Generic `.ninfer` v3 file contract: framing, directory records, binding records, layouts, codecs, materialization, sharding.
- Location: `src/artifact/`.
- Contains: `Reader`, `Binder`, `Materializer`, `formats`, `layouts`, `slices`, `views`, `shard_projection`, `file_io`, `host_residency`.
- Depends on: Core weight/layout primitives, JSON/framing.
- Used by: family loading and Engine startup.

**Text / Media:**
- Location: `src/text/`, `src/media/decode/`.
- Contains: Tokenizers (BPE, o200k), Jinja, XGrammar wrappers, JSON schema/composition, word split, UTF-8 stream, Unicode/script masks; FFmpeg decode.
- Used by: frontends and product prompt input.

## Data Flow

### Primary Request Path (HTTP serving)

1. Gateway starts and binds HTTP routes (`/v1/chat/completions`, `/v1/responses`, `/v1/messages`, token counting, models, health, stats) in `src/serve/http_server.cpp`.
2. Protocol adapter parses JSON into wire-independent `PreparedRequest` (`src/serve/request.h`, `openai_chat_request.cpp`, `openai_responses_request.cpp`, `anthropic_messages_request.cpp`).
3. `GenerationService` resolves media/input and calls `Engine::prepare()`/`prepare_continuation()` then `Engine::submit()` (`src/serve/generation_service.cpp`).
4. `Engine` forwards to `EngineFamily` (`src/runtime/engine/engine.cpp`, `engine_family.h`); `FamilyEngine` delegates prompt preparation to the family Frontend (`src/models/<family>/frontend/`).
5. `EngineCore` worker (`src/runtime/engine/engine_core.h`) admits requests via `Scheduler` + `ResourceManager`; Program seals a `ResourcePlan`, materializes or reuses a continuation, and starts a sequence.
6. Program executes prefill/decode (including MTP/DFlash2/forced control) and returns a move-only `PendingBatch` (`src/runtime/contract/program_handles.h`, `program_values.h`).
7. Frontend previews output, Engine runs accepted-prefix decision, then `Program::commit` or `abort_pending` commits/rolls back KV/state/RNG/speculative state together.
8. `OutputSession` commits the preview, budget/scheduler accounting updates, and response events stream to the Gateway sink.

### Startup / Model Load Path

1. `Engine::Engine()` normalizes options and initializes rank `ExecutionContext` (`src/runtime/engine/engine.cpp`, `src/core/device.cu`).
2. `models::family_of(artifact_path)` selects the family row (`src/models/families.cpp`); `start_engine` is called.
3. Family `construct_model()` validates options, opens `artifact::Reader`, builds bindings via `artifact::Binder`, materializes `Model` via `artifact::Materializer`, and derives `ModelInstance` (frontend, parameters, capacity) (`src/models/<family>/instance.cpp`, `src/runtime/engine/model_startup.h`).
4. `plan_layout` / planner resolves KV capacity from device headroom, then builds the family `Program` and its persistent resources/graphs.
5. `FamilyEngine` constructs `EngineCore` (generation) or `CausalScoreCore` (scoring) and publishes `LoadSummary`.

### Offline Causal Scoring Path

1. `apps/perplexity/main.cpp` creates an Engine with `EnginePurpose::CausalScoring` and calls `Engine::score_tokens()`.
2. Engine routes to `CausalScoreCore<Instance>` (`src/runtime/engine/causal_score_core.h`), which invokes Program serially with temporary empty State/Main KV; no request queue, cache replica, or scheduler path is created.

### Artifact Conversion Path

1. Python recipes under `tools/convert/` select source mapping, formats, packing, and per-input activation permissions.
2. `tools/artifact/writer.py` writes v3 directory/framing; C++ `artifact::Reader` and `Binder` validate and bind on load.

**State Management:**
- Only the Engine worker thread mutates request records, Scheduler, ResourceManager, and Program (`src/runtime/engine/engine_core.h`).
- Ingress, consumer, and transport threads communicate via queues, cancellation flags, and response events.
- Program exclusively owns mutable model state (KV stores, StateImages, workspace, CUDA graphs); resources/plans are opaque and revision-checked.
- Tensor-parallel rank execution is mirrored by Program; rank 0 owns scheduling/policy and rank 1 holds `PeerRuntime` mirrors.

## Key Abstractions

**`ninfer::Engine` / `PreparedPrompt` / `GenerationHandle`:**
- Purpose: Opaque public inference boundary for CLI, server, perplexity, tests, and benchmarks.
- Examples: `include/ninfer/engine.h`, `src/runtime/engine/engine.cpp`.
- Pattern: Pimpl facade over `EngineFamily`; move-only handles; handle destruction cancels unconsumed requests.

**`runtime::EngineFamily` / `FamilyEngine<Instance>`:**
- Purpose: One virtual interface per family; common core over a family `ModelInstance`.
- Examples: `src/runtime/engine/engine_family.h`, `family_engine.h`.
- Pattern: Static table + template instantiation; no runtime polymorphism in the model math itself.

**`ModelInstance` / `ModelContract`:**
- Purpose: Holds model, parameters, frontend, capacity, Program; names Program contract for common cores.
- Examples: `src/models/<family>/instance.{h,cpp}`, `src/models/qwen3_5/instance.cpp`.
- Pattern: Same members in every family (`model`, `parameters`, `peer_parameters`, `frontend`, `kv_capacity_resolution`, `prefill_chunk`, `capacity`, `program`).

**Program (lanes vs context store):**
- Purpose: Physical execution entry point: admission, prefill, decode, speculative/forced control, commit/rollback, resource feasibility.
- Examples: `src/models/lanes/program.h`, `src/models/context/context_store.h`, `src/models/qwen3_5/program/`, `src/models/mistral5/program/`, `src/models/inkling2/program/`, `src/models/glimmer/program/`.
- Pattern: Device-only lane families implement `ProgramContract`; paged-KV families derive from `ContextStore` and supply hooks plus `FamilyTraits`.

**`ContextStore`:**
- Purpose: Shared paged-KV, StateImage, Host/disk tier, pressure planning, and context transactions.
- Examples: `src/models/context/context_store.{h,cpp}`, `planning/`, `storage/`, `transactions/`.
- Pattern: Hooks at class head for family execution; data in `FamilyTraits`/`ContextStoreOptions`.

**Frontend (`ChatFrontend`, `Dialect`, `Turn`, `OutputSession`):**
- Purpose: Prompt preparation, tokenization/template, media/prefix identity, stop/thinking/tool parsing, preview/commit publication.
- Examples: `src/models/frontend/chat_frontend.h`, `output_session.h`, `turn_output.h`; family `frontend/`.
- Pattern: Family supplies a `Dialect` and `Turn`; shared machinery owns the lifecycle.

**Semantic Op + wrapper/launcher/kernel:**
- Purpose: Closed numerical/state transformation with independent qualification.
- Examples: `include/ninfer/ops/linear.h`, `src/ops/wrapper/linear*.cpp`, `src/ops/launcher/`, `src/ops/kernel/`, `src/ops/linear/`.
- Pattern: Contract header defines formula/domain; wrapper validates/dispatches; launcher invokes kernels; shape/format directories own implementations.

**Artifact `Reader` / `Binder` / `Materializer`:**
- Purpose: Read v3 records, demand logical parameters and Uses, plan residency/sharding, materialize stable backing.
- Examples: `src/artifact/reader.h`, `binder.h`, `materializer.h`.
- Pattern: Logical demands produce `ParameterReference` and a `MaterializationPlan`; runtime views borrow materialized storage, never `Reader`.

**`ResourcePlan` / `RunningTransaction` / `PendingBatch`:**
- Purpose: Make global resource transitions and model-unit transactions atomic and terminal.
- Examples: `src/runtime/contract/program_handles.h`, `resources.h`, `src/runtime/engine/context_cache/resource_manager.h`.
- Pattern: Plan sealed against `resource_revision`; Engine adopts complete `ResourceResult`; batch consumed once by commit or abort.

## Entry Points

**`ninfer` CLI:**
- Location: `apps/cli/main.cpp`, `apps/cli/options.{h,cpp}`.
- Triggers: Command line text/chat/image/video inference.
- Responsibilities: Parse options, create Engine, prepare prompt, generate/stream, print result/timings.

**`ninfer-serve` HTTP server:**
- Location: `apps/serve/main.cpp`, `src/serve/`.
- Triggers: Long-running server process; launchers and systemd unit in `tools/release/`, `examples/serving/`.
- Responsibilities: Parse serve options/profiles, bind HTTP, construct `GenerationService`/`HttpServer`, handle OpenAI/Anthropic endpoints and streaming.

**`ninfer-perplexity`:**
- Location: `apps/perplexity/main.cpp`, `corpus.{h,cpp}`, `evaluation.{h,cpp}`, `options.{h,cpp}`.
- Triggers: Offline corpus/text scoring.
- Responsibilities: Build CausalScoring Engine, window corpus/text, call `score_tokens`, aggregate/report.

**`ninfer-tp1-golden`:**
- Location: `tools/golden/tp1_golden.cpp`, built in `apps/CMakeLists.txt`.
- Triggers: Public Engine API golden runner.
- Responsibilities: Run tp1 golden output through public Engine only.

**Python desktop app:**
- Location: `app/capy_app/__main__.py`, launched by `app/launch/capy-app`.
- Triggers: `python3 -m capy_app` or installed desktop icon.
- Responsibilities: Machine/catalog checks, download/verify, launcher management, local API server, chat UI, tuning; does not embed the C++ engine.

**Converter / Python tools:**
- Location: `tools/convert/__main__.py`, `tools/artifact/`, `tools/ref_*/`, `tools/inkling2_tune/`.
- Triggers: Manual/offline CLI invocations.
- Responsibilities: Convert checkpoints to `.ninfer`, validate payloads/frontends/references, tune Inkling 2 speculative policy.

**Tests/benchmarks:**
- Location: `tests/CMakeLists.txt`, `tests/cmake/NinferTests.cmake`, `bench/CMakeLists.txt`.
- Triggers: `ctest`, benchmark executables.
- Responsibilities: Register labeled CPU/GPU tests and performance targets linking Engine via shared device-code library.

## Architectural Constraints

- **Execution boundaries:** Gateway, Frontend, Engine, Program have exclusive non-overlapping ownership defined in `docs/maintainer/engine-architecture.md`; do not move scheduling/cache/model-state decisions across them.
- **Threading:** One Engine worker thread owns all mutation of request state, Scheduler, ResourceManager, and Program. Other threads interact via queues/cancellation/events.
- **Two-GPU ranks:** `ExecutionContext` holds one `DeviceContext` per rank; rank 0 owns scheduling/policy and rank 1 mirrors persistent pools/state; cross-rank collectives live in `src/ops/common/` and `src/core/tp2/`.
- **Global state:** Avoid mutable process-wide singletons beyond explicit process settings (`reasoning_eos_guard`, device/context handles); model code must not allocate device memory implicitly.
- **Compile ownership:** Each source file has one target owner in explicit `CMakeLists.txt`/`sources.cmake` manifests; internal headers are private via `ninfer_internal_includes`; device code is shared to tests/benchmarks via `ninfer_shared`.
- **Header boundaries:** `include/ninfer/engine.h` and `include/ninfer/types.h` are the public in-tree API; `include/ninfer/ops/` are internal Op contracts. No installed/exported C++ SDK.
- **Circular dependencies:** Prevented by layering contracts in `src/runtime/contract/`, shared model directories, and template instantiation; family `sources.cmake` files append to `ninfer_engine`/`ninfer_model_*` targets rather than introducing cross-layer targets.
- **Runtime capability checks:** Native parameter preparation, resource queries, execution, and warmup enforce actual Op support; there is no whole-artifact capability registry.

## Anti-Patterns

### Generic model graph or family base classes for mathematics

**What happens:** Trying to generalize a block/attention/expert formula into a shared graph/interpreter or base class.
**Why it's wrong:** Families have explicit, different math and state; generic layers hide call order and precision boundaries and violate ownership rules in `AGENTS.md` and `docs/maintainer/engine-architecture.md`.
**Do this instead:** Write explicit family math in `src/models/<family>/execution/` and Program; share only identical rules in `src/models/{context,lanes,frontend,vision}/`, as documented in `docs/maintainer/adding-a-model.md`.

### String-driven execution or plugin discovery

**What happens:** Selecting model code by names or adding self-registering families.
**Why it's wrong:** The engine requires a static finite set of explicit call forms; `families.cpp` is the single startup table.
**Do this instead:** Add a row to `src/models/families.cpp` and implement `start_engine`/`construct_model` in the family.

### Hidden device allocation or runtime weight repacking

**What happens:** Allocating device buffers or repacking weights inside model forward or helper functions.
**Why it's wrong:** Persistent resources, workspace, and graphs must be planned at startup; weights are materialized read-only from the artifact binding.
**Do this instead:** Plan backing and workspace in Program startup/planning (`src/models/<family>/program/`, `src/runtime/engine/model_startup.h`) and prepare parameters in `execution/parameters.*`.

### Model code owning transport, media acquisition, or protocol

**What happens:** Model code parsing requests, fetching URLs, or serving HTTP responses.
**Why it's wrong:** Runtime owns common execution/publication policy; product/serving own input acquisition and protocol translation.
**Do this instead:** Acquire media in `src/product/media_acquire/` and `src/media/decode/`, translate in `src/serve/`, and keep model code on `PreparedPrompt`/`OutputSession` semantics.

### Duplicating shared Program/frontend rules per family

**What happens:** Copying paged-KV store or chat-template/output-session behavior into a family directory.
**Why it's wrong:** Shared rules must be written once; divergence risks incompatible cache/state/transaction semantics.
**Do this instead:** Extend `src/models/context/`, `src/models/lanes/`, `src/models/frontend/`, or `src/models/vision/` when two families need exactly the same rule, and supply family hooks/traits.

### Tests that mirror private structure or freeze internals

**What happens:** Adding tests that assert private class/file organization or merely mirror implementation.
**Why it's wrong:** `AGENTS.md` and `tests/README.md` require tests on observable behavior, semantic/math oracles, and realistic regressions.
**Do this instead:** Add contract/oracle/state-transition tests in `tests/ops/`, `tests/models/`, `tests/artifact/`, or `tests/convert/` per `tests/README.md`.

## Error Handling

**Strategy:** Validate at boundaries, make failures terminal and explicit, and never downgrade invariant breaks into retryable cache misses.

**Patterns:**
- Engine facade rejects invalid options/state with standard exceptions (`std::invalid_argument`, `std::logic_error`) in `src/runtime/engine/engine.cpp` and family `instance.cpp`.
- Product protocol errors map to `ApiError`/`ApiException` and wire-specific HTTP bodies in `src/serve/request.h` and protocol adapters.
- Request outcomes use `FinishReason` and structured `GenerationResult`; per-request rejections (timeout, overload, context limit, infeasible prompt) are isolated before Program mutation.
- Resource/model transactions have unique terminal paths: materialization/capture/commit/abort; `PendingBatch` is consumed whole by `Program::commit` or `abort_pending`.
- Engine-wide failure is reserved for broken physical-state or commit invariants; cleanup terminates pending Program transactions before clearing ResourceManager/responses (`docs/maintainer/engine-architecture.md` §7.4).
- Op wrappers validate contracts/workspaces via shared validation helpers (`src/ops/common/validate.h`); tests use independent FP64/state oracles.

## Cross-Cutting Concerns

**Logging:** `src/product/logging/` wraps spdlog (`LoggingRuntime`, pretty formatting, `StartupLogRenderer`); serving adds `src/serve/operational_log.{h,cpp}`, request logs, live stats, GPU/host telemetry. Model/runtime code uses startup observer callbacks (`src/core/startup.h`) and NVTX scopes (`src/core/nvtx.h`).

**Validation:** Options are normalized/validated in `src/runtime/engine/engine_options.cpp`, family `instance.cpp`, and `src/serve/request_validation.cpp`; artifacts are validated by `Reader`/`Binder`; Op inputs are validated by wrappers and `src/ops/common/validate.h`.

**Authentication / transport safety:** `src/serve/http_server.cpp` owns API-key equality, loopback Host/Origin checks, request size/depth limits, streaming SSE, and endpoint routing.

**Telemetry / stats:** `src/serve/live_stats.*`, `gpu_telemetry.*`, `host_telemetry.*`, and `Engine::runtime_stats()/memory_summary()` publish capacity and timing observations without changing execution policy.

**Structured output:** `src/text/grammar.*`, `json_schema.*`, `src/models/output_constraint.*`, and `src/runtime/engine/constraint_masks.h` connect request constraints to Frontend/Program masks.

**Media:** `src/product/media_acquire/` resolves URLs/paths/data to owned bytes; `src/media/decode/` decodes with FFmpeg; `src/models/vision/` prepares/caches prompt media and runs Vision prefill.

---

*Architecture analysis: 2026-12-25*
