---
last_mapped_commit: ea332f8443e0bf64430860b51492d29686ccd9ab
last_mapped_at: 2026-12-25
---
<!-- refreshed: 2026-12-25 -->
# Codebase Concerns

**Analysis Date:** 2026-12-25

## Tech Debt

**Fail-fast invariant checks via `std::terminate`/`std::abort` in core storage and engine code:**
- Issue: 107 `std::terminate()`/`std::abort()` sites enforce internal invariants in hot, user-driven state machines instead of raising recoverable errors. A violated invariant (page accounting, extent state, transaction state, budget overrun) kills the whole process with no request-level failure and little diagnostic context.
- Files: `src/models/context/storage/host_kv_store.h` (23), `src/models/context/transactions/materialization.cpp` (15), `src/models/context/storage/context.cpp` (15), `src/models/context/storage/kv_store.h` (12), `src/models/context/transactions/commit.cpp` (5), `src/runtime/engine/context_cache/resource_manager.h` (4), `src/models/context/planning/pressure_planner.cpp` (3), `src/core/paged_kv_cache.cpp` (3), `src/models/vision/media_cache.cpp` (3), `src/runtime/engine/generation_budget.h` (2), `src/core/host_worker_pool.cpp` (2), `src/models/context/planning/checkpoint_recovery.cpp` (1), `src/core/device.cu` (1), `src/ops/linear_attention/gated_delta_net/common.cuh` (1)
- Impact: single-request or edge-case bookkeeping bugs become server crashes; debugging requires post-mortem; no graceful request error. Combined with the Engine-wide failure model, this compounds availability risk.
- Fix approach: convert invariant checks on non-`noexcept` paths into typed exceptions caught by request/transaction rollback; keep `noexcept` hard checks only in destructors and document them; add assertions/tests around extent and page accounting transitions.

**Monolithic headers and translation units concentrate ownership and review risk:**
- Issue: several files exceed 2,000–4,000 lines, mixing interfaces, invariants, and implementation in headers, making the change surface huge and compilation/IDE tooling heavy.
- Files: `src/runtime/engine/context_cache/resource_manager.h` (4,043 lines), `src/models/qwen3_5/execution/qwen4_experts.cpp` (3,323), `src/models/context/planning/pressure.cpp` (2,746), `src/runtime/engine/engine_core.h` (2,701), `src/ops/relative_sink_attention/relative_sink_attention_kernels.cu` (2,598), `src/ops/sparse_attention/kernels.cu` (2,346), `src/models/mistral5/execution/m5_experts.cpp` (2,314), `src/models/context/transactions/materialization.cpp` (2,220), `src/models/context/storage/context.cpp` (2,033), `src/models/qwen3_5/program/planning/startup.cpp` (2,032), `src/models/context/storage/kv_store.h` (1,959), `src/models/glimmer/program/program_impl.cpp` (1,945), `include/ninfer/types.h` (1,849)
- Impact: expensive to review/debug; high risk of hidden cross-cutting state changes; header edits trigger large rebuilds.
- Fix approach: split by documented ownership boundaries (transaction phases, planner sub-steps, per-model execution units) without adding generic abstractions; move public contract into focused headers and keep private glue in `.cpp`.

**Process-global test hooks embedded in production Op/engine code:**
- Issue: test-only globals and mutators live in production translation units; several are plain `int` (not atomic) and process-wide, so production selection logic depends on mutable global state.
- Files: `src/ops/linear/q3/q3_linear.cu` (`g_route_override`, `q3_force_route_for_test`), `src/ops/linear/q8/q8_a8.cu` (`g_forced`), `src/ops/hyper_connection/up_collapse.cu` (`g_force`), `src/ops/gated_delta_product/chunked/recurrence.cu` (`forced_route`, `forced_value_tile`, `forced_pieces`), `src/ops/linear_attention/gated_delta_net/chunked/recurrence.cu` (`forced_value_tile`), `src/models/qwen3_5/execution/text_forward.cpp` (`g_prefill_moe_int8`), `src/runtime/engine/constraint_masks.h` (`testing::constraint_*`)
- Impact: tests that alter these leak state across requests/threads; non-atomic globals are data-race-prone if called concurrently; production code paths carry test branches.
- Fix approach: inject route/override state through per-instance options/Parameters where practical, or confine hooks behind a test-only build define; make remaining hooks atomic or thread-local and reset in test teardown.

**Ad hoc stderr diagnostics and large environment-variable surface tracked by ratchets:**
- Issue: library code still writes directly to `stderr` (76 occurrences) and reads `getenv()` in 73 places across ~36 files, bypassing the structured logger and documented option paths. The project tracks these as allowed debt in ratchet allow-lists, not as resolved behavior.
- Files: `tools/check_ratchets.py`, `tools/ratchets/stderr.allow` (e.g. `src/models/qwen3_5/execution/qwen4_experts.cpp` 19, `src/models/context/storage/disk_kv.cpp` 11, `src/runtime/engine/engine_core.h` 9, `src/artifact/materializer.cpp` 4), `tools/ratchets/getenv.allow` (e.g. `src/models/qwen3_5/execution/qwen4_tfdump.cpp` 15, `src/models/qwen3_5/program/qwen4_routed_expert_runtime.cpp` 7, `src/models/qwen3_5/program/validation_hooks.cpp` 9), `tools/ratchets/comment_state.allow`, `tools/ratchets/source_include.allow`, `tools/ratchets/family_include.allow`
- Impact: machine-readable pipelines and operators cannot rely on one logging format; environment-variable behavior is hard to discover and easy to diverge from documented diagnostics.
- Fix approach: continue ratchet burn-down by routing diagnostics through `src/product/logging/logging.*` with levels and structured fields; migrate remaining `NINFER_*` switches to flags except validation/diagnostic hooks, and keep `tools/check_docs.py` covering them.

**Polling/wait loops with fixed short sleeps in runtime coordination:**
- Issue: several wait paths use fixed 1–10 ms polling rather than condition-variable predicates with explicit wakeups, creating steady CPU wakeups and latency floors.
- Files: `src/runtime/engine/engine_core.h` (`queue_cv_.wait_for(..., 1ms)` at end of worker loop, request `cv.wait_for` 10 ms), `src/core/disk_kv_cache.cpp` (`buffers_cv_.wait_for(..., 1ms)`), `src/core/host_worker_pool.cpp` (`queue_space.wait_for(..., 10ms)`), `src/models/vision/media_cache.cpp` (three 10 ms waits), `src/ops/host_moe/host_moe_mailbox.cu` (`sleep_for(10ms)` resync path)
- Impact: idle CPU overhead, avoidable wakeups, and up to ~10 ms added latency on queue/backpressure paths; complicates timing-sensitive performance measurements.
- Fix approach: notify condition variables on the corresponding state transitions and wait on predicates; keep a bounded timeout only where cancellation/health checks require it.

**Vendored `third_party/` code carries unresolved TODOs/FIXMEs and is excluded from lint:**
- Issue: `third_party/` (~7.4 MB) contains `llama-jinja`, `xgrammar`, `cpp-httplib`, `spdlog`, `nlohmann`, `utf8proc`, and `ggml-iq`, local copies with no dependency manager or pinned-commit manifest visible beyond CMake comments. `llama-jinja` has open TODOs/FIXMEs (Unicode/case-sensitive filters, lexer comment handling), and `xgrammar` is based on a custom fork commit (`Neroued/ninfer 77c2e5e2` per `cmake/Dependencies.cmake`).
- Files: `third_party/llama-jinja/jinja/runtime.cpp`, `third_party/llama-jinja/jinja/value.cpp`, `third_party/llama-jinja/jinja/lexer.cpp`, `third_party/xgrammar/cpp/fsm.h`, `third_party/xgrammar/cpp/support/encoding.h`, `cmake/Dependencies.cmake`, `.pre-commit-config.yaml`
- Impact: upstream bug fixes are not tracked; custom fork drift makes upgrades harder; vendored code is excluded from formatting/spelling/lint hooks.
- Fix approach: record exact vendored revisions and provenance in one place, add a periodic upstream-diff review, and document whether fork patches are local.

**Project code has no TODO/FIXME/HACK markers:**
- Issue: not debt by itself, but it means known limitations are documented only in prose (`README.md`, `docs/maintainer/*.md`, `docs/capy-flash/diagnostics.md`) and are easy to miss when editing code.
- Files: `docs/maintainer/tensor-parallel.md` (§11), `docs/maintainer/resource-scheduling-and-context-cache.md` (§8.4), `README.md` ("Known limits"), `docs/maintainer/adding-a-model.md` ("Traps")
- Impact: maintainers must read prose authorities to discover non-obvious constraints.
- Fix approach: keep limitations in the owning maintainer reference and link them from the implementing files' headers/comments (without adding history/state comments banned by the `comment_state` ratchet).

## Known Bugs

**Timing-dependent output non-reproducibility on offloaded-expert models:**
- Symptoms: two runs of the same build can produce different greedy texts; long streamed prefills can differ in the last bits. Which experts sit in VRAM (GPU path) or are computed on CPU depends on copy timing.
- Files: `src/models/qwen3_5/execution/qwen4_experts.cpp`, `src/models/mistral5/execution/m5_experts.cpp`, `src/core/expert_cache.cu`, `docs/capy-flash/diagnostics.md` (top note), `README.md` ("Known limits")
- Trigger: Flash-Next / NemoChonk Nano with routed experts on host RAM; concurrent timing changes or diagnostic syncs.
- Workaround: freeze expert residency (`NINFER_QWEN4_EXPERT_FREEZE` under `NINFER_QWEN4_VALIDATION`), use fixed publish lag (`NINFER_QWEN4_FILL_PUBLISH_LAG=1..3`), or compare with frozen residency; tests must not assume bit reproducibility across runs.

**Two-GPU mailbox transport hang / no recovery after step-down:**
- Symptoms: a mailbox hang after `prepare_graphs` fails the running requests and drops the context cache; the transport does not step back up afterward. Kernel-serializing profilers can trigger it; under WSL2 exchanges occasionally hang mid-service.
- Files: `src/models/qwen3_5/program/tp2/program_impl_tp2.cpp`, `src/ops/common/peer_mailbox.cu`, `src/runtime/engine/engine_core.h` (`recover_peer_transport_locked`), `docs/maintainer/tensor-parallel.md` (§4.5.1, §11), `docs/maintainer/adding-a-model.md`
- Trigger: TP2 mailbox exchanges under profilers, WSL2, or a hung peer; recovery was exercised only with an injected hang word and is unverified under WSL2.
- Workaround: `--no-tp-mailbox`; run under a supervisor that restarts on non-zero exit.

**CMA/page-locked memory pressure stalls until systemd-oomd kills the server (#40):**
- Symptoms: pinning more page-locked RAM than sits outside CMA stalls loading until the kernel/OOM killer terminates the server; page-locked limits on Windows/WDDM and WSL2 fall back to pageable RAM.
- Files: `src/core/device.cu`, `src/core/expert_cache.cu`, `src/artifact/materializer.cpp`, `docs/serving/capy-flash.md` ("CMA memory", "Page-locked limit"), `README.md`
- Trigger: Ubuntu 26.04/Linux 7.0 CMA memory, 64 GB machines with desktop, WDDM/WSL2 page-locked caps; `NINFER_RAM_GUARD=0` also disables the cap.
- Workaround: keep `NINFER_RAM_GUARD` on, set `--host-pinned-max-gib`, or boot with `kho=off`/`cma=0`.

**Temperature-0 outputs can vary with speculative draft count at near-ties:**
- Symptoms: at temperature 0, text can depend on drafts per round (none, one, one-to-three) where two tokens are near a tie; acceptance changes rounding/order.
- Files: `src/models/mistral5/program/`, `src/models/glimmer/program/`, `src/models/inkling2/program/`, `README.md` (Mistral/Inkling/Glimmer limits)
- Trigger: speculative decoding with near-tie logits compared against no-draft runs.
- Workaround: compare with the same draft configuration or with an FP32 head; documented in `docs/maintainer/adding-a-model.md` traps.

**NemoChonk long-prompt instruction-following degradation:**
- Symptoms: with a single instruction at the start of a prompt longer than ~350k tokens, the model follows it less often; around ~524k tokens it may copy/close text instead of answering.
- Files: `README.md` (NemoChonk Nano "Limits"), `docs/maintainer/mistral5-model.md`
- Trigger: very long context with early single instruction.
- Workaround: repeat the instruction at the end of the prompt.

**Context-cache pressure planner invalidation credit limitation:**
- Symptoms: planners evict by weighted loss and page need, not lowest `H`; `L` can rise past the `H` of owners they chose to keep, leaving an idle `RecentPrivate` owner without credit. Host-less reuse reclaim can release continuations before confirming a capture fits, releasing them for a capture that is still skipped.
- Files: `src/models/context/planning/pressure.cpp`, `src/models/context/planning/pressure_planner.cpp`, `src/runtime/engine/context_cache/resource_manager.h`, `docs/maintainer/resource-scheduling-and-context-cache.md` (§8.4), `docs/maintainer/tensor-parallel.md` (§11)
- Trigger: mixed retention classes under memory pressure / parallel conversations.
- Workaround: documented limitation; correctness fallback releases all unprotected inactive cache outside the bounded heuristic, so requests still run but cache value can be lost.

## Security Considerations

**Authentication is optional and local-only guard depends on bind host/CORS:**
- Risk: `options.api_key` empty means no authentication (`--api-key` optional); the Host/Origin loopback guard in `http_server.cpp` only activates when the configured host is loopback and CORS is disabled. Binding to a non-loopback address without a key exposes unauthenticated generation/management endpoints; `--cors` adds permissive CORS headers and disables the local-only guard. `/health` and CORS preflight remain unauthenticated by design.
- Files: `src/serve/serve_options.h` (`api_key` comment), `src/serve/http_server.cpp` (`host_header_is_local`, `origin_header_is_local`, `local_only_guard` around lines 703–730), `docs/serving/authentication.md`
- Current mitigation: default host is `127.0.0.1`; API key checked for OpenAI bearer and Anthropic `x-api-key` with constant-time-style comparison (`api_key_equal`); docs explain `--api-key-file`/`NINFER_API_KEY`.
- Recommendations: document/refuse non-loopback binds without an API key; warn when `--cors` is combined with no key.

**API key on command line leaks via process listings:**
- Risk: `--api-key VALUE` is visible in `ps`, `/proc/PID/cmdline`, and `systemctl status` to local users; startup argv is redacted only in `request_log`.
- Files: `src/serve/serve_options.cpp` (redaction of `--api-key`, `read_api_key_file`, `NINFER_API_KEY`), `src/serve/request_log.cpp` (`api_key_configured`), `docs/serving/authentication.md`
- Current mitigation: `--api-key-file` and `NINFER_API_KEY` (mutually exclusive with `--api-key`), one-line file validation, docs recommend file/env.
- Recommendations: consider deprecating plain `--api-key` in help/launchers; ensure every operational log path redacts it (some `std::fprintf(stderr, ...)` sites remain, see Tech Debt).

**Media acquisition local-file path has no default confinement root:**
- Risk: `media_acquire::read_path` restricts paths to `policy.media_root` only when configured, but `media_root` is never set by `src/serve` or other callers. Current serving parsers only build `Data`/`Url` sources (`uri_source_kind`) and reject bare paths, so this is latent; any future parser or reuse that passes `SourceKind::Path` from client input would allow arbitrary local file reads. CLI `prompt_from_messages` intentionally accepts local paths and sets `allow_private_network=true`.
- Files: `src/product/media_acquire/acquire.cpp` (`read_path`, `acquire_bytes`), `src/product/media_acquire/acquire.h` (`media_root`, `allow_private_network`), `src/product/prompt_input/prompt_input.cpp` (line 79 `allow_private_network = true`), `src/serve/generation_service.cpp` (`acquire_media`), `src/serve/openai_chat_request.cpp`, `src/serve/openai_responses_request.cpp`, `src/serve/anthropic_messages_request.cpp`
- Current mitigation: serving URL parsing requires `data:`/`http(s)://`; serving media policy leaves `allow_private_network=false`; `fetch_url` resolves DNS, pins the IP via `CURLOPT_RESOLVE`, blocks private/loopback/link-local/multicast addresses and non-HTTP schemes, disables auto-redirects, caps redirects/bytes/time and verifies TLS.
- Recommendations: set a default `media_root` for any path-capable fetch, or make `SourceKind::Path` explicitly opt-in per caller; add a test asserting serving rejects local paths and public-URL redirects to private addresses.

**Installer/model download verification is partly opt-in:**
- Risk: `install.sh` verifies release tarball SHA-256 from the same GitHub release over TLS, but model download verification is opt-in via `--verify-model`; launchers and the app trust TLS-fetched weights/artifacts unless the user runs it. `curl ... | bash` is the advertised entry point and executes remote script at install time.
- Files: `install.sh` (sha256 checks, `--verify-model`), `README.md` (Quick start), `app/capy_app/downloads.py`, `app/capy_app/installer.py`
- Current mitigation: release `.sha256` verification always; model `SHA256SUMS` check when `--verify-model`; app tests include HTTPS-only checks (`app/tests/test_install.py` `TestHttpsOnly`).
- Recommendations: document the TLS-only trust boundary prominently and consider making per-file SHA verification default for smaller artifacts or verifying downloaded manifests before extraction.

**Request/operational log redaction (positive control):**
- Risk: logs could leak prompts/generated text or keys.
- Files: `src/serve/request_log.cpp`, `docs/serving/request-log.md`, `src/serve/http_server.cpp`
- Current mitigation: JSONL records exclude generated response text and API-key values; `argv` redacts `--api-key`; client label is format-validated; media URLs redacted in Responses `input_items` unless explicitly included. Verify any new diagnostic/stderr path follows the same rule.

## Performance Bottlenecks

**CPU expert execution is host-RAM bandwidth bound:**
- Problem: Flash-Next decodes at roughly 270–300 experts per MTP window on the CPU path; slower CPU/RAM directly reduces decode speed. The routed experts are one huge page-locked allocation.
- Files: `src/models/qwen3_5/execution/qwen4_experts.cpp` (3,323 lines), `src/models/qwen3_5/execution/host_*` / `src/ops/host_moe/`, `src/core/expert_cache.cu`, `src/core/expert_host_pool.h`, `docs/serving/capy-flash.md` ("RAM")
- Cause: PCIe/RAM bandwidth and expert residency/cache policy; page-locked vs pageable layers on Windows/WSL2 fall back slower.
- Improvement path: improve residency/cache policy and overlap; reduce host bytes; keep all experts resident on GPU where VRAM allows (as Qwen4-35B-A3B).

**Page-locked host memory footprint and single-process limitation:**
- Problem: Flash-Next uses 64.6 GiB page-locked routed experts (48 GiB for 64 GB edition) plus pinned embedding and Host KV/state tiers; NemoChonk uses ~46 GiB page-locked. On a 96 GB machine only about 10 GB remains free, and only one Flash-Next process can run (AGENTS.md: “run one such process at a time”).
- Files: `src/core/expert_host_pool.h`, `src/core/expert_cache.cu`, `src/artifact/host_residency.cpp`, `src/models/context/storage/host_kv_store.h`, `docs/serving/capy-flash.md`, `AGENTS.md`
- Cause: design keeps experts/KV in pinned host memory for CPU execution and long contexts.
- Improvement path: tiered/evictable pinned memory, smaller host KV tiers, or GPU-resident variants; `NINFER_RAM_GUARD` already checks and caps (`--host-pinned-max-gib`).

**PCIe contention between RAM↔GPU context moves and TP2 exchanges:**
- Problem: moving conversations between RAM and GPUs shares PCIe with the two GPUs' tensor-parallel exchanges; decode of other requests slows while a move is in flight.
- Files: `src/models/context/transactions/materialization.cpp`, `src/core/kv_staging.cpp`, `src/core/tp2/`, `README.md` ("Known limits")
- Cause: no isolation/QoS between transfer streams and exchange traffic.
- Improvement path: schedule/offload moves against exchange windows; separate transfer scheduling priority; coalesce moves.

**Disk KV cache single writer + staging-ring polling + interrupted rewrites:**
- Problem: one writer thread drains jobs; `Writer::acquire` waits on a 1 ms polling loop when staging buffers are exhausted; idle save drops the in-progress conversation write when a request arrives and rewrites later.
- Files: `src/core/disk_kv_cache.cpp` (`writer_loop`, `Writer::acquire`), `src/core/disk_kv_cache.h`, `src/runtime/engine/engine_core.h` (`save_context_to_disk_while_idle`)
- Cause: simple staging ring and single queue by design; avoids contention but limits disk throughput and causes rewrite churn.
- Improvement path: predicate-based waits, larger/more staged writes, resumable or incremental idle saves.

**Vision encode/streaming memory and preprocessing throughput:**
- Problem: Vision towers add page-locked RAM (3.6 GiB for Qwen/Inkling, 3.3 GiB for NemoChonk) and stream through ~48 MiB slots; large media budgets (1 GiB cache, 2 GiB live, 32768-token prompt cap) can occupy host/VRAM and serialize image preprocessing.
- Files: `src/models/vision/media_cache.cpp`, `src/models/vision/preparation`/`media_preparation.cpp`, `src/models/vision/prefill_session.cpp`, `docs/serving/options.md` (`--media-cache-mib`, `--media-live-mib`, `--max-prompt-vision-tokens`)
- Cause: per-prompt media kept live; image encode on limited slots; GPU memory shared with model/context.
- Improvement path: tune `--media-live-mib`/`--media-cache-mib`/threads; avoid sending large images every turn; keep artifact/tower configuration in mind.

**Context-cache pressure planner CPU cost:**
- Problem: the pressure planner performs a bounded heuristic search over candidates with exact assessments and wall/step budgets; large state spaces can hit budget exhaustion/fallback paths (metrics expose `pressure_search_budget_exhaustions`, `pressure_maximal_fallback_selections`).
- Files: `src/models/context/planning/pressure.cpp` (2,746 lines), `src/models/context/planning/pressure_planner.cpp`, `src/runtime/engine/context_cache/resource_manager.h`
- Cause: complex correctness-preserving planning over state/KV identities; bounded to protect request latency.
- Improvement path: monitor budget-exhaustion counters; cache/estimate more effectively; keep fallback path rare.

**Short-interval polling loops:**
- Problem: 1–10 ms wait polling across engine/disk/pool/vision paths creates wakeups and latency floors (see Tech Debt).
- Files: `src/runtime/engine/engine_core.h:2648`, `src/core/disk_kv_cache.cpp:1089`, `src/core/host_worker_pool.cpp:107`, `src/models/vision/media_cache.cpp:239,289,408`
- Cause: condition-variable predicates not used consistently.
- Improvement path: event-driven waits.

## Fragile Areas

**Context cache / ResourceManager state machine:**
- Files: `src/runtime/engine/context_cache/resource_manager.h` (4,043 lines), `src/models/context/storage/context.cpp` (2,033), `src/models/context/transactions/materialization.cpp` (2,220), `src/models/context/transactions/capture.cpp` (1,394), `src/models/context/planning/pressure.cpp` (2,746), `src/models/context/storage/kv_store.h` (1,959), `src/models/context/storage/host_kv_store.h`
- Why fragile: many interlocking invariants (lane states, transaction ownership, page/extent replicas, publication slots, cancellation) enforced by `std::terminate`; shared by four model families; recent releases fixed an engine stop in the context cache (`docs/changelog.md`, v0.16.10 #137) and a `std::bad_alloc` admission stop (#129). Correctness fallback deliberately releases all unprotected inactive cache, so heuristic regressions can silently destroy cache value while still serving.
- Safe modification: keep changes within one documented boundary (resource scheduling reference), preserve the exact-assessment/ordering-hint contract in `docs/maintainer/resource-scheduling-and-context-cache.md`, add transaction/abort tests (`tests/test_resource_manager.cpp`, `tests/test_context_cache.cpp`, `tests/test_context_store.cpp`), and never turn ordering hints into feasibility proofs.
- Test coverage: substantial CPU policy tests, but invariant violations and termination paths are hard to exercise; real-model pressure scenarios depend on artifacts/GPU.

**Engine worker is single-failure-domain and serialized:**
- Files: `src/runtime/engine/engine_core.h` (single `worker_`, `execution_mutex_`, `queue_mutex_`, `fail_all_locked`), `src/serve/http_server.cpp` (`engine_failed_` monitor), `apps/serve/main.cpp` (exit 2)
- Why fragile: any exception from the worker that is not recognized as TP transport recovery fails all active/pending requests, marks the Engine failed, stops the accept loop within ~250 ms, and exits the server with status 2; failed CUDA calls abort the process. The entire model execution runs on one worker thread behind one execution mutex, so a latent bug in any family/Ops path is a server-wide outage. Operational docs require a supervisor (`Restart=on-failure`).
- Safe modification: catch and isolate per-request failures where recoverable; preserve the `failed_`/`engine_failed_` contract so the server never claims health after inconsistency; test via `tests/test_serve_engine_failure_real.cpp` and CPU engine tests; keep CUDA error checks fail-fast (documented).
- Test coverage: failure injection and unload tests exist (`tests/test_serve_unload_real.cpp`, `tests/test_serve_engine_failure_real.cpp`), but real-engine tests skip without artifacts/GPU and CI does not run them.

**Two-GPU (tp2) transport and tuning assumptions:**
- Files: `src/ops/common/allreduce.cu`, `src/ops/common/peer_mailbox.cu`, `src/core/tp2/`, `src/models/qwen3_5/program/tp2/`, `src/models/qwen3_5/execution/tp2/`, `src/core/tp2/device_tuning.h`, `docs/maintainer/tensor-parallel.md`
- Why fragile: verified only on 2× RTX 5070 Ti 16 GB without P2P, Linux, CUDA 13.1; P2P-capable pairs and other boards untested by maintainers; transport after startup does not step back up; WSL2 hangs/stalls and DFlash2 intermediate step unverified there; per-GPU schedules/thresholds measured on RTX 5090 and inherited by halves; split projections change summation order/rounding and can drift from single-GPU greedy outputs. `tools/tp2/gate.sh` (~13 minutes) is the required gate for tp2 changes.
- Safe modification: run `tools/tp2/gate.sh` for every tp2 change, keep pointer-exchange/pinned-host invariants, test both transports, and avoid editing shared exchange kernels without confirming two-stream behavior.
- Test coverage: many tp2 CPU/GPU tests exist but require model artifacts; hardware coverage limited to maintainers' pair.

**CUDA kernel ordering/race traps and nondeterministic expert path:**
- Files: `src/core/settled_copy.h`, `src/ops/linear/` (BF16/FP8 TMA paths, see `docs/changelog.md` v0.18.0 race fix), `src/ops/relative_sink_attention/relative_sink_attention_kernels.cu`, `src/ops/sparse_attention/kernels.cu`, `src/models/qwen3_5/execution/qwen4_experts.cpp`, `docs/maintainer/adding-a-model.md` ("Traps")
- Why fragile: custom CUDA kernels rely on stream ordering, barriers before buffer release, and unique mangled names; a barrier/order bug may only show with two streams or run intermittently; expert residency changes numerics because CPU vs GPU summation differs. Traps table records real past failures (`cudaMemcpy` from pageable memory returning early, same mangled kernel name, threshold chosen from few cases, wide kernels releasing buffers before reads order).
- Safe modification: test every new kernel with two concurrent streams, run independent FP32/FP64 oracles for floating-point Ops, freeze expert residency for A/B token comparisons, and follow `docs/maintainer/op-development.md` qualification.
- Test coverage: Op oracle suites exist (`tests/ops/`), but two-stream race coverage is not systematic per kernel and requires maintainer discipline.

**Four model families share infrastructure but diverge in supported features and validation:**
- Files: `src/models/qwen3_5/`, `src/models/glimmer/`, `src/models/inkling2/`, `src/models/mistral5/`, `src/models/families.cpp`, `src/runtime/engine/engine.cpp`, `docs/maintainer/*-model.md`
- Why fragile: family implementations are intentionally explicit and separate; shared contracts are enforced by `EngineFamily` and family-include ratchet (`tools/ratchets/family_include.allow`), but each newer family has different option support/refusals, and some validation is weaker (Inkling quality not measured with GSM8K/MMLU-Pro; Glimmer accuracy measured on first 330 GSM8K and 252 MMLU-Pro questions; Mistral 5 is a preview, `--spec auto`/DFlash2/elastic KV/lossy prefill refused; Mistral 5 `validate_options` hardcodes compute capability 12.0). Mistral 5 synthetic checkpoint generator is not in this repository (README Tests), reducing reproducible test setup.
- Safe modification: take the relevant `docs/maintainer/<family>-model.md` scope/refusal table as the contract, add explicit refusals rather than silent no-ops, keep family headers out of `src/runtime/`/`src/serve/`, and update CMake source manifests explicitly.
- Test coverage: family-specific tests exist, but real-model tests skip without artifact paths; Windows/MSVC builds unverified (README).

**Host memory startup/loading assumptions:**
- Files: `src/artifact/host_residency.cpp`, `src/core/expert_cache.cu`, `src/models/qwen3_5/program/planning/startup.cpp`, `src/models/mistral5/program/planning/startup.cpp`, `docs/serving/capy-flash.md`
- Why fragile: startup checks/guards (`NINFER_RAM_GUARD`, `NINFER_HOST_TIER_RAM_GUARD`, `--host-pinned-max-gib`) interact with CMA/WDDM/WSL2 caps; setting `NINFER_RAM_GUARD=0` disables both check and cap; fallback to pageable RAM changes tokens on streamed prompts and slows decode; `--kv-capacity auto` has only 1 GiB headroom on the bottleneck rank for graph allowances (tp2 known limit).
- Safe modification: preserve guard semantics and printed numbers; test with explicit pinned caps; do not assume MemAvailable includes lockable RAM.
- Test coverage: `tests/test_expert_cache*.cu`, `tests/test_expert_host_pool.cpp`, `tests/test_artifact_host_residency*.cpp`; host-pressure scenarios largely manual.

## Scaling Limits

**Single resident model, no preemption, bounded FIFO, low concurrency:**
- Current capacity: one GPU or two (tp 2) with one resident model per process; `--max-concurrency` 1–16 in Engine (`kMaximumEngineConcurrency`), Qwen/Mistral 8; default 1; pending queue 16; no active-request preemption, no priority/QoS; compact decode batch per round.
- Limit: no large-scale/continuous batching, cross-Engine context stores, or multi-model serving in one process; queue waits up to `--pending-timeout-ms` (default 600,000 ms) then fail. Adding these requires product/contract changes (`docs/maintainer/engine-architecture.md` §1).
- Scaling path: multiple processes/supervisor or profile-specific tuning; any true continuous batching requires redesigning admission/fairness contracts.

**VRAM and host RAM ceilings:**
- Current capacity: 16 GB VRAM minimum per GPU; 2 GPUs max (tp 2); Flash-Next 64.6 GiB page-locked host experts (48 GiB 64 GB edition) + pinned host KV/state tiers; NemoChonk ~46 GiB page-locked experts; 96 GB machine practical for Flash-Next, 60 GiB free for NemoChonk; one Flash-Next process at a time.
- Limit: content/uploads/model choice constrained; long contexts need `--kv-ram-active` and profile-specific capacity (e.g. 1,048,576 tokens for Qwen4-35B-A3B/NemoChonk); Muse Glimmer and Inkling 2 have no Host/disk context-cache tiers; `--kv-capacity auto` relies on headroom (tp2 known limit 1 GiB default / 24 MiB margin).
- Scaling path: larger-VRAM GPUs or reduced host tiers; host-tier/disk-tier support in families that lack it; explicit capacity planning via profiles.

**Serving request/media/memory bounds:**
- Current capacity: request body default 384 MiB (`kDefaultMaxRequestBytes` in `src/serve/serve_options.h`), media acquire default 256 MiB per item (`src/product/media_acquire/acquire.h`), live media 2 GiB, media cache 1 GiB, Responses store 1024 records / 256 MiB, JSON depth 5000, HTTP thread pool = `max_concurrency + max_pending_requests + 1`, streaming requests occupy HTTP threads.
- Limit: long-lived streams and large media can exhaust threads/memory; constrained by these flags; defaults documented in `docs/serving/options.md`.
- Scaling path: tune limits per workload, supervise restarts, external proxy for TLS/multi-client.

**Platform/architecture lock-in:**
- Current capacity: Linux x86_64 (tested Ubuntu), CUDA 13.1 toolkit/R580+ driver, `sm_120a` only; CMake `FATAL_ERROR` for any `CMAKE_CUDA_ARCHITECTURES` other than `120a`; native Windows build exists only as external community port; Inkling 2 not built with MSVC/Windows; Windows/WSL2 page-locked caps.
- Limit: cannot run on other GPU architectures or standard CI runners; no ARM/Linux variants.
- Scaling path: explicit new architecture support requires kernel/layout validation and CMake changes; keep local CPU-only test labeling for machines without CUDA.

## Dependencies at Risk

**CUDA 13.1 / `sm_120a` / NVIDIA driver R580+ lock-in:**
- Risk: `CMakeLists.txt` hard-rejects non-`120a` builds; `src/models/mistral5/program/planning/startup.cpp` also hard-checks compute capability 12.0; release binaries link a bundled `libcudart.so.13` (`tools/release/README-release.md`) and require fast-evolving drivers.
- Impact: older/newer GPUs and non-Blackwell systems cannot build or run; CI cannot exercise CUDA without matching hardware.
- Migration plan: treat new architectures as explicit product changes with per-architecture kernels/selectors; keep CPU-only test subset (`ctest -L cpu`) runnable.

**Vendored `third_party` libraries and custom fork provenance:**
- Risk: `llama-jinja`, `xgrammar`, `cpp-httplib`, `spdlog`, `nlohmann`, `utf8proc`, `ggml-iq` are pinned in-tree with no automated updates; `xgrammar` comes from a custom fork (`Neroued/ninfer 77c2e5e2` in `cmake/Dependencies.cmake`) and carries TODOs; `llama-jinja` carries TODOs/FIXMEs (Unicode, case-sensitive filters). They are excluded from lint/typos (`exclude: ^third_party/` in `.pre-commit-config.yaml`).
- Impact: security/bug fixes upstream require manual tracking; custom fork may diverge; parser/grammar edge cases remain (documented as bounded client input, but limited schema keywords).
- Migration plan: record revisions and local patches, review upstream periodically, keep `tools/check_docs.py` coverage for documented behavior.

**System library/ABI dependencies for release binaries:**
- Risk: release binaries link distribution FFmpeg (`libavcodec`, `libavformat`, `libavutil`, `libswscale`) and `libcurl>=7.85` (`cmake/Dependencies.cmake`, `Dockerfile`, `tools/release/README-release.md`); built on Ubuntu 24.04, so other distributions need source builds or the Docker image.
- Impact: runner portability limited; media acquisition requires libcurl API floor.
- Migration plan: document supported distro; build static/containerized distributions if needed.

**Python tooling environment drift:**
- Risk: conversion/reference tools depend on Python 3.11 plus PyTorch/NumPy (`tools/convert/`, `tools/ref_*/`), while CMake finds any Python 3 (`tests/README.md`, `docs/maintainer/build-system.md`) and only `ruff.toml` lints Python. `tools/ref_gl/frontend_fixtures.py` even defaults `--vllm-ref` to a developer path `/home/feyd/capy-flash/dev/gl/vllm-ref`.
- Impact: conversion tests and reference comparisons can fail or silently use wrong interpreter/paths; reproducibility depends on maintainer environment.
- Migration plan: document/version the Python env; remove machine-specific defaults or make them required flags; keep `py_compile`/ruff in pre-commit.

## Missing Critical Features

**Per-family capability gaps documented in model references:**
- Problem: family feature sets are intentionally partial; requests using unsupported options are refused at startup/request time, not silently ignored.
- Files: `README.md` per-model "What it does not do"/"Limits"; `docs/maintainer/mistral5-model.md` (Scope table), `docs/maintainer/inkling2-model.md`, `docs/maintainer/glimmer-model.md`, `docs/maintainer/qwen4-exp-model.md`
- Blocks:
  - Mistral 5 (`src/models/mistral5/`): no elastic KV, no DFlash2, no `--spec auto`, no `--lm-head-draft`, no lossy prefill (`--q8-a8`, `--attn-pv-f16acc`, `--tp-ar-payload int8`), `--kv-dtype` other than config BF16, no `--rope-yarn-factor`, `--mask-scripts`, loop contrast; images only in user messages with tower; no video; no CausalScoring of images; `tool_choice` automatic only.
  - Inkling 2 (`src/models/inkling2/`): no video; `--lm-head-draft` refused; context cache with >1 request refused; >16 requests; one 16 GB card; `tool_choice` other than automatic; RAM/disk tiers of context cache and shared prefixes refused; `--kv-dtype` other than bf16 refused; no continuing final assistant message; empty-reply EOS guard off; quality not measured with GSM8K/MMLU-Pro.
  - Qwen4-35B-A3B (`src/models/qwen3_5/`): one GPU unsupported; CPU routed experts implement Flash-Next geometry only; images together with `--kv-ram-active` untried; quantized projections reduce precision (KL 0.095).
  - Muse Glimmer 1.5 (`src/models/glimmer/`): no video; images only with added tower; two 16 GB GPUs; BF16 KV only; no Host/disk context-cache tiers; profile one request at a time; quality measured only on 330 GSM8K/252 MMLU-Pro/agentic subset.
  - `ninfer-perplexity` / CLI: video and images not supported in perplexity (`README.md` line ~450).

**Experimental or lossy features off by default and unqualified at scale:**
- Problem: `--rope-yarn-factor > 1` quality past native window is not measured; `--q8-a8`, `--attn-pv-f16acc`, `--tp-ar-payload int8` change numerics with documented small perplexity/accuracy deltas; `--attn-pv-f16acc` can overflow FP16 tile accumulation for large values (`docs/capy-flash/diagnostics.md`); multiple expert-offload modes change tokens depending on residency/timing.
- Files: `src/serve/serve_options.cpp`, `docs/serving/options.md`, `docs/capy-flash/diagnostics.md`, `src/models/qwen3_5/program/validation_hooks.cpp`
- Blocks: cannot be treated as default precision; validation gate `NINFER_QWEN4_VALIDATION` protects token-changing knobs from accidental server use; AGENTS.md defines full GSM8K/MMLU-Pro evidence requirements for precision reductions.

**No automated CI build/test workflow:**
- Problem: `.github/workflows/lint.yml` is the only GitHub Actions workflow; it runs pre-commit/ratchets/docs checks on changed files. No CI job builds C++/CUDA or runs tests/benchmarks.
- Files: `.github/workflows/lint.yml`, `.github/`, `tools/tp2/gate.sh` (manual shared gate)
- Blocks: regressions are caught only by local/hosted runs on maintainer hardware; PRs lack automated compile/test signal; GPU/real-artifact tests cannot run on standard runners anyway.

## Test Coverage Gaps

**CI only runs lint/docs/ratchets, not builds or tests:**
- What's not tested: compilation, C++/CUDA tests, Python suites, serving protocol integration in automation.
- Files: `.github/workflows/lint.yml`, `.pre-commit-config.yaml`, `tools/check_ratchets.py`, `tools/check_docs.py`
- Risk: compile breaks and behavior regressions merge unless maintainers run locally; pre-commit hooks only cover changed files in PRs.
- Priority: High

**Real-model/engine tests skip silently without artifacts or matching hardware:**
- What's not tested by default: Engine integration, tensor-parallel, Vision, MTP/DFlash2, serving failure/unload, and context-cache scenarios that require full artifacts (`NINFER_TEST_ARTIFACT`, `NINFER_TEST_QWEN4_ARTIFACT`, `NINFER_TEST_INKLING2_ARTIFACT`, `NINFER_TEST_INKLING2_SYNTH_ARTIFACT`, `NINFER_TEST_MISTRAL5_ARTIFACT`, `NINFER_TEST_M5_ARTIFACT`, `NINFER_TEST_M5_SYNTH_{CHECKPOINT,OPS}`, `NINFER_TEST_GLIMMER_ARTIFACT`, `NINFER_TEST_GLIMMER_SYNTH_ARTIFACT`, `NINFER_TEST_GLIMMER_VISION_ARTIFACT`, tokenizer dirs, `NINFER_TEST_CONSTRAINT_*`). `tests/models/qwen3_5/single_device_fit.h` lets too-large tests skip; `tests/test_request_json_depth.cpp` skips without `NINFER_TEST_TOKENIZER_DIR`.
- Files: `tests/CMakeLists.txt`, `tests/cmake/TestLabels.cmake`, `tests/cmake/ConstraintTests.cmake`, `tests/models/*/tests.cmake`, `tests/test_serve_*_real.cpp`, `tests/README.md`, `README.md` ("Tests")
- Risk: large portions of runtime, synthetic/real model behavior, and GPU kernel paths are only exercised on maintainer machines with configured artifacts; CPU-labeled subset (`ctest -L cpu`) is smaller.
- Priority: High

**Mistral 5 synthetic checkpoint generator is not in the repository:**
- What's not tested: reproducible Mistral 5 loading/forward/engine tests from a synthetic checkpoint; README says the generator for `NINFER_TEST_MISTRAL5_ARTIFACT`/`NINFER_TEST_M5_SYNTH_*` is not in the repository.
- Files: `README.md` ("Tests"), `docs/maintainer/mistral5-model.md`, `tests/models/mistral5/tests.cmake`
- Risk: a new maintainer cannot regenerate the test artifacts; coverage depends on unpublished local fixtures.
- Priority: Medium

**Python suites and app/web UI run outside CTest with no CI gate:**
- What's not tested: `tests/artifact`, `tests/convert` (pytest), `app/tests` (unittest, standard library only), `tests/test_agentic_measurement.py`, `tests/test_long_context.py`; `app/web/*.js` has no automated test harness.
- Files: `tests/README.md`, `app/tests/`, `app/web/`, `.github/workflows/lint.yml` (lint only)
- Risk: conversion/artifact interop, app local API/auth guard, and frontend rendering regressions are caught only when maintainers remember to run them.
- Priority: Medium

**Two-stream kernel race and ordering coverage is not systematic:**
- What's not tested: every wide/tensor-core kernel under concurrent streams and barrier-before-release ordering; the `docs/maintainer/adding-a-model.md` traps explicitly require two-stream testing of new kernels, and the changelog records a BF16/FP8 TMA race fixed in v0.18.0.
- Files: `docs/maintainer/adding-a-model.md` ("Traps"), `src/ops/linear/`, `src/ops/`, `tests/ops/README.md` / `tests/ops/`
- Risk: kernel ordering/race regressions can be intermittent and pass single-stream tests.
- Priority: High (kernel changes are high blast radius: tokens/speed)

**Model quality/benchmark validation is manual and incomplete for some families:**
- What's not tested: GSM8K/MMLU-Pro and agentic benchmarks are not automated in CI; Inkling 2 quality was not measured with these benchmarks; Glimmer/Mistral measured only on subsets; Flash-Next multi-request and long-context behaviors depend on manual benchmarks/reports.
- Files: `README.md`, `docs/changelog.md`, `docs/reports/agentic-bench.md`, `docs/maintainer/*-model.md`, `bench/`
- Risk: precision/rounding or speculative-decoding changes can regress quality without an automated signal; AGENTS.md requires explicit paired benchmarks before release for precision changes.
- Priority: Medium

**Serving concurrency/cancellation edge coverage depends on real artifacts:**
- What's not tested: HTTP streaming cancellation/disconnect, queue timeout, media fetch cancellation/timeouts, multi-client loading and unload under real engine; CPU protocol tests cover parsing only; engine failure tests require artifacts (`tests/test_serve_engine_failure_real.cpp`, `tests/test_serve_unload_real.cpp`, `tests/test_http_error_handler.cpp`, `tests/test_http_transport.cpp`).
- Files: `src/serve/generation_service.cpp`, `src/serve/http_server.cpp`, `tests/test_serve_*_real.cpp`, `tests/test_http_*.cpp`
- Risk: transport/cancellation regressions may only appear with a live model and GPU; CI has no such job.
- Priority: Medium

---

*Concerns audit: 2026-12-25*
