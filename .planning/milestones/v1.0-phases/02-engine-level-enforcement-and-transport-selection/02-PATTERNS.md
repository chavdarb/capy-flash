# Phase 02: Engine-Level Enforcement and Transport Selection - Pattern Map

**Mapped:** 2026-12-25
**Files analyzed:** 20
**Analogs found:** 20 / 20 (3 new files have role-match analogs, none exact)

All analog paths below are git-tracked source (verified with `git ls-files -- <path>`).
New files proposed by `02-RESEARCH.md` (`src/ops/common/peer_access_policy.h`,
`src/models/lanes/tp2_transport.h`, `tests/test_peer_access_policy.cpp`) are not tracked yet;
every *analog* path named below is tracked.

## File Classification

| New/Modified File | Role | Data Flow | Closest Analog | Match Quality |
|-------------------|------|-----------|----------------|---------------|
| `include/ninfer/types.h` | public status/config struct | request-response (status publication) | same file: `LoadSummary::peer_access` + `tp_mailbox_fallback` (lines 1818-1845) | exact (in-file) |
| `include/ninfer/ops/allreduce.h` | ops public API header | request-response (setup call) | same file: `enable_peer_access` declaration (lines 99-107) | exact (in-file) |
| `src/core/device.h` | core state struct | transform (execution fact) | same file: `ExecutionContext` (lines 55-72) | exact (in-file) |
| `src/ops/common/peer_access_policy.h` **(new)** | ops policy unit | state-transition (probe/enable/active-disable) | `src/models/qwen3_5/program/tp2/eager_transport.h` (CUDA-free header decision) + `src/ops/common/math.h` (CUDA-free header) | role-match |
| `src/ops/common/allreduce.cu` | ops CUDA binding | state-transition / request-response | same file: `enable_peer_access` (220-264), `pair_can_access_peer` (376-381), `HostExchange` ctor (428-487) | exact (in-file) |
| `src/runtime/engine/engine.cpp` | runtime Engine startup | request-response (startup policy application) | same file: `initialize_execution` (25-31) + `Engine::Impl` (132-151) | exact (in-file) |
| `src/models/qwen3_5/program/tp2/program_impl_tp2.cpp` | model Program | transform (transport selection) | same file: `construct_tensor_parallel` eager block (219-284) | exact (in-file) |
| `src/models/mistral5/program/tp2/program_impl_tp2.cpp` | model Program | transform (transport selection) | same file: eager block (119-175) | exact (in-file) |
| `src/models/inkling2/program/execution.cpp` | model Program | transform (lane transport selection) | same file: tp 2 constructor block (144-166) and `tp_transport` (640-661) | exact (in-file) |
| `src/models/glimmer/program/execution.cpp` | model Program | transform (lane transport selection) | same file: tp 2 constructor block (152-171) and `tp_transport` (635-644) | exact (in-file) |
| `src/models/lanes/tp2_transport.h` **(new)** | shared lane helper | transform (boolean decision) | `src/models/lanes/no_shared_prefixes.h` (small shared lanes header) + `src/models/qwen3_5/program/tp2/eager_transport.h` (CUDA-free constexpr table) | role-match |
| `src/product/logging/startup_log.cpp` | product logger renderer | request-response (log rendering) | same file: `StartupLogRenderer::engine_ready` (284-357) | exact (in-file) |
| `src/serve/operational_log.cpp` | serve logger renderer | request-response (log rendering) | same file: `log_tensor_parallel` (181-244) | exact (in-file) |
| `tests/test_peer_access_policy.cpp` **(new)** | test (host policy matrix) | state-transition | `tests/test_tp2_eager_transport.cpp` (matrix + `check`) + `tests/ops/test_allreduce.cpp:830-849` (skip 77) | role-match |
| `tests/test_tp2_eager_transport.cpp` | test (host decision matrix) | transform | same file: existing 2×2×env matrix (30-98) | exact (in-file) |
| `tests/test_pretty_logging.cpp` | test (log rendering) | request-response | same file: `engine_ready` capture block (105-153) + `line_count` (73-75) | exact (in-file) |
| `tests/cmake/RuntimeTests.cmake` | config (test registration) | — | `ninfer_tp2_eager_transport_test` entry (25-27) | exact (in-file) |
| `tests/cmake/TestLabels.cmake` | config (test labels) | — | `NINFER_CPU_TESTS` alphabetical list (95-115) | exact (in-file) |
| `tests/ops/test_*.cpp` (11 call sites) | test (GPU Op tests) | request-response (setup) | `tests/ops/test_allreduce.cpp:843-850` | exact (in-list) |
| `tests/models/*` drivers (6 call sites) | test (model drivers) | request-response (setup) | `tests/models/inkling2/inkling2_tf_driver.cpp:418-424` | exact (in-list) |

---

## Pattern Assignments

### `include/ninfer/types.h` (public status struct, status publication)

**Analog:** same file, `LoadSummary` at lines 1818-1845 (`peer_access` at 1819-1821; warning-string
analog `tp_mailbox_fallback` at 1830-1832).

**Placement pattern** (lines 1818-1832):
```cpp
    std::vector<LoadDeviceSummary> devices; // One entry per tensor-parallel rank.
    // tp 2: the driver granted direct peer access between the two devices. When false every
    // cross-device transfer is staged through Host memory by CUDA. Always false at tp 1.
    bool peer_access = false;
    ...
    // Why the mailbox was dropped or narrowed (the probe "timed out" or "took N ms", or an exchange
    // timed out in a graph's first launch; steps joined by "; then "); empty otherwise.
    std::string tp_mailbox_fallback;
```

**Pattern to copy (D-01, D-02, RPT-01):**
- Update the `peer_access` comment to mean **effective direct peer access active** (not "the driver
  granted"), keeping `bool peer_access = false;`.
- Add immediately adjacent `bool peer_access_disabled = false;` with comment: `true` only at tp 2
  when configuration disabled P2P; driver-denied/mapping-failed and tp 1 are `false`; never derive
  it from `!peer_access`.
- For the D-05 active-disable warning, add a default-empty `std::string` field (e.g.
  `peer_access_warning`) beside `tp_mailbox_fallback`, matching that field's "empty otherwise"
  comment style. This is the logger-ratchet-safe channel (see Shared Patterns: Warning channel).
- Do not add an enum/mode vocabulary; the user chose the two booleans (D-01).

---

### `include/ninfer/ops/allreduce.h` (ops public API header, setup call)

**Analog:** same file, `enable_peer_access` declaration and contract comment at lines 99-107:
```cpp
// Probes cudaDeviceCanAccessPeer in both directions and enables peer access on both devices only
// when both directions report support; a device that already had peer access enabled is left
// alone. Returns true when direct P2P is active for the pair, false when the driver denies it and
// the collectives below will therefore run over CUDA's host-staged transfer. Never fails on
// denial: the staged path is a supported transport, not an error.
//
// Call once during setup. cudaDeviceEnablePeerAccess is a context-level operation, not
// stream-ordered and not graph-capturable; it must never appear in a hot path.
bool enable_peer_access(const ExecutionContext& ec);
```

**Pattern to copy (D-08, D-09, `AGENTS.md` change consistency):**
- Replace `enable_peer_access(const ExecutionContext&)` with a single **policy-aware ops entry
  point** taking the mutable `ExecutionContext&` and the resolved permission `bool allow` and
  returning the policy result (`active`, `disabled_by_configuration`, `warning`). It publishes the
  effective fact onto `ec.peer_access`. Exact name is discretion (e.g.
  `PeerAccessResult configure_peer_access(ExecutionContext& ec, bool allow)`); do not keep a
  compatibility alias.
- Document both branches: allowed = current probe/enable/rollback behaviour; configured disabled =
  no probe, no enable, sync both devices then disable both directions, tolerate
  `cudaErrorPeerAccessNotEnabled`, warn on unexpected failure without failing startup.
- Keep the note that the call is setup-only and context-level, not stream-ordered/capturable.

---

### `src/core/device.h` (core state struct, execution fact)

**Analog:** same file, `ExecutionContext` at lines 55-72:
```cpp
// One process, up to two CUDA devices. dev[0..tp-1] hold constructed DeviceContext instances;
// the remaining slots stay empty. tp == 1 is the single-device configuration; tp == 2 is the
// two-device tensor-parallel configuration consumed by the collectives in ninfer/ops/allreduce.h;
// the Engine builds one from EngineOptions::devices.
struct ExecutionContext {
    std::array<std::optional<DeviceContext>, 2> dev;
    int tp = 1;
    ...
```

**Pattern to copy (D-08):**
```cpp
struct ExecutionContext {
    std::array<std::optional<DeviceContext>, 2> dev;
    int tp = 1;
    // Effective direct peer access for tp 2, published once by Engine startup (or a test driver)
    // through the policy-aware ops entry point. False until set; always false at tp 1.
    bool peer_access = false;
    ...
```
- Default member initializer `= false` means `ExecutionContext::ExecutionContext(device_ids)` in
  `src/core/device.cu:88-127` needs no change.
- Do **not** re-probe here. `src/core/device.h` includes `<cuda_runtime.h>` (line 3), which is why
  the new CUDA-free policy unit must not include this header.
- The `ExecutionContext` constructor's postcondition (rank 0 current, `device.cu:122-126`) must
  still hold after policy application: the policy seam restores the previous current device.

---

### `src/ops/common/peer_access_policy.h` (new, ops policy unit, state-transition)

**Analogs:**
- `src/models/qwen3_5/program/tp2/eager_transport.h` (lines 1-41): header-only, CUDA-free,
  documented decision + `[[nodiscard]] constexpr` function.
- `src/ops/common/math.h` (lines 1-11): header-only host/device-safe header guarded by
  `#if defined(__CUDACC__)` macros, no CUDA runtime include.

**Header shape to copy** (`eager_transport.h:1-41`):
```cpp
#pragma once

// The transports of the tp 2 Program's EAGER collectives (prefill), decided once at construction
// ...
// Header-only and free of CUDA so that the decision table is unit-tested on the host (...).

#include <string_view>

namespace ninfer::models::qwen3_5::detail {
...
[[nodiscard]] constexpr Tp2EagerTransport
tp2_eager_transport(...) noexcept { ... }
}
```

**Design contract (D-07, D-04, D-05; RESEARCH Pattern 1 lines 256-297):**
- Own the decision logic in a CUDA-free unit. It must **not** include `<cuda_runtime.h>` or
  `core/device.h`; use plain device ids, plain integer statuses, and injected callbacks:
  - save/restore current device (`get_device`/`set_device`)
  - per-device `synchronize_device`
  - `can_access_peer`, `enable_peer_access`, `disable_peer_access`
  - `clear_last_error` (`cudaGetLastError` returns + resets)
  - `error_name(status)`, `error_string(status)` (bound to `cudaGetErrorName`/`cudaGetErrorString`)
- Do **not** name `cudaError_t`/`cudaSuccess` etc. in this file; classify statuses through small
  injected codes or an enum (success, already-enabled, not-enabled, map-failed, memory-allocation,
  too-many-peers).
- Result struct: `{ bool active; bool disabled_by_configuration; std::string warning; }`.
- Behaviour to implement and expose for the host test:
  1. tp != 2 or malformed/duplicate/empty device slots → early `{false, false, {}}`, **zero** driver
     calls.
  2. Configured disabled (tp 2): **zero** `can_access_peer`, **zero** `enable_peer_access`; save
     current device; for each rank `set_device` + `synchronize_device`; then for each rank
     `set_device` + `disable_peer_access(peer)` in both directions; `NotEnabled` = success +
     `clear_last_error`; unexpected sync/disable/clear error appends a warning naming device(s) and
     driver error name/string, clears best-effort, never throws; restore previous device;
     `{false, true, warning}`.
  3. Allowed (tp 2): same probe-both → enable-both → rollback semantics as current
     `allreduce.cu:220-264` (asymmetric → false; `AlreadyEnabled` tolerated + sticky error cleared;
     mapping-failure class rolls back already-enabled direction and returns
     `MappingFailed`/warning); restore previous device; `{true, false, {}}` on success.
  4. tp 1: never touches drivers; `{false, false, {}}`.
- Comments describe code as it is: no dates, versions, measurement IDs, or history (repo ratchet).

---

### `src/ops/common/allreduce.cu` (ops CUDA binding, state-transition)

**Analog:** same file. Read all of these excerpts before editing:

**Current `enable_peer_access`** (lines 220-264):
```cpp
bool enable_peer_access(const ExecutionContext& ec) {
    if (ec.tp != 2 || !ec.dev[0].has_value() || !ec.dev[1].has_value()) { return false; }
    const int pair[2] = {ec.dev[0]->device, ec.dev[1]->device};
    if (pair[0] == pair[1]) { return false; }

    int forward = 0;
    int reverse = 0;
    CUDA_CHECK(cudaDeviceCanAccessPeer(&forward, pair[0], pair[1]));
    CUDA_CHECK(cudaDeviceCanAccessPeer(&reverse, pair[1], pair[0]));
    // Asymmetric support is not a usable transport for a symmetric collective: fall back to the
    // staged path rather than enabling one direction only.
    if (forward == 0 || reverse == 0) { return false; }

    const CurrentDeviceGuard guard;
    for (int rank = 0; rank < 2; ++rank) {
        CurrentDeviceGuard::set(pair[rank]);
        const cudaError_t status = cudaDeviceEnablePeerAccess(pair[1 - rank], 0);
        if (status == cudaErrorPeerAccessAlreadyEnabled) {
            // Already enabled by an earlier call; clear the sticky runtime error so the next
            // cudaGetLastError() in an unrelated launcher does not observe it.
            cudaGetLastError();
            continue;
        }
        // #41: the driver may advertise peer access and still fail to map the peer's memory ...
        if (status == cudaErrorMapBufferObjectFailed || status == cudaErrorMemoryAllocation ||
            status == cudaErrorTooManyPeers) {
            cudaGetLastError();
            for (int done = 0; done < rank; ++done) {
                CurrentDeviceGuard::set(pair[done]);
                (void)cudaDeviceDisablePeerAccess(pair[1 - done]);
                cudaGetLastError();
            }
            std::fprintf(stderr,
                         "tensor parallel: peer access between devices %d and %d failed (%s); "
                         "using the host-staged path (p2p off). Under VFIO, grow the GPUs' BAR1 "
                         "on the host (see docs/serving.md)\n",
                         pair[0], pair[1], cudaGetErrorString(status));
            return false;
        }
        CUDA_CHECK(status);
    }
    return true;
}
```

**Current capability probe + receive-kernel decision** (lines 375-381, 467-469):
```cpp
// The same rule as enable_peer_access(): P2P only when both directions report support.
bool pair_can_access_peer(int a, int b) {
    int forward = 0, reverse = 0;
    CUDA_CHECK(cudaDeviceCanAccessPeer(&forward, a, b));
    CUDA_CHECK(cudaDeviceCanAccessPeer(&reverse, b, a));
    return forward != 0 && reverse != 0;
}
...
    receive_by_kernel_ =
        xin_kernel_enabled() && !pair_can_access_peer(ec.dev[0]->device, ec.dev[1]->device);
    calls_by_kernel_ = read_by_kernel && receive_by_kernel_;
```

**Pattern to copy (D-04, D-07, D-08, Pitfalls 2/3/10):**
- Replace `enable_peer_access` with the policy-aware function declared in `allreduce.h`. In this
  `.cu` file, bind `PeerAccessOps` to the real CUDA runtime calls (`cudaGetDevice`,
  `cudaSetDevice`, `cudaDeviceSynchronize`, `cudaDeviceCanAccessPeer`,
  `cudaDeviceEnablePeerAccess`, `cudaDeviceDisablePeerAccess`, `cudaGetLastError`,
  `cudaGetErrorName`, `cudaGetErrorString`) and call the CUDA-free policy unit. Preserve the
  exact mapping-failure `std::fprintf(stderr, ...)` message (D-02) — this file already uses all
  3/3 allowed `fprintf(stderr)` occurrences (lines 87, 254, 295), so emit the D-05 warning through
  the returned result/warning string, not a new `fprintf`.
- The CUDA binding owns `CurrentDeviceGuard` (lines 80-99) or exposes save/restore through the
  ops table, ensuring the current device is restored.
- `HostExchange::HostExchange` line 467-469: replace
  `!pair_can_access_peer(ec.dev[0]->device, ec.dev[1]->device)` with `!ec.peer_access`, preserving
  `xin_kernel_enabled()` and `calls_by_kernel_` semantics. Remove `pair_can_access_peer` (no other
  production caller).
- Do **not** change `pull_peer` (lines 73-76, UVA `cudaMemcpyAsync`) or
  `memcpy_device_async` (`src/core/device.cu:61-79`, `cudaMemcpyPeerAsync`) — active disable makes
  the driver stage them; VMM paths depend on them.
- Do not gate `PeerMailbox` on P2P.

---

### `src/runtime/engine/engine.cpp` (runtime Engine startup, startup policy application)

**Analog:** same file, `initialize_execution` (lines 22-31) and `Engine::Impl` (132-151):
```cpp
// One DeviceContext per tensor-parallel rank (normalized options.devices), rank 0 current. At tp 2
// direct peer access is enabled when both directions support it; otherwise the collectives copy
// through CUDA's host-staged transfer, which is equally correct. `peer_access` receives which.
ExecutionContext initialize_execution(const EngineOptions& options, bool& peer_access) {
    StartupPhaseScope phase(options.startup_observer, StartupPhase::CudaInitialize);
    ExecutionContext execution(options.devices);
    peer_access = execution.tp == 2 && ops::enable_peer_access(execution);
    phase.complete();
    return execution;
}
```
```cpp
    explicit Impl(EngineOptions engine_options)
        : options(runtime::normalize_engine_options(std::move(engine_options))),
          execution(initialize_execution(options, peer_access)) {
        nvtx::ScopedRange load_range(nvtx::Name::EngineLoad, nvtx::Category::Runtime);
        family              = models::family_of(options.artifact_path).start(options, execution);
        load                = family->load_summary();
        load.cuda_sync_mode = execution.primary().sync_mode();
        load.peer_access    = peer_access;
        sampling_defaults   = family->sampling_defaults();
    }

    EngineOptions options;
    bool peer_access = false;   // Declared before `execution`, whose initializer writes it.
    ExecutionContext execution; // Rank 0 owns scheduling and sampling.
```

**Pattern to copy (D-01, D-06, D-08, Pitfall 5):**
- `normalize_engine_options` (Phase 1, `engine_options.cpp:53-63`) already leaves a concrete
  `bool` in `options.allow_peer_access` at tp 2. Feed that into the policy-aware ops entry point
  once inside `initialize_execution`, after constructing `ExecutionContext`:
  - `tp == 2`: `ops::configure_peer_access(execution, *options.allow_peer_access)` (use
    `has_value()` check defensively; tp 1 skips policy entirely).
  - tp 1: no policy call; `execution.peer_access == false`.
- Store the policy result (e.g. `ops::PeerAccessResult peer_access_result` or
  `bool peer_access` + `bool peer_access_disabled` + `std::string warning`, declared before
  `execution` per the existing member-order comment) instead of the old bool out-param.
- After `family->load_summary()`:
  ```cpp
  load.peer_access          = execution.peer_access;       // active direct P2P
  load.peer_access_disabled = peer_access_result.disabled_by_configuration; // false at tp 1
  load.peer_access_warning  = std::move(peer_access_result.warning);        // D-05 channel
  ```
- Update the stale comments on `initialize_execution` (they currently describe the old
  `bool& peer_access` flow); comments must describe the new code only (no history/dates).

---

### `src/models/qwen3_5/program/tp2/program_impl_tp2.cpp` (model Program, transport selection)

**Analog:** same file, lines 214-225:
```cpp
            // enable_peer_access() only reports here: the Engine enabled it already, idempotently.
            ...
            const char* host_exchange_env = std::getenv("NINFER_TP_HOST_EXCHANGE");
            const char* peer_overlap_env  = std::getenv("NINFER_TP_PEER_OVERLAP");
            const bool peer_access        = ops::enable_peer_access(*execution_context);
            const Tp2EagerTransport eager =
                tp2_eager_transport(peer_access, plan.inputs.elastic_kv.enabled,
                                    host_exchange_env ? host_exchange_env : "",
                                    peer_overlap_env ? peer_overlap_env : "");
```

**Pattern to copy (D-08, ENF-01):**
- Replace `const bool peer_access = ops::enable_peer_access(*execution_context);` with
  `const bool peer_access = execution_context->peer_access;`.
- Remove the "enable_peer_access() only reports here..." sentence and replace with a comment stating
  the fact comes from the Engine startup policy on `ExecutionContext` (no history reference).
- Keep everything else unchanged: `NINFER_TP_HOST_EXCHANGE`/`NINFER_TP_PEER_OVERLAP` reads (do not
  add `getenv`; guard counts `getenv`), `tp2_eager_transport(...)`, HostExchange/PeerLanes
  attachment, mailbox attachment (lines 285-320), and `TpTransportStatus` strings (lines 272-283)
  — those already derive from `eager.host_exchange` / `eager.peer_lanes_direct`, so they truthfully
  report the selected path under disabled P2P (D-11).

---

### `src/models/mistral5/program/tp2/program_impl_tp2.cpp` (model Program, transport selection)

**Analog:** same file, lines 116-120:
```cpp
            // enable_peer_access() only reports here: the Engine enabled it already, idempotently.
            // With peer access and no HostExchange the split-phase sums take ops::PeerLanes (the
            // direct copy on a side stream per rank), as eager_transport.h decides.
            const bool peer_access        = ops::enable_peer_access(*execution_context);
            const Tp2EagerTransport eager = tp2_eager_transport(peer_access);
```

**Pattern to copy (D-08):** replace with
`const bool peer_access = execution_context->peer_access;` and update the comment to name the
Engine-startup fact on `ExecutionContext`. Keep `eager_transport` status at lines 174-175 and mailbox
attachment at 176+ unchanged.

---

### `src/models/inkling2/program/execution.cpp` (model Program, lane transport selection)

**Analog:** same file, lines 144-166:
```cpp
        if (tp_ == 2) {
            const bool peer_access = ops::enable_peer_access(execution_);
            events_.emplace(execution_);
            if (!peer_access) {
                // Page-locked once, for the widest call ...
                ...
                events_->attach_host_exchange(&*exchange_);
            }
        }
```
And status lines 652-659:
```cpp
        if (tp_ != 2) { return out; }
        out.eager_transport = exchange_ ? "pinned host exchange" : "direct peer copies";
        if (layout_.cuda_graph) {
            out.transport  = "mailbox";
            out.slot_bytes = kMailboxSlotBytes;
        } else {
            out.transport = out.eager_transport;
        }
        return out;
```

**Pattern to copy (D-08, D-10):**
- Read `execution_.peer_access` instead of `ops::enable_peer_access(execution_)`.
- Replace `if (!peer_access)` with the shared lane-family helper from `src/models/lanes/tp2_transport.h`
  (D-10), e.g. `if (lanes::tp2_uses_host_exchange(execution_.peer_access))`.
- Keep `TpTransportStatus` derivation unchanged (it already reflects `exchange_`, so disabled mode
  reports `pinned host exchange` and `mailbox` stays attached when graphs are on).

---

### `src/models/glimmer/program/execution.cpp` (model Program, lane transport selection)

**Analog:** same file, lines 152-171 and 635-644:
```cpp
        if (tp_ == 2) {
            const bool peer_access = ops::enable_peer_access(execution_);
            events_.emplace(execution_);
            if (!peer_access) {
                // Page-locked once, for the widest call ...
                const auto capacity = exec::host_exchange_capacity(...);
                try {
                    exchange_.emplace(execution_, capacity, std::size_t(1) << 20);
                } catch (...) { ... }
                events_->attach_host_exchange(&*exchange_);
            }
        }
```
```cpp
        if (tp_ != 2) { return out; }
        out.eager_transport = exchange_ ? "pinned host exchange" : "direct peer copies";
```

**Pattern to copy (D-08, D-10):** identical to Inkling 2: read `execution_.peer_access`, branch on
the shared `lanes` helper predicate, leave the transport status derivation and mailbox untouched.
Do not include Inkling 2 headers; the shared helper is in `src/models/lanes/` (allowed by
`src/models/CMakeLists.txt:39`).

---

### `src/models/lanes/tp2_transport.h` (new, shared lane helper, boolean decision)

**Analogs:**
- `src/models/lanes/no_shared_prefixes.h` (lines 1-11): small shared header in
  `namespace ninfer::models::lanes` under `src/models/lanes/`, included by the lane families.
- `src/models/qwen3_5/program/tp2/eager_transport.h` (lines 1-41): CUDA-free header holding only
  the explicit decision.

**Pattern to copy (D-10):**
```cpp
#pragma once

// The tp 2 lane families' (Inkling 2, Glimmer) identical eager transport decision: without
// effective direct peer access the pinned-host HostExchange carries the collective; with it the
// direct per-rank path stays. Header-only and free of CUDA so the decision is host-tested.
namespace ninfer::models::lanes {

[[nodiscard]] constexpr bool tp2_uses_host_exchange(bool peer_access) noexcept {
    return !peer_access;
}

} // namespace ninfer::models::lanes
```
- Keep transport selection family-explicit; this shared file holds only the identical predicate.
- Include it from both `inkling2/program/execution.cpp` and `glimmer/program/execution.cpp`.
- Host-test it from `tests/test_tp2_eager_transport.cpp` (or a sibling host test).

---

### `src/product/logging/startup_log.cpp` (product logger renderer, log rendering)

**Analog:** same file, `StartupLogRenderer::engine_ready` at lines 284-357; the 2-device gate is at
lines 293-307:
```cpp
void StartupLogRenderer::engine_ready(const LoadSummary& load) {
    impl_->progress->clear();
    const double total_seconds = impl_->engine_elapsed_ns != 0
                                     ? static_cast<double>(impl_->engine_elapsed_ns) * 1.0e-9
                                     : load.load_seconds;
    // `weights` is the host-to-device transfer total; at tp 2 the rank lines below split it.
    impl_->logger->info("engine ready | {} | total {} | weights {} | CUDA sync {}",
                        format_pretty_text(load.model_name), format_pretty_duration(total_seconds),
                        format_pretty_bytes(load.host_to_device_bytes), load.cuda_sync_mode);
    if (load.devices.size() > 1) {
        for (std::size_t rank = 0; rank < load.devices.size(); ++rank) {
            ...
        }
    }
```

**Pattern to copy (D-02, D-03, Pitfall 6):**
- Add one shared tp 2 peer-access mode line **only** when `load.devices.size() > 1` (never at
  tp 1; this also keeps `tests/test_pretty_logging.cpp:143-153`'s 4-line assertion with empty
  `devices` passing).
- Exact phrases (D-02), preserving the `p2p` prefix parsed by `bench/capy_flash/ladder.py:159`
  (`\bp2p (on|off[^\n]*)`):
  - active: `p2p on`
  - configured disable: `p2p off (disabled by configuration; host-staged copies)`
  - driver-denied/mapping-failed: `p2p off (host-staged copies)`
  Select using `load.peer_access` and `load.peer_access_disabled`, never `!load.peer_access` alone.
- Report only the mode phrase here, not capture/eager transport detail (serve prints those).
- If the D-05 warning field is populated, log it at warn level, e.g.
  `impl_->logger->warn("tensor parallel | {}", load.peer_access_warning);` (analog:
  `operational_log.cpp:218-221`'s `logger.warn("tensor parallel | ...", load.tp_mailbox_fallback)`).
- `StartupLogRenderer` is already called by `apps/cli/main.cpp:280`, `apps/perplexity/main.cpp:134`,
  `apps/serve/main.cpp:77`; no app code changes are needed (verify the exact call sites remain).

---

### `src/serve/operational_log.cpp` (serve logger renderer, log rendering)

**Analog:** same file, `log_tensor_parallel` at lines 181-244; the duplicated `p2p` clause at
189-193:
```cpp
    logger.info("tensor parallel | tp 2 on devices {},{} | p2p {} | KV, StateImages and "
                "runtime reserved per rank | {} Device checkpoint StateImages | {}",
                engine.devices.at(0), engine.devices.at(1),
                service.load_summary().peer_access ? "on" : "off (host-staged copies)",
                cache.enabled ? memory.device_state_slots.value_or(*cache.device_state_slots) : 0U,
                host ? ... : std::string(...));
```
Warning pattern at 217-227:
```cpp
        if (!load.tp_mailbox_fallback.empty() && load.tp_transport == "copies") {
            logger.warn("tensor parallel | pinned-host mailbox disabled: {}; decode uses the "
                        "cross-device copies (slower). ...",
                        load.tp_mailbox_fallback);
```

**Pattern to copy (D-03, Pitfall 6):**
- Drop only the `| p2p {} |` format fragment and its `engine.devices...`/`peer_access ? ...`
  argument from the capacity line. Keep the `tensor parallel | tp 2 on devices {},{} | KV, ...`
  text and every transport line below (captured all-reduces, mailbox probe, fallback warnings,
  proposal head, drafter, capacity, eager all-reduces) intact.
- If a warning field is added to `LoadSummary`, a serve-specific warn line here is optional; the
  shared `engine_ready` line already renders it for all three entry points.

---

### `tests/test_peer_access_policy.cpp` (new, host policy matrix, state-transition)

**Analogs:**
- `tests/test_tp2_eager_transport.cpp` (lines 1-99): host-only test with `check()`, full input
  matrix loops, `static_assert`s, `OK`/`FAIL` summary, exit code.
- `tests/ops/test_allreduce.cpp:830-849`: CUDA skip convention (`return 77`) and device count check.
- `tests/test_engine_options.cpp:40-68`: env save/unset/restore RAII guard (use if any test touches
  `NINFER_TP_P2P`; the policy seam itself is env-free, so only needed for Engine-level cases).

**Pattern to copy (D-07, D-09; RESEARCH lines 293-297):**
- Pure C++/CUDA-free test including `"ops/common/peer_access_policy.h"` (compile with
  `-std=c++20 -O2 -Iinclude -Isrc` fallback, or register in `RuntimeTests.cmake` without CUDA libs).
- Fake `PeerAccessOps` records every call (name + device id) in order and injects statuses.
  Assert:
  1. Disabled tp 2: zero `can_access_peer`, zero `enable_peer_access`; order is save-device →
     set/sync device 0 → set/sync device 1 → set/disable 0↔1 → set/disable 1↔0 → restore; both
     directions disabled; `NotEnabled` tolerated + `clear_last_error` called; result
     `{active=false, disabled=true}`.
  2. Unexpected sync/disable/clear errors: result still `active=false, disabled=true`,
     `warning` non-empty and names device id(s) + error name/string, never throws, continues
     best-effort disable on the other direction.
  3. Allowed tp 2: probe both directions; both 1 → enable both; `AlreadyEnabled` tolerated + clear;
     mapping-failure class rolls back enabled direction; asymmetric → false with no enable calls;
     `disabled=false`.
  4. tp 1 and malformed slots → no driver calls, `{false, false, {}}`; previous device always
     restored.
- Add a **guarded real-CUDA/GPU test** (separate binary or file, e.g. `tests/ops/test_peer_access_policy.cpp`
  using `ninfer_add_op_test` which sets `SKIP_RETURN_CODE 77` per `tests/cmake/NinferTests.cmake:40-44`);
  skip with exit 77 when fewer than 2 devices or a probe fails. It constructs
  `ExecutionContext({0,1})` and runs allow=true → allow=false → allow=true, asserting
  `ec.peer_access` and clean `cudaGetLastError()` each time (no model artifact required). Do not
  mix this into the pure host test binary (it links CUDA and would break the `g++`-only build).

---

### `tests/test_tp2_eager_transport.cpp` (host decision matrix, transform)

**Analog:** same file, matrix at lines 30-98:
```cpp
    const std::string_view host_envs[]    = {"", "0", "1", "2", "on"};
    const std::string_view overlap_envs[] = {"", "0", "1", "auto", "force", "FORCE"};
    for (const bool peer : {false, true}) {
        for (const bool elastic : {false, true}) {
            ...
                    const auto t = tp2_eager_transport(peer, elastic, host, overlap);
```

**Pattern to copy (D-10, D-09, Pitfall 8):**
- Add `#include "models/mistral5/program/tp2/eager_transport.h"` and
  `#include "models/lanes/tp2_transport.h"` (host tests already include headers directly).
- Extend the existing Qwen3.5 matrix with explicit disabled-P2P assertions (keep existing
  auto/true expectations unchanged, Pitfall 12): `peer=false` + `host=="1"` → `host_exchange`;
  `peer=false` + `overlap=="force"` → `peer_lanes && !peer_lanes_direct`; `peer=false` without
  force → no lanes; `peer_lanes_direct == (peer_lanes && peer)`.
- Add Mistral 5 matrix: `(true) -> {false, true, true}`; `(false) -> {true, false, false}`;
  static_asserts.
- Add lane helper matrix: `tp2_uses_host_exchange(false) == true`,
  `tp2_uses_host_exchange(true) == false`.
- Add explicit cases for `NINFER_TP_PEER_OVERLAP=force` under disabled P2P → driver-staged lanes
  only (`peer_lanes_direct=false`), and `NINFER_TP_HOST_EXCHANGE=1` under enabled P2P → host
  exchange.

---

### `tests/test_pretty_logging.cpp` (log rendering test, request-response)

**Analog:** same file, `engine_ready` capture block at lines 105-153 and `line_count` at 73-75:
```cpp
            startup.engine_ready({.model_name           = "qwen3.6-27b",
                                  .cuda_sync_mode       = "blocking",
                                  .weight_formats       = {"q4_g64_fp16", "q8_g32_fp16"},
                                  .host_to_device_bytes = 16ULL << 30});
...
    failures += check(
        line_count(startup_output) == 4 &&
            ...
```
**Pattern to copy (D-02, D-03, Pitfall 6):**
- Keep the existing 1-device (`devices` empty) case asserting 4 lines; add a 2-device
  `LoadSummary` helper (two `LoadDeviceSummary` entries) and capture `engine_ready` output for each
  state:
  - `peer_access=true, peer_access_disabled=false` → contains `p2p on`
  - `peer_access=false, peer_access_disabled=true` → contains
    `p2p off (disabled by configuration; host-staged copies)`
  - `peer_access=false, peer_access_disabled=false` → contains `p2p off (host-staged copies)` and
    does **not** contain `disabled by configuration`
  - 1 device with either boolean → no `p2p` line.
- Also assert the line is emitted via `logger.warn` when the warning field is non-empty (capture
  stderr and check the phrase; note `LogPresentation::Service` prefixes levels).
- Use the existing `StderrCapture` and `line_count` helpers; do not add a new capture framework.

---

### `tests/cmake/RuntimeTests.cmake` / `tests/cmake/TestLabels.cmake` (test registration)

**Analog:** `RuntimeTests.cmake:25-27`:
```cmake
# The tp 2 eager transport decision table, host only (header-only, no CUDA).
ninfer_add_test(ninfer_tp2_eager_transport_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_tp2_eager_transport.cpp")
```
`TestLabels.cmake:109-110`:
```cmake
  ninfer_tp2_eager_transport_test
  ninfer_tp2_prefill_slices_test
```
**Pattern to copy:**
- Register `ninfer_peer_access_policy_test` with
  `ninfer_add_test(... SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_peer_access_policy.cpp")`
  (header-only, no CUDA libs needed) in `RuntimeTests.cmake`, and add its name alphabetically to
  `NINFER_CPU_TESTS` in `TestLabels.cmake` (see comment at `TestLabels.cmake:3`: a new test that
  skips/fails without a device is `gpu`; pure host tests join `cpu`).
- If the guarded real-CUDA test is a separate target, register it via `ninfer_add_op_test` (which
  sets `SKIP_RETURN_CODE 77`; `tests/cmake/NinferTests.cmake:40-44`) and leave it out of
  `NINFER_CPU_TESTS` so it gets the `gpu` label. Do not add a new top-level CMake file unless the
  repo's registration file requires it (repo has no CMake configure working currently; direct
  `g++` compile is the Phase 1 fallback).

---

### `tests/ops/test_*.cpp` and `tests/models/*` drivers (call-site migration)

**Internal calls to remove** (`ops::enable_peer_access` → policy-aware entry point with `allow=true`
and read `ec.peer_access`; D-09, Pitfall 4/11):
- `tests/ops/test_allreduce.cpp:844`
- `tests/ops/test_allreduce_f32.cpp:1173,1267`
- `tests/ops/test_linear_split.cpp:585`
- `tests/ops/test_proposal_head_split.cpp:375`
- `tests/ops/test_linear_swiglu_split.cpp:621`
- `tests/ops/test_output_head_split.cpp:231`
- `tests/ops/test_flash_next_tp2_moe.cpp:778`
- `tests/ops/test_concat_rows_split.cpp:251`
- `tests/ops/test_proposal_topk_split.cpp:407`
- `tests/ops/test_linear_add_split.cpp:396`
- `tests/ops/test_attn_input_proj_split.cpp:486`
- `tests/models/qwen3_5/test_text_context_tp2.cpp:914,1000`
- `tests/models/mistral5/m5_tf_driver.cpp:301`
- `tests/models/glimmer/glimmer_tf_driver.cpp:326`
- `tests/models/glimmer/drafter_replay.cpp:223`
- `tests/models/inkling2/inkling2_tf_driver.cpp:422`
- `tests/models/inkling2/inkling2_vision_driver.cpp:362`

**Analog** (`tests/ops/test_allreduce.cpp:843-850`):
```cpp
    const ExecutionContext ec({0, 1});
    const bool peer_access = ops::enable_peer_access(ec);
    std::cout << "peer access: "
              << (peer_access ? "enabled (direct P2P)"
                              : "unavailable (CUDA stages the device-to-device copies through "
                                "host memory)")
              << '\n';
    const ops::PeerEvents events(ec);
```
**Pattern to copy:** call the new policy-aware entry point with `allow=true`
(`peer_access = ops::configure_peer_access(ec, true).active;`), which sets `ec.peer_access` before
constructing `HostExchange`/`PeerLanes`/`PeerEvents`. Keep the printed status line. For host tests
that only need a boolean, set `ec.peer_access = true/false` directly. Audit with
`grep -rn "HostExchange \\|PeerLanes" tests` to catch constructors whose local bool disagrees with
`ec.peer_access` (Pitfall 11).

---

## Shared Patterns

### Single peer-access fact and policy boundary
**Source:** `src/core/device.h:59-72` (`ExecutionContext`), `src/runtime/engine/engine.cpp:22-31`,
`src/ops/common/allreduce.cu:220-264`, `include/ninfer/ops/allreduce.h:99-107`.
**Apply to:** Engine startup, all four family Programs, `HostExchange`, Op/model test drivers.
- One startup call resolves policy → sets `ExecutionContext::peer_access`; all consumers read the
  field. No `cudaDeviceCanAccessPeer` / `cudaDeviceEnablePeerAccess` outside the single ops binding.
- Default `peer_access = false`; tp 1 always false.
- `peer_access_disabled` is carried out of the policy result, never inferred from `!peer_access`.

### Active-disable driver sequence (D-04/D-05, Pitfalls 2/9/10)
**Source:** `src/ops/common/allreduce.cu:220-264` (existing allowed path), `device.cu:122-126`
(rank 0 current postcondition), `allreduce.cu:80-99` (`CurrentDeviceGuard`).
**Apply to:** `peer_access_policy.h` + its CUDA binding in `allreduce.cu`.
- Disabled tp 2: no probe, no enable; save current device; for each device `set_device` then
  `synchronize_device`; then for each device `set_device` then `disable_peer_access(peer)` in both
  directions; `NotEnabled` is success + clear sticky error; unexpected errors aggregate into
  `warning` naming device(s) and error name/string, clear error, never throw; restore current
  device.
- Allowed tp 2: preserve exact probe-both/enable-both/`AlreadyEnabled`+clear/mapping-failure
  rollback + existing stderr message (`allreduce.cu:254-258`).

### Warning channel under the stderr ratchet (D-05, Pitfall 7)
**Source:** `tools/ratchets/stderr.allow` (3/3 used in `src/ops/common/allreduce.cu`),
`include/ninfer/types.h:1830-1832` (`tp_mailbox_fallback`),
`src/serve/operational_log.cpp:217-227` (`logger.warn` pattern).
**Apply to:** policy result → `LoadSummary` warning string → `StartupLogRenderer::engine_ready`
(`impl_->logger->warn(...)`).
- Do **not** add `std::fprintf(stderr, ...)` in `engine.cpp` or a 4th occurrence in `allreduce.cu`;
  the ratchet only goes down. Preserve the mapping-failure stderr text at `allreduce.cu:254-258`.
- Do **not** add `std::getenv("NINFER_TP_P2P")` anywhere; the single allowed read is in
  `src/runtime/engine/engine_options.cpp:54` (`tools/ratchets/getenv.allow`).

### Stable startup phrase contract and ladder parser (D-02/D-03, Pitfall 6)
**Source:** `bench/capy_flash/ladder.py:159` (`re.search(r"\bp2p (on|off[^\n]*)", text)`),
`src/product/logging/startup_log.cpp:284-357`, `src/serve/operational_log.cpp:189-193`.
**Apply to:** shared `engine_ready` line; serve capacity line.
- Phrases: `p2p on`; `p2p off (host-staged copies)`; `p2p off (disabled by configuration;
  host-staged copies)`. Preserve the `p2p` prefix.
- Shared line gated on `load.devices.size() > 1`; serve capacity line drops only the duplicate
  `p2p ...` fragment.

### Family-explicit transport selection; shared only the identical lane predicate (D-10/D-11)
**Source:** `src/models/qwen3_5/program/tp2/eager_transport.h:31-41`,
`src/models/mistral5/program/tp2/eager_transport.h:19-25`,
`src/models/inkling2/program/execution.cpp:144-166`,
`src/models/glimmer/program/execution.cpp:152-171`,
`src/models/lanes/no_shared_prefixes.h:1-11`.
**Apply to:** all four Programs, plus `HostExchange` ctor (`allreduce.cu:467-469`).
- Keep Qwen3.5 and Mistral 5 decision headers separate; share only the Glimmer/Inkling lane
  HostExchange-vs-direct boolean via `src/models/lanes/tp2_transport.h`.
- Do not create a family base class, generic transport registry, or new transport/kernel/arithmetic.
- Keep `PeerMailbox` and `--no-tp-mailbox` independent of P2P.
- Keep status strings derived from actual attached objects (`exchange_ ? ...`,
  `eager.host_exchange`, `eager.peer_lanes_direct`); do not compute them from capability probes.

### Host test conventions (CUDA-free; guarded GPU tests; env isolation)
**Source:** `tests/test_tp2_eager_transport.cpp:1-99`, `tests/test_engine_options.cpp:40-68`,
`tests/ops/test_allreduce.cpp:830-841`, `tests/cmake/NinferTests.cmake:11-44`.
**Apply to:** `tests/test_peer_access_policy.cpp`, `tests/test_tp2_eager_transport.cpp`,
`tests/test_pretty_logging.cpp`, and the guarded real test.
- Host tests use `check(condition, message)` counters, print `OK`/`FAIL <name>`, return failures != 0.
- `NINFER_TP_P2P` (and any `NINFER_TP_*` env) save/unset/restore with an RAII guard per case; never
  rely on ambient env.
- GPU tests print `SKIP: ...` and return `77` when fewer than 2 devices / unavailable; CMake sets
  `SKIP_RETURN_CODE 77` (`CoreTests.cmake:140-143`, `NinferTests.cmake:42`).
- New pure-host tests join `NINFER_CPU_TESTS` in `TestLabels.cmake`; GPU-only ones stay `gpu`.

### Comment/doc and guard hygiene
**Source:** `tools/check_ratchets.py` constraints (RESEARCH lines 103-104, 453-457),
`AGENTS.md:98-105`.
**Apply to:** every new/modified C++ file.
- Comments describe the code as it is: no dates, versions, measurement IDs, or change history.
- No translation unit includes `.cpp`/`.cu`/`.inc`; model families must not include another
  family's headers (`src/models/lanes/` is shared and allowed).
- Remove superseded aliases/helpers (`enable_peer_access`, `pair_can_access_peer`) instead of
  keeping compatibility wrappers.
- Docs/guards/`tools/tp2/gate.sh` updates belong to Phase 3 (do not update docs here).

---

## No Analog Found

No file is without a close analog. The two new headers and one new host test have role-match (not
exact) analogs:
- `src/ops/common/peer_access_policy.h` — role-match to `eager_transport.h`/`math.h` (CUDA-free
  header) and `allreduce.cu:220-264` (driver sequence); implement from RESEARCH Pattern 1.
- `src/models/lanes/tp2_transport.h` — role-match to `no_shared_prefixes.h` (shared lanes header)
  and `eager_transport.h` (constexpr decision); implement the single predicate from D-10.
- `tests/test_peer_access_policy.cpp` — role-match to `test_tp2_eager_transport.cpp` and
  `test_allreduce.cpp`; the fake-ops matrix content follows RESEARCH lines 293-297 and D-07.

## Metadata

**Analog search scope:** `include/ninfer`, `src/core`, `src/ops/common`, `src/runtime/engine`,
`src/models/{qwen3_5,mistral5,inkling2,glimmer,lanes,context}`, `src/product/logging`,
`src/serve`, `tests`, `bench/capy_flash`, `tools/ratchets`.
**Files scanned:** ~30 tracked files (all analog paths verified with `git ls-files -- <path>`).
**Pattern extraction date:** 2026-12-25
