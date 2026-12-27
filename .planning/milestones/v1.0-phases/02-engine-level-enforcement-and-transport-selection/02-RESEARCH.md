# Phase 2: Engine-Level Enforcement and Transport Selection - Research

**Researched:** 2026-12-25
**Domain:** Brownfield C++20 / CUDA 13.1 tensor-parallel inference engine (`--tp 2`, four model families, no external packages)
**Confidence:** HIGH for repository seams, file/line ownership, status/log contracts, ratchet constraints and host-test design; MEDIUM for CUDA driver behavior generally; HIGH for the local CUDA enable/disable probe, but LOW for P2P-capable hardware behavior on the maintainer pair (2x RTX 5070 Ti without P2P)

<user_constraints>
## User Constraints (from CONTEXT.md)

### Locked Decisions
- **D-01:** Keep the existing `LoadSummary::peer_access` boolean (active direct P2P) and add
  `bool peer_access_disabled` to `LoadSummary` in `include/ninfer/types.h`. Active P2P:
  `peer_access=true`; configured disable: `peer_access=false, peer_access_disabled=true`;
  driver-denied/mapping-failed: `peer_access=false, peer_access_disabled=false` (mapping failure
  keeps its existing startup stderr explanation). At tp 1 both fields are always `false`
  regardless of `--no-tp-p2p`/`allow_peer_access`/`NINFER_TP_P2P`, matching Phase 1 D-03.
- **D-02:** Configured disable uses the distinct phrase
  `p2p off (disabled by configuration; host-staged copies)`. Automatic/driver-denied off keeps
  `p2p off (host-staged copies)`; mapping failure keeps its current stderr explanation. Preserve
  the existing `p2p on` / `p2p off (...)` prefix because `bench/capy_flash/ladder.py` parses
  `\bp2p (on|off[^\n]*)` from server logs.
- **D-03:** Add one shared tp 2 peer-access mode line in
  `StartupLogRenderer::engine_ready(const LoadSummary&)` (called by `ninfer`, `ninfer-perplexity`,
  and `ninfer-serve`). The shared line reports only the P2P mode phrase — not the detailed
  capture/eager transport lines. `src/serve/operational_log.cpp` keeps its captured all-reduce,
  mailbox probe, eager transport, and capacity lines but drops the duplicated `p2p ...` text from
  its `tensor parallel` capacity line. No tp 2 line at tp 1.
- **D-04:** When configured disabled at tp 2, do not call `cudaDeviceCanAccessPeer` and never call
  `cudaDeviceEnablePeerAccess`. Synchronize both devices first, then call
  `cudaDeviceDisablePeerAccess` in both directions; treat `cudaErrorPeerAccessNotEnabled` as
  success and clear the sticky CUDA error.
- **D-05:** Unexpected failures during active disable (sync, disable, or sticky-error clearing)
  never fail startup, but emit a clear warning naming the device(s) and CUDA error rather than
  silently reporting P2P off while direct peer access might still be active.
- **D-06:** Peer access is CUDA-context/process-wide. Document the existing one-resident-Engine-per-
  device-pair assumption instead of adding a registry/refcount; active disable applies at every
  Engine startup, sequential unload/reload works (a later Engine with policy allowing P2P
  re-enables), and tests cover Engine A enabled followed by Engine B disabled in one process.
- **D-07:** Put peer-access policy application in a CUDA-free unit whose driver operations (sync,
  can-access, enable, disable, error get/clear) are supplied as a small injectable function
  table/interface. Production binds the real CUDA runtime functions in a `.cu` file; the host test
  binds fakes that record calls and verify disabled mode does no probe/enable, syncs then disables
  both directions, tolerates `NotEnabled`, and warns on other errors. Add a guarded real-CUDA/GPU
  test where available.
- **D-08:** Expose the single effective peer-access fact on `ExecutionContext`
  (`src/core/device.h`) and have every Program and transport helper read it; remove all
  `ops::enable_peer_access` re-probe/re-enable calls from production Programs. Replace
  `ops::enable_peer_access` with the policy-aware ops entry point backed by the injectable seam.
  `HostExchange::receive_by_kernel_` derives from the effective fact (`!ec.peer_access`) instead of
  `pair_can_access_peer`, so `NINFER_TP_XIN_KERNEL` keeps its documented non-P2P receive-kernel
  semantics on a capable pair whose peer access is configured off.
- **D-09:** Migrate GPU Op tests and model test drivers that need real direct P2P to the
  policy-aware ops helper with allow=true; host decision tests set the `ExecutionContext` fact
  directly. Remove the policy-bypassing `ops::enable_peer_access` helper.
- **D-10:** Host-test every family's eager transport decision under disabled P2P. Extend the
  Qwen3.5 and Mistral 5 `eager_transport.h` tests, and extract the identical Glimmer/Inkling lane
  HostExchange-vs-direct choice into a small CUDA-free helper (under `src/models/lanes/` or an
  equivalent shared location) used by both and host-tested. Keep transport selection
  family-explicit; the shared code only holds the identical lane-family decision.
- **D-11:** Keep the existing transport status vocabulary on `LoadSummary`
  (`tp_transport`, `tp_eager_transport`, `tp_prefill_overlap`: `mailbox`, `copies`,
  `pinned host exchange`, `direct peer copies`, `pinned host lanes + slices`, etc.) and ensure it
  reflects the actual selected paths under disabled P2P. Do not add a new transport, kernel, or
  arithmetic path; the pinned-host mailbox remains independent of the P2P toggle.

### Requirements locked by REQUIREMENTS.md / ROADMAP.md (not re-asked)
- **ENG-02:** When disabled, the Engine neither enables P2P nor leaves existing context
  enablement active on either device; disabling an enabled pair is non-fatal best-effort.
- **ENF-01:** One effective startup decision on `ExecutionContext`; Qwen3.5, Mistral 5, Inkling 2,
  and Glimmer `tp 2` Programs and transport helpers read it instead of re-probing/re-enabling.
- **ENF-02:** Disabled mode consistently selects existing non-P2P transports (HostExchange/staged
  copies, direct peer lanes off except the existing test-only override, pinned-host mailbox
  unchanged); no new transport/kernel/arithmetic.
- **RPT-01:** `LoadSummary`/startup output distinguish active P2P, driver-denied/mapping-failed
  P2P, and configured disable; transport status lines report actual paths; CLI/perplexity startup
  surfaces the selected mode at tp 2.
- **Diagnostic switches under disabled P2P (ROADMAP SC5):** `--elastic`,
  `NINFER_TP_HOST_EXCHANGE`, `NINFER_TP_PEER_OVERLAP` (`=force` still attaches only driver-staged,
  test-only lanes with `peer_lanes_direct=false`, never direct P2P), and `--no-tp-mailbox` keep
  their documented semantics subordinate to the P2P policy.

### Agent's Discretion
- Exact names/signatures of the policy-aware ops entry point, `ExecutionContext` field/accessor,
  injectable driver-operations type, and warning message/stream for disable failures.
- Exact placement/ordering of the shared tp 2 startup line relative to existing `engine_ready`
  lines, and whether the lane-family helper lives in `src/models/lanes/` or per-family headers.
- Test target/file names and how guarded real-CUDA tests are registered/skipped (repo convention:
  exit 77 when devices are missing).

### Deferred Ideas (OUT OF SCOPE)
- No new deferred ideas from this discussion. Existing REQUIREMENTS.md v2/out-of-scope items remain deferred: machine-readable P2P mode/reason fields in `server_start` JSONL (RPT-02), value-form `--tp-p2p auto|off` (CLI-03), runtime/mid-service P2P toggling, new P2P-off transports/kernels/arithmetic, per-family/per-transport flags, auto-disabling the pinned-host mailbox, and forcing P2P on when unsupported.
- Documentation updates, `tools/check_docs.py`/`tools/check_ratchets.py` guard compliance, and `tools/tp2/gate.sh` evidence consolidation belong to Phase 3.
</user_constraints>

## Project Constraints (from AGENTS.md)

- **Stack/ownership** (`AGENTS.md:41-43`, `:69-96`): C++20 / CUDA 13.1 targeting `sm_120a`; Core owns physical primitives/transfers, Ops own closed mathematical and state-transition implementations, Models own fixed mathematics/config/execution composition/transport selection, Runtime owns common execution contracts and Engine publication policy. The Engine reaches a family through `runtime::EngineFamily` (`src/models/families.cpp`). No generic model graphs, base classes for family mathematics, plugin discovery/self-registration, string-driven execution, hidden device allocation, runtime weight repacking, or hypothetical-target placeholders.
- **Change consistency** (`AGENTS.md:98-105`): project-owned APIs/CLIs/tools/docs do not preserve backward compatibility. When replacing behavior, remove superseded aliases, fallbacks, transition branches, and their tests within the affected contract. This directly supports deleting `ops::enable_peer_access` and `pair_can_access_peer` in the same change rather than keeping a bypass shim.
- **Verification/evidence** (`AGENTS.md:112-163`): protect observable behavior/state semantics/realistic regressions, not implementation mirroring. Numerical changes need an independent oracle; this phase introduces no new arithmetic and reuses existing qualified host-staged paths, so the change is transport selection. State what was verified and what could not run; no bit-identity claim on hardware not exercised.
- **Reporting** (`AGENTS.md:165-198`): report favorable and unfavorable findings, gaps, and uncertainty without overclaiming.
- **Local operations** (`AGENTS.md:218-232`): `cmake --build <build-dir> -j`; Python 3.11+ explicitly; CUDA 13.1 `-DCMAKE_CUDA_ARCHITECTURES=120a`; artifacts selected by explicit path, one full Flash-Next process at a time; install/upgrade dependencies only when needed (none needed here).
- **Git** (`AGENTS.md:234-237`): create commits only when requested; subjects name the area/change; pre-commit hooks format changed files and check spelling; AI-assisted commits carry `Co-Authored-By:`. `.planning/config.json` sets `commit_docs: false`, so do not commit planning docs.
- **Repo guards that constrain Phase 2 code** (`tools/check_ratchets.py`, `tools/ratchets/*.allow`): `getenv` counts only go down (`src/runtime/engine/engine_options.cpp` already has its 1 allowed `NINFER_TP_P2P` read — do not add another); `stderr` ratchet says "messages go through the logger with a level" and `src/ops/common/allreduce.cu` already uses all 3 of 3 allowed `fprintf(stderr)` occurrences (`stderr.allow`); comments must describe the code as it is (no dates/versions/measurement IDs/history); translation units must not include `.cpp`/`.cu`/`.inc`; model families must not include another family's headers (`models/lanes/` is shared and allowed: `NINFER_MODEL_FAMILIES qwen3_5 inkling2 mistral5 glimmer`, `src/models/CMakeLists.txt:39`).
- **Ratchet check detail** (`tools/check_ratchets.py:7-12`): a file exceeding its allowance or not listed fails; updating a count upward runs against the ratchet's "may only go down" contract. Treat the existing stderr in `allreduce.cu:254` as the only allowed driver-path message; route the new D-05 warning through the logger/`LoadSummary` channel (see pitfalls/open questions).

<phase_requirements>
## Phase Requirements

| ID | Description | Research Support |
|----|-------------|------------------|
| ENG-02 | When peer access is disabled, the Engine neither enables P2P nor leaves existing CUDA-context enablement active on either device; disabling an enabled pair is non-fatal best-effort. | Startup flow `Engine::Impl` → `initialize_execution` → policy seam (`engine.cpp:25-31,132-147`); active-disable semantics in D-04/D-05; CUDA header semantics (`cudaDeviceDisablePeerAccess` returns `cudaErrorPeerAccessNotEnabled`, error codes 704/705, sticky enablement until disable/reset); local CUDA probe confirmed enable/disable/705 behavior; injectable CUDA-free seam (D-07) and guarded real test plan. |
| ENF-01 | A single effective peer-access decision is made at Engine startup and exposed on `ExecutionContext`; Qwen3.5, Mistral 5, Inkling 2, and Glimmer `tp 2` Programs and transport helpers read that fact instead of re-probing or re-enabling P2P. | `ExecutionContext` (`device.h:59-72`); four re-probe sites (`qwen3_5/program/tp2/program_impl_tp2.cpp:221`, `mistral5/program/tp2/program_impl_tp2.cpp:119`, `inkling2/program/execution.cpp:145`, `glimmer/program/execution.cpp:153`); `HostExchange` capability probe (`allreduce.cu:376-381,467-469`); 19 call sites to migrate; define `peer_access` default `false` and read-only consumers. |
| ENF-02 | With P2P disabled, every `tp 2` path selects the existing non-P2P transports consistently (HostExchange/staged copies, direct peer lanes off except existing test-only override, pinned-host mailbox unchanged); no new transport, kernel, or arithmetic is introduced. | Existing decision tables (`qwen3_5/.../eager_transport.h:31-41`, `mistral5/.../eager_transport.h:19-25`, Inkling/Glimmer `if (!peer_access)` branches); extract shared lane helper (D-10); `HostExchange::receive_by_kernel_` from `!ec.peer_access`; mailbox independence verified in `allreduce.h:24-28,150-196` and `Program` code (`program_impl_tp2.cpp:288-322`); diagnostic switch semantics verified in eager tables and `HostExchange` constructor. |
| RPT-01 | `LoadSummary` and startup output distinguish active P2P, driver-denied/mapping-failed P2P, and configured disable; transport status lines report actual paths; CLI/perplexity startup surfaces the selected mode at `tp 2`. | `LoadSummary` fields (`types.h:1818-1845`); `StartupLogRenderer::engine_ready` (`startup_log.cpp:284-357`) shared by `apps/cli/main.cpp:280`, `apps/perplexity/main.cpp:134`, `apps/serve/main.cpp:77`; `operational_log.cpp:181-244` duplicate p2p segment; `ladder.py:159` regex; D-01/D-02/D-03 phrase contract; status strings derive from actual selected transport in all four families. |
</phase_requirements>

## Summary

Phase 2 makes the Phase 1 resolved `EngineOptions::allow_peer_access` policy physically authoritative. Today `normalize_engine_options` resolves the option/env into a concrete boolean at tp 2 (`engine_options.cpp:53-63`), but `Engine::initialize_execution` ignores it and calls `ops::enable_peer_access(execution)` unconditionally (`engine.cpp:28`). Worse, all four `tp 2` Programs independently call `ops::enable_peer_access` again at construction (`qwen3_5/.../program_impl_tp2.cpp:221`, `mistral5/.../program_impl_tp2.cpp:119`, `inkling2/program/execution.cpp:145`, `glimmer/program/execution.cpp:153`), and `HostExchange` probes raw capability through `pair_can_access_peer` (`allreduce.cu:376-381,467-469`). Gating only the Engine would still let a capable pair re-enable P2P and choose direct peer transports.

The required design is a narrow fact propagation plus one policy-aware ops boundary. The Engine applies the resolved policy once during startup through a CUDA-free policy unit with an injectable driver-operations table; the unit writes the effective fact onto `ExecutionContext`, actively disables both directions (sync both, disable both, tolerate `cudaErrorPeerAccessNotEnabled`, clear sticky errors, warn without throwing) when configured disabled, and preserves the existing probe/enable/rollback behavior when allowed. All four family Programs and `HostExchange` read the `ExecutionContext` fact instead of probing or re-enabling. `LoadSummary` gains `peer_access_disabled`; `StartupLogRenderer::engine_ready` emits the shared tp 2 mode phrase; serve keeps its detailed transport lines but drops the duplicated `p2p ...` from its capacity line. No new transport, kernel, arithmetic, or external dependency is introduced.

**Primary recommendation:** Implement a header-only, CUDA-free peer-access policy seam (injectable driver-ops table) bound to real CUDA calls in `src/ops/common/allreduce.cu`, expose `bool peer_access` (default `false`, effective active direct P2P) on `ExecutionContext`, replace `ops::enable_peer_access` with the policy-aware entry point and migrate all 19 call sites across the staged migration plans, then have qwen3_5/mistral5/inkling2/glimmer Programs and `HostExchange` read the fact; report three states via `LoadSummary::peer_access` + `peer_access_disabled` and the D-02 phrases. Keep the D-05 warning out of `fprintf(stderr)` (ratchet fully used in `allreduce.cu`); return warning text through the policy result and surface it via the resolved `LoadSummary::peer_access_warning` field rendered by `StartupLogRenderer::engine_ready`.

## Architectural Responsibility Map

| Capability | Primary Tier | Secondary Tier | Rationale |
|------------|--------------|----------------|-----------|
| Resolve P2P policy at Engine startup (`allow_peer_access` bool after Phase 1 normalization) | Runtime / Engine (`src/runtime/engine/engine.cpp`) | — | Runtime owns Engine startup policy publication; `Engine::Impl` already patches `LoadSummary` after family load. |
| Carry the effective peer-access fact | Core (`src/core/device.h` `ExecutionContext`) | — | `ExecutionContext` is already passed to every Program and transport helper; carries devices/tp today. |
| Apply policy to CUDA context (probe/enable/active-disable/error handling) | Ops (`src/ops/common/allreduce.cu` + new CUDA-free policy header) | Runtime calls it once | Ops owns driver/physical state transitions; injectable CUDA-free table keeps host testing deterministic (D-07). |
| Select `tp 2` eager/captured transports per family | Models (`qwen3_5`, `mistral5`, `inkling2`, `glimmer`, shared `models/lanes/`) | Ops (`HostExchange`, `PeerLanes`, `PeerMailbox`) | Models own family-explicit transport selection; shared helper only for the identical lane-family HostExchange decision (D-10). |
| Select `HostExchange` receive leg (`receive_by_kernel_`) | Ops (`src/ops/common/allreduce.cu` `HostExchange` ctor) | Core fact | Reads `!ec.peer_access` instead of capability probe; affects `NINFER_TP_XIN_KERNEL` parity. |
| Publish startup status fields | Runtime / Engine (`LoadSummary` in `include/ninfer/types.h`) | — | Public status contract; family Programs already copy transport strings into `LoadSummary`. |
| Render tp 2 mode and serve transport lines | Product logging (`src/product/logging/startup_log.cpp`) and serve (`src/serve/operational_log.cpp`) | Apps call `engine_ready` | Single shared line for CLI/perplexity/serve; detailed serve transport lines stay in `operational_log.cpp`. |
| Sticky CUDA context peer enablement | CUDA primary context (process-wide driver state) | Ops policy seam | Not represented in repo files; must be actively cleared at each Engine startup when disabled (D-04/D-06). |

## Standard Stack

No external libraries or package-manager artifacts are added or upgraded. This phase uses the existing in-repo C++20/CUDA code and local toolchain.

### Core
| Component | Version (verified this session) | Purpose | Why Standard |
|-----------|----------------------------------|---------|--------------|
| C++ compiler | `g++ (Ubuntu 13.3.0-6ubuntu2~24.04.2) 13.3.0` `[VERIFIED: session command g++ --version]` | C++20 host code and host tests | Toolchain required by `AGENTS.md:223-225` |
| CUDA toolkit | `Cuda compilation tools, release 13.1, V13.1.115` `[VERIFIED: session command nvcc --version]` | `.cu` binding and `sm_120a` compilation | Project toolchain (`AGENTS.md:224`) |
| CMake | `cmake version 3.28.3` `[VERIFIED: session command cmake --version]` | Build system (pre-existing configure blocker noted below) | Repo build system |
| Python | `Python 3.12.3` `[VERIFIED: session command python3 --version]` | Guard scripts and tooling | `AGENTS.md:223` requires 3.11+ |
| CUDA runtime API header | `/usr/local/cuda/include/cuda_runtime_api.h`, `driver_types.h` `[CITED: /usr/local/cuda/include/cuda_runtime_api.h:8553-8573]` | `cudaDeviceCanAccessPeer` / `cudaDeviceEnablePeerAccess` / `cudaDeviceDisablePeerAccess` / `cudaGetLastError` contracts | Existing API used by `allreduce.cu`; no new dependencies |

### Supporting
| Component | Location | Purpose | When to Use |
|-----------|----------|---------|-------------|
| `opencv`-free test harness style | `tests/test_tp2_eager_transport.cpp`, `tests/test_pretty_logging.cpp` | Pure-host tests with `check()` failure counters and direct `g++` fallback | New host tests for policy seam, transport decisions, status rendering |
| CMake test registration | `tests/cmake/RuntimeTests.cmake:26`, `tests/cmake/TestLabels.cmake:109` | `ninfer_add_test` + `NINFER_CPU_TESTS` labels | New host tests join the CPU label; guarded GPU tests use `SKIP_RETURN_CODE 77` |

### Alternatives Considered
| Instead of | Could Use | Tradeoff |
|------------|-----------|----------|
| Injectable CUDA-free driver-ops table (D-07) | Link-time `WRAP` on `cudaDevice*` symbols or GPU-only coverage | `WRAP` only reaches statically linked code (`tests/cmake/NinferTests.cmake:7-9`) and cannot assert call ordering/absence cleanly; GPU-only tests on non-P2P hardware are vacuous. User locked D-07 seam. |
| New `LoadSummary` warning string rendered by logger | `fprintf(stderr)` in production `.cu`/Engine | `fprintf(stderr)` violates the ratchet intent ("messages go through the logger with a level"); `allreduce.cu` has all 3 allowed occurrences used. Use LoadSummary/logger (resolved: see Open Questions #1). |
| New transport or arithmetic path | Existing `HostExchange` / driver-staged copies / mailbox | Explicitly out of scope; would require numerical qualification and risks regression. |

**Installation:**
```bash
# None — no packages are installed. Build/test commands:
# (repo fallback due to pre-existing CMake configure failure) direct host-test compile:
g++ -std=c++20 -O2 -Iinclude -Isrc tests/<host_test>.cpp -o /tmp/opencode/<test> && /tmp/opencode/<test>
```

**Version verification:** Toolchain versions above were obtained with the session commands `g++ --version`, `nvcc --version`, `cmake --version`, `python3 --version`. No `npm`/`pip`/`cargo` registry packages apply.

## Package Legitimacy Audit

**Not applicable.** This phase installs, upgrades, or imports no external packages. Every change is in existing in-tree C++/CUDA source, tests, and headers; the driver operations are already linked through `CUDA::cudart` / CUDA runtime.

**Packages removed due to [SLOP] verdict:** none
**Packages flagged as suspicious [SUS]:** none

## Architecture Patterns

### System Architecture Diagram

```
EngineOptions (normalized: allow_peer_access concrete bool at tp 2; nullopt untouched at tp 1)
        |
        v
Engine::Impl::initialize_execution(options)  [StartupPhase::CudaInitialize]
        |
        v
ExecutionContext(options.devices)  (Core: dev[0..tp-1], tp, peer_access default=false)
        |
        v
Policy-aware ops entry point (CUDA-free policy unit + injectable driver-ops table)
   |                                                     |
   | allow_peer_access == true (auto / explicit allow)  | allow_peer_access == false (configured disable, tp 2)
   | tp 2:                                               | tp 2: NO can-access probe, NO enable call
   |   can_access_peer(both directions)                  |   sync device[0], sync device[1]
   |     |-- any 0 -> effective=false                    |   disable peer 0<->1 on device[0] (tolerate NotEnabled; clear error)
   |     `-- both 1 -> enable both directions            |   disable peer 1<->0 on device[1] (tolerate NotEnabled; clear error)
   |           |-- AlreadyEnabled -> clear, continue      |   unexpected sync/disable/clear error -> warning (never throw)
   |           `-- MapBufferObjectFailed/MemoryAllocation|   effective=false, configured-disabled=true
   |               /TooManyPeers -> rollback + existing   |
   |               stderr explanation + effective=false   |
   | tp 1: skip entirely, effective=false                 | tp 1: skip entirely, effective=false
        |
        v
ExecutionContext::peer_access = effective (true only when direct P2P active)
        |
        +--> family Programs (Qwen3.5, Mistral 5, Inkling 2, Glimmer) read fact; no re-probe/re-enable
        |        |-> eager_transport tables / lane helper -> attach HostExchange / PeerLanes(direct=true only when fact)
        |        `-> HostExchange ctor reads !ec.peer_access -> receive_by_kernel_ (NINFER_TP_XIN_KERNEL)
        |-> Executed collectives (unchanged): cudaMemcpyAsync D2D (pull_peer), cudaMemcpyPeerAsync
        |   (memcpy_device_async), PeerMailbox (pinned host, independent of P2P)
        v
Engine::Impl patches LoadSummary: peer_access, peer_access_disabled (+ warning channel if chosen)
        |
        v
StartupLogRenderer::engine_ready(LoadSummary)  [CLI / perplexity / serve shared tp 2 mode line]
        +  operational_log.cpp serve transport lines (captured all-reduces / probe / eager / capacity without duplicate p2p text)
```

### Recommended Project Structure

```text
src/
├── core/
│   └── device.h                  # add bool peer_access = false to ExecutionContext (D-08)
├── ops/
│   └── common/
│       ├── peer_access_policy.h  # PROPOSED: CUDA-free policy unit + injectable driver-ops table (D-07)
│       └── allreduce.cu          # replace enable_peer_access; bind real CUDA ops; HostExchange uses !ec.peer_access
├── models/
│   ├── lanes/
│   │   └── tp2_transport.h       # PROPOSED: shared Glimmer/Inkling lane HostExchange-vs-direct decision (D-10)
│   ├── qwen3_5/program/tp2/program_impl_tp2.cpp
│   ├── mistral5/program/tp2/program_impl_tp2.cpp
│   ├── inkling2/program/execution.cpp
│   └── glimmer/program/execution.cpp
├── runtime/engine/
│   ├── engine_options.cpp        # unchanged Phase 1 resolver (allow_peer_access concrete at tp 2)
│   └── engine.cpp                # apply policy once; populate peer_access + peer_access_disabled
├── product/logging/
│   └── startup_log.cpp           # shared tp 2 mode line in engine_ready
└── serve/
    └── operational_log.cpp       # drop duplicated p2p text from tensor parallel capacity line
tests/
├── test_peer_access_policy.cpp   # PROPOSED host test with fake driver-ops table (+ guarded real-CUDA test)
├── test_tp2_eager_transport.cpp  # extend: Mistral 5 + shared lane helper + disabled/elastic/env matrix
├── test_pretty_logging.cpp       # extend or add host status-render test for the three phrases + tp 1 no line
└── cmake/RuntimeTests.cmake + TestLabels.cmake   # register host tests, CPU label, SKIP 77 for guarded
```

*(All proposed paths/identifiers are design recommendations under CONTEXT discretion; existing paths are verified below.)*

### Pattern 1: Injectable CUDA-free policy seam (D-07)

**What:** A header-only CUDA-free unit owns the decision logic; its driver operations are a small function table. Production binds real CUDA runtime calls in `src/ops/common/allreduce.cu`; host tests supply fakes that record call order and inject errors.

**When to use:** For the one policy-aware ops entry point that Engine calls. The seam must operate on device ids, plain error codes/results and injected error-string hooks — it must not include `<cuda_runtime.h>` or `core/device.h` (because `core/device.h` includes `<cuda_runtime.h>`), so host tests compile with `g++` alone (`tests/test_tp2_eager_transport.cpp` style).

**Example (PROPOSED API sketch — identifiers/new fields are new and open per CONTEXT discretion):**
```cpp
// Proposed, header-only, CUDA-free: src/ops/common/peer_access_policy.h
enum class PeerAccessOutcome { Active, DriverDenied, MappingFailed, DisabledByConfiguration };

struct PeerAccessOps {
    // Current-device save/restore and per-device operations.
    int (*get_device)(int* device);
    int (*set_device)(int device);
    int (*synchronize_device)(void);            // cudaDeviceSynchronize on current device
    int (*can_access_peer)(int* can_access, int device, int peer_device);
    int (*enable_peer_access)(int peer_device); // cudaDeviceEnablePeerAccess(peer, 0) on current device
    int (*disable_peer_access)(int peer_device);
    int (*clear_last_error)(void);              // cudaGetLastError: returns + resets sticky error
    const char* (*error_name)(int status);
    const char* (*error_string)(int status);
};

struct PeerAccessResult {
    bool active = false;               // effective direct P2P
    bool disabled_by_configuration = false;
    std::string warning;               // D-05 warning text when active disable had unexpected failure
};

// `driver_success`, `driver_already_enabled`, `driver_not_enabled`,
// `driver_map_failed`, `driver_memory_alloc`, `driver_too_many_peers` are injected
// classifier codes or a small status enum so the CUDA-free unit never names cudaError_t.
PeerAccessResult apply_peer_access(ExecutionContext& ec, bool allow, const PeerAccessOps& ops,
                                   int driver_success, /* ... status classification ... */);
```

Design requirements to enforce in the host test:
- Disabled tp 2: **zero** `can_access_peer` and **zero** `enable_peer_access` calls (D-04); `set_device` + `synchronize_device` for both devices before any `disable_peer_access`; then `disable_peer_access` for the peer in both directions with the corresponding device current; `NotEnabled` is treated as success and `clear_last_error` is called; unexpected sync/disable/clear errors are collected into `warning` naming the device(s) and error, and never throw.
- Allowed tp 2: same probe-both/enable-both/rollback semantics as current `allreduce.cu:220-264`, including `AlreadyEnabled` tolerated + sticky error cleared, and mapping/allocation/too-many-peers rollback of the already-enabled direction.
- tp 1 / malformed device slots: early return `{false, false, {}}` with no driver calls.
- Restore the originally current device before returning (production path must leave rank 0 current, `device.cu:122-126`).

### Pattern 2: Single effective fact on `ExecutionContext` (D-08)

**What:** Add one boolean default-`false` field (recommended name `peer_access`, meaning effective direct P2P active — mirror `LoadSummary::peer_access`; do not name it `peer_access_allowed` because that reads as configured permission rather than effective state). Engine startup applies the policy and sets it once; Programs and transport helpers read it.

**Example (existing + proposed field placement):**
```cpp
// Existing: src/core/device.h:59-61
struct ExecutionContext {
    std::array<std::optional<DeviceContext>, 2> dev;
    int tp = 1;
    bool peer_access = false; // PROPOSED: effective direct P2P active; safe default false
};
```
Verified existing struct start (`src/core/device.h:59-61`):
```cpp
struct ExecutionContext {
    std::array<std::optional<DeviceContext>, 2> dev;
    int tp = 1;
```

**Startup flow (existing, to change):**
```cpp
// VERIFIED: src/runtime/engine/engine.cpp:25-31
ExecutionContext initialize_execution(const EngineOptions& options, bool& peer_access) {
    StartupPhaseScope phase(options.startup_observer, StartupPhase::CudaInitialize);
    ExecutionContext execution(options.devices);
    peer_access = execution.tp == 2 && ops::enable_peer_access(execution);
    phase.complete();
    return execution;
}
```
`Engine::Impl` receives `peer_access` and sets `load.peer_access` after `family->load_summary()` (`engine.cpp:132-147`: `load.peer_access = peer_access;`). Replace the bool out-param with the policy result (active + disabled-by-configuration + warning) and set `load.peer_access_disabled` from the result (false at tp 1).

### Pattern 3: Family-explicit decision tables, shared only where identical (D-10)

**What:** Qwen3.5 and Mistral 5 already have CUDA-free eager decision headers; keep them separate and extend tests. Inkling 2 and Glimmer have identical inline lane decisions; extract only that HostExchange-vs-direct boolean into a shared CUDA-free helper under `src/models/lanes/`.

Existing Qwen3.5 table (`src/models/qwen3_5/program/tp2/eager_transport.h:31-41`):
```cpp
[[nodiscard]] constexpr Tp2EagerTransport
tp2_eager_transport(bool peer_access, bool elastic_kv, std::string_view host_exchange_env,
                    std::string_view peer_overlap_env) noexcept {
    Tp2EagerTransport t;
    const bool host_exchange_auto = !peer_access || elastic_kv;
    t.host_exchange               = host_exchange_env == "1" || host_exchange_auto;
    const bool forced             = peer_overlap_env == "force";
    t.peer_lanes                  = forced || (peer_access && !t.host_exchange);
    t.peer_lanes_direct           = t.peer_lanes && peer_access;
    return t;
}
```
Existing Mistral 5 table (`src/models/mistral5/program/tp2/eager_transport.h:19-25`):
```cpp
[[nodiscard]] constexpr Tp2EagerTransport tp2_eager_transport(bool peer_access) noexcept {
    Tp2EagerTransport t;
    t.host_exchange     = !peer_access;
    t.peer_lanes        = peer_access;
    t.peer_lanes_direct = peer_access;
    return t;
}
```
Shared lane-family helper (PROPOSED): a small CUDA-free header under `src/models/lanes/` holding only `host_exchange = !peer_access` (Inkling/Glimmer do not attach `PeerLanes` and read no diagnostic env switches) used by both `inkling2/program/execution.cpp` and `glimmer/program/execution.cpp`, with a host test.

### Pattern 4: Truthful three-state status and stable phrase contract (D-01/D-02/D-11)

**What:** Derive status from the startup policy result, not from a capability probe or from the fact alone, because `peer_access == false` has two causes. Keep the existing transport strings (already derived from actual attached objects: `exchange_ ? "pinned host exchange" : "direct peer copies"` at `glimmer/program/execution.cpp:636` and `inkling2/program/execution.cpp:653`; `eager.host_exchange` at `qwen3_5/.../program_impl_tp2.cpp:272-273` and `mistral5/.../program_impl_tp2.cpp:174`).

| Condition (tp 2) | `peer_access` | `peer_access_disabled` | Mode phrase on shared line / ladder-compatible |
|---|---|---|---|
| Auto/allow, driver+map grant | `true` | `false` | `p2p on` |
| Configured disable (explicit false / `NINFER_TP_P2P=off`) | `false` | `true` | `p2p off (disabled by configuration; host-staged copies)` |
| Driver denied or mapping failed (allow path) | `false` | `false` | `p2p off (host-staged copies)` (mapping failure also keeps existing stderr explanation) |
| tp 1 (any option/env/flag) | `false` | `false` | no tp 2 line |

### Pattern 5: Shared startup line via `StartupLogRenderer::engine_ready` (D-03)

**What:** All three entry points already call `startup_log.engine_ready(...)` (`apps/cli/main.cpp:280`, `apps/perplexity/main.cpp:134`, `apps/serve/main.cpp:77`). Add one tp 2 line there, gated on `load.devices.size() > 1` (one entry per rank, `types.h:1818`; `model_startup.cpp:65-74`). This keeps `tests/test_pretty_logging.cpp:135-153` (which passes a `LoadSummary` with empty `devices` and asserts `line_count(startup_output) == 4`) passing. Remove the `p2p {}` format clause + argument from `src/serve/operational_log.cpp:189-193`; keep the remaining capacity/transport lines.

### Anti-Patterns to Avoid
- **Gating only the Engine:** leaves four Program re-probe/re-enable calls (`allreduce.cu:220` idempotent enable) active on capable hardware — toggle silently does nothing.
- **A capability probe as a proxy for effective state:** `pair_can_access_peer` selects the wrong `receive_by_kernel_` leg and loses the non-P2P xin-kernel path on a capable pair with P2P configured off.
- **Suppressing enable without clearing context state:** `cudaDeviceEnablePeerAccess` is context-sticky (`cuda_runtime_api.h:8514-8517`), so sequential Engines/unload-reload and direct `cudaMemcpyPeerAsync`/`pull_peer` copies stay direct.
- **Using `fprintf(stderr)` for the new warning:** `stderr.allow` has 3/3 used in `allreduce.cu`, and the ratchet rule is "messages go through the logger with a level".
- **Changing `memcpy_device_async` away from `cudaMemcpyPeerAsync`:** breaks VMM/elastic KV; the comment (`device.h:17-22`, `device.cu:75`) records why.
- **Defaulting `ExecutionContext::peer_access` true, or deriving `peer_access_disabled` from `!peer_access`:** tp 1 and driver-denial must stay distinct from configured disable; safe default is `false`.
- **Gating `PeerMailbox` or `--no-tp-mailbox` on P2P:** mailbox is pinned-host transport independent of P2P (`allreduce.h:24-28`, `150-196`; `Program` attaches it when `plan.inputs.tp_mailbox` at `program_impl_tp2.cpp:288-315`).

## Don't Hand-Roll

| Problem | Don't Build | Use Instead | Why |
|---------|-------------|-------------|-----|
| Peer access probe/enable/disable/error policy | Ad-hoc `cudaDevice*` calls spread across Engine/Programs | One CUDA-free policy unit + injectable `PeerAccessOps` bound in `allreduce.cu` (D-07) | Deterministic host tests, single driver boundary, no re-probe divergence |
| Effective execution fact plumbing | New option plumbing per family or globals | `ExecutionContext::peer_access` read by all Programs/ops | Already passed everywhere (`device.h:59-72`); avoids editing planners/signatures |
| Startup mode rendering | Per-app duplicate log lines / new enum mode vocabulary | `StartupLogRenderer::engine_ready` shared line + D-02 phrases | User locked D-03; CLI/perplexity/serve already call it |
| Warning delivery | New `fprintf`/custom stderr channel or raising ratchet allowances | Policy result warning string surfaced by product logger (`StartupLogRenderer`), optionally via `LoadSummary` field | Guards require logger levels; `allreduce.cu` stderr allowance exhausted |
| Host/device error names | Hard-coded CUDA error strings in CUDA-free unit | Injectable error name/string callbacks (`cudaGetErrorName`/`cudaGetErrorString` in binding) | Keeps unit CUDA-free and warning text truthful |
| Lane family transport decision | Duplicating `exchange_ ? ...` logic in Inkling/Glimmer | One small CUDA-free helper in `src/models/lanes/` | D-10; identical behavior, host testable; keep family-explicit otherwise |
| Transport status selection | New status vocabulary or computing strings from probes | Existing `TpTransportStatus` strings derived from attached transport objects | D-11; preserve log/dashboard compatibility |
| Real-CUDA validation | Mock-only or vacuous non-P2P token comparison | Guarded real-CUDA test (skip 77 on <2 devices) plus simulated fake-op tests | Local machine has 2 devices with capability; maintainer hardware gap remains |

**Key insight:** The hard part is not adding a flag — it is making "disabled" physically true (no probe, no enable, active context clear), making one startup fact the only source every family reads, and keeping the change inside the existing transport/log/guard contracts.

## Runtime State Inventory

Phase 2 is a behavior/enforcement migration rather than a rename, but the central state is process-global CUDA context state, not files.

| Category | Items Found | Action Required |
|----------|-------------|------------------|
| Stored data | None in repo/database/file state. The relevant stored state is CUDA primary-context peer-access enablement (per process/device pair); `cudaDeviceEnablePeerAccess` persists until `cudaDeviceDisablePeerAccess` or `cudaDeviceReset` (`cuda_runtime_api.h:8514-8517`). `DeviceContext` destruction does not clear it. | Active disable at every Engine startup when policy is disabled; test Engine A enabled → Engine B disabled in one process (simulated seam and guarded real-CUDA test). |
| Live service config | None persisted. `ninfer-serve` unload/reload rebuilds Engine through `to_engine_options`, which Phase 1 already propagates `allow_peer_access` through (`generation_service.cpp:451`). `NINFER_TP_P2P` is read once during option normalization per Engine build (`engine_options.cpp:53-63`). | No data migration. Verify sequential Engine construction/teardown in one process and repeated serve unload/load honor the policy. |
| OS-registered state | None — no services/tasks/plist/systemd units embed any P2P string. | None. |
| Secrets and env vars | `NINFER_TP_P2P` is the only env var (already added Phase 1; `tools/ratchets/getenv.allow` has its 1 allowed read in `engine_options.cpp`). No secret is involved. Test processes inherit ambient env; tests must clear/restore `NINFER_TP_P2P` (Phase 1 established the RAII guard pattern in `tests/test_engine_options.cpp`). | No env rename/key change; new tests must isolate ambient `NINFER_TP_P2P`. |
| Build artifacts / installed packages | None carry the changed state. Existing build dirs are absent; CMake configure has a pre-existing failure (`src/CMakeLists.txt:25` `WHOLE_ARCHIVE` link-feature conflict per `STATE.md:73-75`). | No reinstall. Host tests can be compiled directly with `g++`/`nvcc`; CMake/CTest target execution remains blocked by the pre-existing configure error. |

**Canonical answer:** After every file is updated, the process-level CUDA context may still have peer access enabled from an earlier Engine/probe; active-disable at startup is what clears it. No persistent repo/DB/OS/secrets state needs migration.

## Common Pitfalls

### Pitfall 1: The four `tp 2` Programs re-probe and re-enable P2P
**What goes wrong:** Every Program calls `ops::enable_peer_access(ec)` at construction (`qwen3_5/.../program_impl_tp2.cpp:221`, `mistral5/.../program_impl_tp2.cpp:119`, `inkling2/program/execution.cpp:145`, `glimmer/program/execution.cpp:153`). `enable_peer_access` probes capability and enables with `cudaErrorPeerAccessAlreadyEnabled` treated as success (`allreduce.cu:220-264`), so on a capable pair with configuration disabled it re-enables P2P and selects direct transport while the Engine reports `false`.
**Why it happens:** `enable_peer_access` is idempotent-looking and was the only way Programs learned the state; `ExecutionContext` carries only `dev`/`tp`.
**How to avoid:** D-08: publish `ExecutionContext::peer_access`; remove all Program calls; replace `ops::enable_peer_access` with the policy-aware helper; grep `enable_peer_access|cudaDeviceEnablePeerAccess` in `src` after the change.
**Warning signs:** `enable_peer_access` or `cudaDeviceEnablePeerAccess` still appears under `src/models/**`; logs show `p2p off` with `eager all-reduces: direct peer copies` or `prefill overlap: direct peer lanes + slices`.

### Pitfall 2: Skipping enable without actively disabling an already-enabled CUDA context
**What goes wrong:** Peer access is agent-scoped in the CUDA context and survives Engine destruction. `DeviceContext` teardown does not disable it; `memcpy_device_async` uses `cudaMemcpyPeerAsync` (`device.cu:73-76`), `pull_peer` uses UVA D2D (`allreduce.cu:73-76`); both go direct whenever context peer access remains enabled. A prior Engine/unload reload/Op test can leave it enabled.
**Why it happens:** `enable_peer_access` has no symmetric disable path in normal operation (only rollback at `allreduce.cu:249-253`); `cudaDeviceCanAccessPeer` reports capability, not current enablement.
**How to avoid:** D-04: when configured disabled, do not probe; set each device, `cudaDeviceSynchronize`, then `cudaDeviceDisablePeerAccess` both directions; treat `cudaErrorPeerAccessNotEnabled` as success; clear sticky error via `cudaGetLastError` (resets to `cudaSuccess`, `cuda_runtime_api.h:1122-1127`); keep `cudaMemcpyPeerAsync` unchanged.
**Warning signs:** `cudaDeviceDisablePeerAccess` absent from main tree; no Engine A-enabled → Engine B-disabled test; direct copies still used on a capable pair after disabled startup.

### Pitfall 3: `HostExchange` still probes raw capability (`pair_can_access_peer`)
**What goes wrong:** `receive_by_kernel_` is `xin_kernel_enabled() && !pair_can_access_peer(...)` (`allreduce.cu:467-469`, probe at `376-381`). On a capable pair configured off, this returns true capability and disables the `NINFER_TP_XIN_KERNEL` receive kernel, diverging from a genuine non-P2P board and causing copy-engine queueing (documented at `allreduce.cu:359-366`).
**Why it happens:** capability probe was a reasonable proxy before an explicit policy existed.
**How to avoid:** D-08: `receive_by_kernel_ = xin_kernel_enabled() && !ec.peer_access;` remove `pair_can_access_peer`. Note default `ec.peer_access=false` keeps the non-P2P behavior for standalone/legacy callers; drivers that enable P2P set the fact via the policy helper. Host-test the predicate (extract a tiny CUDA-free helper if desired) or assert via seam tests; keep `NINFER_TP_XIN_KERNEL=0` semantics.
**Warning signs:** `pair_can_access_peer` remains; disabled-on-capable prefill is unexpectedly slower than a non-P2P board; `NINFER_TP_XIN_KERNEL` has no visible effect.

### Pitfall 4: Removing `ops::enable_peer_access` before migrating its 19 call sites breaks the build
**What goes wrong:** The helper is called in 4 production Programs, 6 model test drivers (`test_text_context_tp2.cpp` x2, `m5_tf_driver.cpp`, `glimmer_tf_driver.cpp`, `inkling2_tf_driver.cpp`, `inkling2_vision_driver.cpp`, `drafter_replay.cpp`) and 11 Op test files (including `test_allreduce.cpp:844`, `test_allreduce_f32.cpp:1173,1267`, split tests). `AGENTS.md:100-103` forbids keeping a backward-compat alias.
**Why it happens:** `enable_peer_access(const ExecutionContext&)` is const-ref and returns bool; changing it to a policy-aware call that sets the fact forces all callers to update together.
**How to avoid:** Stage the migration across the adopted sequence: plan 02-01 replaces the Engine/API and keeps the legacy helper temporarily; plan 02-02 migrates the four Programs and six model drivers; plan 02-03 migrates the 11 Op tests and then removes the legacy helper; plan 02-04 owns HostExchange/lane helper/transport decision semantics. Keep build green at every plan boundary and keep every plan within the file budget.
**Warning signs:** compile errors after deleting the helper; leftover local `bool p2p` used for `PeerLanes` direct while `ec.peer_access` disagrees (split-brain).

### Pitfall 5: Three-state status collapses into two, or drops to tp 1
**What goes wrong:** `LoadSummary::peer_access` comment currently says "the driver granted direct peer access" (`types.h:1819-1821`). With configured disable on capable hardware the driver did grant capability, so leaving the comment/semantics misleads tests/readers. Deriving `peer_access_disabled = !peer_access` conflates driver denial/mapping failure with configured disable. At tp 1, `EngineOptions::allow_peer_access` may be `true`/`false`/unset, but both summary fields must be false (D-01).
**Why it happens:** "off" previously only meant driver denial; `normalize_engine_options` leaves `allow_peer_access` untouched at tp 1 (`engine_options.cpp:53-63`).
**How to avoid:** Compute `peer_access_disabled = execution.tp == 2 && options.allow_peer_access.has_value() && !*options.allow_peer_access` (or carry it from the policy result computed only at tp 2); update the `peer_access` comment to "effective direct peer access active"; add three-state host tests + tp 1 test.
**Warning signs:** `peer_access_disabled` true on driver-denied auto; tp 1 startup prints a P2P line or reports disabled.

### Pitfall 6: Duplicate/changed p2p text breaks `bench/capy_flash/ladder.py` or startup line tests
**What goes wrong:** `ladder.py:159` parses `\bp2p (on|off[^\n]*)` from server logs. If the new shared line omits the `p2p` prefix or the operational capacity line keeps a different phrase, `from_server_log()` records the wrong/missing state. `tests/test_pretty_logging.cpp:143-153` asserts exactly 4 startup lines for a `LoadSummary` with empty `devices`; an unconditional new line breaks it.
**Why it happens:** `engine_ready` currently prints only `engine ready`, rank lines when `devices.size() > 1`, host-mapped/released lines, projection routes, and debug lines (`startup_log.cpp:284-357`). `operational_log.cpp:189-193` currently prints `p2p ...` inside its capacity line.
**How to avoid:** D-02/D-03: use exact phrases; gate the shared line on `load.devices.size() > 1`; remove only the `p2p ...` fragment from the serve capacity line, keep all transport lines. Add a status-render host test with 2-device `LoadSummary` for each of the three states and one with 1 device asserting no line.
**Warning signs:** `ladder.py` returns no `p2p` key; two different p2p phrases in logs; pretty-logging test fails line count.

### Pitfall 7: New warning violates ratchet / logger policy
**What goes wrong:** D-05 requires a clear warning on unexpected active-disable failures, naming device(s) and CUDA error. Adding `std::fprintf(stderr, ...)` to `src/runtime/engine/engine.cpp` (not in `stderr.allow`) or a 4th occurrence in `src/ops/common/allreduce.cu` (allowance 3, all used at lines 87, 254, 295) fails `tools/check_ratchets.py`; updating the allowlist upward contradicts the ratchet contract (`stderr.allow` header, `check_ratchets.py:7-12`).
**Why it happens:** Runtime cannot include product logger headers (product is built after runtime, `src/CMakeLists.txt`); the existing mapping-failure explanation is a special allowed stderr in `allreduce.cu:254-258`.
**How to avoid:** Return warning text from the policy seam/result; expose it through `LoadSummary` (a warning string field with empty default, analogous to `tp_mailbox_fallback`) and log it at warn level in `StartupLogRenderer::engine_ready` (spdlog, product tier). Confirm no new `getenv`, no date/history comments (`comment_state`), and no `.cpp` include. If the user explicitly prefers stderr instead, obtain a deliberate ratchet allowlist decision before coding.
**Warning signs:** `check_ratchets.py` fails on `stderr`/`comment_state`; warning only printed on one entry point; D-05 warning absent when sync/disable fails.

### Pitfall 8: Diagnostic switches and mailbox interact with disabled P2P
**What goes wrong:** `NINFER_TP_PEER_OVERLAP=force` attaches `PeerLanes` even when `peer_access == false` with `peer_lanes_direct = false` (`qwen3_5/.../eager_transport.h:37-39`); `--elastic` forces `HostExchange`; `NINFER_TP_HOST_EXCHANGE=1` is Qwen-only; `--no-tp-mailbox` yields `copies`; `NINFER_TP_XIN_KERNEL` changes receive leg. A test asserting "all disabled runs use pinned host exchange" or a code path that disables mailbox with P2P is wrong.
**Why it happens:** These switches are subordinate diagnostics with documented semantics.
**How to avoid:** ROADMAP SC5/D-11: preserve them; extend host matrix with `(peer_access=false, elastic=true/false, host_exchange_env="1"/other, peer_overlap_env="force"/other)` asserting `host_exchange` rule, `peer_lanes_direct == (peer_lanes && peer_access)` (never true when disabled), and `PeerLanes(direct=false)` only under force; keep mailbox attachment unchanged; never auto-disable mailbox.
**Warning signs:** disabled + force shows `peer_lanes_direct` true; `tp_transport` loses `mailbox` on disabled without `--no-tp-mailbox`; tests fail if ambient `NINFER_TP_PEER_OVERLAP=force`.

### Pitfall 9: CUDA current device, async state, and sticky errors in active-disable
**What goes wrong:** `cudaDeviceSynchronize` and `cudaDeviceDisablePeerAccess` act on the current device; disabling without making each device current/synced leaves work racing or disables the wrong direction. A failed `cudaDeviceDisablePeerAccess` leaves `cudaErrorPeerAccessNotEnabled` (705) as the sticky last error; leaving it set makes unrelated later CUDA calls/`CUDA_CHECK` observe it. The existing local probe showed a repeat disable returns 705 and `cudaGetLastError()` returns 705 and clears it `[VERIFIED: local CUDA 13.1 runtime probe, 2x RTX 5060 Ti]`.
**Why it happens:** `CurrentDeviceGuard` is private in `allreduce.cu:80-99`; the injectable table must expose device save/restore so `initialize_execution` still returns with rank 0 current (`device.cu:122-126`).
**How to avoid:** In the seam: save current device; for each rank set device then sync; for each rank set device then disable peer; on `NotEnabled` call clear-last-error; on unexpected error record warning with device and error name/string, clear error best-effort, never fail startup; restore previous current device. Include call-order assertions in the host test.
**Warning signs:** seam tests don't assert `set_device`/sync ordering or device restoration; warning missing device id; `CUDA_CHECK` abort after active disable.

### Pitfall 10: Mapping-failure and driver-denied paths lose their existing semantics
**What goes wrong:** The allowed path has a documented `#41` mapping-failure branch (`allreduce.cu:243-260`): on `cudaErrorMapBufferObjectFailed`, `cudaErrorMemoryAllocation`, or `cudaErrorTooManyPeers`, roll back the already-enabled direction with disable + error clear, print the existing multi-line stderr explanation, and return false (host-staged). Refactoring into a CUDA-free unit must preserve the rollback call sequence, the status classification (`peer_access=false, peer_access_disabled=false`), and the stderr text (D-02 says mapping failure keeps its existing startup stderr explanation). `D-01` explicitly puts mapping failure in the driver-denied class.
**Why it happens:** The message uses `cudaGetErrorString(status)` and is currently in `allreduce.cu` with an allowed stderr occurrence.
**How to avoid:** Keep the mapping-failure explanation text/emit in the CUDA binding (same `allreduce.cu` allowed occurrence) or return a `MappingFailed` outcome and have the binding print it; test the seam outcome + rollback via fakes; do not add a fourth stderr.
**Warning signs:** mapping failure message disappears or changes; rollback disable skipped; `peer_access_disabled` true on mapping failure.

### Pitfall 11: Test drivers and Op tests create `HostExchange`/`PeerLanes` without setting the fact
**What goes wrong:** After `HostExchange` reads `ec.peer_access`, drivers that forgot to call the policy helper see `false` and take the non-P2P branch on a capable machine, while their local `peer_` bool says true (split-brain). Op tests `test_allreduce*.cpp` and split tests print `peer access: ...` and use the bool for lanes; all must set the fact.
**Why it happens:** `ExecutionContext` constructor cannot infer policy; the fact defaults false until someone applies policy.
**How to avoid:** D-09: update every driver/Op-test call site to the policy-aware helper with `allow=true` (which sets `ec.peer_access`); host decision tests that only need a boolean keep using the CUDA-free helper tables and set the fact directly where a real `ExecutionContext` is used. Audit `grep -rn "HostExchange \\|PeerLanes" tests` after migration.
**Warning signs:** standalone GPU test logs "peer access: direct" while HostExchange takes kernel leg; split-brain failures on P2P-capable hardware.

### Pitfall 12: Default regression on auto path / overclaiming disabled semantics
**What goes wrong:** Editing eager decision tables can accidentally change `peer_access == true` behavior or treat unset as disabled. Local validation may run on a P2P-capable pair (this execution environment reports two RTX 5060 Ti with `cudaDeviceCanAccessPeer` = 1 both ways `[VERIFIED: local CUDA 13.1 probe]`) while maintainer hardware has no P2P; results can be misread. Claiming bit-identical P2P-on vs P2P-off ignores the documented Qwen4Exp `HostExchange::begin_sum_f32` narrow FP16 payload caveat (`docs/capy-flash/diagnostics.md:101`, `allreduce.h:287-293`).
**Why it happens:** Auto defaults are easiest to break silently; disabled mode reuses existing host-staged paths, not new arithmetic.
**How to avoid:** Keep auto as default; assert existing auto expectations in `tests/test_tp2_eager_transport.cpp` (`(true,false,"","")` → `!host_exchange && peer_lanes && peer_lanes_direct`, lines 73-78); classify change as existing transport selection; describe disabled as selecting the existing qualified non-P2P paths and state the hardware gap per `AGENTS.md`/PITFALLS; no new transport or kernel.
**Warning signs:** `tp2_eager_transport(true, ...)` expectations change; PR claims P2P-on performance or bit-identity unmeasured; mailbox lost on default/disabled.

## Code Examples

### Existing P2P gate and HostExchange capability probe (to replace)
Verified from `src/ops/common/allreduce.cu`:
```cpp
// src/ops/common/allreduce.cu:220-231 (excerpt)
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
```
```cpp
// src/ops/common/allreduce.cu:236-253 (excerpt)
        const cudaError_t status = cudaDeviceEnablePeerAccess(pair[1 - rank], 0);
        if (status == cudaErrorPeerAccessAlreadyEnabled) {
            // Already enabled by an earlier call; clear the sticky runtime error so the next
            // cudaGetLastError() in an unrelated launcher does not observe it.
            cudaGetLastError();
            continue;
        }
        if (status == cudaErrorMapBufferObjectFailed || status == cudaErrorMemoryAllocation ||
            status == cudaErrorTooManyPeers) {
            cudaGetLastError();
            for (int done = 0; done < rank; ++done) {
                CurrentDeviceGuard::set(pair[done]);
                (void)cudaDeviceDisablePeerAccess(pair[1 - done]);
                cudaGetLastError();
            }
```
```cpp
// src/ops/common/allreduce.cu:376-381
bool pair_can_access_peer(int a, int b) {
    int forward = 0, reverse = 0;
    CUDA_CHECK(cudaDeviceCanAccessPeer(&forward, a, b));
    CUDA_CHECK(cudaDeviceCanAccessPeer(&reverse, b, a));
    return forward != 0 && reverse != 0;
}
// src/ops/common/allreduce.cu:467-469
    receive_by_kernel_ =
        xin_kernel_enabled() && !pair_can_access_peer(ec.dev[0]->device, ec.dev[1]->device);
    calls_by_kernel_ = read_by_kernel && receive_by_kernel_;
```
Source: `src/ops/common/allreduce.cu` (read this session). Existing header contract (`include/ninfer/ops/allreduce.h:99-107`):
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

### Family Program re-probe sites (to replace with the ExecutionContext fact)
```cpp
// src/models/qwen3_5/program/tp2/program_impl_tp2.cpp:219-225 (excerpt)
            const char* host_exchange_env = std::getenv("NINFER_TP_HOST_EXCHANGE");
            const char* peer_overlap_env  = std::getenv("NINFER_TP_PEER_OVERLAP");
            const bool peer_access        = ops::enable_peer_access(*execution_context);
            const Tp2EagerTransport eager =
                tp2_eager_transport(peer_access, plan.inputs.elastic_kv.enabled,
                                    host_exchange_env ? host_exchange_env : "",
                                    peer_overlap_env ? peer_overlap_env : "");
```
```cpp
// src/models/mistral5/program/tp2/program_impl_tp2.cpp:119-120
            const bool peer_access        = ops::enable_peer_access(*execution_context);
            const Tp2EagerTransport eager = tp2_eager_transport(peer_access);
```
```cpp
// src/models/inkling2/program/execution.cpp:145-147
            const bool peer_access = ops::enable_peer_access(execution_);
            events_.emplace(execution_);
            if (!peer_access) {
```
```cpp
// src/models/glimmer/program/execution.cpp:153-155
            const bool peer_access = ops::enable_peer_access(execution_);
            events_.emplace(execution_);
            if (!peer_access) {
```
All four read the same fact after migration; only the local decision tables/helpers differ.

### Status and log surfaces (existing)
```cpp
// src/runtime/engine/engine.cpp:132-147 (excerpt)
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
```
```cpp
// src/serve/operational_log.cpp:189-193 (excerpt; remove the p2p clause)
    logger.info("tensor parallel | tp 2 on devices {},{} | p2p {} | KV, StateImages and "
                "runtime reserved per rank | {} Device checkpoint StateImages | {}",
                engine.devices.at(0), engine.devices.at(1),
                service.load_summary().peer_access ? "on" : "off (host-staged copies)",
```
```cpp
// src/product/logging/startup_log.cpp:284-292 (entry point for the shared tp 2 line)
void StartupLogRenderer::engine_ready(const LoadSummary& load) {
    impl_->progress->clear();
    const double total_seconds = impl_->engine_elapsed_ns != 0
                                     ? static_cast<double>(impl_->engine_elapsed_ns) * 1.0e-9
                                     : load.load_seconds;
    // `weights` is the host-to-device transfer total; at tp 2 the rank lines below split it.
    impl_->logger->info("engine ready | {} | total {} | weights {} | CUDA sync {}",
                        format_pretty_text(load.model_name), format_pretty_duration(total_seconds),
                        format_pretty_bytes(load.host_to_device_bytes), load.cuda_sync_mode);
```
```python
# bench/capy_flash/ladder.py:159 (parser contract)
    m = re.search(r"\bp2p (on|off[^\n]*)", text)
```

### CUDA header contracts for active disable
`[CITED: /usr/local/cuda/include/cuda_runtime_api.h:8514-8517]`
```text
 * On success, all allocations from \p peerDevice will immediately be accessible by
 * the current device.  They will remain accessible until access is explicitly
 * disabled using ::cudaDeviceDisablePeerAccess() or either device is reset using
 * ::cudaDeviceReset().
```
`[CITED: /usr/local/cuda/include/cuda_runtime_api.h:8553-8573]`
```text
 * \brief Disables direct access to memory allocations on a peer device.
 *
 * Returns ::cudaErrorPeerAccessNotEnabled if direct access to memory on
 * \p peerDevice has not yet been enabled from the current device.
...
 * \return
 * ::cudaSuccess,
 * ::cudaErrorPeerAccessNotEnabled,
 * ::cudaErrorInvalidDevice
...
extern __host__ cudaError_t CUDARTAPI cudaDeviceDisablePeerAccess(int peerDevice);
```
`[VERIFIED: /usr/local/cuda/include/driver_types.h:808,815]`
```text
    cudaErrorPeerAccessAlreadyEnabled     =     704,
    cudaErrorPeerAccessNotEnabled         =     705,
```
`[CITED: /usr/local/cuda/include/cuda_runtime_api.h:1122-1127]` — the `cudaGetLastError` documentation states it returns the last runtime error in the host thread and "resets it to ::cudaSuccess" (declaration line 1171). `cudaDeviceEnablePeerAccess` returns `cudaErrorPeerAccessAlreadyEnabled` when already enabled and requires `flags == 0` (`cuda_runtime_api.h:8530-8536`).

## State of the Art

| Old Approach | Current Approach | When Changed | Impact |
|---|---|---|---|
| Engine calls `ops::enable_peer_access(execution)` directly; four Programs re-probe/re-enable at construction | One startup policy seam produces `ExecutionContext::peer_access`; Programs and `HostExchange` read it | Phase 2 | Disabled policy cannot be bypassed by Programs; removes idempotent re-enable setup |
| "P2P off" means driver denied; no active context disable | Configured disable performs no probe/enable and actively disables both directions after syncing both devices | Phase 2 | Sequential Engines / serve unload-reload cannot inherit direct P2P |
| `LoadSummary` only has `peer_access` (documented as "driver granted") | `peer_access` = effective active; add `peer_access_disabled`; three distinct startup phrases | Phase 2 | Operators/tools can distinguish configured disable from driver denial/mapping failure |
| Serve capacity line prints `p2p ...`; CLI/perplexity print no P2P mode | Shared `StartupLogRenderer::engine_ready` tp 2 line; serve capacity line drops duplicate p2p text | Phase 2 | All entry points surface selected mode; ladder regex preserved |
| `HostExchange` uses raw `cudaDeviceCanAccessPeer` capability probe for `receive_by_kernel_` | Uses `!ec.peer_access` effective fact | Phase 2 | Disabled-capable pair matches non-P2P board's xin-kernel path |

**Deprecated/outdated:**
- `ops::enable_peer_access(const ExecutionContext&)` (policy-bypassing helper) — remove per D-08/D-09 and `AGENTS.md` change-consistency.
- `pair_can_access_peer` in `allreduce.cu` — no other caller; remove.
- `LoadSummary::peer_access` comment "the driver granted direct peer access" — update to effective active direct P2P.
- Docs describing `p2p off (host-staged copies)` as the only off phrase — docs updated Phase 3, but code phrases per D-02 now.

## Assumptions Log

| # | Claim | Section | Status / Resolution |
|---|-------|---------|---------------------|
| A1 | Proposed identifiers/paths (`peer_access` field, new policy header, `PeerAccessOps`, policy-aware entry-point name, shared lanes helper name, warning field) were design recommendations under CONTEXT discretion, not existing repository values. | Architecture Patterns / Code Examples | RESOLVED — the names are now pinned by the adopted plans: `ExecutionContext::peer_access`, `src/ops/common/peer_access_policy.h`, `ninfer::ops::detail::PeerAccessOps`, `ninfer::ops::apply_peer_access`, `src/models/lanes/tp2_transport.h` / `ninfer::models::lanes::tp2_uses_host_exchange`, and `LoadSummary::peer_access_warning`. No open naming assumption remains. |
| A2 | The D-05 warning channel needed a decision; routing it through a `LoadSummary` warning string rendered by `StartupLogRenderer` (logger warn) is compatible with D-01's minimal status representation and the stderr ratchet. | Summary / Pitfall 7 / Open Questions (RESOLVED) 1 | RESOLVED — the chosen channel is `LoadSummary::peer_access_warning`, rendered at warn level by `StartupLogRenderer::engine_ready` through `logger->warn`; no new `fprintf(stderr)` and no ratchet allowance change is required. This requires no plan revision. |
| A3 | `cudaDeviceDisablePeerAccess` after `cudaDeviceSynchronize` per device guarantees driver-staged cross-device copies even on a capable pair; this was confirmed at the API-return level locally (enable/disable succeed; repeat disable returns 705) but not by measuring copy staging/performance. | Standard Stack / Pitfall 2 | RESOLVED AS EXTERNAL HARDWARE GAP — the API-return behavior is verified locally and the policy/host tests pin the sequence; real P2P-capable hardware staging/performance equivalence (the maintainer 2x RTX 5070 Ti pair lacks P2P) remains an explicit unverified hardware gap to disclose, not an open planning decision. Verify on a real capable pair when available. |

**Resolution:** A1 and A2 (planning-shape assumptions) are resolved by the adopted plan set. A3 is retained as an explicit hardware-verification gap; plans state it as an unverified gap and do not claim hardware equivalence.

## Open Questions (RESOLVED)

1. **D-05 warning stream/field — RESOLVED**
   - **Decision:** Return warning text in `PeerAccessResult::warning`; the CUDA binding in `src/ops/common/allreduce.cu` writes no new stderr; Engine copies the text into `LoadSummary::peer_access_warning`; `StartupLogRenderer::engine_ready` renders it with `logger->warn("tensor parallel | {}", load.peer_access_warning)` only when non-empty.
   - **Basis:** `allreduce.cu` already uses its 3/3 allowed `fprintf(stderr)` occurrences and the ratchet cannot increase; `LoadSummary::tp_mailbox_fallback` is the existing warning-string precedent; the shared `engine_ready` reaches CLI, perplexity, and serve.

2. **Active-disable error continuation policy — RESOLVED**
   - **Decision:** Unexpected sync, disable, save, restore, or sticky-error-clearing failures never throw and never fail startup; the policy appends warning text naming the affected device(s) and driver error name/string, clears the error best-effort, continues best-effort sync/disable on both devices and both directions, restores the previously current device when it was saved, and returns `active=false, disabled_by_configuration=true`. `clear_last_error` is bound to `cudaGetLastError()`, which returns the sticky status it clears; clearing is success when it returns either `statuses.success` or the status just observed by the operation being cleared (for example `cudaErrorPeerAccessNotEnabled` after a mismatched disable). Only a clear return different from both is an unexpected clearing failure that appends a warning. Fake-ops tests inject a sync failure, an unexpected disable failure, and an unexpected clear result; they also assert the normal `not_enabled` clear produces no warning.

3. **Plan/wave sequencing for removing `ops::enable_peer_access` — RESOLVED**
   - **Decision:** Five sequential plans keep the tree compile-consistent and within the file budget: 02-01 (wave 1) adds the policy seam, `ExecutionContext::peer_access`, Engine wiring, host and guarded real-CUDA tests, and CMake registration while keeping the legacy helper temporarily; 02-02 (wave 2) migrates the four Programs and six model test drivers; 02-03 (wave 3) migrates the 11 Op tests and removes the legacy declaration/definition; 02-04 (wave 4) moves HostExchange's receive leg onto the fact, removes `pair_can_access_peer`, and adds the shared lane helper; 02-05 (wave 5) adds `LoadSummary` status/warning, startup mode rendering, serve cleanup, and the transport decision matrix. Every plan has <=15 `files_modified` and every task touches <=10 files.

4. **Host coverage of the `NINFER_TP_XIN_KERNEL` receive-leg decision — RESOLVED**
   - **Decision:** Extract the CUDA-free predicate `ninfer::ops::detail::host_exchange_receive_by_kernel(bool xin_kernel_enabled, bool peer_access)` in `src/ops/common/peer_access_policy.h` returning `xin_kernel_enabled && !peer_access`; `HostExchange` calls it with `xin_kernel_enabled()` and `ec.peer_access`; remove `pair_can_access_peer`; host-test all four input combinations (`(true,false)->true`, `(true,true)->false`, `(false,false)->false`, `(false,true)->false`) and keep `NINFER_TP_XIN_KERNEL=0` forcing copies.

5. **Guarded real-CUDA test scope on this environment — RESOLVED**
   - **Decision:** Add a separate guarded test `tests/ops/test_peer_access_policy_cuda.cpp` built with `nvcc` against the real binding (`src/ops/common/allreduce.cu`, `src/core/device.cu`, `src/ops/common/peer_mailbox.cu`, `src/ops/launcher/residual_add.cu`, `src/core/tensor.cpp` with `--gc-sections`). It constructs `ExecutionContext({0,1})`, runs `ops::apply_peer_access(ec, true)` → `false` → `true`, asserts `ec.peer_access`, result fields, and clean `cudaGetLastError()`, and skips with exit 77 when fewer than two devices or capability is absent. It runs on this 2-device environment without model artifacts; Engine-level real-model tests remain artifact-gated and the maintainer hardware gap stays explicit.

6. **Exact `ExecutionContext` field and policy-entry names — RESOLVED**
   - **Decision:** Adopt `bool peer_access = false;` on `ExecutionContext`; `ninfer::ops::PeerAccessResult`; `ninfer::ops::detail::{PeerAccessOps, PeerAccessStatuses, apply_peer_access_policy, host_exchange_receive_by_kernel}`; `ninfer::ops::apply_peer_access(ExecutionContext& ec, bool allow)` in `include/ninfer/ops/allreduce.h` bound in `src/ops/common/allreduce.cu`; `ninfer::models::lanes::tp2_uses_host_exchange(bool)` in `src/models/lanes/tp2_transport.h`; and `LoadSummary::{peer_access, peer_access_disabled, peer_access_warning}`. Remove `ops::enable_peer_access` and `pair_can_access_peer`.

## Environment Availability

| Dependency | Required By | Available | Version | Fallback |
|------------|-------------|-----------|---------|----------|
| C++ compiler (`g++`) | Host code/tests | ✓ | 13.3.0 | — |
| CUDA toolkit (`nvcc`) | `.cu` binding, GPU tests | ✓ | 13.1 (V13.1.115) | — |
| CUDA runtime devices | Real-CUDA policy test / GPU tests | ✓ | 2x NVIDIA GeForce RTX 5060 Ti; capability probe: `can 0->1: 1 (no error), 1->0: 1 (no error)` `[VERIFIED: local CUDA 13.1 probe]` | Skip 77 when <2 devices |
| CMake | CTest target generation | ✓ | 3.28.3 | Pre-existing configure failure at `src/CMakeLists.txt:25` (`WHOLE_ARCHIVE` link-feature conflict, `STATE.md:73-75`); fallback direct `g++`/`nvcc` compile of tests as in Phase 1 |
| Python | Guards/tooling | ✓ | 3.12.3 | — |
| Model artifacts | Engine-level real tests | ✗ (unset) | — | `NINFER_TEST_*` env vars unset; tests skip 77; use synthetic artifact via `tools/capy_flash/make_test_artifact.sh` only if in scope |
| `NINFER_TP_P2P`, `NINFER_TP_PEER_OVERLAP`, `NINFER_TP_HOST_EXCHANGE`, `NINFER_TP_XIN_KERNEL` | Tests | unset in session env (checked `env | grep '^NINFER_'` empty) | — | Tests must save/clear/restore env to stay deterministic |

**Missing dependencies with no fallback:**
- CMake/CTest target build remains blocked by the pre-existing `ninfer_shared` link-feature error at `src/CMakeLists.txt:25` (`STATE.md:73-75`). Direct compilation of host tests is the documented Phase 1 fallback; report this gap if it persists.

**Missing dependencies with fallback:**
- Model artifacts for Engine-level real tests (`NINFER_TEST_ARTIFACT` / `NINFER_TEST_QWEN4_ARTIFACT` / Inkling 2 env/CMake paths): tests must skip 77; host seam/decision/status tests cover the behavior deterministically. (Note: Flash-Next full model pins 64.6 GiB RAM; run one at a time, `AGENTS.md:225-229`.)

## Security Domain

`security_enforcement` is `true` (`security_asvs_level: 1`) in `.planning/config.json`. Threat surface is a local, single-owner, trusted-model process (`AGENTS.md:66-67`); no network/auth/data handling is added.

### Applicable ASVS Categories

| ASVS Category | Applies | Standard Control |
|---------------|---------|-----------------|
| V2 Authentication | no | No identity/authentication surface in this phase |
| V3 Session Management | no | No sessions/tokens |
| V4 Access Control | no | Local process policy toggle is an execution-policy control, not a multi-tenant authorization boundary |
| V5 Input Validation | yes | Phase 1 strict `NINFER_TP_P2P` / `--no-tp-p2p` / `EngineOptions` validation must remain the single authority; do not add alternate env/CLI parsing in Programs (`engine_options.cpp:53-63`); test env isolation/restoration |
| V6 Cryptography | no | No cryptography |

### Known Threat Patterns for C++/CUDA local process

| Pattern | STRIDE | Standard Mitigation |
|---------|--------|---------------------|
| Policy bypass: a Program re-probes/re-enables P2P after startup configured it off | Elevation of privilege / Tampering (execution policy) | Single `ExecutionContext::peer_access` fact; remove Program probes; policy-aware ops entry point; grep audit for `cudaDeviceEnablePeerAccess` outside the single boundary |
| Stale context state from earlier Engine or test leaves direct P2P active while logs claim off | Tampering / Repudiation (misleading status) | Active disable both directions with sync first; tolerate `NotEnabled`; clear sticky errors; warn on unexpected failure; sequential A→B test; truthful three-state status |
| Unchecked/CUDA-error sticky state masks subsequent failures or aborts startup | Denial of service / Tampering | Best-effort warning without throwing (D-05); clear last error after expected/failed calls; keep existing mapping-failure rollback; test with fake error injection |
| `NINFER_TP_P2P` malformed value silently accepted or bypassed by explicit config | Tampering (policy misconfiguration) | Phase 1 normalization remains sole validator; Engine consumes resolved bool; no new getenv in Programs; existing precedence tests extended if needed |

## Sources

### Primary (HIGH confidence)
- Repository source read directly this session:
  - `include/ninfer/types.h` (`EngineOptions::allow_peer_access` 565-568; `LoadSummary` 1783-1851; `StartupEvent/Observer` 169-210), `src/core/device.h:59-72`, `src/core/device.cu:61-79,88-127`, `src/runtime/engine/engine_options.cpp:15-147`, `src/runtime/engine/engine.cpp:22-31,132-151`, `src/runtime/engine/model_startup.cpp:47-76`.
  - `include/ninfer/ops/allreduce.h:1-653` (transport contract, `enable_peer_access` 99-107, `PeerEvents` 126-205, `HostExchange` 231-442, `PeerLanes` 470-506).
  - `src/ops/common/allreduce.cu:1-540` (`pull_peer` 73-76, `CurrentDeviceGuard` 80-99, `enable_peer_access` 220-264, `pair_can_access_peer` 376-381, `HostExchange` ctor 428-487); `src/ops/basic_sources.cmake`.
  - `src/models/qwen3_5/program/tp2/{program_impl_tp2.cpp:180-319,eager_transport.h:1-43}`, `src/models/mistral5/program/tp2/{program_impl_tp2.cpp:90-169,eager_transport.h:1-27}`, `src/models/inkling2/program/execution.cpp:110-239,630-694`, `src/models/glimmer/program/execution.cpp:120-249,590-659`, `src/models/qwen3_5/instance.cpp:360-397`, `src/models/lanes/instance.h:100-160`, `src/models/mistral5/instance.cpp:140-180`, `src/models/glimmer/instance.cpp:60-90`, `src/models/context/program.h:579-603`, `src/models/lanes/program.h:36-46`.
  - `src/product/logging/startup_log.{h,cpp}` (engine_ready 284-357), `src/serve/operational_log.cpp:180-265,581-597`, `apps/cli/main.cpp:250-300`, `apps/perplexity/main.cpp:100-150,330-345`, `apps/serve/main.cpp:40-95`, `src/serve/generation_service.cpp` mapping context, `src/serve/request_log.cpp` (no peer fields; RPT-02 deferred), `bench/capy_flash/ladder.py:152-168`.
  - Tests/tooling: `tests/test_tp2_eager_transport.cpp:1-99`, `tests/test_pretty_logging.cpp:79-172`, `tests/test_public_api.cpp:1-80`, `tests/test_engine_options.cpp` (Phase 1 matrix), `tests/ops/test_allreduce*.cpp` call sites, model drivers call sites, `tests/cmake/RuntimeTests.cmake:26`, `tests/cmake/ProductTests.cmake:9`, `tests/cmake/TestLabels.cmake:79,109`, `tests/cmake/NinferTests.cmake:1-35`, `tools/check_ratchets.py`, `tools/check_docs.py`, `tools/ratchets/{getenv,stderr,comment_state,source_include}.allow`.
  - Planning/reference docs: `.planning/phases/02-.../02-CONTEXT.md`, `.planning/{REQUIREMENTS,ROADMAP,STATE,PROJECT}.md`, `.planning/research/{SUMMARY,PITFALLS}.md`, `.planning/phases/01-.../{01-CONTEXT.md,01-REVIEW.md,01-04-SUMMARY.md,01-PATTERNS.md}`, `AGENTS.md`, `docs/maintainer/tensor-parallel.md` (P2P/eager/reporting sections), `docs/serving/options.md:340-390`, `docs/capy-flash/diagnostics.md:180-215`.
- Local CUDA 13.1 header documentation (`/usr/local/cuda/include/cuda_runtime_api.h`, `driver_types.h`) for `cudaDeviceCanAccessPeer`, `cudaDeviceEnablePeerAccess` (lines 8511-8551), `cudaDeviceDisablePeerAccess` (lines 8553-8573), `cudaGetLastError` (lines 1122-1131, declaration 1171), error codes 704/705 (`driver_types.h:808,815`).
- Local runtime probes this session (CUDA 13.1, 2 devices):
  - `cudaGetDeviceCount`: `count=2 (no error)`; `cudaDeviceCanAccessPeer`: `can 0->1: 1 (no error), 1->0: 1 (no error)`.
  - Enable/disable probe: both directions enable success; sync success; disable success; second disable `705 cudaErrorPeerAccessNotEnabled / peer access has not been enabled`; `cudaGetLastError` after that returns and clears 705; re-enable and final disable succeed.

### Secondary (MEDIUM confidence)
- Planning synthesis in `.planning/research/{SUMMARY,PITFALLS}.md` and Phase 1 pattern map (design recommendations consistent with repo conventions but not all locked beyond 02-CONTEXT decisions).
- Existing maintainer/user documentation describing current P2P and transport behavior (docs updated in Phase 3).

### Tertiary (LOW confidence)
- P2P-capable hardware execution/equivalence claims on the maintainer's 2x RTX 5070 Ti pair (unverified; hardware gap). The execution environment here differs (2x RTX 5060 Ti, capability reported), so local real-CUDA results do not prove maintainer-hardware or cross-hardware bit-identity.

## Metadata

**Confidence breakdown:**
- Standard stack / toolchain: HIGH — versions verified via session commands; no new packages.
- Architecture / ownership / code seams: HIGH — all cited files/lines read in this session; ownership matches `AGENTS.md` and maintainer docs.
- Status/log/guard constraints: HIGH — exact phrases, call sites, line-count test, ladder regex, and ratchet allowances verified in-tree.
- CUDA API semantics and local active-disable behavior: HIGH for documented semantics + local API probe; LOW for copy-staging/performance equivalence on P2P hardware (unmeasured).
- Pitfalls / test strategy: HIGH for repository seams/decision tables/guard traps; MEDIUM for hardware-bound behaviors.

**Research date:** 2026-12-25
**Valid until:** 2027-01-24 (30 days; stable C++/CUDA codebase)
