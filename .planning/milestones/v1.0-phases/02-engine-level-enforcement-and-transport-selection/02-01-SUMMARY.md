---
phase: 02-engine-level-enforcement-and-transport-selection
plan: 01
subsystem: runtime-ops
tags: [p2p, cuda, peer-access, policy-seam, engine-startup, host-tests, guarded-cuda-test]

# Dependency graph
requires:
  - phase: 01-configurable-p2p-policy-surface-and-precedence
    provides: "Resolved EngineOptions::allow_peer_access boolean at tp 2 from normalize_engine_options"
provides:
  - "ExecutionContext::peer_access effective direct peer-access fact (default false, always false at tp 1)"
  - "CUDA-free peer-access policy unit with injectable driver ops and statuses (src/ops/common/peer_access_policy.h)"
  - "Policy-aware ops entry point ops::apply_peer_access with active context disable, sticky-error clearing, rollback, and warning aggregation"
  - "Engine startup applies the resolved policy once at tp 2 and populates load.peer_access"
  - "Host fake-ops policy matrix and guarded real-CUDA sequence test with CMake/cpu-label registration"
affects: [phase-02 plans 02-02..02-06, phase-03]

actuals:
  tokens: 14977
  tasks: 2
  commits: 2
  plan_head_before: 0d286c388c518967d4a66e39738be4f29f6662ff
  plan_head_after: d360ed32715f407138a868ad2fc98363e779567e

tech-stack:
  added: []
  patterns:
    - "Header-only CUDA-free policy unit with injected PeerAccessOps function table and PeerAccessStatuses constants"
    - "Single effective fact on ExecutionContext published by Engine startup through the policy-aware ops entry point"
    - "clear_last_error success contract: return equal to success or the just-observed operation status"
    - "Guarded real-CUDA tests skip with exit 77 when fewer than two devices or capability is absent"

key-files:
  created:
    - src/ops/common/peer_access_policy.h
    - tests/test_peer_access_policy.cpp
    - tests/ops/test_peer_access_policy_cuda.cpp
  modified:
    - src/core/device.h
    - include/ninfer/ops/allreduce.h
    - src/ops/common/allreduce.cu
    - src/runtime/engine/engine.cpp
    - tests/cmake/RuntimeTests.cmake
    - tests/cmake/TestLabels.cmake
    - tests/ops/tests.cmake

key-decisions:
  - "Policy failures are returned through PeerAccessResult::warning rather than a fourth fprintf(stderr) in allreduce.cu, keeping the 3/3 stderr ratchet unchanged."
  - "The legacy ops::enable_peer_access and pair_can_access_peer stay in place during this plan for later migration plans; Production code paths other than Engine startup are not yet migrated."
  - "Guarded real-CUDA test performs a final cleanup disable after the required allow -> disable -> allow sequence so the test process leaves peer access disabled."
  - "LoadSummary population of disabled/warning fields is deferred to plan 02-06 as specified by this plan; only load.peer_access is set from execution.peer_access here."

patterns-established:
  - "CUDA-free policy headers take device ids, integer statuses, and injected error formatters; real CUDA bindings live in the .cu translation unit."
  - "Host tests compile and run directly with g++ when the pre-existing CMake configure failure blocks CTest target generation; CMake registration is verified statically."

requirements-completed: [ENG-02, ENF-01]

coverage:
  - id: D1
    description: "ExecutionContext::peer_access, the CUDA-free peer-access policy header, the CUDA binding with active disable/rollback, and Engine startup applying the resolved policy once"
    requirement: "ENF-01"
    verification:
      - kind: unit
        ref: "g++ -std=c++20 -O2 -Iinclude -Isrc tests/test_peer_access_policy.cpp -o /tmp/opencode/ninfer_peer_access_policy_test && /tmp/opencode/ninfer_peer_access_policy_test"
        status: pass
      - kind: other
        ref: "g++ -std=c++20 -fsyntax-only -Iinclude -Isrc -Ithird_party -Ithird_party/spdlog/include -Ithird_party/utf8proc/include -I/usr/local/cuda/include src/runtime/engine/engine.cpp && nvcc -std=c++20 -arch=sm_120a -Iinclude -Isrc -c src/ops/common/allreduce.cu -o /tmp/opencode/ninfer_allreduce_syntax_check.o && python3 -B tools/check_ratchets.py"
        status: pass
    human_judgment: false
  - id: D2
    description: "Host fake-ops policy matrix covering disabled clean/NotEnabled/unexpected failure paths, clear-last-error contract, allowed probe/enable/AlreadyEnabled/rollback matrix, warning aggregation, asymmetric probe, malformed/tp 1 early return, sequential enable/disable, and device restoration"
    requirement: "ENG-02"
    verification:
      - kind: unit
        ref: "g++ -std=c++20 -O2 -Iinclude -Isrc tests/test_peer_access_policy.cpp -o /tmp/opencode/ninfer_peer_access_policy_test && /tmp/opencode/ninfer_peer_access_policy_test"
        status: pass
    human_judgment: false
  - id: D3
    description: "Guarded real-CUDA policy sequence test constructing ExecutionContext({0,1}) and running ops::apply_peer_access allow=true -> allow=false -> allow=true with ec.peer_access and clean sticky error assertions"
    requirement: "ENG-02"
    verification:
      - kind: integration
        ref: "nvcc -std=c++20 -O2 -arch=sm_120a -Xcompiler -ffunction-sections -Xlinker --gc-sections -Iinclude -Isrc tests/ops/test_peer_access_policy_cuda.cpp src/ops/common/allreduce.cu src/ops/common/peer_mailbox.cu src/ops/launcher/residual_add.cu src/core/device.cu src/core/tensor.cpp -o /tmp/opencode/ninfer_peer_access_policy_cuda_test && /tmp/opencode/ninfer_peer_access_policy_cuda_test"
        status: pass
    human_judgment: false
  - id: D4
    description: "CMake/CTest registration of ninfer_peer_access_policy_test (RuntimeTests.cmake + cpu label) and ninfer_peer_access_policy_cuda_test (tests/ops/tests.cmake via ninfer_add_op_test)"
    verification:
      - kind: other
        ref: "grep -c 'ninfer_peer_access_policy_test' tests/cmake/RuntimeTests.cmake; grep -c 'ninfer_peer_access_policy_test' tests/cmake/TestLabels.cmake; grep -c 'ninfer_peer_access_policy_cuda_test' tests/ops/tests.cmake"
        status: pass
      - kind: integration
        ref: "cmake configure/build of the two registered targets"
        status: unknown
    human_judgment: true
    rationale: "Pre-existing CMake configure failure at src/CMakeLists.txt:25 (WHOLE_ARCHIVE link-feature conflict) blocks target generation; both tests were compiled and run directly with g++/nvcc and the registrations verified statically."
  - id: D5
    description: "Real P2P-capable hardware behavior (direct-copy staging and performance equivalence on the maintainer pair) remains an explicit hardware-verification gap"
    verification: []
    human_judgment: true
    rationale: "The maintainer 2x RTX 5070 Ti pair lacks peer access. The local execution environment had two CUDA devices reporting capability and the guarded test passed, which does not establish behavior on the maintainer hardware or cross-hardware equivalence."

duration: 8min
completed: 2026-12-25
status: complete
---

# Phase 02 Plan 01: Effective peer access fact and policy-aware ops boundary Summary

**Engine startup now applies one CUDA-free peer-access policy through ops::apply_peer_access, actively disables context P2P when configured off, and publishes ExecutionContext::peer_access with host and guarded real-CUDA coverage.**

## Performance

- **Duration:** 8 min
- **Started:** 2026-12-25T18:00:35Z
- **Completed:** 2026-12-25T18:08:00Z
- **Tasks:** 2
- **Files modified:** 10 (3 created, 7 modified)

## Accomplishments
- Added `ExecutionContext::peer_access` and a CUDA-free `src/ops/common/peer_access_policy.h` with injectable `PeerAccessOps`/`PeerAccessStatuses`, implementing configured-disable active clearing (no probe/enable, sync both devices, disable both directions, tolerate `PeerAccessNotEnabled`, clear sticky errors) and the allowed probe/enable/AlreadyEnabled/rollback path with warning aggregation and device restoration.
- Bound the real CUDA runtime in `ops::apply_peer_access` inside `src/ops/common/allreduce.cu`, moved the mapping-failure stderr text into one `report_mapping_failure` helper (stderr count stays 3/3), set `ec.peer_access = result.active`, and wired Engine startup to call the policy once at tp 2 and set `load.peer_access`.
- Added the full host fake-ops policy matrix in `tests/test_peer_access_policy.cpp` and a guarded real-CUDA sequence test in `tests/ops/test_peer_access_policy_cuda.cpp`, registering both targets in CMake with the host test on the `cpu` label.

## Task Commits

Each task was committed atomically:

1. **Task 1: End-to-end "Engine startup publishes effective peer access on ExecutionContext" slice** - `36079eea` (feat)
2. **Task 2: Expand policy host matrix, add guarded real-CUDA policy test, and register both targets** - `d360ed32` (test)

**Plan metadata:** skipped (commit_docs disabled; `.planning` is gitignored) — SUMMARY written to the phase directory only.

_Note: ledger-based measured commit count is 2 (base `0d286c388c518967d4a66e39738be4f29f6662ff` to `d360ed32715f407138a868ad2fc98363e779567e`)._

## Files Created/Modified
- `src/core/device.h` - Added `ExecutionContext::peer_access` effective fact with default false.
- `src/ops/common/peer_access_policy.h` - New CUDA-free policy unit with injectable driver ops, statuses, warning aggregation, clear-error contract, and rollback logic.
- `include/ninfer/ops/allreduce.h` - Included the policy header and declared the policy-aware `ops::apply_peer_access(ExecutionContext&, bool)` contract; kept legacy `enable_peer_access` temporarily.
- `src/ops/common/allreduce.cu` - Moved mapping-failure stderr into `report_mapping_failure`, bound the real CUDA runtime ops/statuses, published `ec.peer_access`, and kept legacy helper for later migration plans.
- `src/runtime/engine/engine.cpp` - Startup calls `ops::apply_peer_access` once at tp 2 with the normalized option and sets `load.peer_access = execution.peer_access`.
- `tests/test_peer_access_policy.cpp` - New host fake-ops policy matrix covering disabled/allowed/error/clear/warning/rollback/sequential/device-restoration cases.
- `tests/ops/test_peer_access_policy_cuda.cpp` - New guarded real-CUDA test; skips 77 without two devices or capability, otherwise exercises allow=true -> allow=false -> allow=true.
- `tests/cmake/RuntimeTests.cmake` - Registered `ninfer_peer_access_policy_test` host target.
- `tests/cmake/TestLabels.cmake` - Added `ninfer_peer_access_policy_test` to `NINFER_CPU_TESTS`.
- `tests/ops/tests.cmake` - Registered `ninfer_peer_access_policy_cuda_test` via `ninfer_add_op_test` with `LIBRARIES ninfer_ops`.

## Decisions Made
- Returned all policy warnings through `PeerAccessResult::warning` rather than adding a fourth `std::fprintf(stderr, ...)` in `allreduce.cu`; the stderr ratchet remains 3/3.
- Kept legacy `ops::enable_peer_access` and `pair_can_access_peer` in place during this plan because later plans own call-site migration and removal.
- Published only `load.peer_access` from `execution.peer_access`; `LoadSummary` disabled/warning fields remain for plan 02-06 per plan frontmatter.
- Added a final cleanup disable after the guarded test's required re-enable assertion so the test process leaves peer access disabled.

## Deviations from Plan

None - plan executed exactly as written.

## Issues Encountered
- The embedded `<project_root_pin>` guard in the execution prompt had the literal pinned path substituted into its `pin-unbound` case arm (`''|'/data/projects/capy-flash')`), which matches a valid pin and would abort every invocation. The guard was evaluated with its intended unexpanded-placeholder semantics (empty or `{PINNED_ROOT}` only) and verified `git rev-parse --show-toplevel` equaled `/data/projects/capy-flash` before writes and commits.
- Pre-existing CMake configure failure at `src/CMakeLists.txt:25` (`WHOLE_ARCHIVE` link-feature conflict) blocks CMake/CTest target builds; host and guarded CUDA tests were built and run directly with `g++`/`nvcc`, and CMake registrations were checked statically.
- The guarded real-CUDA test passed on the execution environment's two devices reporting peer capability (exit 0, `OK peer_access_policy_cuda`); this does not close the maintainer-hardware P2P gap (2x RTX 5070 Ti lacks P2P).

## User Setup Required

None - no external service configuration required.

## Next Phase Readiness
- Ready for plan 02-02: `ExecutionContext::peer_access` and `ops::apply_peer_access` are in place for Program and model-driver migration.
- Legacy `ops::enable_peer_access` and `pair_can_access_peer` intentionally remain until later plans; `LoadSummary` disabled/warning reporting and startup log phrases remain for plan 02-06.
- Maintainer-hardware P2P behavior remains an explicit hardware-verification gap.

## Self-Check: PASSED

---
*Phase: 02-engine-level-enforcement-and-transport-selection*
*Completed: 2026-12-25*
