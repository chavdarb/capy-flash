---
phase: 02-engine-level-enforcement-and-transport-selection
plan: 05
subsystem: ops-transport
tags: [p2p, peer-access, host-exchange, xin-kernel, lanes, transport-selection]

# Dependency graph
requires:
  - phase: 02-01
    provides: "ExecutionContext::peer_access effective fact and CUDA-free peer-access policy header"
  - phase: 02-04
    provides: "Legacy ops::enable_peer_access helper removed; all Op tests on ops::apply_peer_access"
provides:
  - "CUDA-free host_exchange_receive_by_kernel predicate wired into HostExchange with ec.peer_access"
  - "pair_can_access_peer capability probe removed with zero matches across src, include, and tests"
  - "Shared CUDA-free tp2_uses_host_exchange helper used by Inkling 2 and Glimmer tp 2 Programs"
affects: [phase-02 plan 02-06, phase-03]

actuals:
  tokens: 1763
  tasks: 2
  commits: 2
  plan_head_before: 2f295295065d48648f2b00c70fe5396bf9dcb903
  plan_head_after: c1b94c46514d0a63462838773a6278395cc60cc0

tech-stack:
  added: []
  patterns:
    - "HostExchange receive-kernel leg selected through a CUDA-free boolean predicate on the effective peer-access fact"
    - "Lane families share only the identical HostExchange-vs-direct predicate in src/models/lanes/"

key-files:
  created:
    - src/models/lanes/tp2_transport.h
  modified:
    - src/ops/common/peer_access_policy.h
    - src/ops/common/allreduce.cu
    - tests/test_peer_access_policy.cpp
    - src/models/inkling2/program/execution.cpp
    - src/models/glimmer/program/execution.cpp

key-decisions:
  - "HostExchange computes receive_by_kernel_ via detail::host_exchange_receive_by_kernel(xin_kernel_enabled(), ec.peer_access); NINFER_TP_XIN_KERNEL=0 still forces copies and calls_by_kernel_ stays read_by_kernel && receive_by_kernel_."
  - "pair_can_access_peer is deleted; no production code calls cudaDeviceCanAccessPeer outside the single policy binding in src/ops/common/allreduce.cu."
  - "Inkling 2 and Glimmer branch on lanes::tp2_uses_host_exchange(execution_.peer_access), leaving mailbox attachment and transport status strings unchanged."

patterns-established:
  - "CUDA-free transport predicates live beside the policy or family helpers and are exercised by direct g++ host tests"
  - "Lane-family shared decisions live in src/models/lanes/ without cross-family includes or a family base class"

requirements-completed: [ENF-01, ENF-02]

coverage:
  - id: D1
    description: "HostExchange receives by kernel only on the effective non-P2P path (xin_kernel_enabled && !peer_access), the raw capability probe is removed, and the four-case predicate matrix is host-tested"
    requirement: "ENF-01"
    verification:
      - kind: unit
        ref: "g++ -std=c++20 -O2 -Iinclude -Isrc tests/test_peer_access_policy.cpp -o /tmp/opencode/ninfer_peer_access_policy_test && /tmp/opencode/ninfer_peer_access_policy_test (OK peer_access_policy)"
        status: pass
      - kind: unit
        ref: "nvcc -std=c++20 -arch=sm_120a -Iinclude -Isrc -c src/ops/common/allreduce.cu -o /tmp/opencode/ninfer_allreduce_syntax_check.o && ! grep -Rn 'pair_can_access_peer' src include tests && grep -c 'host_exchange_receive_by_kernel' src/ops/common/allreduce.cu"
        status: pass
    human_judgment: false
  - id: D2
    description: "Inkling 2 and Glimmer use the shared CUDA-free lanes::tp2_uses_host_exchange(execution_.peer_access) predicate for HostExchange attachment while keeping status strings and mailbox attachment unchanged"
    requirement: "ENF-02"
    verification:
      - kind: unit
        ref: "grep -c 'tp2_uses_host_exchange' src/models/lanes/tp2_transport.h src/models/inkling2/program/execution.cpp src/models/glimmer/program/execution.cpp && for f in src/models/inkling2/program/execution.cpp src/models/glimmer/program/execution.cpp; do g++ -std=c++20 -fsyntax-only -Iinclude -Isrc -Ithird_party -Ithird_party/spdlog/include -Ithird_party/utf8proc/include -I/usr/local/cuda/include \"$f\"; done"
        status: pass
    human_judgment: false
  - id: D3
    description: "Runtime two-device behavior of HostExchange receive-leg selection and lane-family HostExchange attachment under configured-disabled P2P"
    verification: []
    human_judgment: true
    rationale: "Running the transports needs two CUDA devices with a model/op driver, the maintainer pair lacks direct P2P, and the pre-existing CMake configure blocker at src/CMakeLists.txt:25 prevents CTest target builds; this plan's declared verification is host predicate tests, source assertions, and direct g++/nvcc compile checks."

duration: 2 min
completed: 2026-12-25
status: complete
---

# Phase 02 Plan 05: HostExchange Receive-Leg Predicate and Shared Lane Transport Helper Summary

**HostExchange now selects its receive kernel from the effective peer-access fact through a host-tested predicate, the raw capability probe is removed, and Inkling 2 and Glimmer share one CUDA-free HostExchange attachment predicate.**

## Performance

- **Duration:** 2 min
- **Started:** 2026-12-25T18:18:30Z
- **Completed:** 2026-12-25T18:20:44Z
- **Tasks:** 2
- **Files modified:** 6 (1 created, 5 modified)

## Accomplishments
- Added `ninfer::ops::detail::host_exchange_receive_by_kernel(xin_kernel_enabled, peer_access)` returning `xin_kernel_enabled && !peer_access` to the CUDA-free `src/ops/common/peer_access_policy.h`, and wired `HostExchange` to call it with `xin_kernel_enabled()` and `ec.peer_access`.
- Removed the `pair_can_access_peer` capability probe and its only call site; `grep -Rn 'pair_can_access_peer' src include tests` now returns zero matches, and `NINFER_TP_XIN_KERNEL=0` still forces copies while `calls_by_kernel_` keeps its existing derivation.
- Added `static_assert`s and runtime assertions for all four predicate combinations in `tests/test_peer_access_policy.cpp`; the host test compiles directly with `g++` and prints `OK peer_access_policy`.
- Created `src/models/lanes/tp2_transport.h` with `ninfer::models::lanes::tp2_uses_host_exchange(bool peer_access)` returning `!peer_access`, and updated Inkling 2 and Glimmer `tp 2` constructors to branch on `lanes::tp2_uses_host_exchange(execution_.peer_access)`; status strings and mailbox attachment are unchanged.

## Task Commits

Each task was committed atomically:

1. **Task 1: Derive HostExchange receive leg from the effective fact and remove the capability probe** - `916545a9` (feat)
2. **Task 2: Extract the shared lane-family HostExchange predicate and use it in Inkling 2 and Glimmer** - `c1b94c46` (refactor)

**Plan metadata:** skipped (commit_docs disabled; `.planning` is gitignored) — SUMMARY written to the phase directory only.

_Note: ledger-based measured commit count is 2 (base `2f295295065d48648f2b00c70fe5396bf9dcb903` to `c1b94c46514d0a63462838773a6278395cc60cc0`)._

## Files Created/Modified
- `src/ops/common/peer_access_policy.h` - Added the CUDA-free `host_exchange_receive_by_kernel` predicate.
- `src/ops/common/allreduce.cu` - Removed `pair_can_access_peer`; `HostExchange` calls the predicate with `xin_kernel_enabled()` and `ec.peer_access`.
- `tests/test_peer_access_policy.cpp` - Added static and runtime assertions for all four receive-leg predicate combinations.
- `src/models/lanes/tp2_transport.h` - New shared lane-family `tp2_uses_host_exchange` helper (CUDA-free).
- `src/models/inkling2/program/execution.cpp` - Includes the lanes header and branches on `lanes::tp2_uses_host_exchange(execution_.peer_access)`.
- `src/models/glimmer/program/execution.cpp` - Includes the lanes header and branches on `lanes::tp2_uses_host_exchange(execution_.peer_access)`.

## Decisions Made
- `HostExchange` derives `receive_by_kernel_` from `detail::host_exchange_receive_by_kernel(xin_kernel_enabled(), ec.peer_access)`; `calls_by_kernel_`, receive-stream priority, `pull_peer`, `memcpy_device_async`, and `PeerMailbox` stay unchanged.
- The capability probe is deleted rather than kept behind a shim, consistent with the repo's change-consistency rule and the zero-match audit.
- The lane families share only the identical HostExchange-vs-direct boolean via `src/models/lanes/tp2_transport.h`, with no family base class, registry, or new transport path.

## Deviations from Plan

None - plan executed exactly as written.

## Issues Encountered
- The task commit was re-created locally to wrap two over-100-column lines for the repo's clang-format column limit (pre-commit is not installed in this clone); commit boundaries and content are unchanged apart from formatting.
- The hook-installed clang-format binary is not present in this environment, so formatting compliance was checked manually against `.clang-format` (ColumnLimit 100); `python3 -B tools/check_ratchets.py` passed.
- Pre-existing unrelated working-tree changes (`.gitignore`, `.planning/PROJECT.md`, untracked `a.out`) were left untouched.

## User Setup Required

None - no external service configuration required.

## Next Phase Readiness
- Ready for plan 02-06: `HostExchange` reads `ec.peer_access` through the host-tested predicate, `pair_can_access_peer` is gone, and both lane families use the shared `tp2_uses_host_exchange` helper; plan 02-06 can add the LoadSummary/startup status and transport decision matrix tests.
- The maintainer-hardware P2P gap and pre-existing CMake configure blocker are unchanged from earlier plans.

---
*Phase: 02-engine-level-enforcement-and-transport-selection*
*Completed: 2026-12-25*

## Self-Check: PASSED
