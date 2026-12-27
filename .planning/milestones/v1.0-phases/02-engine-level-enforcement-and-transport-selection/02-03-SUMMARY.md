---
phase: 02-engine-level-enforcement-and-transport-selection
plan: 03
subsystem: ops-tests
tags: [p2p, peer-access, execution-context, op-tests, syntax-check]

# Dependency graph
requires:
  - phase: 02-01
    provides: "ExecutionContext::peer_access effective fact and policy-aware ops::apply_peer_access"
provides:
  - "Six GPU Op tests set the effective peer-access fact via ops::apply_peer_access(ec, true) before constructing PeerEvents, PeerMailbox, HostExchange, or PeerLanes"
affects: [phase-02 plan 02-04, phase-03]

actuals:
  tokens: 1198
  tasks: 1
  commits: 1
  plan_head_before: c9e0b670008fa7e6159358a670ce4942ee1f700c
  plan_head_after: f28b1512ef0ed4926603761ad5f5ebe050a60334

tech-stack:
  added: []
  patterns:
    - "GPU Op tests declare a mutable ExecutionContext and set the effective peer-access fact through ops::apply_peer_access(ec, true).active before constructing transports"

key-files:
  created: []
  modified:
    - tests/ops/test_allreduce.cpp
    - tests/ops/test_allreduce_f32.cpp
    - tests/ops/test_linear_split.cpp
    - tests/ops/test_proposal_head_split.cpp
    - tests/ops/test_linear_swiglu_split.cpp
    - tests/ops/test_output_head_split.cpp

key-decisions:
  - "Six Op tests declare mutable ExecutionContext ec({0, 1}) and consume ops::apply_peer_access(ec, true).active at all seven peer-access sites before constructing transports."
  - "The legacy enable_peer_access declaration/definition remains in include/ninfer/ops/allreduce.h and src/ops/common/allreduce.cu until plan 02-04 migrates the remaining five Op tests and removes it."

requirements-completed: [ENF-01]

coverage:
  - id: D1
    description: "Six GPU Op tests set the effective peer-access fact through ops::apply_peer_access(ec, true) before constructing PeerEvents, PeerMailbox, HostExchange, or PeerLanes; no legacy helper call remains in them and all six compile syntax-only"
    requirement: "ENF-01"
    verification:
      - kind: other
        ref: "! grep -n 'enable_peer_access' <six Op tests> && grep -c 'apply_peer_access' (1 for test_allreduce.cpp, 2 for test_allreduce_f32.cpp, 1 each for the four split tests) && g++ -std=c++20 -fsyntax-only -Iinclude -Isrc -Itests -Itests/ops -Ithird_party -Ithird_party/spdlog/include -Ithird_party/utf8proc/include -I/usr/local/cuda/include <each Op test>"
        status: pass
    human_judgment: false
  - id: D2
    description: "Runtime transport selection of the six migrated Op tests on a two-GPU node"
    verification: []
    human_judgment: true
    rationale: "This plan's declared verification is source assertions and direct g++ syntax-only; executing the GPU Op tests needs two CUDA devices and model-free fixtures, and the pre-existing CMake configure blocker at src/CMakeLists.txt:25 blocks CTest target generation."

duration: 1min
completed: 2026-12-25
status: complete
---

# Phase 02 Plan 03: Six Op Tests on Policy-Aware Peer Access Summary

**Six GPU Op tests now set ExecutionContext::peer_access through ops::apply_peer_access(ec, true) before constructing any transport.**

## Performance

- **Duration:** 1 min
- **Started:** 2026-12-25T18:13:13Z
- **Completed:** 2026-12-25T18:14:11Z
- **Tasks:** 1
- **Files modified:** 6

## Accomplishments
- Migrated `tests/ops/test_allreduce.cpp` and `tests/ops/test_allreduce_f32.cpp` to mutable `ExecutionContext ec({0, 1})` and `ops::apply_peer_access(ec, true).active`, covering all three sites including the `PeerLanes` direct-selection boolean in `test_allreduce_f32.cpp`.
- Migrated the four split Op tests (`test_linear_split.cpp`, `test_proposal_head_split.cpp`, `test_linear_swiglu_split.cpp`, `test_output_head_split.cpp`) to the same mutable context and `.active` status expression, keeping all printed messages and downstream test bodies unchanged.
- Confirmed zero `enable_peer_access` calls remain in the six files and passed direct `g++ -std=c++20 -fsyntax-only` with the repo include paths on all six translation units; `python3 -B tools/check_ratchets.py` exited 0.

## Task Commits

Each task was committed atomically:

1. **Task 1: Migrate six Op tests to ops::apply_peer_access(ec, true)** - `f28b1512` (test)

**Plan metadata:** skipped (commit_docs disabled; `.planning` is gitignored) — SUMMARY written to the phase directory only.

_Note: ledger-based measured commit count is 1 (base `c9e0b670008fa7e6159358a670ce4942ee1f700c` to `f28b1512ef0ed4926603761ad5f5ebe050a60334`)._

## Files Created/Modified
- `tests/ops/test_allreduce.cpp` - Mutable `ExecutionContext ec({0, 1})`; `peer_access = ops::apply_peer_access(ec, true).active` before `PeerEvents`.
- `tests/ops/test_allreduce_f32.cpp` - Mutable context; `.active` at both the printed status site and the split-lane `p2p` boolean before `PeerLanes`/`HostExchange`.
- `tests/ops/test_linear_split.cpp` - Mutable context; `.active` in the printed peer-access status expression before `PeerEvents`.
- `tests/ops/test_proposal_head_split.cpp` - Mutable context; `.active` in the printed peer-access status expression before `PeerMailbox`.
- `tests/ops/test_linear_swiglu_split.cpp` - Mutable context; `.active` in the printed peer-access status expression before `PeerEvents`.
- `tests/ops/test_output_head_split.cpp` - Mutable context; `.active` in the printed peer-access status expression before head-split execution.

## Decisions Made
- Six Op tests declare mutable `ExecutionContext` and consume `ops::apply_peer_access(ec, true).active` at every site so the effective fact on `ExecutionContext` agrees with the boolean used to construct transports.
- The legacy `enable_peer_access` declaration/definition and `pair_can_access_peer` remain untouched in `include/ninfer/ops/allreduce.h` / `src/ops/common/allreduce.cu` and `test_allreduce_f32.cpp`'s existing comments; plan 02-04 removes them after the remaining five Op tests migrate.

## Deviations from Plan

None - plan executed exactly as written.

## Issues Encountered
- The embedded `<project_root_pin>` guard in the execution prompt had the literal pinned path substituted into its `pin-unbound` case arm, which would match a valid pin and abort every invocation. The guard was evaluated with its intended unexpanded-placeholder semantics and verified `git rev-parse --show-toplevel` equaled `/data/projects/capy-flash` before writes and the commit.
- The pre-existing CMake configure failure at `src/CMakeLists.txt:25` (`WHOLE_ARCHIVE` link-feature conflict) blocks CMake/CTest target builds; verification used the plan-specified direct `g++ -fsyntax-only` checks and source assertions.
- The six GPU Op tests were not executed at runtime (needs two CUDA devices and the blocked CMake test targets); this plan's declared verification is syntax-only and source assertions.
- Pre-existing unrelated working-tree changes (`.gitignore`, `.planning/PROJECT.md`, untracked `a.out`) were left untouched.

## User Setup Required

None - no external service configuration required.

## Next Phase Readiness
- Ready for plan 02-04: no legacy helper calls remain in these six Op tests; the remaining five Op tests (`test_flash_next_tp2_moe.cpp`, `test_concat_rows_split.cpp`, `test_proposal_topk_split.cpp`, `test_linear_add_split.cpp`, `test_attn_input_proj_split.cpp`) and legacy helper removal remain for plan 02-04.
- The maintainer-hardware P2P gap and pre-existing CMake configure blocker are unchanged from earlier plans.

---
*Phase: 02-engine-level-enforcement-and-transport-selection*
*Completed: 2026-12-25*

## Self-Check: PASSED
