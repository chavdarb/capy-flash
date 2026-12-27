---
phase: 02-engine-level-enforcement-and-transport-selection
plan: 04
subsystem: ops-tests
tags: [p2p, peer-access, execution-context, op-tests, allreduce, syntax-check]

# Dependency graph
requires:
  - phase: 02-01
    provides: "ExecutionContext::peer_access effective fact and policy-aware ops::apply_peer_access"
  - phase: 02-03
    provides: "First six Op tests migrated to ops::apply_peer_access(ec, true)"
provides:
  - "All eleven GPU Op tests set the effective peer-access fact through ops::apply_peer_access(ec, true) before constructing PeerEvents, PeerMailbox, HostExchange, or PeerLanes"
  - "Legacy ops::enable_peer_access declaration, definition, and comment references removed from include/ninfer/ops/allreduce.h and src/ops/common/allreduce.cu"
  - "Zero enable_peer_access matches across src/, include/, and tests/"
affects: [phase-02 plan 02-05, phase-03]

actuals:
  tokens: 3909
  tasks: 1
  commits: 1
  plan_head_before: f28b1512ef0ed4926603761ad5f5ebe050a60334
  plan_head_after: 2f295295065d48648f2b00c70fe5396bf9dcb903

tech-stack:
  added: []
  patterns:
    - "GPU Op tests declare a mutable ExecutionContext and set the effective peer-access fact through ops::apply_peer_access(ec, true).active before constructing transports"
    - "Ops peer-access setup exposes only the policy-aware ops::apply_peer_access entry point"

key-files:
  created: []
  modified:
    - include/ninfer/ops/allreduce.h
    - src/ops/common/allreduce.cu
    - src/ops/common/peer_access_policy.h
    - tests/ops/test_flash_next_tp2_moe.cpp
    - tests/ops/test_concat_rows_split.cpp
    - tests/ops/test_proposal_topk_split.cpp
    - tests/ops/test_linear_add_split.cpp
    - tests/ops/test_attn_input_proj_split.cpp
    - tests/test_peer_access_policy.cpp

key-decisions:
  - "Five remaining Op tests declare mutable ExecutionContext ec({0, 1}) and call ops::apply_peer_access(ec, true) before constructing any transport, consuming .active in the existing printed status expression."
  - "Removed the legacy ops::enable_peer_access declaration, definition, and comment references; the policy-aware ops::apply_peer_access remains the sole ops peer-access setup API."
  - "Renamed the internal PeerAccessOps injected enable function pointer and the host-test fake/call-log tokens from enable_peer_access to enable_peer so the zero-match repo audit holds without aliasing the removed helper."
  - "pair_can_access_peer and its probe body remain for plan 02-05 to replace with the ExecutionContext fact."

patterns-established:
  - "Op tests use ops::apply_peer_access(ec, true).active as both the printed peer-access status and the transport-selection precondition"
  - "Removed legacy helper names are audited with grep -Rn over src, include, and tests"

requirements-completed: [ENF-01]

coverage:
  - id: D1
    description: "All five remaining Op tests set peer access through ops::apply_peer_access(ec, true) on a mutable ExecutionContext before constructing PeerEvents, PeerMailbox, HostExchange, or PeerLanes, keeping printed messages and test bodies unchanged"
    requirement: "ENF-01"
    verification:
      - kind: unit
        ref: "! grep -Rn 'enable_peer_access' src include tests && for f in tests/ops/test_{flash_next_tp2_moe,concat_rows_split,proposal_topk_split,linear_add_split,attn_input_proj_split}.cpp; do grep -q apply_peer_access \"$f\"; g++ -std=c++20 -fsyntax-only -Iinclude -Isrc -Itests -Itests/ops -Ithird_party -Ithird_party/spdlog/include -Ithird_party/utf8proc/include -I/usr/local/cuda/include \"$f\"; done"
        status: pass
    human_judgment: false
  - id: D2
    description: "Legacy ops::enable_peer_access declaration/definition and comment references are removed from include/ninfer/ops/allreduce.h and src/ops/common/allreduce.cu with no compatibility alias, and the zero-match grep audit holds across src, include, and tests"
    requirement: "ENF-01"
    verification:
      - kind: unit
        ref: "! grep -Rn 'enable_peer_access' src include tests && nvcc -std=c++20 -arch=sm_120a -Iinclude -Isrc -c src/ops/common/allreduce.cu -o /tmp/opencode/ninfer_allreduce_syntax_check.o"
        status: pass
      - kind: unit
        ref: "g++ -std=c++20 -O2 -Iinclude -Isrc tests/test_peer_access_policy.cpp -o /tmp/opencode/test_peer_access_policy && /tmp/opencode/test_peer_access_policy (OK peer_access_policy)"
        status: pass
    human_judgment: false
  - id: D3
    description: "Runtime two-device execution of the five migrated GPU Op tests and direct-P2P behavior on the maintainer pair"
    verification: []
    human_judgment: true
    rationale: "Executing these Op tests requires two CUDA devices; the maintainer hardware lacks direct P2P and the pre-existing CMake configure blocker at src/CMakeLists.txt:25 prevents CTest target builds, so this plan's declared verification is source assertions plus direct g++/nvcc compile checks."

duration: 2 min
completed: 2026-12-25
status: complete
---

# Phase 02 Plan 04: Remaining Op Tests and Legacy Peer-Access Helper Removal Summary

**All eleven GPU Op tests now set the effective peer-access fact through `ops::apply_peer_access(ec, true)`, and the policy-bypassing `ops::enable_peer_access` helper is fully removed from the ops header and CUDA binding.**

## Performance

- **Duration:** 2 min
- **Started:** 2026-12-25T18:14:49Z
- **Completed:** 2026-12-25T18:16:29Z
- **Tasks:** 1
- **Files modified:** 9

## Accomplishments
- Migrated `tests/ops/test_flash_next_tp2_moe.cpp`, `tests/ops/test_concat_rows_split.cpp`, `tests/ops/test_proposal_topk_split.cpp`, `tests/ops/test_linear_add_split.cpp`, and `tests/ops/test_attn_input_proj_split.cpp` to mutable `ExecutionContext ec({0, 1})` and `ops::apply_peer_access(ec, true)` before transport construction; the four split tests consume `.active` in the existing printed `"direct" : "host-staged"` expression, with printed messages and test bodies unchanged.
- Removed the `bool enable_peer_access(const ExecutionContext& ec)` declaration and contract comment from `include/ninfer/ops/allreduce.h` and its definition from `src/ops/common/allreduce.cu`; updated the header top comment to name `apply_peer_access()` and the `pair_can_access_peer` comment to state the bidirectional-support rule without naming the removed helper.
- Renamed the internal `PeerAccessOps` injected enable function pointer and the host-test fake/call-log tokens from `enable_peer_access` to `enable_peer`, leaving zero `enable_peer_access` matches across `src/`, `include/`, and `tests/`.

## Task Commits

Each task was committed atomically:

1. **Task 1: Migrate remaining five Op tests and remove legacy peer-access helper** - `2f295295` (refactor)

**Plan metadata:** skipped (commit_docs disabled; `.planning` is gitignored) — SUMMARY written to the phase directory only.

_Note: ledger-based measured commit count is 1 (base `f28b1512ef0ed4926603761ad5f5ebe050a60334` to `2f295295065d48648f2b00c70fe5396bf9dcb903`)._

## Files Created/Modified
- `include/ninfer/ops/allreduce.h` - Removed legacy `enable_peer_access` declaration/comment; top comment now names `apply_peer_access()`.
- `src/ops/common/allreduce.cu` - Removed legacy `enable_peer_access` definition; `pair_can_access_peer` comment updated (probe code unchanged).
- `src/ops/common/peer_access_policy.h` - Renamed injected `PeerAccessOps::enable_peer_access` field to `enable_peer` (behavior unchanged).
- `tests/ops/test_flash_next_tp2_moe.cpp` - Mutable `ExecutionContext`; `(void)ops::apply_peer_access(ec, true)` before `PeerEvents`/`PeerMailbox`.
- `tests/ops/test_concat_rows_split.cpp` - Mutable context; `.active` status expression before `PeerEvents`/`HostExchange`.
- `tests/ops/test_proposal_topk_split.cpp` - Mutable context; `.active` status expression before `PeerMailbox`.
- `tests/ops/test_linear_add_split.cpp` - Mutable context; `.active` status expression before `PeerEvents`.
- `tests/ops/test_attn_input_proj_split.cpp` - Mutable context; `.active` status expression before split-rejection and parity cases.
- `tests/test_peer_access_policy.cpp` - Renamed fake and call-log tokens to `enable_peer`; host policy test still passes.

## Decisions Made
- Five remaining Op tests declare mutable `ExecutionContext` and call `ops::apply_peer_access(ec, true)` before constructing any transport, consuming `.active` where a boolean was used; printed messages and downstream test bodies stay unchanged.
- The policy-aware `ops::apply_peer_access` is the only ops peer-access setup API; no compatibility alias remains.
- The internal injected driver-operation field is named `enable_peer` so the legacy helper name is fully absent from `src/`, `include/`, and `tests/`.
- `pair_can_access_peer` and its probe body remain untouched for plan 02-05.

## Deviations from Plan

### Auto-fixed Issues

**1. [Rule 3 - Blocking acceptance criterion] Renamed internal policy-seam enable token to satisfy zero-match grep audit**
- **Found during:** Task 1 (acceptance-criteria verification)
- **Issue:** The plan requires `grep -Rn 'enable_peer_access' src include tests` to return zero matches, but plan 02-01's CUDA-free `PeerAccessOps` struct named its injected enable function pointer `enable_peer_access` and `tests/test_peer_access_policy.cpp` used `fake_enable_peer_access` plus `"enable_peer_access:..."` call-log strings. After migrating the five Op tests and removing the legacy declaration/definition/comments, 15 matches remained in those two policy-seam files.
- **Fix:** Renamed `PeerAccessOps::enable_peer_access` to `enable_peer` and its call site in `src/ops/common/peer_access_policy.h`; renamed the host-test fake function, aggregate initializer entry, call-log prefixes, and `has_call` probes in `tests/test_peer_access_policy.cpp`. No behavior changed.
- **Files modified:** `src/ops/common/peer_access_policy.h`, `tests/test_peer_access_policy.cpp`
- **Verification:** `grep -Rn 'enable_peer_access' src include tests` exits 1 (zero matches); `g++ -std=c++20 -O2 -Iinclude -Isrc tests/test_peer_access_policy.cpp` compiles and prints `OK peer_access_policy`; `python3 -B tools/check_ratchets.py` exits 0.
- **Committed in:** `2f295295` (part of task commit)

---

**Total deviations:** 1 auto-fixed (1 Rule 3)
**Impact on plan:** Mechanical rename of internal policy-seam identifiers to satisfy the declared zero-match audit; no behavioral, transport, or API change beyond the planned legacy helper removal.

## Issues Encountered
- The plan's stated grep baseline (30) did not match the actual pre-edit count (24); the planner's count included the seven Op-test call sites that plan 02-03 had already migrated. The zero-match target was met after migrating the remaining five sites and the internal rename deviation above.
- The embedded `<project_root_pin>` guard had the literal pinned path substituted into its `pin-unbound` case arm, which would match a valid pin and abort every invocation. The guard was evaluated with its intended unexpanded-placeholder semantics and verified `git rev-parse --show-toplevel` equaled `/data/projects/capy-flash` before writes and the commit.
- The pre-existing CMake configure failure at `src/CMakeLists.txt:25` (`WHOLE_ARCHIVE` link-feature conflict) blocks CMake/CTest target builds; verification used the plan-specified direct `g++ -fsyntax-only` checks, the `nvcc -c` compile check, and the direct `g++` host policy test.
- The five migrated GPU Op tests were not executed at runtime (needs two CUDA devices and the blocked CMake test targets); this plan's declared verification is syntax-only and source assertions.
- Pre-existing unrelated working-tree changes (`.gitignore`, `.planning/PROJECT.md`, untracked `a.out`) were left untouched.

## User Setup Required

None - no external service configuration required.

## Next Phase Readiness
- Ready for plan 02-05: `ops::enable_peer_access` is fully removed and all eleven Op tests use `ops::apply_peer_access(ec, true)`; `pair_can_access_peer` remains in `src/ops/common/allreduce.cu` for replacement with the `ExecutionContext` fact.
- The maintainer-hardware P2P gap and pre-existing CMake configure blocker are unchanged from earlier plans.

---
*Phase: 02-engine-level-enforcement-and-transport-selection*
*Completed: 2026-12-25*

## Self-Check: PASSED
