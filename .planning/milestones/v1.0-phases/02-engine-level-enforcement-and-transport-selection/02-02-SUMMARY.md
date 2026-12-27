---
phase: 02-engine-level-enforcement-and-transport-selection
plan: 02
subsystem: models-ops-migration
tags: [p2p, peer-access, execution-context, model-programs, test-drivers, syntax-check]

# Dependency graph
requires:
  - phase: 02-01
    provides: "ExecutionContext::peer_access effective fact and policy-aware ops::apply_peer_access"
provides:
  - "Qwen3.5, Mistral 5, Inkling 2, and Glimmer tp 2 Programs read ExecutionContext::peer_access instead of re-probing or re-enabling P2P"
  - "Six model test drivers call ops::apply_peer_access(..., true) before constructing PeerEvents, HostExchange, or PeerLanes"
affects: [phase-02 plans 02-03..02-06, phase-03]

actuals:
  tokens: 2271
  tasks: 2
  commits: 2
  plan_head_before: d360ed32715f407138a868ad2fc98363e779567e
  plan_head_after: c9e0b670008fa7e6159358a670ce4942ee1f700c

tech-stack:
  added: []
  patterns:
    - "Family Program transport decisions read the single Engine-published ExecutionContext::peer_access fact"
    - "Model test drivers set the effective fact via ops::apply_peer_access(..., true) before constructing transport objects"

key-files:
  created: []
  modified:
    - src/models/qwen3_5/program/tp2/program_impl_tp2.cpp
    - src/models/mistral5/program/tp2/program_impl_tp2.cpp
    - src/models/inkling2/program/execution.cpp
    - src/models/glimmer/program/execution.cpp
    - tests/models/qwen3_5/test_text_context_tp2.cpp
    - tests/models/mistral5/m5_tf_driver.cpp
    - tests/models/glimmer/glimmer_tf_driver.cpp
    - tests/models/glimmer/drafter_replay.cpp
    - tests/models/inkling2/inkling2_tf_driver.cpp
    - tests/models/inkling2/inkling2_vision_driver.cpp

key-decisions:
  - "Programs read the Engine-published ExecutionContext::peer_access fact directly; transport attachment, mailbox behavior, and status strings stay unchanged."
  - "The legacy enable_peer_access declaration and definition stay in place because plan 02-04 removes them after the remaining Op tests migrate."

requirements-completed: [ENF-01]

coverage:
  - id: D1
    description: "Qwen3.5, Mistral 5, Inkling 2, and Glimmer tp 2 Programs read ExecutionContext::peer_access and keep their transport/mailbox/status decisions unchanged"
    requirement: "ENF-01"
    verification:
      - kind: other
        ref: "! grep -Rn 'enable_peer_access' src/models && grep -c 'execution_context->peer_access' for Qwen3.5/Mistral 5 and 'execution_.peer_access' for Inkling 2/Glimmer && g++ -std=c++20 -fsyntax-only -Iinclude -Isrc -Ithird_party -Ithird_party/spdlog/include -Ithird_party/utf8proc/include -I/usr/local/cuda/include <each Program>.cpp"
        status: pass
    human_judgment: false
  - id: D2
    description: "Six model test drivers call ops::apply_peer_access(..., true) before constructing PeerEvents, HostExchange, or PeerLanes; Mistral 5 uses its existing execution_ member"
    requirement: "ENF-01"
    verification:
      - kind: other
        ref: "! grep -Rn 'enable_peer_access' tests/models && grep -q 'apply_peer_access' for all six drivers && grep -c 'apply_peer_access(execution_, true)' tests/models/mistral5/m5_tf_driver.cpp && g++ -std=c++20 -fsyntax-only -Iinclude -Isrc -Itests -Itests/ops -Ithird_party -Ithird_party/spdlog/include -Ithird_party/utf8proc/include -I/usr/local/cuda/include <each driver>.cpp"
        status: pass
    human_judgment: false
  - id: D3
    description: "Runtime transport selection of the migrated Programs and model drivers on a two-GPU node"
    verification: []
    human_judgment: true
    rationale: "This plan's declared verification is source assertions and direct g++ syntax-only; model driver execution needs real model artifacts and GPUs, and the pre-existing CMake configure blocker at src/CMakeLists.txt:25 blocks CTest target generation."

duration: 1min
completed: 2026-12-25
status: complete
---

# Phase 02 Plan 02: Family Programs and Model Drivers on Effective Peer Access Summary

**Four family tp 2 Programs now read ExecutionContext::peer_access, and six model test drivers set it via ops::apply_peer_access(..., true) before constructing any transport.**

## Performance

- **Duration:** 1 min
- **Started:** 2026-12-25T18:10:36Z
- **Completed:** 2026-12-25T18:11:54Z
- **Tasks:** 2
- **Files modified:** 10

## Accomplishments
- Replaced every `ops::enable_peer_access` call in the four family `tp 2` Programs with a read of the single published fact: `execution_context->peer_access` in Qwen3.5 and Mistral 5, `execution_.peer_access` in Inkling 2 and Glimmer; comments now describe the Engine-published fact and transport/mailbox/status code is unchanged.
- Migrated all six model test drivers to `ops::apply_peer_access(..., true)` before `PeerEvents`, `HostExchange`, or `PeerLanes` construction, consuming `.active` in the Glimmer and Inkling 2 drivers and using the existing `execution_` member in Mistral 5.
- Confirmed zero `enable_peer_access` occurrences remain under `src/models` and `tests/models`, left the legacy declaration/definition untouched in `include/ninfer/ops/allreduce.h` / `src/ops/common/allreduce.cu`, and passed direct `g++ -std=c++20 -fsyntax-only` on all ten modified translation units.

## Task Commits

Each task was committed atomically:

1. **Task 1: Migrate the four family tp 2 Programs to read ExecutionContext::peer_access** - `c5ad5bc1` (feat)
2. **Task 2: Migrate the six model test drivers to ops::apply_peer_access(..., true)** - `c9e0b670` (test)

**Plan metadata:** skipped (commit_docs disabled; `.planning` is gitignored) — SUMMARY written to the phase directory only.

_Note: ledger-based measured commit count is 2 (base `d360ed32715f407138a868ad2fc98363e779567e` to `c9e0b670008fa7e6159358a670ce4942ee1f700c`)._

## Files Created/Modified
- `src/models/qwen3_5/program/tp2/program_impl_tp2.cpp` - Reads `execution_context->peer_access`; updated eager-transport comment.
- `src/models/mistral5/program/tp2/program_impl_tp2.cpp` - Reads `execution_context->peer_access`; updated eager-transport comment.
- `src/models/inkling2/program/execution.cpp` - Reads `execution_.peer_access` in the `tp_ == 2` block.
- `src/models/glimmer/program/execution.cpp` - Reads `execution_.peer_access` in the `tp_ == 2` block.
- `tests/models/qwen3_5/test_text_context_tp2.cpp` - Both sites call `ops::apply_peer_access(execution, true)` before `PeerEvents`.
- `tests/models/mistral5/m5_tf_driver.cpp` - Calls `ops::apply_peer_access(execution_, true)` before `PeerEvents`/`HostExchange`.
- `tests/models/glimmer/glimmer_tf_driver.cpp` - `peer_ = ops::apply_peer_access(*execution_, true).active` before `PeerEvents`.
- `tests/models/glimmer/drafter_replay.cpp` - Calls `ops::apply_peer_access(execution, true)` before `PeerEvents`.
- `tests/models/inkling2/inkling2_tf_driver.cpp` - `peer_ = ops::apply_peer_access(*execution_, true).active` before `PeerEvents`.
- `tests/models/inkling2/inkling2_vision_driver.cpp` - `const bool peer = tp == 2 && ops::apply_peer_access(execution, true).active` before `PeerEvents`.

## Decisions Made
- Programs read the single Engine-published `peer_access` fact directly and keep all transport attachment, mailbox, and status-string decisions unchanged.
- The legacy `enable_peer_access` declaration/definition and `pair_can_access_peer` remain untouched in this plan; plan 02-04 removes them after the remaining Op tests migrate.

## Deviations from Plan

None - plan executed exactly as written.

## Issues Encountered
- The embedded `<project_root_pin>` guard in the execution prompt had the literal pinned path substituted into its `pin-unbound` case arm, which matches a valid pin and would abort every invocation. The guard was evaluated with its intended unexpanded-placeholder semantics (empty or placeholder only) and verified `git rev-parse --show-toplevel` equaled `/data/projects/capy-flash` before writes and each commit.
- The pre-existing CMake configure failure at `src/CMakeLists.txt:25` (`WHOLE_ARCHIVE` link-feature conflict) blocks CMake/CTest target builds; verification used the plan-specified direct `g++ -fsyntax-only` checks and source assertions, plus `python3 -B tools/check_ratchets.py` (exit 0).
- Model driver runtime execution was not run (requires real artifacts and GPUs); this plan's declared verification is syntax-only and source assertions.
- Pre-existing unrelated working-tree changes (`.gitignore`, `.planning/PROJECT.md`, untracked `a.out`) were left untouched.

## User Setup Required

None - no external service configuration required.

## Next Phase Readiness
- Ready for plan 02-03: no legacy helper calls remain under `src/models` or `tests/models`; Op test migration and legacy helper removal are still pending in later plans.
- Runtime transport behavior of the migrated Programs/drivers remains to be exercised on a two-GPU node; the maintainer-hardware P2P gap from plan 02-01 is unchanged.

---
*Phase: 02-engine-level-enforcement-and-transport-selection*
*Completed: 2026-12-25*

## Self-Check: PASSED
