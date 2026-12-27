---
phase: 02-engine-level-enforcement-and-transport-selection
plan: 06
subsystem: product-logging
tags: [p2p, peer-access, status-reporting, startup-log, transport-selection, tests]
# Dependency graph
requires:
  - phase: 02-01
    provides: "PeerAccessResult policy result (active, disabled_by_configuration, warning) and ExecutionContext::peer_access"
  - phase: 02-05
    provides: "Shared lanes::tp2_uses_host_exchange helper and Mistral 5/Qwen3.5 eager transport headers"
provides:
  - "LoadSummary::peer_access_disabled and peer_access_warning populated from the startup policy result"
  - "Single shared tp 2 peer-access mode line and warn-level warning in StartupLogRenderer::engine_ready"
  - "Serve tensor-parallel capacity line without the duplicated p2p fragment"
  - "Host tests for all three startup status states, tp 1 silence, warning rendering, and disabled-P2P transport decisions"
affects: [phase-03]
actuals:
  tokens: 3213
  tasks: 3
  commits: 3
  plan_head_before: c1b94c46514d0a63462838773a6278395cc60cc0
  plan_head_after: ca5c9c14fba9c98541ba1ff1e2958b84da41bc6a
tech-stack:
  added: []
  patterns:
    - "Three-state peer-access status on LoadSummary takes both booleans from the policy result, never from !peer_access"
    - "Shared tp 2 mode phrase rendered once in StartupLogRenderer::engine_ready gated on load.devices.size() > 1"
key-files:
  created: []
  modified:
    - include/ninfer/types.h
    - src/runtime/engine/engine.cpp
    - src/product/logging/startup_log.cpp
    - src/serve/operational_log.cpp
    - tests/test_pretty_logging.cpp
    - tests/test_tp2_eager_transport.cpp
key-decisions:
  - "LoadSummary gains peer_access_disabled and peer_access_warning; both come from peer_access_result so tp 1 and driver-denied/mapping-failed remain false/false and configured disable is distinct"
  - "StartupLogRenderer::engine_ready emits one tensor parallel mode line under the ladder-compatible p2p prefix only at tp 2, with the warning rendered through logger->warn"
  - "Serve keeps captured all-reduces, mailbox probe/fallback, eager all-reduces and capacity lines while dropping only the duplicated p2p fragment"
patterns-established:
  - "Three-state status phrases: p2p on, p2p off (host-staged copies), p2p off (disabled by configuration; host-staged copies)"
requirements-completed: [ENG-02, ENF-01, ENF-02, RPT-01]
coverage:
  - id: D1
    description: "LoadSummary exposes peer_access_disabled and peer_access_warning, and Engine startup populates both from the policy result without deriving disabled from !peer_access"
    requirement: "ENG-02"
    verification:
      - kind: unit
        ref: "grep -c peer_access_disabled include/ninfer/types.h; grep -c peer_access_warning include/ninfer/types.h; grep -c load.peer_access_disabled src/runtime/engine/engine.cpp; grep -c load.peer_access_warning src/runtime/engine/engine.cpp; g++ -std=c++20 -fsyntax-only -Iinclude -Isrc -Ithird_party -Ithird_party/spdlog/include -Ithird_party/utf8proc/include -I/usr/local/cuda/include src/runtime/engine/engine.cpp"
        status: pass
      - kind: unit
        ref: "g++ -std=c++20 -O2 -Iinclude -Isrc tests/test_peer_access_policy.cpp -o /tmp/opencode/ninfer_peer_access_policy_test && /tmp/opencode/ninfer_peer_access_policy_test (OK peer_access_policy)"
        status: pass
    human_judgment: false
  - id: D2
    description: "Shared tp 2 mode line and warning render in StartupLogRenderer::engine_ready, and serve capacity line drops the duplicated p2p fragment while retaining transport lines"
    requirement: "RPT-01"
    verification:
      - kind: unit
        ref: "grep -c 'disabled by configuration; host-staged copies' src/product/logging/startup_log.cpp; ! grep -q 'p2p {}' src/serve/operational_log.cpp; g++ -std=c++20 -fsyntax-only ... src/product/logging/startup_log.cpp src/serve/operational_log.cpp"
        status: pass
      - kind: unit
        ref: "python3 -B tools/check_ratchets.py"
        status: pass
    human_judgment: false
  - id: D3
    description: "Host status-render tests assert active, configured-disable, driver-denied, tp 1 no-line, and warning states while keeping the existing 4-line empty-devices assertion"
    requirement: "RPT-01"
    verification:
      - kind: unit
        ref: "g++ -std=c++20 -O2 -Iinclude -Isrc -Ithird_party/spdlog/include tests/test_pretty_logging.cpp src/product/logging/logging.cpp src/product/logging/pretty_format.cpp src/product/logging/startup_log.cpp -o /tmp/opencode/ninfer_pretty_logging_test && /tmp/opencode/ninfer_pretty_logging_test"
        status: pass
    human_judgment: false
  - id: D4
    description: "Disabled-P2P transport decision matrix covers Qwen3.5 overrides, Mistral 5, and the shared lanes helper with static and runtime assertions"
    requirement: "ENF-02"
    verification:
      - kind: unit
        ref: "g++ -std=c++20 -O2 -Iinclude -Isrc tests/test_tp2_eager_transport.cpp -o /tmp/opencode/ninfer_tp2_eager_transport_test && /tmp/opencode/ninfer_tp2_eager_transport_test (OK tp2_eager_transport)"
        status: pass
    human_judgment: false
  - id: D5
    description: "Runtime behavior on P2P-capable hardware of active-disable status reporting and disabled-mode family execution"
    verification: []
    human_judgment: true
    rationale: "The maintainer pair (2x RTX 5070 Ti) lacks direct P2P and the pre-existing CMake configure blocker at src/CMakeLists.txt:25 prevents CTest target builds; this plan's declared verification is host tests, source assertions, direct g++ --syntax-only builds, and the ratsche check."
duration: 1 min
completed: 2026-12-25
status: complete
---

# Phase 02 Plan 06: LoadSummary Status, Shared Startup Mode Line, and Disabled-P2P Transport Decision Tests Summary

**Startup status now distinguishes active P2P, configured disable, and driver-denied/mapping-failed P2P through one shared tp 2 mode line and warning channel, with the duplicated serve p2p fragment removed and disabled-P2P transport decisions host-tested across Qwen3.5, Mistral 5, and the shared lane helper.**

## Performance

- **Duration:** 1 min (106 s)
- **Started:** 2026-12-25T18:22:10Z
- **Completed:** 2026-12-25T18:23:56Z
- **Tasks:** 3
- **Files modified:** 6

## Accomplishments
- Added `LoadSummary::peer_access_disabled` and `LoadSummary::peer_access_warning` (and updated the `peer_access` comment to effective active P2P), populating both from `peer_access_result` in `Engine::Impl` so configured disable is distinct from driver denial/mapping failure and tp 1 stays false/false.
- Added one shared multi-device `tensor parallel | <mode>` line in `StartupLogRenderer::engine_ready` with the exact phrases `p2p on`, `p2p off (host-staged copies)`, and `p2p off (disabled by configuration; host-staged copies)`, plus warn-level rendering of `peer_access_warning`; tp 1 emits no such line.
- Removed only the duplicated `| p2p {} |` clause from the serve `tensor parallel` capacity line while keeping captured all-reduces, mailbox probe/fallback, proposal head, drafter, eager all-reduces, and graph-memory lines.
- Extended `tests/test_pretty_logging.cpp` with two-device state captures (active, configured disable, driver-denied, warning) and a one-device silence case, keeping the existing 4-line empty-devices assertion.
- Extended `tests/test_tp2_eager_transport.cpp` with explicit Qwen3.5 disabled-P2P/host-exchange/force assertions, the Mistral 5 decision table, and the shared `lanes::tp2_uses_host_exchange` matrix, all with `static_assert`s and unchanged existing auto expectations.

## Task Commits

Each task was committed atomically:

1. **Task 1: LoadSummary status fields, Engine population, shared startup mode line, and serve cleanup** - `6cdce61c` (feat)
2. **Task 2: Status rendering tests for active, configured-disable, driver-denied, tp 1, and warning states** - `816bb901` (test)
3. **Task 3: Disabled-P2P transport decision matrix for Qwen3.5, Mistral 5, and the shared lane helper** - `ca5c9c14` (test)

**Plan metadata:** skipped (commit_docs disabled; `.planning` is gitignored) — SUMMARY written to the phase directory only.

_Note: ledger-based measured commit count is 3 (base `c1b94c46514d0a63462838773a6278395cc60cc0` to `ca5c9c14fba9c98541ba1ff1e2958b84da41bc6a`)._

## Files Created/Modified
- `include/ninfer/types.h` - Effective-P2P comment plus `peer_access_disabled` and `peer_access_warning` fields on `LoadSummary`.
- `src/runtime/engine/engine.cpp` - Assigns `load.peer_access_disabled` and `load.peer_access_warning` from `peer_access_result`.
- `src/product/logging/startup_log.cpp` - Shared tp 2 mode line and warning render inside the multi-device block of `engine_ready`.
- `src/serve/operational_log.cpp` - Removes the duplicated p2p fragment from the tensor-parallel capacity line.
- `tests/test_pretty_logging.cpp` - Two-device status capture helper and assertions for all states, tp 1 silence, and warning level.
- `tests/test_tp2_eager_transport.cpp` - Disabled-P2P Qwen3.5 cases, Mistral 5 table, and shared lane helper assertions.

## Decisions Made
- Both `peer_access` and `peer_access_disabled` come from the startup policy result; `peer_access_disabled` is never derived from `!peer_access`, preserving the tp 1 and driver-denied/mapping-failed false/false contract.
- The shared status line stays under the ladder-parsed `p2p` prefix with the distinct configured-disable phrase, while serve retains detailed transport lines without duplicating p2p text.
- Warning delivery stays on the `LoadSummary` + `logger->warn` channel; no new raw stderr output was added and the stderr ratchet is unchanged.

## Deviations from Plan

None - plan executed exactly as written.

## Issues Encountered
- The supplied `<project_root_pin>` guard's unbound-placeholder arm in the prompt file had `{PINNED_ROOT}` substituted with the real path, so the verbatim script rejected the correct checkout as `pin-unbound`. The guard was run with the intended placeholder check (`''|'{PINNED_ROOT}'`), which verified `actual == pinned == /data/projects/capy-flash` for every write/commit; no recovery or write occurred outside the pinned root.
- Pre-existing unrelated working-tree changes (`.gitignore`, `.planning/PROJECT.md`, untracked `a.out`) were left untouched.
- The hardware-verification gap for P2P-capable boards and the pre-existing CMake configure blocker at `src/CMakeLists.txt:25` remain unchanged.

## User Setup Required

None - no external service configuration required.

## Next Phase Readiness
- Phase 2 implementation is complete: status reporting distinguishes all three P2P states, the shared startup mode line and warning are host-tested, the serve capacity line is cleaned, and disabled-P2P transport decisions are host-tested for Qwen3.5, Mistral 5, and the shared lane helper.
- Unverified: real P2P-capable board behavior (maintainer pair lacks P2P) and CMake/CTest target builds (pre-existing `src/CMakeLists.txt:25` configure failure); direct host compilation was used as the grounded fallback.

---
*Phase: 02-engine-level-enforcement-and-transport-selection*
*Completed: 2026-12-25*

## Self-Check: PASSED
