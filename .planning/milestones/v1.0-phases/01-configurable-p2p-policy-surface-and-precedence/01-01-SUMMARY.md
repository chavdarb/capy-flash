---
phase: 01-configurable-p2p-policy-surface-and-precedence
plan: 01
subsystem: runtime
tags: [p2p, engine-options, environment-variables, cmake, ctest]

requires: []
provides:
  - "Public tri-state EngineOptions::allow_peer_access option"
  - "tp-2 NINFER_TP_P2P strict precedence resolution in runtime::normalize_engine_options"
  - "ninfer_engine_options_test host smoke test and cpu label registration"
  - "getenv allowlist entry and Engine-level diagnostics documentation for NINFER_TP_P2P"
affects: [01-02, 01-03, 01-04, phase-02, phase-03]

actuals:
  tokens: 3027
  tasks: 2
  commits: 2
  plan_head_before: 9c79d144a5078b9b71a02763512cf58d1f40d596
  plan_head_after: 9fdde76ca5433bbfbda43b1fe102936c85597dbc

tech-stack:
  added: []
  patterns:
    - "Option-first environment fallback with has_value() presence checks"
    - "RAII scoped environment guard for host-only option tests"
    - "Disable-only option resolved before the disabled-cache early return"

key-files:
  created:
    - tests/test_engine_options.cpp
  modified:
    - include/ninfer/types.h
    - src/runtime/engine/engine_options.cpp
    - tests/cmake/RuntimeTests.cmake
    - tests/cmake/TestLabels.cmake
    - tools/ratchets/getenv.allow
    - docs/capy-flash/diagnostics.md

key-decisions:
  - "Resolve NINFER_TP_P2P immediately after tp/devices validation and before context-cache validation so Generation, CausalScoring, and disabled-cache paths resolve identically."
  - "Host test covers the four tracer cases plus the must-have precedence checks (explicit true/false skip malformed env, empty/auto/off/invalid values, tp-1 untouched)."
  - "NINFER_TP_P2P documented as an Engine-level production variable under Two-GPU transport, not with the Qwen-only NINFER_TP_* switches."

requirements-completed: [ENG-01, ENV-01, PREC-01]

coverage:
  - id: D1
    description: "EngineOptions::allow_peer_access resolves NINFER_TP_P2P at tp 2 with strict validation and explicit-option precedence, before the cache early return; tp 1 leaves the field untouched."
    requirement: "ENV-01"
    verification:
      - kind: unit
        ref: "g++ -std=c++20 -O2 -Iinclude -Isrc tests/test_engine_options.cpp src/runtime/engine/engine_options.cpp -o /tmp/opencode/ninfer_engine_options_test && /tmp/opencode/ninfer_engine_options_test"
        status: pass
    human_judgment: false
  - id: D2
    description: "ninfer_engine_options_test is registered in RuntimeTests.cmake, labeled cpu in TestLabels.cmake, and builds through the project CMake/CTest targets."
    verification:
      - kind: other
        ref: "grep ninfer_engine_options_test tests/cmake/RuntimeTests.cmake tests/cmake/TestLabels.cmake"
        status: pass
      - kind: integration
        ref: "cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON -DPython3_EXECUTABLE=$(command -v python3) && cmake --build build --target ninfer_engine_options_test -j && ctest --test-dir build -R '^ninfer_engine_options_test$' --output-on-failure"
        status: unknown
    human_judgment: true
    rationale: "The repository CMake configure fails at generate time before compiling tests with a pre-existing WHOLE_ARCHIVE link-feature error in src/CMakeLists.txt (independent of this plan's test registration); the test binary itself was verified by direct compilation and execution."
  - id: D3
    description: "NINFER_TP_P2P getenv literal is allowlisted at count 1 and documented as an Engine-level variable; both repository guards pass."
    requirement: "PREC-01"
    verification:
      - kind: other
        ref: "python3 -B tools/check_docs.py ."
        status: pass
      - kind: other
        ref: "python3 -B tools/check_ratchets.py"
        status: pass
    human_judgment: false

duration: 2min
completed: 2026-12-25
status: complete
---

# Phase 01 Plan 01: Allowlist and document NINFER_TP_P2P with tri-state EngineOptions policy Summary

**Added tri-state EngineOptions::allow_peer_access and strict tp-2 NINFER_TP_P2P resolution before the cache early return, with host smoke coverage, getenv allowlist, and diagnostics row.**

## Performance

- **Duration:** 2 min
- **Started:** 2026-12-25T14:56:22Z
- **Completed:** 2026-12-25T14:58:27Z
- **Tasks:** 2
- **Files modified:** 7

## Accomplishments
- Added `EngineOptions::allow_peer_access` (`std::optional<bool>`) with documented unset/environment/auto/true/false/tp-1 contract.
- Resolved `NINFER_TP_P2P` once at tp 2 in `runtime::normalize_engine_options`: unset/empty/`auto` -> `true`, `off` -> `false`, every other value throws `std::invalid_argument` naming `NINFER_TP_P2P`, `auto`, `off`; explicit `true`/`false` skips the environment, and tp 1 is untouched. Resolution precedes the disabled-context-cache early return.
- Added `tests/test_engine_options.cpp` and registered `ninfer_engine_options_test` in CMake with the `cpu` label.
- Added the sorted `getenv` allowlist line and an Engine-level `NINFER_TP_P2P` row under Two-GPU transport.

## Task Commits

Each task was committed atomically:

1. **Task 1: End-to-end "EngineOptions::allow_peer_access resolves at tp 2" slice** - `8d11569a` (feat)
2. **Task 2: Guard compliance for the new NINFER_TP_P2P environment read** - `9fdde76c` (docs)

**Plan metadata:** skipped (commit_docs disabled; .planning is gitignored) — SUMMARY written to the phase directory only.

_Note: The ledger-based measured commit count is 2 (base `9c79d144a5078b9b71a02763512cf58d1f40d596` to `9fdde76ca5433bbfbda43b1fe102936c85597dbc`)._

## Files Created/Modified
- `include/ninfer/types.h` - Added tri-state `EngineOptions::allow_peer_access` after `tp_mailbox`.
- `src/runtime/engine/engine_options.cpp` - Added tp-2 `NINFER_TP_P2P` resolution and validation block before context-cache handling.
- `tests/test_engine_options.cpp` - Host smoke test for tp-2 resolution, strict validation, explicit-option precedence, CausalScoring early-return ordering, and tp-1 pass-through.
- `tests/cmake/RuntimeTests.cmake` - Registered `ninfer_engine_options_test` compiling `engine_options.cpp` with `ninfer_runtime_support`.
- `tests/cmake/TestLabels.cmake` - Added `ninfer_engine_options_test` to `NINFER_CPU_TESTS`.
- `tools/ratchets/getenv.allow` - Added `1 src/runtime/engine/engine_options.cpp` in sorted order.
- `docs/capy-flash/diagnostics.md` - Added Engine-level `NINFER_TP_P2P` row under Two-GPU transport.

## Decisions Made
- Placed the resolution block after tp/devices validation and before the `ContextCacheOptions& cache` / `!cache.enabled` return so Generation, CausalScoring, and CLI disabled-cache paths all observe it.
- Covered the plan's must-have truths (explicit skip of malformed env, empty/`auto`/`off`/invalid values, tp-1 untouched) in the host smoke test in addition to the four specified tracer cases.
- Documented `NINFER_TP_P2P` as an Engine-level production variable so it does not inherit the Qwen-only `NINFER_TP_*` note.

## Deviations from Plan

None - plan executed exactly as written.

## Issues Encountered
- The plan's CMake/CTest verification command could not reach the build step: `cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON ...` fails during generation with pre-existing errors in `src/CMakeLists.txt:25` ("Impossible to link target 'ninfer_shared' because the link item ... has already occurred with the feature 'WHOLE_ARCHIVE'"). This occurs before test CMake files are involved and is independent of this plan's changes (Ninja generator reproduces it too).
- Verification fallback performed: compiled `tests/test_engine_options.cpp` together with `src/runtime/engine/engine_options.cpp` directly using `g++ -std=c++20 -O2 -Iinclude -Isrc`; the test printed `ok` and exited 0. Both repository guards (`check_docs.py`, `check_ratchets.py`) exited 0.
- Implication: the `ninfer_engine_options_test` target registration and `cpu` label are verified statically, and the underlying test logic is verified by direct compilation, but the CMake/CTest target build itself remains unverified in this environment until the pre-existing `ninfer_shared` link-feature error is resolved.

## Known Stubs
None.

## Threat Flags
None.

## User Setup Required
None - no external service configuration required.

## Next Phase Readiness
- `EngineOptions::allow_peer_access` and `NINFER_TP_P2P` resolution are ready for plan 01-02 CLI plumbing (`ninfer`, `ninfer-perplexity`) and later plans.
- The pre-existing CMake configure failure blocks CMake-based test builds for any plan in this worktree until fixed separately.

---
*Phase: 01-configurable-p2p-policy-surface-and-precedence*
*Completed: 2026-12-25*

## Self-Check: PASSED
