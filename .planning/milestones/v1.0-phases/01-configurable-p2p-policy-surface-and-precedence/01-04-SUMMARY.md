---
phase: 01-configurable-p2p-policy-surface-and-precedence
plan: 04
subsystem: testing
tags: [p2p, engine-options, cli, serve, perplexity, host-tests, ctest]

requires:
  - phase: 01-configurable-p2p-policy-surface-and-precedence
    provides: "Public EngineOptions::allow_peer_access and NINFER_TP_P2P resolution from 01-01"
  - phase: 01-configurable-p2p-policy-surface-and-precedence
    provides: "apply_allow_peer_access and --no-tp-p2p CLI/perplexity parsing from 01-02"
  - phase: 01-configurable-p2p-policy-surface-and-precedence
    provides: "ninfer-serve --no-tp-p2p parsing and to_engine_options mapping from 01-03"
provides:
  - "Full option x environment x tp x cache resolution matrix in tests/test_engine_options.cpp"
  - "CLI and perplexity --no-tp-p2p parser, help, and shared-helper mapping coverage"
  - "Serve --no-tp-p2p parser, help, and to_engine_options mapping coverage"
affects: [phase-02, phase-03]

actuals:
  tokens: 7045
  tasks: 3
  commits: 3
  plan_head_before: f3012f6c9435d40ce0c456811313710b5838ce1d
  plan_head_after: b792ef0d261c336a74d3132d6e065a45966ba94f

tech-stack:
  added: []
  patterns:
    - "RAII environment guard that clears NINFER_TP_P2P per cell and restores the ambient value"
    - "Matrix assertions check both has_value() and the resolved boolean or exception substrings"

key-files:
  created: []
  modified:
    - tests/test_engine_options.cpp
    - tests/test_cli_options.cpp
    - tests/test_perplexity_options.cpp
    - tests/test_serve_options.cpp

key-decisions:
  - "Resolve every environment-driven cell from a fresh unset baseline so ambient NINFER_TP_P2P cannot leak between matrix entries."
  - "Assert both field presence and resolved value on success, and variable/accepted-value substrings on invalid environment values."
  - "Verify guard restoration by saving a non-default ambient value, mutating it inside a scoped guard, and checking the ambient value after the scope."

patterns-established:
  - "Host option tests compile and run directly with g++ when the pre-existing CMake configure failure blocks CTest target generation."

requirements-completed: [ENG-01, CLI-01, CLI-02, ENV-01, PREC-01]

coverage:
  - id: D1
    description: "tests/test_engine_options.cpp covers the full option x environment x tp x cache matrix, including invalid values, explicit-option precedence, disabled-cache/CausalScoring ordering, tp 1 pass-through, and environment guard restoration."
    requirement: "ENV-01"
    verification:
      - kind: unit
        ref: "g++ -std=c++20 -O2 -Iinclude -Isrc tests/test_engine_options.cpp src/runtime/engine/engine_options.cpp -o /tmp/opencode/ninfer_engine_options_test && /tmp/opencode/ninfer_engine_options_test"
        status: pass
    human_judgment: false
  - id: D2
    description: "tests/test_cli_options.cpp and tests/test_perplexity_options.cpp cover absent flags, both flag orders at tp 2, tp 1 no-op, rejected forms, usage text, and apply_allow_peer_access mapping."
    requirement: "CLI-02"
    verification:
      - kind: unit
        ref: "g++ -std=c++20 -O2 -Iinclude -Isrc -Iapps/cli -Ithird_party/spdlog/include tests/test_cli_options.cpp apps/cli/options.cpp src/product/logging/logging.cpp -o /tmp/opencode/ninfer_cli_options_test && /tmp/opencode/ninfer_cli_options_test"
        status: pass
      - kind: unit
        ref: "g++ -std=c++20 -O2 -Iinclude -Isrc -Iapps/perplexity -Ithird_party/spdlog/include tests/test_perplexity_options.cpp apps/perplexity/options.cpp src/product/logging/logging.cpp -o /tmp/opencode/ninfer_perplexity_options_test && /tmp/opencode/ninfer_perplexity_options_test"
        status: pass
    human_judgment: false
  - id: D3
    description: "tests/test_serve_options.cpp covers absent flags, both flag orders at tp 2, tp 1 no-op, rejected forms, serve help, source-scan help test, and to_engine_options mapping for absent/tp 2/tp 1."
    requirement: "CLI-01"
    verification:
      - kind: unit
        ref: "Direct g++ build of tests/test_serve_options.cpp with serve/artifact/runtime sources and --gc-sections; /tmp/opencode/ninfer_serve_options_test exited 0 with ok"
        status: pass
    human_judgment: false
  - id: D4
    description: "All four CMake/CTest host option targets (ninfer_engine_options_test, ninfer_cli_options_test, ninfer_perplexity_options_test, ninfer_serve_options_test) build and pass through CMake."
    verification:
      - kind: integration
        ref: "cmake -S . -B /tmp/opencode/p04-build -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON -DPython3_EXECUTABLE=$(command -v python3)"
        status: unknown
    human_judgment: true
    rationale: "Repository CMake configure fails at generate time with the pre-existing WHOLE_ARCHIVE link-feature error in src/CMakeLists.txt:25 (observed in plans 01-01, 01-02, 01-03 as well). All four test translation units and their required sources were compiled and executed directly with g++ instead; the CMake/CTest target build remains unverified in this environment."

duration: 9min
completed: 2026-12-25
status: complete
---

# Phase 01 Plan 04: Full host verification matrix for P2P option resolution and CLI flags Summary

**Expanded host tests now cover the full option/environment/tp/cache resolution matrix, `--no-tp-p2p` parser/help/mapping behavior across CLI, perplexity, and serve, and isolated environment restoration.**

## Performance

- **Duration:** 9 min
- **Started:** 2026-12-25T15:05:00Z
- **Completed:** 2026-12-25T15:14:20Z
- **Tasks:** 3
- **Files modified:** 4

## Accomplishments
- Expanded `tests/test_engine_options.cpp` to cover every matrix row: tp 2 Generation cache enabled/disabled, CausalScoring, explicit true/false precedence with valid and malformed environments, all invalid environment literals with error-message substring checks, tp 1 pass-through (`tp 1 never reads NINFER_TP_P2P`), and RAII environment guard restoration.
- Added `tests/test_cli_options.cpp` and `tests/test_perplexity_options.cpp` cases for absent flag, both flag orders at tp 2, tp 1 no-op, rejected `--tp-p2p`/`--no-tp-p2p on` forms, help text, and `apply_allow_peer_access` mapping.
- Added `tests/test_serve_options.cpp` cases for the same parser/help contract plus `to_engine_options` mapping for absent, tp 2, and tp 1, while keeping the source-scan help test green.

## Task Commits

Each task was committed atomically:

1. **Task 1: Full normalize_engine_options option x environment x tp x cache matrix** - `3f3ef3e9` (test)
2. **Task 2: CLI and perplexity parser, help, and mapping test cases** - `b29c87fc` (test)
3. **Task 3: Serve parser, help, and to_engine_options mapping test cases** - `b792ef0d` (test)

**Plan metadata:** skipped (commit_docs disabled; `.planning` is gitignored) — SUMMARY written to the phase directory only.

_Note: the ledger-based measured commit count is 3 (base `f3012f6c9435d40ce0c456811313710b5838ce1d` to `b792ef0d261c336a74d3132d6e065a45966ba94f`). STATE.md and ROADMAP.md were intentionally not modified; the orchestrator owns those post-wave writes._

## Files Created/Modified
- `tests/test_engine_options.cpp` - Full resolution matrix, invalid environment coverage, tp 1 untouched checks, and environment guard restoration test.
- `tests/test_cli_options.cpp` - `--no-tp-p2p` parser/help/mapping cases and rejected forms.
- `tests/test_perplexity_options.cpp` - `--no-tp-p2p` parser/help/mapping cases and rejected forms.
- `tests/test_serve_options.cpp` - `--no-tp-p2p` parser/help/mapping cases, rejected forms, and `to_engine_options` assertions.

## Decisions Made
- Kept the 01-01 RAII environment guard and used it for a dedicated restoration check in addition to per-cell unset/set baselines.
- Covered invalid environment literals with `throws_invalid_naming` so malformed values cannot pass vacuously by merely not throwing.
- Verified test behavior by direct g++ compilation and execution because the CMake configure failure is pre-existing and independent of this plan.

## Deviations from Plan

None - plan executed exactly as written.

## Issues Encountered
- The plan's CMake/CTest verification commands fail at configure/generate time with the pre-existing `WHOLE_ARCHIVE` link-feature errors in `src/CMakeLists.txt:25`, observed in plans 01-01, 01-02, and 01-03 as well. Fallback evidence: all four option tests were compiled directly with `g++ -std=c++20` against their real source translation units and exited 0; the serve test build also compiled and ran the source-scan help check. `python3 -B tools/check_docs.py .`, `python3 -B tools/check_ratchets.py`, and `git diff --check` all exited 0.
- Implication: all test logic and required source compilation are verified, but the CMake/CTest target build for the four host option tests remains unverified in this environment until the pre-existing `ninfer_shared` link-feature error is resolved.

## Known Stubs
None.

## Threat Flags
None.

## User Setup Required
None - no external service configuration required.

## Next Phase Readiness
- Phase 01 host verification matrix is complete for ENG-01, CLI-01, CLI-02, ENV-01, and PREC-01.
- The pre-existing CMake configure failure remains the only verification gap for CMake/CTest target execution.
- STATE.md and ROADMAP.md are untouched for orchestrator post-wave synchronization.

---
*Phase: 01-configurable-p2p-policy-surface-and-precedence*
*Completed: 2026-12-25*

## Self-Check: PASSED
