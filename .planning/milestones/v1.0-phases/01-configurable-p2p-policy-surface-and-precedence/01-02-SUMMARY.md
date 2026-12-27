---
phase: 01-configurable-p2p-policy-surface-and-precedence
plan: 02
subsystem: cli
tags: [p2p, cli, perplexity, engine-options, documentation]

requires:
  - phase: 01-configurable-p2p-policy-surface-and-precedence
    provides: "Public EngineOptions::allow_peer_access and NINFER_TP_P2P normalization from 01-01"
provides:
  - "Shared ninfer::product::apply_allow_peer_access helper for EngineOptions mapping"
  - "Disable-only --no-tp-p2p flag on ninfer and ninfer-perplexity with post-loop tp-2 gating"
  - "Help/usage text and docs/perplexity.md coverage for --no-tp-p2p"
affects: [01-03, 01-04]
actuals:
  tokens: 2430
  tasks: 2
  commits: 2
  plan_head_before: 0eb664f9bc88b42c83fa7ad47fabcc8bbf50890b
  plan_head_after: 13c3809389680dcdd36c790594d707385d25a35b

tech-stack:
  added: []
  patterns:
    - "Parser-local disable bool mapped to std::optional<bool> only after resolve_tensor_parallel_devices at final tp 2"
    - "Shared inline EngineOptions mapping helper preserving std::nullopt"

key-files:
  created: []
  modified:
    - src/product/engine_options.h
    - apps/cli/options.h
    - apps/cli/options.cpp
    - apps/cli/main.cpp
    - apps/perplexity/options.h
    - apps/perplexity/options.cpp
    - apps/perplexity/main.cpp
    - docs/perplexity.md

key-decisions:
  - "Implement --no-tp-p2p as a disable-only, value-less parser-local boolean, gated on final resolved tp == 2 so flag order relative to --tp/--devices does not matter and tp 1 leaves allow_peer_access nullopt."
  - "Map parser results into EngineOptions through one shared apply_allow_peer_access helper that assigns the optional unchanged (preserving std::nullopt)."
  - "Document --no-tp-p2p in the Two GPUs section of docs/perplexity.md with the automatic-default, NINFER_TP_P2P precedence, tp-1 ignore, and fixed-for-Engine-lifetime contract."

requirements-completed: [CLI-01, CLI-02, PREC-01]

coverage:
  - id: D1
    description: "Shared apply_allow_peer_access helper plus disable-only --no-tp-p2p parsing, tp-2 gating, help text, and EngineOptions mapping for ninfer."
    requirement: "CLI-01"
    verification:
      - kind: unit
        ref: "g++ -std=c++20 -O2 -Iinclude -Isrc -Iapps/cli -Ithird_party/spdlog/include tests/test_cli_options.cpp apps/cli/options.cpp src/product/logging/logging.cpp -o /tmp/opencode/ninfer_cli_options_test && /tmp/opencode/ninfer_cli_options_test"
        status: pass
      - kind: other
        ref: "g++ -std=c++20 -fsyntax-only -Iinclude -Isrc -Iapps/cli -Ithird_party/spdlog/include -Ithird_party/nlohmann/include apps/cli/main.cpp"
        status: pass
      - kind: integration
        ref: "cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON -DPython3_EXECUTABLE=$(command -v python3) && cmake --build build --target ninfer_cli_options_test ninfer -j && ctest --test-dir build -R '^ninfer_cli_options_test$' --output-on-failure"
        status: unknown
    human_judgment: true
    rationale: "The repository CMake configure fails at generate time before compiling tests with a pre-existing WHOLE_ARCHIVE link-feature error in src/CMakeLists.txt (independent of this plan); the options test was verified by direct compilation and execution and apps/cli/main.cpp by syntax-only compilation. The CMake target build remains unverified in this environment."
  - id: D2
    description: "Perplexity --no-tp-p2p parsing, tp-2 gating, help text, EngineOptions mapping, and docs/perplexity.md documentation."
    requirement: "CLI-02"
    verification:
      - kind: unit
        ref: "g++ -std=c++20 -O2 -Iinclude -Isrc -Iapps/perplexity -Ithird_party/spdlog/include tests/test_perplexity_options.cpp apps/perplexity/options.cpp src/product/logging/logging.cpp -o /tmp/opencode/ninfer_perplexity_options_test && /tmp/opencode/ninfer_perplexity_options_test"
        status: pass
      - kind: other
        ref: "g++ -std=c++20 -fsyntax-only -Iinclude -Isrc -Iapps/perplexity -Ithird_party/spdlog/include -Ithird_party apps/perplexity/main.cpp"
        status: pass
      - kind: other
        ref: "python3 -B tools/check_docs.py . && python3 -B tools/check_ratchets.py"
        status: pass
      - kind: integration
        ref: "cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON -DPython3_EXECUTABLE=$(command -v python3) && cmake --build build --target ninfer_perplexity_options_test ninfer-perplexity -j && ctest --test-dir build -R '^ninfer_perplexity_options_test$' --output-on-failure"
        status: unknown
    human_judgment: true
    rationale: "Same pre-existing CMake generate failure blocks the CMake/CTest target build; the options test compiled and passed directly, perplexity main.cpp passed syntax-only compilation, and both repository guards passed."

duration: 1min
completed: 2026-12-25
status: complete
---

# Phase 01 Plan 02: CLI and perplexity --no-tp-p2p plumbing Summary

**Added disable-only `--no-tp-p2p` to `ninfer` and `ninfer-perplexity` with tp-2 gating, help/docs coverage, and shared `apply_allow_peer_access` EngineOptions mapping.**

## Performance

- **Duration:** 1 min
- **Started:** 2026-12-25T15:00:27Z
- **Completed:** 2026-12-25T15:01:50Z
- **Tasks:** 2
- **Files modified:** 8

## Accomplishments
- Added `ninfer::product::apply_allow_peer_access(EngineOptions&, std::optional<bool>)` preserving `std::nullopt` and explicit values unchanged.
- `ninfer` and `ninfer-perplexity` accept `--no-tp-p2p` as a value-less flag, record `allow_peer_access = false` only when final tp is 2 (order-independent), and leave `std::nullopt` at tp 1 or when absent.
- Mapped parser fields into `EngineOptions` in `apps/cli/main.cpp` and `apps/perplexity/main.cpp`.
- Updated usage/help text for both entry points and documented the flag in the Two GPUs section of `docs/perplexity.md`.

## Task Commits

Each task was committed atomically:

1. **Task 1: Shared option helper and ninfer --no-tp-p2p plumbing** - `c02cb1d3` (feat)
2. **Task 2: ninfer-perplexity --no-tp-p2p plumbing and documentation** - `13c38093` (feat)

**Plan metadata:** skipped (commit_docs disabled; `.planning` is gitignored) — SUMMARY written to the phase directory only.

_Note: The ledger-based measured commit count is 2 (base `0eb664f9bc88b42c83fa7ad47fabcc8bbf50890b` to `13c3809389680dcdd36c790594d707385d25a35b`)._

## Files Created/Modified
- `src/product/engine_options.h` - Added shared `apply_allow_peer_access` mapping helper.
- `apps/cli/options.h` - Added `std::optional<bool> allow_peer_access` field.
- `apps/cli/options.cpp` - Added `--no-tp-p2p` branch, post-loop tp-2 gating, and usage/help text.
- `apps/cli/main.cpp` - Mapped `cli.allow_peer_access` through `apply_allow_peer_access`.
- `apps/perplexity/options.h` - Added `std::optional<bool> allow_peer_access` field.
- `apps/perplexity/options.cpp` - Added `--no-tp-p2p` branch, post-loop tp-2 gating, and usage/help text.
- `apps/perplexity/main.cpp` - Included `product/engine_options.h` and mapped `options.allow_peer_access`.
- `docs/perplexity.md` - Documented `--no-tp-p2p` in the Two GPUs section.

## Decisions Made
- Kept `--no-tp-p2p` value-less and parser-local, assigning `false` only after `resolve_tensor_parallel_devices` at `tp == 2` so flag order is irrelevant and tp 1 never records a value.
- Used one shared `apply_allow_peer_access` helper so CLI, perplexity, and later serve mapping preserve `std::nullopt` consistently.

## Deviations from Plan

None - plan executed exactly as written.

## Issues Encountered
- The plan's CMake/CTest verification command failed at `cmake -S . -B build ...` generation with the pre-existing `WHOLE_ARCHIVE` link-feature errors in `src/CMakeLists.txt:25` (also observed in plan 01-01). Fallback evidence: `tests/test_cli_options.cpp` and `tests/test_perplexity_options.cpp` were compiled directly with their `options.cpp` sources and `src/product/logging/logging.cpp` and both exited 0; `apps/cli/main.cpp` and `apps/perplexity/main.cpp` passed `g++ -fsyntax-only`; `tools/check_docs.py` and `tools/check_ratchets.py` both exited 0.
- Implication: parser behavior and compilation of both entry points are verified, but the CMake/CTest target build for `ninfer_cli_options_test`, `ninfer_perplexity_options_test`, `ninfer`, and `ninfer-perplexity` remains unverified in this environment until the pre-existing `ninfer_shared` link-feature error is resolved.

## Known Stubs
None.

## Threat Flags
None.

## User Setup Required
None - no external service configuration required.

## Next Phase Readiness
- `apply_allow_peer_access` and the `--no-tp-p2p` parser/gating/help/documentation pattern are ready for plan 01-03 to reuse in `ninfer-serve`.
- The pre-existing CMake configure failure continues to block CMake-based test builds in this worktree.

---
*Phase: 01-configurable-p2p-policy-surface-and-precedence*
*Completed: 2026-12-25*

## Self-Check: PASSED
