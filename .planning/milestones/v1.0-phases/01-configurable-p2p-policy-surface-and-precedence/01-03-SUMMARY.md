---
phase: 01-configurable-p2p-policy-surface-and-precedence
plan: 03
subsystem: serving
tags: [p2p, serve, cli, engine-options, documentation]

requires:
  - phase: 01-configurable-p2p-policy-surface-and-precedence
    provides: "Public EngineOptions::allow_peer_access and NINFER_TP_P2P normalization from 01-01"
  - phase: 01-configurable-p2p-policy-surface-and-precedence
    provides: "Shared apply_allow_peer_access helper and --no-tp-p2p CLI pattern from 01-02"
provides:
  - "Disable-only --no-tp-p2p flag on ninfer-serve with post-loop tp-2 gating"
  - "Serve help/usage text and docs/serving/options.md row for --no-tp-p2p"
  - "to_engine_options mapping of allow_peer_access through apply_allow_peer_access for serve unload/reload"
affects: [01-04, phase-03]
actuals:
  tokens: 1779
  tasks: 1
  commits: 1
  plan_head_before: c429a0abce853ceccb0d6efaffd45633f879db8f
  plan_head_after: 7bc1e5e6a574c7b585724c3efa0b9aac66972e86

tech-stack:
  added: []
  patterns:
    - "Parser-local disable bool mapped to std::optional<bool> only after resolve_tensor_parallel_devices at final tp 2"
    - "Shared apply_allow_peer_access mapping preserving std::nullopt in to_engine_options"

key-files:
  created: []
  modified:
    - src/serve/serve_options.h
    - src/serve/serve_options.cpp
    - src/serve/generation_service.cpp
    - docs/serving/options.md

key-decisions:
  - "Implement --no-tp-p2p as a disable-only, value-less parser-local boolean, gated on final resolved tp == 2 so flag order relative to --tp/--devices does not matter and tp 1 leaves allow_peer_access nullopt."
  - "Map ServeOptions::allow_peer_access into EngineOptions in to_engine_options through the shared apply_allow_peer_access helper so the explicit disable survives initial load and unload/reload."

requirements-completed: [CLI-01, PREC-01]

coverage:
  - id: D1
    description: "ninfer-serve accepts disable-only --no-tp-p2p, records allow_peer_access=false only at final tp 2, documents the flag in help/synopsis and docs/serving/options.md, and propagates it through to_engine_options for unload/reload."
    requirement: "CLI-01"
    verification:
      - kind: unit
        ref: "direct g++ build of a host parser harness linking serve_options.cpp: checks absent flag, flag before/after --tp 2, tp 1 untouched, and rejection of --tp-p2p and trailing 'on'"
        status: pass
      - kind: other
        ref: "g++ -std=c++20 -fsyntax-only -Iinclude -Isrc -Ithird_party -Ithird_party/spdlog/include -Ithird_party/cpp-httplib src/serve/serve_options.cpp && g++ -std=c++20 -fsyntax-only ... src/serve/generation_service.cpp"
        status: pass
      - kind: other
        ref: "python3 -B tools/check_docs.py ."
        status: pass
      - kind: integration
        ref: "cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON -DPython3_EXECUTABLE=$(command -v python3) && cmake --build build --target ninfer_serve_options_test -j && ctest --test-dir build -R '^ninfer_serve_options_test$' --output-on-failure"
        status: unknown
    human_judgment: true
    rationale: "The repository CMake configure fails at generate time with a pre-existing WHOLE_ARCHIVE link-feature error in src/CMakeLists.txt (also observed in plans 01-01 and 01-02 and independent of this plan). Parser behavior was verified by a directly compiled host harness, both changed translation units passed syntax-only compilation, and check_docs.py passed; the CMake/CTest target build remains unverified in this environment."

duration: 3min
completed: 2026-12-25
status: complete
---

# Phase 01 Plan 03: ninfer-serve --no-tp-p2p plumbing and serving option row Summary

**Added disable-only `--no-tp-p2p` to `ninfer-serve` with tp-2 gating, help/docs coverage, and `to_engine_options` mapping through the shared `apply_allow_peer_access` helper.**

## Performance

- **Duration:** 3 min
- **Started:** 2026-12-25T15:03:00Z
- **Completed:** 2026-12-25T15:06:10Z
- **Tasks:** 1
- **Files modified:** 4

## Accomplishments
- Added `std::optional<bool> allow_peer_access` to `ServeOptions`.
- `ninfer-serve` accepts `--no-tp-p2p` as a value-less flag and assigns `allow_peer_access = false` only after `resolve_tensor_parallel_devices` when the final `tp == 2`; absent flag or `tp == 1` leaves `std::nullopt`.
- Added `[--no-tp-p2p]` to the usage synopsis and a two-space-prefixed help entry under `TP and devices`.
- Included `product/engine_options.h` and called `apply_allow_peer_access(out, options.allow_peer_access)` in `to_engine_options`, preserving the explicit disable across serve unload/reload.
- Added the `--no-tp-p2p` option table row to `docs/serving/options.md`.

## Task Commits

Each task was committed atomically:

1. **Task 1: ninfer-serve --no-tp-p2p plumbing, unload/reload mapping, and serving option row** - `7bc1e5e6` (feat)

**Plan metadata:** skipped (commit_docs disabled; `.planning` is gitignored) — SUMMARY written to the phase directory only.

_Note: the ledger-based measured commit count is 1 (base `c429a0abce853ceccb0d6efaffd45633f879db8f` to `7bc1e5e6a574c7b585724c3efa0b9aac66972e86`)._

## Files Created/Modified
- `src/serve/serve_options.h` - Added `std::optional<bool> allow_peer_access` beside `tp_mailbox`.
- `src/serve/serve_options.cpp` - Added `tp_p2p_disabled` local, `--no-tp-p2p` branch, post-loop tp-2 gating, synopsis entry, and help entry.
- `src/serve/generation_service.cpp` - Included `product/engine_options.h` and mapped `options.allow_peer_access` via `apply_allow_peer_access` in `to_engine_options`.
- `docs/serving/options.md` - Added `--no-tp-p2p` option table row next to `--no-tp-mailbox`.

## Decisions Made
- Kept `--no-tp-p2p` value-less and parser-local, assigning `false` only after `resolve_tensor_parallel_devices` at `tp == 2` so flag order is irrelevant and tp 1 never records a value.
- Used the shared `apply_allow_peer_access` helper in `to_engine_options` so serve mapping matches the other entry points and preserves `std::nullopt`.

## Deviations from Plan

None - plan executed exactly as written.

## Issues Encountered
- The plan's CMake/CTest verification command failed at `cmake -S . -B build ...` generation with the pre-existing `WHOLE_ARCHIVE` link-feature errors in `src/CMakeLists.txt:25` (same failure as plans 01-01 and 01-02, independent of this plan). Fallback evidence: a directly compiled host harness linked `serve_options.cpp` and exercised the parser (absent flag -> nullopt, flag before/after `--tp 2 --devices 0,1` -> false, `--tp 1` -> nullopt, `--tp-p2p` and trailing `on` rejected) and exited 0; `src/serve/serve_options.cpp` and `src/serve/generation_service.cpp` both passed `g++ -std=c++20 -fsyntax-only`; `python3 -B tools/check_docs.py .` exited 0 (`126 flags, 69 variables, 22 recipes documented`).
- Implication: parser behavior and compilation of both changed sources are verified, but the CMake/CTest target build for `ninfer_serve_options_test` remains unverified in this environment until the pre-existing `ninfer_shared` link-feature error is resolved. Full behavioral matrix assertions are planned for 01-04.

## Known Stubs
None.

## Threat Flags
None.

## User Setup Required
None - no external service configuration required.

## Next Phase Readiness
- `ninfer-serve` `--no-tp-p2p` parsing, help/docs, and `to_engine_options` mapping are ready for plan 01-04's host verification matrix.
- The pre-existing CMake configure failure continues to block CMake-based test builds in this worktree.

---
*Phase: 01-configurable-p2p-policy-surface-and-precedence*
*Completed: 2026-12-25*

## Self-Check: PASSED
