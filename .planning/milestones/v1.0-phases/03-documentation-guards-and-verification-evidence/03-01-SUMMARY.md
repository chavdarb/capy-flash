---
phase: 03-documentation-guards-and-verification-evidence
plan: 01
subsystem: documentation
tags: [p2p, documentation, guards, cli-help, measurement-reports]
requires:
  - phase: 02-engine-level-enforcement-and-transport-selection
    provides: shipped P2P policy, ExecutionContext/LoadSummary fields, three startup phrases, and Phase 2 tests
provides:
  - canonical --no-tp-p2p/NINFER_TP_P2P policy contract in the docs/serving/options.md Two GPUs section
  - three 2x RTX 5060 Ti measurement reports moved unchanged into docs/reports/ and linked from docs/README.md
  - concise parity notes and canonical cross-links in docs/cli.md, docs/perplexity.md, and docs/capy-flash/diagnostics.md
  - concise ninfer --no-tp-p2p help text with precedence, restart and timing-only wording
affects: [03-02, 03-03]
actuals:
  tokens: 9397
  tasks: 2
  commits: 2
plan_head_before: ca5c9c14fba9c98541ba1ff1e2958b84da41bc6a
plan_head_after: 7324de0856a8e5c7ab7f4e762f12df8e41b4c257
tech-stack:
  added: []
  patterns:
    - canonical P2P contract in docs/serving/options.md and concise parity notes cross-linked from other guides
    - byte-identical relocation of measurement reports into docs/reports/ with navigation links in docs/README.md
key-files:
  created:
    - docs/reports/p2p-prefill-decode-comparison.md
    - docs/reports/p2p-toggle-regression-summary.md
    - docs/reports/qwen4-decode-investigation.md
  modified:
    - docs/serving/options.md
    - docs/README.md
    - docs/cli.md
    - docs/perplexity.md
    - docs/capy-flash/diagnostics.md
    - apps/cli/options.cpp
key-decisions:
  - "Kept docs/serving/options.md Two GPUs as the single canonical D-04 contract and used concise parity notes with cross-links elsewhere (D-04, D-05)."
  - "Moved the three root measurement reports byte-identically into docs/reports/ without editing their content/scope (D-02)."
  - "Stated the timing-only/token-equivalent contract backed by the 2x RTX 5060 Ti runs, retaining only the maintainer 2x RTX 5070 Ti lacks-P2P / other-boards-unverified scope note (D-01)."
  - "Updated only executable help wording in apps/cli/options.cpp; no parser or runtime behavior changed (D-06)."
patterns-established:
  - "Canonical section plus linked parity notes across guides avoids duplicated P2P policy contracts."
  - "Measurement report relocation preserves file bytes and is verified by sha256sum."
requirements-completed: [DOC-01]
coverage:
  - id: D1
    description: "Three 2x RTX 5060 Ti reports moved byte-identically into docs/reports/, root copies removed, and linked from docs/README.md; options.md carries the canonical contract; ninfer help updated."
    requirement: DOC-01
    verification:
      - kind: other
        ref: "sha256sum -c over the three moved reports and test ! -e of the three root copies"
        status: pass
      - kind: other
        ref: "exact-phrase greps in docs/serving/options.md, docs/README.md, apps/cli/options.cpp"
        status: pass
      - kind: other
        ref: "python3 tools/check_docs.py && python3 -B tools/check_ratchets.py"
        status: pass
      - kind: unit
        ref: "tests/test_cli_options.cpp (direct g++ build, help assertion and --no-tp-p2p tests)"
        status: pass
    human_judgment: false
  - id: D2
    description: "Concise parity notes and canonical cross-links in docs/cli.md, docs/perplexity.md, and docs/capy-flash/diagnostics.md, including timing-only/token-equivalent wording and 2x RTX 5060 Ti evidence where applicable."
    requirement: DOC-01
    verification:
      - kind: other
        ref: "exact-phrase greps in docs/cli.md, docs/perplexity.md, docs/capy-flash/diagnostics.md"
        status: pass
      - kind: other
        ref: "python3 tools/check_docs.py && python3 -B tools/check_ratchets.py && git diff --check"
        status: pass
    human_judgment: false
  - id: D3
    description: "Semantic documentation completeness and D-01/D-04/D-05/D-06 wording accuracy across the edited guides and help."
    requirement: DOC-01
    verification: []
    human_judgment: true
    rationale: "DOC-01 is an unclassified edge-probe row: no automated semantic documentation test exists, so wording completeness is reviewed alongside the exact-literal greps and guard scripts."
duration: 2min
completed: 2026-12-26
status: complete
---

# Phase 03 Plan 01: Canonical P2P Contract, Report Moves, and User-Guide Parity Summary

**Moved three 2x RTX 5060 Ti P2P reports into docs/reports and made docs/serving/options.md the canonical --no-tp-p2p/NINFER_TP_P2P contract, with concise parity notes in cli.md, perplexity.md, diagnostics.md, README, and ninfer help**

## Performance

- **Duration:** 2 min
- **Started:** 2026-12-26T16:48:27Z
- **Completed:** 2026-12-26T16:50:31Z
- **Tasks:** 2
- **Files modified:** 9 (3 created report files, 6 modified)

## Accomplishments
- Relocated `P2P_PREFILL_DECODE_COMPARISON.md`, `P2P_TOGGLE_REGRESSION_SUMMARY.md`, and `QWEN4_DECODE_INVESTIGATION.md` byte-identically to `docs/reports/p2p-prefill-decode-comparison.md`, `docs/reports/p2p-toggle-regression-summary.md`, and `docs/reports/qwen4-decode-investigation.md`, verified by sha256, and removed the root copies.
- Expanded the `docs/serving/options.md` "Two GPUs" section into the canonical D-04 contract: disable-only `--no-tp-p2p` across all three executables, strict `NINFER_TP_P2P` (`auto`/unset/empty or `off`) and exact error text, explicit > environment > automatic precedence, no `on`/`force`, `tp 1` no-op, fixed Engine lifetime/restart, single-resident-Engine assumption, active-disable cleanup and warn-level warning, mapping-failure stderr, three exact startup phrases, timing-only/token-equivalent contract with 2x RTX 5060 Ti evidence, mailbox independence, and the maintainer 2x RTX 5070 Ti/other-board scope note, with relative links to all three reports.
- Added the three report links to the `docs/README.md` Measurements table.
- Extended the `ninfer` `--no-tp-p2p` help text with `NINFER_TP_P2P (auto or off)`, `--tp 1` no-op, fixed-for-Engine-lifetime/restart wording, and timing-only wording.
- Added a `--no-tp-p2p` option-table row and concise "Two GPUs" parity note in `docs/cli.md`, timing-only/token-equivalent evidence and canonical link in `docs/perplexity.md`, and fixed-lifetime/timing-only/canonical-link wording in the `NINFER_TP_P2P` row of `docs/capy-flash/diagnostics.md`.

## Task Commits

Each task was committed atomically:

1. **Task 1: End-to-end canonical P2P contract slice: report moves, options.md contract, README links, CLI help, guard pass** - `c4b36f82` (docs)
2. **Task 2: User-guide parity notes and cross-links for cli, perplexity, and diagnostics** - `7324de08` (docs)

**Plan metadata:** skipped (`commit_docs: false`; SUMMARY/STATE/ROADMAP/REQUIREMENTS not committed)

## Files Created/Modified
- `docs/reports/p2p-prefill-decode-comparison.md` - moved 2x RTX 5060 Ti prefill/decode comparison report, content unchanged
- `docs/reports/p2p-toggle-regression-summary.md` - moved P2P-toggle regression summary, content unchanged
- `docs/reports/qwen4-decode-investigation.md` - moved Qwen4 decode investigation, content unchanged
- `docs/serving/options.md` - canonical Two GPUs P2P contract and three startup phrases
- `docs/README.md` - Measurements table rows linking the three moved reports
- `docs/cli.md` - `--no-tp-p2p` option row and concise Two GPUs parity note
- `docs/perplexity.md` - concise timing-only/5060 Ti evidence and canonical cross-link
- `docs/capy-flash/diagnostics.md` - `NINFER_TP_P2P` row fixed-lifetime/timing-only parity and canonical link
- `apps/cli/options.cpp` - concise `--no-tp-p2p` help wording

## Decisions Made
- Kept `docs/serving/options.md` as the single full P2P contract per D-04; other guides only carry concise parity notes and cross-links per D-05.
- Kept the three measurement report contents untouched per D-02; only their tracked location and links changed.
- Referenced the 2x RTX 5060 Ti evidence as the timing-only/token-equivalent contract per D-01, retaining only the maintainer 2x RTX 5070 Ti lacks-P2P / other-boards-unverified scope note.
- Changed only help prose in `apps/cli/options.cpp`; parser behavior and syntax are unchanged per D-06.

## Deviations from Plan

None - plan executed exactly as written.

## Issues Encountered
None.

## Verification Evidence

- `sha256sum -c` confirmed the three moved reports match their recorded hashes and the three root copies are absent.
- Exact-phrase greps passed for every required literal and link in `docs/serving/options.md`, `docs/README.md`, `apps/cli/options.cpp`, `docs/cli.md`, `docs/perplexity.md`, and `docs/capy-flash/diagnostics.md`.
- `python3 tools/check_docs.py` -> `check_docs: 126 flags, 69 variables, 22 recipes documented`.
- `python3 -B tools/check_ratchets.py` -> exit 0; `tools/ratchets/getenv.allow` unchanged.
- `git diff --check` -> clean.
- Direct g++ build/run of `tests/test_cli_options.cpp` with `apps/cli/options.cpp` -> exit 0 (help assertion and `--no-tp-p2p` mapping checks green). The CMake/CTest binaries are covered in 03-02/03-03.

## Next Phase Readiness
- The canonical P2P contract and report links are in place for 03-02 to complete the serving guide/README parity, maintainer authority rewrite, and serve/perplexity help text.
- No runtime behavior, option, transport, kernel, or arithmetic changed.

## Self-Check: PASSED
