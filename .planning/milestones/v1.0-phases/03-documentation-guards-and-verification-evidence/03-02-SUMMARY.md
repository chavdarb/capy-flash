---
phase: 03-documentation-guards-and-verification-evidence
plan: 02
subsystem: documentation
tags: [p2p, documentation, guards, maintainer-authority, cli-help]
requires:
  - phase: 03-documentation-guards-and-verification-evidence
    provides: canonical P2P contract in docs/serving/options.md, moved measurement reports, and user-guide parity notes from 03-01
provides:
  - concise serving-guide and README parity notes with canonical cross-links and a Known limits report pointer
  - rewritten maintainer tensor-parallel peer-access policy, all three startup phrases, D-01 hardware scope, and D-03 known P2P-enabled prefill regression with report links
  - resolved-policy peer-access sentence in the engine-architecture authority
  - concise ninfer-serve and ninfer-perplexity --no-tp-p2p help text with precedence, tp-1, restart, and timing-only wording
affects: [03-03]
actuals:
  tokens: 3189
  tasks: 2
  commits: 2
  plan_head_before: 7324de0856a8e5c7ab7f4e762f12df8e41b4c257
  plan_head_after: bc11bc056607c107275ec2ea02eb135122e2ee32
tech-stack:
  added: []
  patterns:
    - canonical P2P contract in docs/serving/options.md with concise parity notes and cross-links elsewhere
    - maintainer authority quotes exact code phrases and startup status strings verbatim
    - help-text phrases kept contiguous on a single source line for exact-phrase guards
key-files:
  created: []
  modified:
    - docs/serving/capy-flash.md
    - README.md
    - docs/maintainer/tensor-parallel.md
    - docs/maintainer/engine-architecture.md
    - src/serve/serve_options.cpp
    - apps/perplexity/options.cpp
key-decisions:
  - "Kept docs/serving/options.md Two GPUs as the single canonical D-04 contract; added only concise parity notes and cross-links to docs/serving/capy-flash.md and README.md (D-04, D-05)."
  - "Rewrote the tensor-parallel peer-access policy around ops::apply_peer_access, peer_access_policy.h, and ExecutionContext::peer_access, quoting all three exact startup phrases (D-05)."
  - "Stated the D-01 timing-only/token-equivalent contract verified on 2x RTX 5060 Ti and retained only the maintainer 2x RTX 5070 Ti/other-board scope; recorded the D-03 known prefill regression with links to the three moved reports without editing them (D-01, D-03, D-02)."
  - "Updated only --no-tp-p2p help prose in serve_options.cpp and perplexity options.cpp; kept the two-space serve help line and existing help assertions unchanged (D-06)."
patterns-established:
  - "Parity surfaces carry short notes and cross-link to docs/serving/options.md#two-gpus instead of duplicating the full contract."
  - "Exact-phrase guard targets in C++ help text stay contiguous within one string literal line."
requirements-completed: [DOC-01]
coverage:
  - id: D1
    description: "Concise --no-tp-p2p/NINFER_TP_P2P parity notes and cross-links in docs/serving/capy-flash.md and README.md, plus the README Known limits pointer to the P2P-toggle regression report."
    requirement: DOC-01
    verification:
      - kind: other
        ref: "exact-phrase greps in docs/serving/capy-flash.md and README.md"
        status: pass
      - kind: other
        ref: "python3 tools/check_docs.py && python3 -B tools/check_ratchets.py && git diff --check"
        status: pass
    human_judgment: false
  - id: D2
    description: "Rewritten maintainer tensor-parallel peer-access policy, all three startup phrases, mapping-failure/warning reporting, D-01 hardware scope, D-03 known prefill regression, and links to all three moved reports; engine-architecture resolved-policy sentence."
    requirement: DOC-01
    verification:
      - kind: other
        ref: "exact-phrase greps in docs/maintainer/tensor-parallel.md and docs/maintainer/engine-architecture.md plus legacy-helper absence check"
        status: pass
      - kind: other
        ref: "python3 tools/check_docs.py && python3 -B tools/check_ratchets.py && git diff --check"
        status: pass
    human_judgment: false
  - id: D3
    description: "Concise --no-tp-p2p help text in ninfer-serve and ninfer-perplexity with NINFER_TP_P2P values, tp-1 no-op, Engine-lifetime restart, and timing-only wording, preserving existing help assertions."
    requirement: DOC-01
    verification:
      - kind: other
        ref: "exact-phrase greps in src/serve/serve_options.cpp and apps/perplexity/options.cpp"
        status: pass
      - kind: unit
        ref: "tests/test_cli_options.cpp and tests/test_perplexity_options.cpp (direct g++ build/run, exit 0)"
        status: pass
      - kind: other
        ref: "g++ -std=c++20 -fsyntax-only src/serve/serve_options.cpp"
        status: pass
      - kind: other
        ref: "python3 tools/check_docs.py && python3 -B tools/check_ratchets.py && git diff --check"
        status: pass
    human_judgment: false
  - id: D4
    description: "Semantic documentation wording accuracy for D-01/D-03/D-04/D-05/D-06 across parity notes, maintainer authorities, and help text."
    requirement: DOC-01
    verification: []
    human_judgment: true
    rationale: "DOC-01 is an unclassified edge-probe row: no automated semantic documentation test exists, so wording completeness is reviewed alongside exact-literal greps and guard scripts."
duration: 7min
completed: 2026-12-26
status: complete
---

# Phase 03 Plan 02: Serving/README Parity, Maintainer P2P Authority, and Serve/Perplexity Help Summary

**Completed the P2P-policy documentation and help contract with concise guide parity, a shipped-policy maintainer authority rewrite, hardware-scope and known-regression disclosures, and concise serve/perplexity help**

## Performance

- **Duration:** 7 min
- **Started:** 2026-12-26T16:46:00Z
- **Completed:** 2026-12-26T16:53:19Z
- **Tasks:** 2
- **Files modified:** 6

## Accomplishments
- Added concise `--no-tp-p2p`/`NINFER_TP_P2P` parity notes and cross-links to `docs/serving/capy-flash.md` and `README.md`, plus a README Known limits pointer to the P2P-enabled prefill regression and `docs/reports/p2p-toggle-regression-summary.md`.
- Rewrote the stale `docs/maintainer/tensor-parallel.md` peer-access paragraph to the shipped `ops::apply_peer_access`/`peer_access_policy.h`/`ExecutionContext::peer_access` policy, listed all three exact startup phrases, active-disable warning and separate mapping-failure stderr, replaced the blanket untested-hardware bullet with the D-01 timing-only/token-equivalent 2× RTX 5060 Ti scope, added the D-03 known `P2P-enabled prefill regression` finding, and linked all three moved reports.
- Updated the `docs/maintainer/engine-architecture.md` peer-access sentence to the resolved policy with a `configured disable` statement.
- Extended `src/serve/serve_options.cpp` and `apps/perplexity/options.cpp` `--no-tp-p2p` help text with `NINFER_TP_P2P (auto or off)`, `--tp 1` no-op, fixed-for-Engine-lifetime restart, and timing-only wording; existing help assertions compiled and passed unchanged.

## Task Commits

Each task was committed atomically:

1. **Task 1: Serving/README parity notes, maintainer authority rewrite, and known-finding/hardware-scope disclosure** - `cf79c41f` (docs)
2. **Task 2: Concise serve/perplexity help text, conditional assertion parity, and final guard/test pass** - `bc11bc05` (docs)

**Plan metadata:** skipped (`commit_docs: false`; SUMMARY/STATE/ROADMAP/REQUIREMENTS not committed)

## Files Created/Modified
- `docs/serving/capy-flash.md` - two-GPU P2P toggle parity note and canonical cross-link
- `README.md` - hardware-bullet P2P toggle note and Known limits regression pointer/report link
- `docs/maintainer/tensor-parallel.md` - shipped peer-access policy, three startup phrases, warning/mapping-failure reporting, D-01 scope, D-03 known finding, report links
- `docs/maintainer/engine-architecture.md` - resolved-policy peer-access sentence with configured-disable wording
- `src/serve/serve_options.cpp` - concise `--no-tp-p2p` help description preserving the `"  --no-tp-p2p\n"` line
- `apps/perplexity/options.cpp` - concise `--no-tp-p2p` usage description

## Decisions Made
- Kept `docs/serving/options.md` "Two GPUs" as the single canonical contract; parity surfaces stay concise with cross-links per D-04/D-05.
- Quoted the shipped code facts and exact startup phrases verbatim in the maintainer authority; left the three moved reports untouched per D-02.
- Used the D-01 timing-only/token-equivalent contract with 2× RTX 5060 Ti evidence and only the maintainer 2× RTX 5070 Ti/other-board scope note; did not copy the Qwen4 report's older section-6 unverified sentence into the authority.
- Changed only help prose; no runtime behavior, option, parser, transport, kernel, arithmetic, getenv, stderr, or dated comment was introduced per D-06/D-10.

## Deviations from Plan

None - plan executed exactly as written.

## Issues Encountered
None.

## Verification Evidence

- Exact-phrase greps passed for every acceptance literal across `docs/serving/capy-flash.md`, `README.md`, `docs/maintainer/tensor-parallel.md`, `docs/maintainer/engine-architecture.md`, `src/serve/serve_options.cpp`, and `apps/perplexity/options.cpp`; `ops::enable_peer_access` is absent from `docs/maintainer/tensor-parallel.md`.
- `python3 tools/check_docs.py` -> `check_docs: 126 flags, 69 variables, 22 recipes documented`.
- `python3 -B tools/check_ratchets.py` -> exit 0; `tools/ratchets/getenv.allow` unchanged.
- `git diff --check` -> clean.
- `g++ -std=c++20 -fsyntax-only ... src/serve/serve_options.cpp` -> exit 0.
- Direct g++ builds/runs of `tests/test_cli_options.cpp` and `tests/test_perplexity_options.cpp` -> exit 0; existing help assertions needed no changes. `tests/test_serve_options.cpp` CTest run is covered in 03-03 per plan verification.
- No pre-existing unrelated working-tree changes were staged, committed, reverted, or deleted.

## Next Phase Readiness
- Documentation, maintainer authority, help text, and guard checks for DOC-01 are complete, clearing 03-03 to run the host/CTest and TP2 gate verification evidence.
- No runtime behavior, option, transport, kernel, or arithmetic changed.

---
*Phase: 03-documentation-guards-and-verification-evidence*
*Completed: 2026-12-26*

## Self-Check: PASSED
