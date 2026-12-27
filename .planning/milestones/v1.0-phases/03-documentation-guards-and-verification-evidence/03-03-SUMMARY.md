---
phase: 03-documentation-guards-and-verification-evidence
plan: 03
subsystem: verification
tags: [p2p, verification, cmake, ctest, tp2-gate, hardware-evidence]
requires:
  - phase: 02-engine-level-enforcement-and-transport-selection
    provides: shipped P2P policy, LoadSummary/status fields, and the eight host/guarded tests
  - phase: 03-documentation-guards-and-verification-evidence
    provides: canonical P2P contract, moved measurement reports, and guard-passing docs from 03-01/03-02
provides:
  - minimal whole-archive CMake repair in src/CMakeLists.txt preserving NINFER_ARCHIVES/NINFER_DEVICE_CODE
  - regenerated build tree with the eight named D-08 P2P tests passing via CTest and the synthetic golden model
  - three TP2 gate summaries over shards/ctest/golden/ppl with explicit artifact-missing and tool gaps
  - consolidated host/gate evidence and D-01 hardware-scope record in 03-VERIFICATION.md
affects: []
actuals:
  tokens: 4567
  tasks: 3
  commits: 1
  plan_head_before: bc11bc056607c107275ec2ea02eb135122e2ee32
  plan_head_after: 5cedd32f44776fbb6e709ee64f7db394b8a8c136
tech-stack:
  added: []
  patterns:
    - target-file whole-archive list plus normal archive closure for ninfer_shared
    - consolidated GSD phase verification evidence with explicit artifact-missing and tool gaps
key-files:
  created:
    - .planning/phases/03-documentation-guards-and-verification-evidence/03-VERIFICATION.md
  modified:
    - src/CMakeLists.txt
key-decisions:
  - "Repaired ninfer_shared whole-archive linking with TARGET_FILE entries plus the normal archives closure, preserving NINFER_ARCHIVES and NINFER_DEVICE_CODE (D-07)."
  - "Built and verified the current working tree including the uncommitted Phase 2 review fixes; did not stage or commit unrelated working-tree files. Pre-existing untracked root a.out disappeared externally during the first gate run and an untracked harness-created opencode.json appeared; neither was touched by this plan's commands (T-03-09)."
  - "Ran gate ctest with GATE_CTEST_EXCLUDE naming exactly the six DFlash2-component failures; recorded them as artifact-missing gaps (D-09)."
  - "Recorded the --no-tp-p2p golden runner usage failure and one flaky disk-KV test failure honestly; never fabricated a pass and never used --record (D-09)."
  - "Default and NINFER_TP_P2P=off gate golden/ppl matched the 2x RTX 5070 Ti reference exactly; reference unchanged; hardware scope follows D-01."
patterns-established:
  - "Gate ctest artifact exclusions are limited to tests failing solely on missing _df2nv/_mtpnv components and are recorded explicitly."
  - "Consolidated verification evidence lives in the GSD phase verification artifact, not a new permanent docs report (D-10)."
requirements-completed: [VER-01, VER-02]
coverage:
  - id: D1
    description: "Minimal CMake whole-archive configure fix; clean configure and full build of the current working tree including Phase 2 review fixes."
    requirement: VER-02
    verification:
      - kind: other
        ref: "cmake -S . -B build && cmake --build build -j"
        status: pass
    human_judgment: false
  - id: D2
    description: "Eight named D-08 P2P host/guarded tests pass through CTest on the rebuilt tree."
    requirement: VER-01
    verification:
      - kind: unit
        ref: "ctest --test-dir build --output-on-failure -R '^(ninfer_engine_options_test|ninfer_cli_options_test|ninfer_perplexity_options_test|ninfer_serve_options_test|ninfer_tp2_eager_transport_test|ninfer_pretty_logging_test|ninfer_peer_access_policy_test|ninfer_peer_access_policy_cuda_test)$'"
        status: pass
    human_judgment: false
  - id: D3
    description: "Synthetic golden model generated at /tmp/opencode/phase3-golden/synthetic/model.ninfer."
    requirement: VER-02
    verification:
      - kind: other
        ref: "./build/tests/ninfer_qwen3_5_text_context_tp2_test write /tmp/opencode/phase3-golden/synthetic && test -f /tmp/opencode/phase3-golden/synthetic/model.ninfer"
        status: pass
    human_judgment: false
  - id: D4
    description: "Three TP2 gate invocations (default, GATE_EXTRA_FLAGS=--no-tp-p2p, NINFER_TP_P2P=off) over shards/ctest/golden/ppl with overrides; summaries recorded and artifact-missing/tool gaps disclosed; tracked reference unchanged."
    requirement: VER-02
    verification:
      - kind: integration
        ref: "build/gate/phase3-default/summary.txt, build/gate/phase3-no-tp-p2p/summary.txt, build/gate/phase3-env-off/summary.txt"
        status: pass
      - kind: other
        ref: "git status --porcelain -- tools/tp2/reference (empty)"
        status: pass
    human_judgment: true
    rationale: "Invocation 2 RESULT is FAIL because ninfer-tp1-golden does not accept --no-tp-p2p and one pre-existing flaky disk-KV test failed; the summaries are honest evidence and must not be represented as an all-pass gate. Hardware-scope/gap interpretation follows D-01/D-09."
duration: 3h 4m
completed: 2026-12-26
status: complete
---

# Phase 03 Plan 03: Host Verification, TP2 Gate Runs, and Hardware-Scope Evidence Summary

**Repaired the ninfer_shared whole-archive CMake blocker, rebuilt the working tree with all eight D-08 P2P tests green, generated the synthetic golden model, ran three TP2 gate invocations with explicit artifact-missing and tool gaps recorded, and consolidated the evidence in the GSD phase verification artifact**

## Performance

- **Duration:** 3h 4m
- **Started:** 2026-12-26T16:54:53Z
- **Completed:** 2026-12-26T19:59:26Z
- **Tasks:** 3
- **Files modified:** 2 (`src/CMakeLists.txt`, `.planning/.../03-VERIFICATION.md`; plus generated `build/gate/phase3-*` outputs and golden model outside git)

## Accomplishments

- Applied the minimal D-07 fix in `src/CMakeLists.txt`: built `whole_files` from `$<TARGET_FILE:${lib}>` entries for every archive, joined into `whole`, and linked `"$<LINK_LIBRARY:WHOLE_ARCHIVE,${whole}>"` plus the normal `${archives}` closure; preserved `NINFER_ARCHIVES "${archives}"` and `NINFER_DEVICE_CODE ON` and added no `LINK_LIBRARY_OVERRIDE`.
- Regenerated the existing `build/` tree cleanly (`cmake -S . -B build` exit 0) and built the full working tree (`cmake --build build -j` exit 0, 861 steps), preserving the uncommitted Phase 2 review fixes. The pre-existing untracked root `a.out` was not touched by this plan's commands, though it disappeared externally during the first gate run (see Issues Encountered).
- Ran all eight named D-08 P2P host/guarded tests through CTest: `100% tests passed, 0 tests failed out of 8` (including `ninfer_peer_access_policy_cuda_test`, which ran and passed on the P2P-capable 2x RTX 5060 Ti pair).
- Generated the synthetic golden model at `/tmp/opencode/phase3-golden/synthetic/model.ninfer` via `./build/tests/ninfer_qwen3_5_text_context_tp2_test write`.
- Ran three `tools/tp2/gate.sh` invocations over `shards,ctest,golden,ppl` with explicit artifact overrides and the artifact-forced ctest exclusion: default (RESULT PASS), `GATE_EXTRA_FLAGS="--no-tp-p2p"` (RESULT FAIL; ppl PASS, golden tool-flag failure, one flaky disk-KV test failure), and `NINFER_TP_P2P=off` (RESULT PASS). Recorded all summaries, stage verdicts, explicit `Artifact-missing` gaps, and the reference comparison in `03-VERIFICATION.md`.
- Confirmed `tools/tp2/reference` unchanged and no `--record` used; default and `NINFER_TP_P2P=off` golden ids (`6a252462`) and ppl tables matched the 2x RTX 5070 Ti reference exactly.

## Task Commits

Each task was committed atomically where tracked files changed:

1. **Task 1: End-to-end minimal CMake whole-archive repair: configure, targeted build, two CTest runs** - `5cedd32f` (fix)
2. **Task 2: Full build, eight named P2P tests through CTest, synthetic golden model, and host evidence record** - no tracked commit (only `.planning/03-VERIFICATION.md`; `commit_docs: false`)
3. **Task 3: Three TP2 gate invocations with artifact overrides and consolidated gap/hardware evidence** - no tracked commit (only `.planning/03-VERIFICATION.md`; `commit_docs: false`)

**Plan metadata:** skipped (`commit_docs: false`; SUMMARY/STATE/ROADMAP/REQUIREMENTS not committed)

## Files Created/Modified

- `src/CMakeLists.txt` - minimal whole-archive list fix (`whole_files` target-file entries + normal `${archives}` link)
- `.planning/phases/03-documentation-guards-and-verification-evidence/03-VERIFICATION.md` - consolidated Host Verification Evidence and TP2 Gate Evidence with hardware context and explicit gaps
- `.planning/phases/03-documentation-guards-and-verification-evidence/deferred-items.md` - out-of-scope flaky disk-KV test and `tp1_golden` flag gap
- `build/gate/phase3-default/summary.txt`, `build/gate/phase3-no-tp-p2p/summary.txt`, `build/gate/phase3-env-off/summary.txt` - gate run summaries (generated, not tracked)
- `/tmp/opencode/phase3-golden/synthetic/model.ninfer` - synthetic golden model (generated, not tracked)

## Decisions Made

- Used the target-file whole-archive list plus normal archive closure so `ninfer_shared` keeps one device-code copy without the failing feature override (D-07).
- Verified the current working tree with the uncommitted Phase 2 review fixes included rather than reverting or excluding them (T-03-09).
- Applied `GATE_CTEST_EXCLUDE` naming exactly the six tests failing solely on `missing component dflash2`, and recorded them as artifact-missing gaps (D-09).
- Reported the `--no-tp-p2p` golden runner usage failure and the one-off flaky `ninfer_disk_kv_cache_test` failure honestly without fabricating passes or altering the tracked reference (D-09).
- Kept evidence in the GSD phase verification artifact rather than adding a permanent docs report (D-10).

## Deviations from Plan

None - plan executed as written. `GATE_CTEST_EXCLUDE` was used for the artifact-forced ctest failures exactly as the plan's D-09 action instructs.

## Issues Encountered

- `GATE_CTEST_EXCLUDE` was required because the available `qwen3_8_27b_quasar_nvfp4.ninfer` artifact lacks the DFlash2 (`_df2nv`) component; the six excluded tests printed `Qwen3.5 config: missing component dflash2`.
- In the `GATE_EXTRA_FLAGS="--no-tp-p2p"` invocation, the gate `golden` stage failed because `ninfer-tp1-golden` does not accept `--no-tp-p2p` (usage exit 2); recorded as a tool/gate gap, while ppl stages passed identically.
- `ninfer_disk_kv_cache_test` aborted once in that invocation's ctest with a pre-existing `directory_bytes`/`file_size` temp-file race; it passed in isolation (0.56 s) and in the default and `NINFER_TP_P2P=off` ctest runs. Recorded as a flaky pre-existing host-test gap.
- The `greedy` and `dflash2` gate stages were not run because the `_mtpnv`/`_df2nv` artifacts are absent; both are recorded as explicit artifact-missing gaps, never as passes.
- Working-tree observation: at ~17:43Z (19:43 local) during the first gate ctest, an untracked root `opencode.json` appeared and the previously present pre-existing untracked root `a.out` disappeared from `git status`. This plan's commands did not create, delete, stage, or commit either file; the discrepancy is recorded in `03-VERIFICATION.md` for transparency.

## User Setup Required

None - no external service configuration required.

## Next Phase Readiness

- All Phase 3 plans (03-01, 03-02, 03-03) are complete; VER-01 and VER-02 evidence is consolidated in `03-VERIFICATION.md`.
- Remaining explicit gaps: greedy/dflash2 artifacts absent, the tp1-golden `--no-tp-p2p` runner limitation, the pre-existing flaky disk-KV test, and the D-01 hardware scope (maintainer 2x RTX 5070 Ti lacks P2P; other boards unverified).

## Verification Evidence

- `cmake -S . -B build` exit 0 with no `CMake Error`; `cmake --build build -j` exit 0.
- Eight named D-08 tests via CTest: `100% tests passed, 0 tests failed out of 8`.
- Golden generation exit 0 and `model.ninfer` present (3,300,141,824 bytes).
- Gate summaries exist with RESULT and stage verdict lines: `phase3-default` RESULT PASS, `phase3-no-tp-p2p` RESULT FAIL (documented gaps), `phase3-env-off` RESULT PASS.
- `git status --porcelain -- tools/tp2/reference` empty; no new file under `docs/reports/`.
- `python3 tools/check_docs.py` -> `check_docs: 126 flags, 69 variables, 22 recipes documented`; `python3 -B tools/check_ratchets.py` exit 0; `git diff --check` clean.

## Self-Check: PASSED
