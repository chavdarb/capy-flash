---
phase: 03-documentation-guards-and-verification-evidence
plan: 06
subsystem: documentation
tags: [p2p, documentation, guards, gap-closure, tensor-parallel, host-tier]
requires:
  - phase: 03-documentation-guards-and-verification-evidence
    provides: scoped P2P-disable equivalence wording and accurate switch semantics from 03-04
provides:
  - qualified expert-residency freeze recipe limited to Qwen3.8-Flash-Next and NemoChonk Nano no-server-freeze statement in options.md and tensor-parallel.md
  - corrected tp 2 Host State/KV tier behavior in tensor-parallel.md (§1, §6) and engine-architecture.md (§8.1)
  - passing guard, report-integrity, and exact-phrase checks
affects: []
actuals:
  tokens: 1907
  tasks: 2
  commits: 2
  plan_head_before: a3541696bf11b613bb83974c61786a4a56816205
  plan_head_after: 0db91576f691f91bf661e1e4d432f2474712906e
tech-stack:
  added: []
  patterns: []
key-files:
  created: []
  modified:
    - docs/serving/options.md
    - docs/maintainer/tensor-parallel.md
    - docs/maintainer/engine-architecture.md
key-decisions:
  - "Limited the NINFER_QWEN4_VALIDATION=1/NINFER_QWEN4_EXPERT_FREEZE=1 freeze recipe to Qwen3.8-Flash-Next and stated that NemoChonk Nano (Mistral 5) reads none of those variables and has no server-side freeze switch (ValidationOptions::expert_freeze validation-driver only), resolving WR-03."
  - "Removed the stale tp 2 Host State/KV rejection row and the no-rank-1-copy/capacity-zero claims, replacing them with omitted tiers defaulting to 0 at tp 2, supported explicit nonzero Host tiers, and the combined two-rank Host record with per-rank transfer stream, resolving WR-04."
  - "Kept docs/serving/options.md Two GPUs as the canonical Host-tier contract and preserved all documented --no-tp-p2p/NINFER_TP_P2P/startup-phrase literals, guards, and byte-identical moved reports."
patterns-established: []
requirements-completed: [DOC-01, VER-02]
coverage:
  - id: D1
    description: "docs/serving/options.md and docs/maintainer/tensor-parallel.md limit the NINFER_QWEN4_VALIDATION=1/NINFER_QWEN4_EXPERT_FREEZE=1 recipe to Qwen3.8-Flash-Next and state NemoChonk Nano (Mistral 5) reads none of those variables and has no server-side freeze switch (validation-driver only)."
    requirement: DOC-01
    verification:
      - kind: other
        ref: "exact-phrase positive greps and old-recipe negative greps on docs/serving/options.md and docs/maintainer/tensor-parallel.md"
        status: pass
      - kind: other
        ref: "python3 tools/check_docs.py && python3 -B tools/check_ratchets.py && git diff --check"
        status: pass
    human_judgment: true
    rationale: "DOC-01 is an unclassified edge-probe row: exact-phrase gates and guards pass, but semantic accuracy of the documentation wording has no automated test and needs human re-review."
  - id: D2
    description: "docs/maintainer/tensor-parallel.md (§1 rejection table and §6) and docs/maintainer/engine-architecture.md (§8.1) describe shipped tp 2 Host State/KV tier behavior: omitted tiers default to 0, explicit nonzero tiers are supported, combined two-rank Host record keeps rank 0's half followed by rank 1's, each rank copies its own half on its own transfer stream."
    requirement: DOC-01
    verification:
      - kind: other
        ref: "exact-phrase positive greps and stale-claim negative greps on docs/maintainer/tensor-parallel.md and docs/maintainer/engine-architecture.md"
        status: pass
      - kind: other
        ref: "python3 tools/check_docs.py && python3 -B tools/check_ratchets.py && git diff --check"
        status: pass
    human_judgment: true
    rationale: "Exact-phrase gates and guards pass, but prose consistency between maintainer authorities and docs/serving/options.md demands human re-review."
  - id: D3
    description: "Guards and report-integrity checks pass; the three moved reports stay byte-identical; no runtime, option, transport, test, or arithmetic source changes."
    requirement: VER-02
    verification:
      - kind: other
        ref: "sha256sum -c over the three docs/reports/ files; git diff --name-only over src include apps tests tools cmake; git diff -- tools/ratchets/getenv.allow"
        status: pass
      - kind: other
        ref: "python3 tools/check_docs.py && python3 -B tools/check_ratchets.py && git diff --check"
        status: pass
    human_judgment: false
duration: 1min
completed: 2026-12-27
status: complete
---

# Phase 03 Plan 06: Expert-Residency Freeze Scope and tp 2 Host-Tier Authority Summary

**Limited the NINFER_QWEN4_* expert-residency freeze recipe to Qwen3.8-Flash-Next with NemoChonk Nano's lack of a server-side switch, and corrected tp 2 Host State/KV tier behavior in the maintainer authorities**

## Performance

- **Duration:** 1 min
- **Started:** 2026-12-27T16:43:40Z
- **Completed:** 2026-12-27T16:44:44Z
- **Tasks:** 2
- **Files modified:** 3

## Accomplishments

- Rewrote the expert-residency qualification in `docs/serving/options.md` so the `NINFER_QWEN4_VALIDATION=1`/`NINFER_QWEN4_EXPERT_FREEZE=1` exact A/B recipe applies to Qwen3.8-Flash-Next only, while `NemoChonk Nano (Mistral 5) reads none of those variables` and has `no server-side freeze switch` (`ValidationOptions::expert_freeze` is `validation-driver only`), aligned with `docs/capy-flash/diagnostics.md` and Mistral 5 source.
- Applied the same WR-03 qualification to the §11 known-limits bullet in `docs/maintainer/tensor-parallel.md`, keeping the scoped timing-only/token-equivalent statement, the 2× RTX 5060 Ti evidence and report links, the exact token/logit equivalence remaining-work disclosure, and the maintainer 2× RTX 5070 Ti / other-boards scope note.
- Removed the stale tp 2 Host State/KV rejection row from `docs/maintainer/tensor-parallel.md` §1 and added a note that omitted `--host-state-slots`/`--host-kv-mib` default to 0 at tp 2 while explicit nonzero Host tiers are supported, matching `src/serve/serve_options.cpp:1383-1395` and the canonical Two GPUs paragraph.
- Rewrote `docs/maintainer/tensor-parallel.md` §6 and `docs/maintainer/engine-architecture.md` §8.1 to describe the combined two-rank Host record (`rank 0's half followed by rank 1's`) and each rank copying its own half on its own transfer stream, replacing the stale no-rank-1-copy/capacity-zero claims while keeping the Device StateImage default and `--device-state-slots` sentences.
- Confirmed all guards pass, documented literals remain, `tools/ratchets/getenv.allow` is unchanged, the three moved reports remain byte-identical, and no source/option/transport/test/arithmetic file changed.

## Task Commits

Each task was committed atomically:

1. **Task 1: Limit the expert-residency freeze recipe to Qwen3.8-Flash-Next and document NemoChonk Nano's lack of a server-side freeze switch** - `9e80327f` (docs)
2. **Task 2: Correct maintainer authorities to describe shipped tp 2 Host State/KV tier behavior** - `0db91576` (docs)

**Plan metadata:** skipped (`commit_docs: false`; SUMMARY/STATE/ROADMAP/REQUIREMENTS not committed)

## Files Created/Modified

- `docs/serving/options.md` - WR-03 expert-residency qualification limited to Qwen3.8-Flash-Next; NemoChonk Nano no-server-freeze statement
- `docs/maintainer/tensor-parallel.md` - same WR-03 qualification in §11; removed stale tp 2 Host State/KV rejection row and added accurate §1 note; corrected §6 Host-tier description
- `docs/maintainer/engine-architecture.md` - corrected §8.1 tp 2 Host State/KV tier description and canonical link
- `.planning/phases/03-documentation-guards-and-verification-evidence/03-06-SUMMARY.md` - this summary

## Decisions Made

- Limited the freeze recipe to Qwen3.8-Flash-Next and stated NemoChonk Nano's `ValidationOptions::expert_freeze` is validation-driver only, matching `docs/capy-flash/diagnostics.md:58-60` and Mistral 5 source (WR-03).
- Described tp 2 Host tier behavior as omitted-defaults-to-0 with supported explicit nonzero tiers and the combined two-rank Host record/per-rank transfer stream, matching `src/serve/serve_options.cpp:1383-1395` and `docs/serving/options.md:372-382` (WR-04).
- Kept `docs/serving/options.md` as the canonical Host-tier contract and left `docs/reports/` byte-identical.

## Deviations from Plan

None - plan executed exactly as written.

## Issues Encountered

None.

## User Setup Required

None - no external service configuration required.

## Next Phase Readiness

- Both remaining Phase 03 documentation-accuracy gaps (WR-03 and WR-04) are closed in the canonical guide and maintainer authorities.
- All six Phase 03 plans are complete; guards pass and the three moved reports remain byte-identical.
- Semantic documentation re-review remains the verifier's final check for DOC-01 wording accuracy.

## Verification Evidence

- Task 1 exact-phrase greps: all required literals present in `docs/serving/options.md` and `docs/maintainer/tensor-parallel.md`; old joint-recipe wording absent; line 733 `NINFER_QWEN4_VALIDATION=1 NINFER_QWEN4_EXPERT_FREEZE=all` row unchanged.
- Task 2 exact-phrase greps: `explicit nonzero Host tiers are supported`, `default to 0 at tp 2`, `rank 0's half followed by rank 1's`, `own transfer stream`, and `../serving/options.md#two-gpus` present in both maintainer authorities; all stale-claim negative greps returned no match.
- `sha256sum -c` passed for `docs/reports/p2p-prefill-decode-comparison.md` (`b26155a7…`), `docs/reports/p2p-toggle-regression-summary.md` (`adbed328…`), and `docs/reports/qwen4-decode-investigation.md` (`76cbfd81…`).
- `python3 tools/check_docs.py` -> `check_docs: 126 flags, 69 variables, 22 recipes documented`; `python3 -B tools/check_ratchets.py` exit 0; `git diff --check` clean.
- `git diff --name-only` across the plan shows only the three documentation files; no changes under `src`, `include`, `apps`, `tests`, `tools`, or `cmake`; `tools/ratchets/getenv.allow` unchanged.
- Plan commits measured from ledger `a3541696..0db91576`: 2 commits.

## Self-Check: PASSED
