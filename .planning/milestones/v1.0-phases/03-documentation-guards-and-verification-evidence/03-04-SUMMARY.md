---
phase: 03-documentation-guards-and-verification-evidence
plan: 04
subsystem: documentation
tags: [p2p, documentation, guards, hardware-evidence, gap-closure]
requires:
  - phase: 03-documentation-guards-and-verification-evidence
    provides: canonical P2P contract, parity guides, and moved measurement reports from 03-01/03-02 plus verification evidence from 03-03
provides:
  - scoped P2P-disable equivalence contract separated from measured 2x RTX 5060 Ti evidence in options.md and tensor-parallel.md
  - expert-residency qualification with NINFER_QWEN4_VALIDATION=1/NINFER_QWEN4_EXPERT_FREEZE=1 recipe and unverified exact P2P-on/off remaining-work disclosure
  - accurate switch override semantics and device-to-device copy scope in the canonical and maintainer authorities
  - concise scoped parity wording in five user/maintainer guides with retained links and byte-identical reports
affects: []
actuals:
  tokens: 4125
  tasks: 2
  commits: 2
  plan_head_before: f031b3a1c9f8055fe57e25726578e11318844640
  plan_head_after: 3effcfa150765c10e890b5feb26a4bda49a8588b
tech-stack:
  added: []
  patterns:
    - "Canonical contract separated from measured evidence; parity guides carry concise scoped wording and cross-links."
key-files:
  created: []
  modified:
    - docs/serving/options.md
    - docs/maintainer/tensor-parallel.md
    - docs/perplexity.md
    - docs/cli.md
    - README.md
    - docs/serving/capy-flash.md
    - docs/capy-flash/diagnostics.md
key-decisions:
  - "Stated the P2P-disable contract as identical arithmetic for a fixed expert residency and separated it from what the 2x RTX 5060 Ti runs measured (active/inactive-P2P arms, host-staged controlled Qwen4 runs, NINFER_TP_P2P=off; host-staged runs matched perplexity/golden output) (WR-01)."
  - "Qualified token-equivalence for expert-offload models on unchanged expert residency with the NINFER_QWEN4_VALIDATION=1/NINFER_QWEN4_EXPERT_FREEZE=1 recipe and recorded exact token/logit equivalence between direct-P2P-enabled and --no-tp-p2p as unverified remaining work (WR-01, D-01)."
  - "Described diagnostic switches with their documented override semantics and narrowed the maintainer copy statement to device-to-device copies while covering HostExchange/pinned-host and mailbox transports separately (WR-02)."
  - "Retained the maintainer 2x RTX 5070 Ti lacks-P2P / other-boards-unverified scope note and the three report links; left docs/reports/ byte-identical (D-01, D-02)."
patterns-established: []
requirements-completed: [DOC-01, VER-02]
coverage:
  - id: D1
    description: "Canonical docs/serving/options.md states the scoped equivalence contract, 2x RTX 5060 Ti evidence, expert-residency qualification with freeze recipe, unverified exact P2P-on/off remaining work, and accurate switch override semantics."
    requirement: DOC-01
    verification:
      - kind: other
        ref: "exact/forbidden phrase grep gates on docs/serving/options.md; python3 tools/check_docs.py; python3 -B tools/check_ratchets.py; git diff --check"
        status: pass
    human_judgment: true
    rationale: "Exact and forbidden phrase gates and repository guards passed, but documentation semantic accuracy has no automated test and needs human re-review (DOC-01)."
  - id: D2
    description: "docs/maintainer/tensor-parallel.md states device-to-device copy scope, HostExchange/pinned-host and mailbox transports, switch override semantics, and scoped known-limits evidence."
    requirement: DOC-01
    verification:
      - kind: other
        ref: "exact/forbidden phrase grep gates on docs/maintainer/tensor-parallel.md; python3 tools/check_docs.py; python3 -B tools/check_ratchets.py; git diff --check"
        status: pass
    human_judgment: true
    rationale: "Exact and forbidden phrase gates and repository guards passed, but documentation semantic accuracy has no automated test and needs human re-review (DOC-01)."
  - id: D3
    description: "Five parity guides (docs/perplexity.md, docs/cli.md, README.md, docs/serving/capy-flash.md, docs/capy-flash/diagnostics.md) carry scoped wording with retained links, and the three moved reports remain byte-identical."
    requirement: VER-02
    verification:
      - kind: other
        ref: "parity grep gates; sha256sum -c on the three docs/reports/*.md hashes; python3 tools/check_docs.py; python3 -B tools/check_ratchets.py; git diff --check"
        status: pass
    human_judgment: true
    rationale: "Mechanical parity and byte-identity checks passed; semantic disclosure of the unverified equivalence gap needs human re-review (VER-02)."
duration: 2 min
completed: 2026-12-26
status: complete
---

# Phase 03 Plan 04: Scoped P2P Equivalence Evidence and Switch Semantics Summary

**Corrected the canonical and parity P2P-disable documentation to separate the timing-only/token-equivalent contract from what the 2x RTX 5060 Ti runs measured, qualify expert-offload token-equivalence on unchanged expert residency, record exact direct-P2P-on/off equivalence as unverified remaining work, and state the shipped diagnostic-switch override semantics and device-to-device copy scope**

## Performance

- **Duration:** 2 min
- **Started:** 2026-12-26T20:47:30Z
- **Completed:** 2026-12-26T20:49:21Z
- **Tasks:** 2
- **Files modified:** 7 tracked docs (plus the GSD summary)

## Accomplishments

- Rewrote the canonical Two GPUs equivalence paragraph in `docs/serving/options.md`: identical arithmetic for a fixed expert residency, intended timing-only/token-equivalent contract, the measured 2x RTX 5060 Ti evidence (active-P2P/inactive-P2P arms, host-staged controlled Qwen4 runs, `NINFER_TP_P2P=off`, matching perplexity and golden output), the expert-offload (`Qwen3.8-Flash-Next`/`NemoChonk Nano`) unchanged-expert-residency qualification with the `NINFER_QWEN4_VALIDATION=1`/`NINFER_QWEN4_EXPERT_FREEZE=1` recipe linked to `docs/capy-flash/diagnostics.md`, and exact token/logit equivalence between direct-P2P-enabled and `--no-tp-p2p` recorded as unverified remaining work.
- Rewrote the switches paragraph in `docs/serving/options.md` and the peer-access paragraph in `docs/maintainer/tensor-parallel.md`: the pinned-host mailbox is independent of P2P; `--elastic`/`NINFER_TP_HOST_EXCHANGE=1` force pinned-host `HostExchange` even with active peer access; `NINFER_TP_PEER_OVERLAP=force` attaches the peer lanes without P2P; `NINFER_TP_XIN_KERNEL` is gated by `peer_access`; `--no-tp-mailbox` keeps captured all-reduces on copies; device-to-device copies are stream-ordered `cudaMemcpyAsync(..., cudaMemcpyDeviceToDevice)`, while `HostExchange` uses `cudaMemcpyDeviceToHost`/`cudaMemcpyHostToDevice` and captured graphs use the mailbox.
- Rewrote the section 11 known-limits bullets in `docs/maintainer/tensor-parallel.md` with the same scoped statement, the unverified remaining work, and the host-staged greedy-repeat/`NINFER_TP_P2P=off` known-finding wording, retaining the three report links and the 2x RTX 5070 Ti lacks-P2P / other-boards-unverified scope note.
- Propagated concise scoped wording to `docs/perplexity.md`, `docs/cli.md`, `README.md`, `docs/serving/capy-flash.md`, and `docs/capy-flash/diagnostics.md` while retaining all existing option/env literals and cross-links; removed the old verified-contract, subordinate-switch, and unconditional equivalence wording.
- Verified `docs/reports/` reports remain byte-identical to their recorded sha256 hashes, guards (`check_docs.py`, `check_ratchets.py`) pass, and `git diff --check` is clean.

## Task Commits

Each task was committed atomically:

1. **Task 1: Canonical contract and maintainer authority wording: scoped equivalence evidence and accurate switch override semantics** - `6389ba14` (docs)
2. **Task 2: Propagate scoped equivalence wording to parity guides and re-verify guards and frozen reports** - `3effcfa1` (docs)

**Plan metadata:** skipped (`commit_docs: false`; SUMMARY/STATE/ROADMAP/REQUIREMENTS not committed)

## Files Created/Modified

- `docs/serving/options.md` - scoped equivalence/evidence paragraph, expert-residency qualification, remaining-work disclosure, accurate switch override semantics
- `docs/maintainer/tensor-parallel.md` - device-to-device copy scope, HostExchange/mailbox transports, switch override semantics, scoped known-limits bullets
- `docs/perplexity.md` - scoped parity note with 5060 Ti evidence and unverified remaining work
- `docs/cli.md` - concise scoped Two GPUs parity wording
- `README.md` - scoped hardware-bullet P2P toggle note
- `docs/serving/capy-flash.md` - scoped two-GPU toggle capability bullet
- `docs/capy-flash/diagnostics.md` - scoped `NINFER_TP_P2P` row
- `.planning/phases/03-documentation-guards-and-verification-evidence/03-04-SUMMARY.md` - this summary

## Decisions Made

- Kept the canonical contract and its measured evidence separate to resolve WR-01 and the phase-equivalence gap honestly (D-01).
- Qualified token-equivalence for the expert-offload models on unchanged expert residency and documented the exact freeze recipe rather than making an unqualified guarantee.
- Corrected the diagnostic-switch and copy-transport descriptions to match `eager_transport.h` and `allreduce.cu`, resolving WR-02.
- Left all files under `docs/reports/` untouched and preserved every existing backticked option/env literal and cross-link.

## Deviations from Plan

None - plan executed exactly as written.

## Issues Encountered

None.

## User Setup Required

None - no external service configuration required.

## Next Phase Readiness

- Documentation for the P2P disable toggle now reflects the scoped measured contract, the expert-residency qualification, the unverified exact direct-P2P-on/off remaining work, and accurate switch override semantics in the canonical, maintainer, and parity guides.
- The three measurement reports remain byte-identical; `tools/check_docs.py`, `tools/check_ratchets.py`, and `git diff --check` pass.
- Phase 03 plan 03-05 (runtime gate evidence for VER-02) remains the next incomplete plan.

## Verification Evidence

- `grep -c -F` positive exact-phrase gates passed for all required options.md, tensor-parallel.md, and parity-guide phrases; forbidden-phrase negative gates all returned 0 matches.
- `sha256sum -c` passed for `docs/reports/p2p-prefill-decode-comparison.md` (`b26155a7…`), `docs/reports/p2p-toggle-regression-summary.md` (`adbed328…`), and `docs/reports/qwen4-decode-investigation.md` (`76cbfd81…`).
- `python3 tools/check_docs.py` -> `check_docs: 126 flags, 69 variables, 22 recipes documented`; `python3 -B tools/check_ratchets.py` exit 0; `git diff --check` clean.

## Self-Check: PASSED
