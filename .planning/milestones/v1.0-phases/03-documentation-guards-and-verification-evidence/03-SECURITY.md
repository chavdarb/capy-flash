---
phase: "03"
slug: "documentation-guards-and-verification-evidence"
status: verified
# threats_open = count of OPEN threats at or above workflow.security_block_on severity (the blocking gate)
threats_open: 0
asvs_level: 1
created: "2026-12-26"
---

# Phase 03 — Security

> Per-phase security contract: threat register, accepted risks, and audit trail.

---

## Trust Boundaries

| Boundary | Description | Data Crossing |
|----------|-------------|---------------|
| shipped source facts -> user guides, maintainer authorities, executable help | Precedence, validation, startup phrases, restart and timing behavior copied from code to operator-facing and maintainer surfaces. | Documentation/help text |
| measurement reports -> tracked `docs/reports/` | Dated 2× RTX 5060 Ti measurement evidence moved unchanged and linked; content must not drift. | Measurement evidence |
| documentation/help edits -> repository guards | `tools/check_docs.py` and `tools/check_ratchets.py` enforce documented flag/env literals and per-file source ratchets. | Guard configuration |
| CMake build configuration -> `ninfer_shared` link and test binaries | The `src/CMakeLists.txt` whole-archive fix determines linked code/tests and device-code uniqueness. | Build configuration |
| gate candidate run -> tracked 2× RTX 5070 Ti reference | `tools/tp2/gate.sh` compares available-stage outputs against `tools/tp2/reference`; mismatch or absent artifacts must not mutate the reference or fabricate passes. | Reference artifacts |
| host/gate evidence -> GSD phase verification artifact | Recorded commands, verdicts, hardware context, and gaps must reflect actual observed output. | Verification evidence |

---

## Threat Register

| Threat ID | Category | Component | Severity | Disposition | Mitigation | Status |
|-----------|----------|-----------|----------|-------------|------------|--------|
| T-03-01 | Repudiation | `docs/serving/options.md`, other guides, executable help strings | high | mitigate | Exact values/phrases copied from source and verified by exact-phrase greps, help assertion tests, and `tools/check_docs.py`. | closed |
| T-03-02 | Tampering | Documented literals and ratchet allowances | high | mitigate | Backticked `--no-tp-p2p`/`NINFER_TP_P2P` preserved; `tools/ratchets/getenv.allow` unchanged; no new `getenv()`/stderr/dated comments; `check_docs.py`, `check_ratchets.py`, `git diff --check` pass. | closed |
| T-03-03 | Repudiation | Hardware-equivalence disclosure in `docs/README` and guides | high | mitigate | D-01 timing-only/token-equivalent contract with 2× RTX 5060 Ti evidence and only the maintainer 2× RTX 5070 Ti/other-board scope stated; moved reports unchanged. | closed |
| T-03-04 | Tampering | Moved measurement reports and root copies | medium | mitigate | Reports moved byte-identically into `docs/reports/` (sha256 checked), root copies removed, and correct relative links added in `docs/serving/options.md` and `docs/README.md`. | closed |
| T-03-05 | Spoofing | `docs/maintainer/tensor-parallel.md` / `engine-architecture.md` authority text | medium | mitigate | Stale legacy-helper paragraph rewritten to `apply_peer_access`/`peer_access_policy.h`/`ExecutionContext::peer_access`; legacy helper name absent; all three startup phrases and D-03 finding/report links verified. | closed |
| T-03-06 | Tampering | `src/CMakeLists.txt` `ninfer_shared` link | high | mitigate | Explicit `TARGET_FILE` whole-archive list plus normal `${archives}` link; `NINFER_ARCHIVES`/`NINFER_DEVICE_CODE` preserved; no feature-override property; configure, build, and CTest pass. | closed |
| T-03-07 | Tampering | `tools/tp2/reference` and gate `--record` path | high | mitigate | No `--record` used; `git status --porcelain -- tools/tp2/reference` empty and no commits touch the reference; mismatches investigated and recorded. | closed |
| T-03-08 | Repudiation | Gate summaries and verification evidence | high | mitigate | Each `summary.txt` inspected and recorded verbatim; greedy/dflash2 artifact gaps, ctest exclusions, `--no-tp-p2p` golden runner usage failure, and the disk-KV flake explicitly recorded, never as passes. | closed |
| T-03-09 | Tampering | Working-tree Phase 2 review fixes and unrelated root `a.out` | medium | mitigate | Current working tree including Phase 2 review fixes was built/verified without reverting, stashing, or excluding; `a.out` was untouched by plan commands (its external disappearance recorded); fixes later committed separately as `f031b3a1`. | closed |
| T-03-10 | Denial of Service | Concurrent GPU/P2P or memory pressure during build/gate | medium | mitigate | GPU idle checked before serve stages, gate invocations run sequentially, build used `-j`, and one full RAM-pinned model process ran at a time. | closed |
| T-03-11 | Tampering | Parity notes and serve/perplexity help strings | high | mitigate | Exact values/phrases copied from source and verified by exact-phrase greps, help assertion tests, and `tools/check_docs.py`. | closed |
| T-03-12 | Tampering | Documented literals and ratchet allowances | high | mitigate | Same controls as T-03-02: literals preserved, ratchet allowance unchanged, no new `getenv()`/stderr/dated comments, guards green. | closed |
| T-03-13 | Repudiation | Hardware-equivalence and known-regression disclosure in README and maintainer authorities | high | mitigate | D-01 timing-only/token-equivalent wording with 2× RTX 5060 Ti scope and D-03 known prefill regression plus report links recorded without editing moved reports. | closed |
| T-03-SC | Tampering | Package-manager installs | high | mitigate | Phase installs no packages and adds no external dependencies; package-legitimacy gate not triggered. | closed |

*Status: open · closed · open — below high threshold (non-blocking)*
*Severity: critical > high > medium > low — only open threats at or above workflow.security_block_on count toward threats_open*
*Disposition: mitigate (implementation required) · accept (documented risk) · transfer (third-party)*

---

## Accepted Risks Log

No accepted risks.

---

## Security Audit Trail

| Audit Date | Threats Total | Closed | Open | Run By |
|------------|---------------|--------|------|--------|
| 2026-12-26 | 14 | 14 | 0 | orchestrator (ASVS L1) |

---

## Sign-Off

- [x] All threats have a disposition (mitigate / accept / transfer)
- [x] Accepted risks documented in Accepted Risks Log
- [x] `threats_open: 0` confirmed
- [x] `status: verified` set in frontmatter

**Approval:** verified 2026-12-26

## Security Audit 2026-12-27

| Metric | Count |
|---|---|
| Threats found | 14 |
| Closed | 14 |
| Open | 0 |
