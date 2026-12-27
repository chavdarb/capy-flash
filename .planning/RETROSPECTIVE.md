# Project Retrospective

*A living document updated after each milestone. Lessons feed forward into future planning.*

## Milestone: v1.0 — P2P Policy

**Shipped:** 2026-12-27
**Phases:** 3 | **Plans:** 16 | **Sessions:** not tracked

### What Was Built
- Tri-state `EngineOptions::allow_peer_access`, strict `NINFER_TP_P2P` normalization/precedence, and disable-only `--no-tp-p2p` across `ninfer`, `ninfer-serve`, and `ninfer-perplexity`
- Single Engine-startup peer-access policy via `ops::apply_peer_access`, published on `ExecutionContext::peer_access` and `LoadSummary`, with active context-disable and rollback
- Consistent non-P2P transport selection across all four model families (HostExchange predicate, shared lane helper, pinned-host mailbox independent of P2P) and truthful startup status/log reporting
- Canonical user/maintainer documentation, passing docs/ratchet guards, host precedence/transport/status tests, guarded CUDA policy evidence, and honest disclosure of the remaining hardware-verification gap

### What Worked
- Centralizing the policy in a CUDA-free module with injectable CUDA ops made rollback, active-disable, and warnings host-testable and kept the transport/kernel set unchanged.
- Making a single canonical contract (`docs/serving/options.md` Two GPUs) with cross-linked parity notes avoided divergent per-guide wording.
- Preserving failed gate summaries before re-running and requiring exact reference matches kept verification claims honest.

### What Was Inefficient
- `ninfer-tp1-golden` did not accept the new `--no-tp-p2p` flag initially, so the disabled-mode gate failed late in Phase 3 and required a follow-up fix.
- A concurrent filesystem-stat race in `test_disk_kv_cache` surfaced during gate runs and required a separate test fix.
- Phase 1 verification became stale after Phase 3 changed covered docs/CLI files, forcing an override closeout.

### Patterns Established
- One Engine-level policy fact published on `ExecutionContext`; families and transports consume the fact instead of probing or re-enabling CUDA peer access.
- Startup status distinguishes active P2P, configured disable, and driver-denied/mapping-failed P2P through one shared reporting line/warning channel.
- Deferred-item status cells use the exact value `resolved` (details in Notes) so the milestone-close audit recognizes closure.

### Key Lessons
1. When a new CLI flag is accepted by one entry point, add it to every gate/golden runner in the same change to avoid late gate failures.
2. Keep equivalence claims scoped to what was actually measured (timing-only/token-equivalent, fixed expert residency) and state hardware gaps explicitly.
3. Refresh phase verification after later phases touch covered files, or record the override explicitly at closeout.

### Cost Observations
- Model mix: not tracked
- Sessions: not tracked
- Notable: 3 phases / 16 plans / 33 tasks shipped in 3 days across 35 commits; late review-disposition fixes in Phase 3 were absorbed before closeout.

---

## Cross-Milestone Trends

### Process Evolution

| Milestone | Sessions | Phases | Key Change |
|-----------|----------|--------|------------|
| v1.0 | not tracked | 3 | Initial milestone; established Engine-level policy seam and canonical docs contract |

### Cumulative Quality

| Milestone | Tests | Coverage | Zero-Dep Additions |
|-----------|-------|----------|-------------------|
| v1.0 | Phase 3 gate ctest 420/420 (six recorded DFlash2 artifact-missing exclusions) | not tracked | 0 |

### Top Lessons (Verified Across Milestones)

1. Scoped verification claims plus explicit hardware-gap disclosure are required for changes that cannot be exercised on maintainer hardware.
2. Single-authority policy seams and exact reference comparisons keep fallback behavior and docs auditable.
