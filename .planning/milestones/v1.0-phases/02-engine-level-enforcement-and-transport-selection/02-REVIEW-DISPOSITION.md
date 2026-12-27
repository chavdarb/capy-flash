---
phase: 02
review: 02-REVIEW.md
titles: json
findings:
  - id: WR-01
    severity: warning
    disposition: fixed
    title: "Allowed-path `set_device` failure does not roll back the direction already enabled"
  - id: WR-02
    severity: warning
    disposition: fixed
    title: "Real-CUDA policy test false-fails on capability-advertised pairs that cannot map peer memory"
  - id: WR-03
    severity: warning
    disposition: fixed
    title: "`apply_peer_access` contract promises a warning for every driver failure, but mapping failures return an empty warning"
  - id: IN-01
    severity: info
    disposition: fixed
    title: "`LoadSummary::peer_access_warning` comment describes only the active-disable path, while the Engine stores all policy warnings"
  - id: IN-02
    severity: info
    disposition: fixed
    title: "`inkling2_vision_driver` `session()` constructs a tp 2 Program without setting the published peer-access fact"
  - id: IN-03
    severity: info
    disposition: fixed
    title: "Added lines exceed the 100-column format limit and will be rewritten by the pre-commit `clang-format` hook"
open: 0
total: 6
recorded: 2026-12-26T14:46:33Z
---

# Phase 02: Code Review Disposition

| Finding | Severity | Disposition | Source |
|---------|----------|-------------|--------|
| WR-01 | warning | fixed | `peer_access_policy.h` rolls back before restoring the device. Host regression tests reproduced the missed rollback and now pass, including rollback failure. |
| WR-02 | warning | fixed | CUDA sequence passed on two RTX 5060 Ti GPUs. Injected initial mapping failures returned 77 for all three classes; unexpected enable, rollback and re-enable failures returned 1. |
| WR-03 | warning | fixed | `allreduce.h` and `types.h` distinguish mapping diagnostics on stderr from accompanying cleanup warnings. Checked against the CUDA binding and Engine. Host policy tests passed. |
| IN-01 | info | fixed | `include/ninfer/types.h` describes warnings for both policy paths. |
| IN-02 | info | fixed | Inkling vision `session()` applies the policy at TP 2 before Program construction. Syntax checked only. |
| IN-03 | info | fixed | Wrapped all six reported lines and checked their lengths. |

Dispositions: `open` (recorded, not yet triaged), `fixed`, `skipped`, `deferred`.
Set `deferred` by hand and put the reason in the Source cell; both are preserved. A `|` in the reason is kept as prose and escaped on the next run.
Re-running the gate keeps every row it can. A row the current review no longer reports is kept and its Source cell flagged, so a finding does not leave this record silently. ONE exception: when a finding id is REUSED by a different finding, the earlier decision cannot keep a row — the id is taken — and it is dropped. A RECORDED decision (anything but `open`) is named on the console when that happens; a row still at `open` is replaced silently, because `open` records no decision to lose.
