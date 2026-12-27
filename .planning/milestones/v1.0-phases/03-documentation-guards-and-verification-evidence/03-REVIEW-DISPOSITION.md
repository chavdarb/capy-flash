---
phase: 03
review: 03-REVIEW.md
titles: json
findings:
  - id: WR-01
    severity: warning
    disposition: open
    title: "`--host-pinned-max-gib` help still says \"Same results\" although paged-out experts can change tokens"
  - id: WR-02
    severity: warning
    disposition: open
    title: "Perplexity guide still says tp 2 Main KV is `bf16`/`int8` only, omitting supported `nvfp4`"
  - id: WR-05
    severity: warning
    disposition: open
    title: "Environment-variable reference says all `NINFER_TP_*` switches apply only to the Qwen models"
  - id: WR-06
    severity: warning
    disposition: open
    title: "P2P evidence prose claims \"host-staged runs matched ... golden output\", but the golden gate is tp 1 and ignores P2P"
  - id: WR-07
    severity: warning
    disposition: open
    title: "`ninfer-serve` float option parsing accepts trailing garbage and can convert infinity/out-of-range doubles to `size_t` (undefined behavior)"
  - id: WR-08
    severity: warning
    disposition: open
    title: "`--turn-anchors` help and options table state the wrong default for NemoChonk Nano and Muse Glimmer at tp 1"
  - id: IN-01
    severity: info
    disposition: open
    title: "Docs index still labels the controlled Qwen4 runs \"A/B/B/A\" and omits their host-staged scope"
  - id: IN-02
    severity: info
    disposition: open
    title: "Moved Qwen4 report cites stale source line numbers"
  - id: IN-03
    severity: info
    disposition: open
    title: "P2P override paragraph mislabels production/performance options as \"diagnostic switches\""
  - id: IN-04
    severity: info
    disposition: open
    title: "`ninfer-perplexity --device` accepts negative device ids unlike the other entry points"
  - id: WR-03
    severity: warning
    disposition: open
    title: "Expert-residency freeze recipe is claimed for NemoChonk Nano, which does not read the `NINFER_QWEN4_*` variables"
  - id: WR-04
    severity: warning
    disposition: open
    title: "Maintainer authorities still claim tp 2 rejects nonzero Host State/KV tiers"
open: 12
total: 12
recorded: 2026-12-27T16:53:12.238Z
---

# Phase 03: Code Review Disposition

| Finding | Severity | Disposition | Source |
|---------|----------|-------------|--------|
| WR-01 | warning | open | - |
| WR-02 | warning | open | - |
| WR-05 | warning | open | - |
| WR-06 | warning | open | - |
| WR-07 | warning | open | - |
| WR-08 | warning | open | - |
| IN-01 | info | open | - |
| IN-02 | info | open | - |
| IN-03 | info | open | - |
| IN-04 | info | open | - |
| WR-03 | warning | open | - (not in the current review) |
| WR-04 | warning | open | - (not in the current review) |

Dispositions: `open` (recorded, not yet triaged), `fixed`, `skipped`, `deferred`.
Set `deferred` by hand and put the reason in the Source cell; both are preserved. A `|` in the reason is kept as prose and escaped on the next run.
Re-running the gate keeps every row it can. A row the current review no longer reports is kept and its Source cell flagged, so a finding does not leave this record silently. ONE exception: when a finding id is REUSED by a different finding, the earlier decision cannot keep a row — the id is taken — and it is dropped. A RECORDED decision (anything but `open`) is named on the console when that happens; a row still at `open` is replaced silently, because `open` records no decision to lose.
