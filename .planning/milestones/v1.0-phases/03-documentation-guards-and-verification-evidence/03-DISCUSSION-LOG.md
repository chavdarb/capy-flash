# Phase 3: Documentation, Guards, and Verification Evidence - Discussion Log

> **Audit trail only.** Do not use as input to planning, research, or execution agents.
> Decisions are captured in CONTEXT.md — this log preserves the alternatives considered.

**Date:** 2026-12-26
**Phase:** 3-documentation-guards-and-verification-evidence
**Areas discussed:** Hardware-gap claim, Regression disclosure, Documentation layout, Gate and CMake blocker

---

## Hardware-gap claim

| Option | Description | Selected |
|--------|-------------|----------|
| Selection verified, equivalence unproven | State transport selection/status and guarded policy sequence exercised on 2× RTX 5060 Ti, exact token/logit equivalence unverified | |
| Keep broad gap statement | Only state P2P-capable pairs untested by maintainers; omit 5060 Ti evidence | |
| Claim equivalence verified | State direct-P2P and disabled are verified equivalent based on active-P2P smoke/benchmark runs | ✓ |

**User's choice:** Verified on 2× RTX 5060 Ti with both P2P disable and enable at driver level; measurements are in `P2P_PREFILL_DECODE_COMPARISON.md`, `P2P_TOGGLE_REGRESSION_SUMMARY.md`, `QWEN4_DECODE_INVESTIGATION.md`. Then clarified wording as "Timing-only contract, verified by 5060 Ti runs": disabling P2P changes transport/timing only and keeps token outputs equivalent; cite the reports; drop the blanket untested gap and retain only maintainer-pair/other-board scope.
**Notes:** User explicitly chose the timing-only contract verified by the 5060 Ti runs rather than an exhaustive bit-identity overclaim.

### Follow-up choices

| Option | Description | Selected |
|--------|-------------|----------|
| Timing-only contract, verified by 5060 Ti runs | State timing-only/token-equivalence; cite the 5060 Ti driver-level runs and Qwen4 identical-output runs; retain only maintainer/other-board scope | ✓ |
| Exhaustive bit-identical equivalence | Claim fully verified bit-identical across all families/workloads | |
| Contract only, no hardware claim | Document contract and cite reports without general hardware verification claim | |

---

## Regression disclosure

| Option | Description | Selected |
|--------|-------------|----------|
| Tracked known finding, no fix | Record reproducible prefill slowdowns and Qwen4 decode difference as tracked known finding; no Phase 3 code fix | ✓ |
| Planning evidence only | Keep findings only in phase verification/reports, not docs | |
| Block on fixing regression | Expand Phase 3 to investigate/fix the direct-P2P slowdown | |
| Omit from Phase 3 | Do not mention findings | |

**User's choice:** Tracked known finding, no fix.

| Option | Description | Selected |
|--------|-------------|----------|
| Move to docs/reports/ | Move all three reports into docs/reports/, link from docs/README.md and maintainer tensor-parallel.md, remove root copies | ✓ |
| Move to docs/maintainer/ | Place beside maintainer authorities | |
| Keep at repo root | Leave root reports and reference from verification evidence | |
| Keep root and also summarize in maintainer doc | Leave root copies and add distilled findings section | |

**User's choice:** Move to docs/reports/.

---

## Documentation layout

| Option | Description | Selected |
|--------|-------------|----------|
| Canonical section + concise parity | Full contract in docs/serving/options.md Two GPUs; concise matching notes/cross-links in cli.md, perplexity.md, diagnostics.md, capy-flash.md, README; rewrite maintainer tensor-parallel peer-access section | ✓ |
| Repeat full contract everywhere | Complete contract text in each guide/README | |
| Minimal per-surface rows | Only add flag/env entries and short references | |

**User's choice:** Canonical section + concise parity.

| Option | Description | Selected |
|--------|-------------|----------|
| Concise flag/env/precedence/restart | Keep help lines and add fixed-for-Engine-lifetime/restart and timing-only wording; details stay in guides | ✓ |
| Full contract in --help | Repeat every element in each executable help | |
| Keep current help text | Leave --help unchanged and document only in guides | |

**User's choice:** Concise flag/env/precedence/restart.

---

## Gate and CMake blocker

| Option | Description | Selected |
|--------|-------------|----------|
| Fix configure, rebuild, run gate | Fix pre-existing WHOLE_ARCHIVE configure failure minimally, rebuild/regenerate build tree, run host P2P tests and gate.sh default/disabled with artifact overrides, record evidence | ✓ |
| Leave CMake, use prebuilt + direct tests | Do not modify CMake; direct g++ tests + existing binaries, document blocked CMake/CTest and stale binaries | |
| Host tests + focused gate only | Direct tests and focused gate stages, document skipped full stages | |

**User's choice:** Fix configure, rebuild, run gate.

| Option | Description | Selected |
|--------|-------------|----------|
| Run available stages, record missing gaps | Run stages possible with available artifacts via GATE_* overrides, run disabled variants, record missing greedy/dflash2 or artifact-missing stages as gaps | ✓ |
| Obtain/generate full artifacts first | Produce/download all missing gate artifacts so every stage runs | |
| Focused P2P verification instead of gate | Direct host tests, guarded CUDA test, and serve smoke only | |

**User's choice:** Run available stages, record missing gaps.

| Option | Description | Selected |
|--------|-------------|----------|
| Default, --no-tp-p2p, and NINFER_TP_P2P=off | Three gate invocations covering default and both disable paths end to end | ✓ |
| Default + --no-tp-p2p only | Rely on host tests for env path | |
| One default + one combined disabled run | Set both flag and env in one disabled run | |

**User's choice:** Default, --no-tp-p2p, and NINFER_TP_P2P=off.

| Option | Description | Selected |
|--------|-------------|----------|
| Phase verification + docs/reports summary | Add concise verification summary under docs/reports/ | |
| Phase verification only | Keep evidence in phase verification; docs carry contract and reports | |
| Tests/tools README | Document commands/results in tests/README and tools/tp2/README | |
| Other | "Only if this is usually recorded in the repository" | ✓ |

**User's choice:** "Only if this is usually recorded in the repository."
**Notes:** Checked repository convention: `docs/reports/` holds measurement reports (PDFs, `agentic-bench.md`), while per-change verification evidence lives in GSD phase verification artifacts; no permanent per-change verification-summary doc convention exists. Captured decision: record consolidated evidence in phase verification + moved reports; no new summary doc unless convention calls for it.

| Option | Description | Selected |
|--------|-------------|----------|
| Run and record existing tests only | No new test code unless running the suite exposes a concrete gap; register/run all existing P2P host and guarded tests through fixed CMake/CTest and record results | ✓ |
| Add an aggregate P2P test target | Add CTest label/aggregate target grouping P2P tests | |
| Add new documentation/help assertions | Add tests checking new help/contract wording and docs guard | |

**User's choice:** Run and record existing tests only.

---

## the agent's Discretion

- Exact wording/placement in guides and help strings; kebab-case report paths; minimal CMake fix shape; gate stage subset/ordering given artifact availability; whether to update the brief engine-architecture peer-access sentence.

## Deferred Ideas

- Investigating/fixing P2P-enabled prefill regressions and Qwen4 decode difference; exhaustive active-P2P token/logit equivalence checks.
- Existing v2/out-of-scope P2P items (CLI-03, RPT-02, runtime toggling, new P2P-off transports, per-family flags, auto-disabling mailbox, forcing P2P on when unsupported).
- Missing gate stages needing unavailable `_mtpnv`/`_df2nv`/synthetic artifacts.
