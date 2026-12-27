# Phase 3: Documentation, Guards, and Verification Evidence - Context

**Gathered:** 2026-12-26
**Status:** Ready for planning

<domain>
## Phase Boundary

Document the P2P disable policy and its contract across the user guides, the environment-variable
reference, executable help, and the maintainer tensor-parallel authority; move the existing
P2P measurement reports into the tracked documentation tree; pass `tools/check_docs.py` and
`tools/check_ratchets.py`; fix the pre-existing CMake configure blocker so the real build/CTest
tree can be regenerated; consolidate host and TP2 gate verification evidence for default and
disabled modes; and disclose the measured P2P-enabled performance regression honestly. No new
transport, kernel, arithmetic, CLI syntax, option, runtime behavior, or P2P-enabled code fix is
delivered in this phase. The only code changes are documentation/help wording and the minimal
CMake build fix needed to run the verification.

</domain>

<decisions>
## Implementation Decisions

### Hardware verification and equivalence claim
- **D-01:** Treat the P2P disable toggle as timing-only with token-equivalent outputs and state
  that contract in the docs, verified by the 2× RTX 5060 Ti driver-level runs with P2P both
  disabled and enabled (active-P2P and inactive-P2P arms across all six models, plus the
  controlled Qwen4 greedy A/B/B/A and `NINFER_TP_P2P=off` runs). Remove the blanket
  "P2P-capable hardware untested" claim; retain only the accurate scope note that the maintainer
  2× RTX 5070 Ti pair lacks P2P and other boards remain unverified.
- **D-02:** Move the three root measurement reports into `docs/reports/` as tracked measurement
  reports (kebab-case names: `p2p-prefill-decode-comparison.md`,
  `p2p-toggle-regression-summary.md`, `qwen4-decode-investigation.md`), link them from
  `docs/README.md` and the maintainer tensor-parallel authority, and remove the untracked root
  copies. Keep their content and scope intact.
- **D-03:** Record the reproducible P2P-enabled prefill regressions as a tracked known finding
  without fixing them in Phase 3: Qwen4-35B-A3B ~9–10 %, Inkling-2-Mini ~13 %, Muse-Glimmer
  ~34–35 % lower prompt throughput with P2P enabled than with `--no-tp-p2p`; Qwen4 also shows a
  smaller decode difference while other families' decode is unchanged. Include the Qwen4
  investigation conclusion that no `--no-tp-p2p`-induced regression was established (exact
  identical outputs across greedy A/B/B/A and env-off runs; original difference was sampling
  noise). Link the reports and keep the finding in the maintainer known-limits/evidence, not as
  a code fix.

### Documentation scope and layout
- **D-04:** Make the "Two GPUs" section of `docs/serving/options.md` the canonical full contract:
  `--no-tp-p2p` disable-only flag; `NINFER_TP_P2P` values `auto`/unset/empty = automatic and
  `off` = disabled with strict case-sensitive validation that fails startup naming the variable
  and accepted values; default automatic driver-gated detection; precedence explicit
  `EngineOptions::allow_peer_access`/`--no-tp-p2p` > `NINFER_TP_P2P` > automatic; no `on`/`force`;
  tp 1 accepts and ignores all P2P configuration; the decision is fixed for the Engine lifetime
  and changing it requires restart; timing-only/token-equivalence and the 2× RTX 5060 Ti evidence;
  the three startup phrases (`p2p on`, `p2p off (host-staged copies)`,
  `p2p off (disabled by configuration; host-staged copies)`), including mapping-failure stderr,
  active-disable warning behavior, single-resident-Engine assumption, and that the pinned-host
  mailbox stays independent of P2P while existing diagnostic switches keep their semantics.
- **D-05:** Add concise parity notes/cross-links rather than repeating the full contract:
  `docs/cli.md` "Two GPUs", `docs/perplexity.md` "Two GPUs", the `NINFER_TP_P2P` row in
  `docs/capy-flash/diagnostics.md`, `docs/serving/capy-flash.md` if relevant, and a short README
  note. Rewrite the stale peer-access section of `docs/maintainer/tensor-parallel.md` (currently
  describes removed `ops::enable_peer_access`) to the shipped policy: single startup decision via
  `ops::apply_peer_access`/`peer_access_policy.h`, `ExecutionContext::peer_access`, active-disable
  cleanup best-effort semantics, existing transport decisions, shared startup phrases, known
  findings and report links; update the brief peer-access sentence in
  `docs/maintainer/engine-architecture.md` if it still implies enable-on-startup wording.
- **D-06:** Keep executable `--help`/usage concise for `ninfer`, `ninfer-serve`, and
  `ninfer-perplexity`: flag behavior, `NINFER_TP_P2P` precedence/values, tp 1 no-op, plus the
  choice being fixed for the Engine lifetime (restart to change) and that disabling changes
  transport/timing only. Leave the detailed evidence and hardware scope in the guides. Update any
  existing help-text assertions in host tests to match only if wording changes require it.

### Guards, CMake, and verification evidence
- **D-07:** Fix the pre-existing CMake configure failure at `src/CMakeLists.txt:25` (the
  `WHOLE_ARCHIVE` link-feature conflict on `ninfer_shared`) minimally, then regenerate `build/`
  and rebuild so the binaries and CTest tree reflect the final working tree. This is in scope as
  a blocker to VER-02 evidence, not a redesign of the build.
- **D-08:** Run the existing P2P host and guarded tests through the fixed CMake/CTest tree —
  `ninfer_engine_options_test`, `ninfer_cli_options_test`, `ninfer_perplexity_options_test`,
  `ninfer_serve_options_test`, `ninfer_tp2_eager_transport_test`, `ninfer_pretty_logging_test`,
  `ninfer_peer_access_policy_test`, and `ninfer_peer_access_policy_cuda_test` — and record
  results in the phase verification. Add no new test code unless running the suite exposes a
  concrete coverage gap.
- **D-09:** Run `tools/tp2/gate.sh` for the stages whose artifacts are available, using `GATE_*`
  path overrides (for example `GATE_ARTIFACT=/data/work/capy-swap/models/27b/qwen3_8_27b_quasar_nvfp4.ninfer`,
  `GATE_CORPUS=eval/corpora/perplexity-1m/manifest.json`, and generating the synthetic golden
  model if feasible), in three invocations: (1) default, (2) `GATE_EXTRA_FLAGS="--no-tp-p2p"`,
  (3) `NINFER_TP_P2P=off` in the environment. Record `greedy`/`dflash2` or any stage whose
  required `_mtpnv`/`_df2nv`/synthetic artifact is unavailable as an explicit
  artifact-missing verification gap — never fabricate a pass. The recorded gate reference comes
  from a 2× RTX 5070 Ti pair; running on the 2× RTX 5060 Ti machine must record hardware/context
  and investigate any reference mismatch rather than silently overriding it.
- **D-10:** Keep `tools/check_docs.py` and `tools/check_ratchets.py` passing (including the
  deliberate `tools/ratchets/getenv.allow` entry for `src/runtime/engine/engine_options.cpp`).
  Repository convention does not keep per-change verification-summary documents: record the
  consolidated host/gate evidence in the GSD phase verification artifact and the moved
  measurement reports, while maintainer/user docs carry the contract and known findings. No new
  permanent verification report document is required unless the repository's report convention
  clearly calls for it.

### Agent's Discretion
- Exact wording and paragraph placement in each guide/help string, and whether kebab-case report
  renames keep a compatibility mention; use existing documentation style.
- The minimal CMake fix shape (how to remove the link-feature conflict while preserving
  whole-archive linking and one device-code copy), and exact gate stage subset/ordering given
  artifact availability and machine state.
- Whether to update `docs/maintainer/engine-architecture.md`'s short peer-access sentence if the
  stale wording is limited to that sentence.

</decisions>

<canonical_refs>
## Canonical References

**Downstream agents MUST read these before planning or implementing.**

### Product requirements and planning state
- `.planning/PROJECT.md` — milestone goal, validated Phase 1–2 capabilities, hardware gap context.
- `.planning/REQUIREMENTS.md` — DOC-01, VER-01, VER-02; v2 deferred items and out-of-scope list.
- `.planning/ROADMAP.md` — Phase 3 goal, success criteria, planned split 03-01/03-02.
- `.planning/STATE.md` — current position, decisions, known CMake blocker, hardware notes.
- `.planning/phases/01-configurable-p2p-policy-surface-and-precedence/01-CONTEXT.md` — D-01–D-04
  precedence/strict env/tp-1 ignore/normalized permission.
- `.planning/phases/02-engine-level-enforcement-and-transport-selection/02-CONTEXT.md` — D-01–D-11
  status shape, active-disable contract, decision seam, transport/reporting decisions.
- `.planning/phases/02-engine-level-enforcement-and-transport-selection/02-VERIFICATION.md` —
  shipped behavior and verified artifacts from Phase 2.
- `.planning/phases/02-engine-level-enforcement-and-transport-selection/02-UAT.md` — UAT
  results and remaining hardware context.

### Measurement reports to move into tracked docs
- `P2P_PREFILL_DECODE_COMPARISON.md` — active/inactive P2P prefill/decode comparison across all
  six models on 2× RTX 5060 Ti (move to `docs/reports/p2p-prefill-decode-comparison.md`).
- `P2P_TOGGLE_REGRESSION_SUMMARY.md` — full regression summary, startup/transport evidence,
  repeat runs, findings and remaining work (move to
  `docs/reports/p2p-toggle-regression-summary.md`).
- `QWEN4_DECODE_INVESTIGATION.md` — controlled Qwen4 A/B/B/A and `NINFER_TP_P2P=off` evidence,
  exact-output SHA and conclusion (move to `docs/reports/qwen4-decode-investigation.md`).

### User documentation and help surfaces
- `docs/serving/options.md` — canonical "Two GPUs" section, option table row for `--no-tp-p2p`,
  startup transfer-path paragraph and transport details.
- `docs/cli.md` — CLI "Two GPUs" section (currently lacks the toggle/env contract).
- `docs/perplexity.md` — "Two GPUs" section (already has a short flag/env paragraph).
- `docs/capy-flash/diagnostics.md` — `NINFER_TP_P2P` row and two-GPU transport variable section.
- `docs/serving/capy-flash.md` — serving guide references if hardware/transport scope is stated.
- `docs/README.md` — documentation map; add report links and maintainer responsibility updates.
- `README.md` — hardware note "Peer-to-peer is not needed" and any short toggle/known-finding note.
- `apps/cli/options.cpp` — `ninfer` usage/help text for `--no-tp-p2p`.
- `src/serve/serve_options.cpp` — `ninfer-serve` synopsis/help text for `--no-tp-p2p`.
- `apps/perplexity/options.cpp` — `ninfer-perplexity` usage/help text for `--no-tp-p2p`.

### Maintainer authorities
- `docs/maintainer/tensor-parallel.md` — peer-access contract (stale `ops::enable_peer_access`
  lines 38–46), reporting phrases, known limits and report links; update together with the
  moved reports and hardware finding.
- `docs/maintainer/engine-architecture.md` — Engine startup/peer access ownership wording.
- `docs/maintainer/two-gpu-layer.md` — mandatory gate description and "Adding a new GPU" report
  conventions.
- `docs/reports/` — existing measurement-report convention (currently speed PDFs and
  `agentic-bench.md`).

### Guards, build, and verification code
- `tools/check_docs.py` — requires serve flags in table rows and every `getenv("NINFER_*")` in
  diagnostics/serving docs.
- `tools/check_ratchets.py`, `tools/ratchets/getenv.allow` — per-file ratchets; deliberate
  `NINFER_TP_P2P` allowlist entry present.
- `src/CMakeLists.txt` — line 25 `ninfer_shared` `WHOLE_ARCHIVE` link-feature configure failure;
  also `cmake/NinferTargets.cmake` link helper if the fix belongs there.
- `tests/cmake/RuntimeTests.cmake`, `tests/cmake/ProductTests.cmake`,
  `tests/cmake/TestLabels.cmake`, `tests/ops/tests.cmake` — registrations/labels for P2P host
  and guarded CUDA tests.
- `tests/test_engine_options.cpp`, `tests/test_cli_options.cpp`,
  `tests/test_perplexity_options.cpp`, `tests/test_serve_options.cpp`,
  `tests/test_tp2_eager_transport.cpp`, `tests/test_pretty_logging.cpp`,
  `tests/test_peer_access_policy.cpp`, `tests/ops/test_peer_access_policy_cuda.cpp` — existing
  VER-01 coverage to run/record.
- `tools/tp2/gate.sh`, `tools/tp2/README.md`, `tools/tp2/reference/`,
  `tools/tp2/ppl_paired.py`, `tools/golden/record.sh`, `tools/golden/README.md` — TP2 gate
  stages, reference, path overrides and synthetic golden model instructions.
- `src/ops/common/peer_access_policy.h`, `include/ninfer/ops/allreduce.h`,
  `src/runtime/engine/engine.cpp`, `src/product/logging/startup_log.cpp`,
  `include/ninfer/types.h` — shipped policy/status facts docs must describe accurately.

### Working-tree facts relevant to evidence integrity
- `git status` shows uncommitted Phase 2 review fixes in `include/ninfer/ops/allreduce.h`,
  `include/ninfer/types.h`, `src/ops/common/peer_access_policy.h`,
  `tests/models/inkling2/inkling2_vision_driver.cpp`, several `tests/ops/*` files,
  `tests/ops/tests.cmake`, `tests/test_peer_access_policy.cpp`, plus the untracked root reports
  and `a.out`. Preserve the Phase 2 fixes and include them in the rebuilt/verified tree.

</canonical_refs>

<code_context>
## Existing Code Insights

### Reusable Assets
- `tools/check_docs.py` and `tools/check_ratchets.py` already pass on the current tree; they
  enforce the flag/env/recipe docs surfaces and the `getenv` allowance.
- `StartupLogRenderer::engine_ready` and `tests/test_pretty_logging.cpp` already encode the three
  exact startup phrases and warning level; docs should quote those exact phrases.
- `tools/tp2/gate.sh` already supports `--stages`, `--out`, `GATE_EXTRA_FLAGS`, `GATE_ARTIFACT`,
  `GATE_DF2_ARTIFACT`, `GATE_TEST_ARTIFACT`, `GATE_GOLDEN_MODEL`, `GATE_CORPUS`, `GATE_DEVICES`,
  etc., and its default stages are `shards,ctest,golden,ppl,greedy,dflash2`.
- `tests/golden` synthetic model is generated by
  `./build/tests/ninfer_qwen3_5_text_context_tp2_test write <dir>` per `tools/golden/README.md`.
- `docs/reports/` already holds measurement reports (`agentic-bench.md`, speed report PDFs) and
  is listed in `docs/README.md`.

### Established Patterns
- Docs live as user guides under `docs/` and active maintainer authorities under
  `docs/maintainer/`; the README and `docs/README.md` are the navigation map.
- Documentation describes current code, no history/tags/dates in comments; ratchet
  `comment_state` and spelling `typos` apply. Docs are clear, concise prose with backticked
  flags/env/commands and markdown tables for options.
- Tests are plain C++ `int main()` programs registered with `ninfer_add_test`/`ninfer_add_op_test`;
  host tests belong in `NINFER_CPU_TESTS`; GPU-guarded tests skip with exit 77.
- Verification evidence per GSD is recorded in phase VERIFICATION.md / UAT artifacts; permanent
  repo measurement reports belong in `docs/reports/`, not ad-hoc tracking documents.
- CTest/CTest labels and direct `g++` verification patterns from Phase 2; current `build/` is
  Ninja Release `BUILD_TESTING=ON` with 439 registered tests.

### Integration Points
- CMake fix touches `src/CMakeLists.txt` around the `ninfer_shared` target and possibly
  `cmake/NinferTargets.cmake`'s static-library link feature configuration; regenerate the
  existing `build/` tree rather than inventing a second build directory unless needed.
- Help strings are in three option parsers; check existing host help tests for exact substring
  assertions that may need matching updates.
- Docs updates connect through `docs/README.md` map, `docs/maintainer/tensor-parallel.md` peer
  access/reporting/known-limits sections, and the user-guide Two GPUs sections.
- Gate run needs the 27b QUASAR artifact for `ppl` and (if generated) the synthetic golden model
  for `golden`; `greedy`/`dflash2` default artifacts are absent on this machine. The gate
  reference (`tools/tp2/reference/summary.txt`) was recorded on 2× RTX 5070 Ti without P2P;
  candidate hardware is 2× RTX 5060 Ti with P2P active.

</code_context>

<specifics>
## Specific Ideas

- The user explicitly stated they verified on a 2× RTX 5060 Ti with both P2P disabled and enabled
  at the driver level; the measurements are the three named project reports. Treat those reports
  as the authoritative hardware evidence and cite them in the docs/evidence.
- The user wants the token-equivalence wording as a **timing-only contract verified by the
  5060 Ti runs**, not an "untested hardware gap" statement and not an exhaustive bit-identity
  overclaim.
- The user chose to track the P2P-enabled prefill regression as a known finding without fixing it
  in this phase, and to move the three reports into `docs/reports/`.
- The user wants the canonical contract in `docs/serving/options.md`, concise parity elsewhere,
  concise `--help` with restart/timing-only, and the minimal gate/host evidence that the
  repository actually records (phase verification + moved reports; no new summary doc unless
  convention calls for it).
- The user selected fixing the CMake configure blocker and running existing P2P tests plus
  available gate stages for default, `--no-tp-p2p`, and `NINFER_TP_P2P=off`, explicitly recording
  missing-artifact stages as gaps.

</specifics>

<deferred>
## Deferred Ideas

- Investigate and fix the P2P-enabled prefill regression for Qwen4-35B-A3B, Inkling-2-Mini, and
  Muse-Glimmer-1.5 (direct-peer eager exchange vs pinned-host exchange), and the smaller Qwen4
  decode difference; run exhaustive exact token/logit equivalence checks on fixed deterministic
  workloads under active P2P across all families. These are recorded findings, not Phase 3 work.
- Existing v2/out-of-scope items remain deferred: `--tp-p2p auto|off` value form (CLI-03),
  machine-readable P2P fields in `server_start` JSONL (RPT-02), runtime/mid-service toggling,
  new P2P-off transports/kernels/arithmetic, per-family/per-transport flags, auto-disabling the
  pinned-host mailbox, forcing P2P on when unsupported.
- Missing gate stages that need `_mtpnv`/`_df2nv` artifacts or a synthetic model not available on
  disk remain a verification gap unless an artifact is produced during execution; do not
  download/generate large external artifacts without an explicit task need.

</deferred>

---

*Phase: 3-Documentation, Guards, and Verification Evidence*
*Context gathered: 2026-12-26*
