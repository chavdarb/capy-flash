# Phase 3: Documentation, Guards, and Verification Evidence - Research

**Researched:** 2026-12-26
**Domain:** Brownfield C++20 / CUDA documentation, repository guards, CMake build repair, and host/TP2-gate verification evidence (no external packages)
**Confidence:** HIGH for repository facts, guard requirements, documentation surfaces, and the CMake failure/fix shape; MEDIUM for TP2 gate/reference behavior on this 2× RTX 5060 Ti machine; HIGH for the local environment probe

<user_constraints>
## User Constraints (from CONTEXT.md)

### Locked Decisions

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

### Deferred Ideas (OUT OF SCOPE)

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
</user_constraints>

## Project Constraints (from AGENTS.md)

- **Deliverable-first scope** (`AGENTS.md:13-37`): complete the Phase 3 deliverable — docs, guards, CMake repair, host/gate evidence, honest gap disclosure. Do not turn this into a P2P transport/kernel/arithmetic change or a benchmark campaign. A necessary fix (the CMake configure blocker) is in scope because it blocks VER-02 evidence.
- **Documentation/help consistency** (`AGENTS.md:98-110`): project-owned docs/help do not preserve backward compatibility; one current authority, no parallel `final`/`v2` documents. Update the active guide/authority rather than adding history. Keep documentation clear, concise, and consistent with executable behavior.
- **Verification/evidence** (`AGENTS.md:112-163`): select evidence for the changed behavior and material claims; for documentation, affected links/references and `git diff --check`; for C++/build changes, affected build targets and behavioral tests. State what could not run and its implications. Record target, hardware/toolchain, workload/command, and summarized result needed to interpret a claim. Do not overclaim bit-identity; D-01 is a timing-only/token-equivalence contract verified by the stated 5060 Ti runs, not exhaustive bit-identity.
- **Reporting and completion** (`AGENTS.md:165-198`): report favorable and unfavorable findings in the final reply, including regressions, costs, rejected approaches, failures fixed, unresolved issues, and verification gaps. Never fabricate a gate pass or narrow criteria after seeing unfavorable results. Disclose remaining uncertainty without silently turning it into a new requirement.
- **Local operations** (`AGENTS.md:218-232`): use `cmake --build <build-dir> -j` by default; use Python 3.11+ explicitly (host has 3.12.3); CUDA 13.1, `-DCMAKE_CUDA_ARCHITECTURES=120a`; artifacts selected by explicit path; one full Flash-Next process at a time (64.6 GiB host RAM); install/upgrade dependencies only when needed (none needed here).
- **Git/commit hygiene** (`AGENTS.md:234-237`): create commits only when requested; commit subjects name the area/change; pre-commit hooks format/check ruff, clang-format, typos; AI-assisted commits carry `Co-Authored-By:`. `.planning/config.json` has `commit_docs: false`. Preserve the uncommitted Phase 2 review fixes in the working tree and include them in the regenerated/rebuilt tree (`03-CONTEXT.md` code context); do not touch the unrelated root `a.out`.
- **Repo guards** (`tools/check_docs.py:24-40`, `tools/check_ratchets.py:32-58`): serve flags must be backticked in a serving option-table row (`docs/serving.md` or `docs/serving/*.md`); every `getenv("NINFER_*")` under `src`/`include` must have a backticked literal in `docs/capy-flash/diagnostics.md` or serving docs; `getenv`, `stderr`, `comment_state`, source includes and family includes are per-file ratchets whose counts may only go down. `src/runtime/engine/engine_options.cpp` already has its deliberate `1` allowance in `tools/ratchets/getenv.allow:32`.

## Phase Requirements

| ID | Description | Research Support |
|----|-------------|------------------|
| DOC-01 | User guides (`docs/cli.md`, `docs/serving/options.md`, `docs/capy-flash/diagnostics.md`, `docs/perplexity.md`), maintainer authorities, README if needed, and executable help describe the flag, environment variable, default, precedence, restart requirement, timing-only/token-equivalence contract, and hardware-verification gap. `tools/check_docs.py` and `tools/check_ratchets.py` pass. | Documentation edit map below gives every surface, current state, exact required contract (D-04), parity notes (D-05), concise help wording (D-06), report move/links (D-02/D-03), and guard-compatible literals. Verified current guard pass: `check_docs: 126 flags, 69 variables, 22 recipes documented`; `check_ratchets` exit 0. |
| VER-01 | Host tests cover the option/environment precedence matrix, invalid values, CLI/serve/perplexity option mapping and help text, transport decision tables under disabled P2P, status/log rendering, and a mockable/guarded peer-access path confirming disabled mode does not enable P2P. | Existing eight tests in D-08 already encode the coverage: `test_engine_options.cpp` precedence/env matrix; CLI/serve/perplexity option tests; `test_tp2_eager_transport.cpp` decision table; `test_pretty_logging.cpp` three phrases/tp1 silence/warning; `test_peer_access_policy.cpp` fake-driver matrix incl. zero probe/enable; guarded CUDA test allow→disable→enable. Run them through the repaired CMake/CTest tree; add tests only if the run exposes a concrete gap (D-08). |
| VER-02 | Default automatic behavior remains unchanged; existing tests and `tools/tp2/gate.sh` pass (default and with `--no-tp-p2p` / `NINFER_TP_P2P=off`); any P2P-capable hardware equivalence remains explicitly documented as an unverified gap. | CMake configure failure reproduced and a minimal fix shape verified in a temp configure probe; gate stage/artifact matrix identified; three-invocation gate procedure and artifact-missing gap rules from D-09; D-01 supersedes the older blanket/unverified wording in ROADMAP/REQUIREMENTS — document the timing-only contract verified by 5060 Ti runs, retain only the maintainer 2× RTX 5070 Ti/other-board scope note. |

## Summary

Phase 3 is an evidence-and-consistency phase, not a behavior phase. The shipped Phase 1–2 code already has the P2P policy, status fields, startup phrases, and eight host/guarded tests; the work is to (1) make `docs/serving/options.md` the complete canonical contract and add concise parity/cross-links plus help wording, (2) move the three 2× RTX 5060 Ti measurement reports into `docs/reports/` and reframe the maintainer authority around the shipped policy and known P2P-enabled prefill regression, (3) repair the pre-existing `ninfer_shared` CMake configure blocker, regenerate/rebuild `build/`, run the eight existing P2P tests through CTest, and run the available TP2 gate stages in default, `--no-tp-p2p`, and `NINFER_TP_P2P=off` modes, recording artifact/reference gaps honestly, and (4) keep `tools/check_docs.py` and `tools/check_ratchets.py` green.

The most important planning facts discovered this session: the CMake blocker reproduces at `src/CMakeLists.txt:25`; `LINK_LIBRARY_OVERRIDE` alone configures but produces duplicate `--whole-archive` archive groups and fails at link in a minimal reproduction. A whole-archive list of `$<TARGET_FILE:...>` paths plus the normal archive target link (which supplies transitive external dependencies) configured cleanly on the real tree in a temporary probe and linked correctly in a minimal CMake 3.28.3 reproduction; the full project link remains to be confirmed during execution. `gate.sh`'s default `GATE_TEST_ARTIFACT` is the missing `_df2nv` artifact, and real-artifact tests only skip when `NINFER_TEST_ARTIFACT` is unset/empty, not when its path does not exist — the plan must handle this explicitly. The current machine is 2× RTX 5060 Ti with P2P `OK` in both directions, while the tracked gate reference was recorded on 2× RTX 5070 Ti without P2P, so a reference mismatch must be investigated and recorded (D-09), not silently re-recorded. Finally, D-01 deliberately replaces the older blanket "P2P-capable hardware untested/unverified" wording in ROADMAP/REQUIREMENTS: state the timing-only/token-equivalence contract verified by the 5060 Ti runs and retain only "maintainer 2× RTX 5070 Ti pair lacks P2P and other boards remain unverified."

**Primary recommendation:** Follow the locked decisions literally: use `docs/serving/options.md`'s "Two GPUs" section as the sole full contract, keep every other guide/help concise and linked, move the three reports without editing them, fix the CMake blocker with a one-place whole-archive fix (avoid `LINK_LIBRARY_OVERRIDE` alone), regenerate/rebuild `build/`, then run the eight CTest tests and the available gate stages (`shards`, `ctest` with an explicit artifact strategy, `golden` with generated synthetic model, `ppl` with the available QUASAR artifact) for default, `--no-tp-p2p`, and `NINFER_TP_P2P=off`, explicitly recording greedy/dflash2/missing-artifact and any 5070-Ti-reference mismatch gaps in the GSD phase verification.

## Architectural Responsibility Map

| Capability | Primary Tier | Secondary Tier | Rationale |
|------------|--------------|----------------|-----------|
| Canonical P2P policy contract | User guide (`docs/serving/options.md`) | CLI/perplexity/serving guides cross-links; executable `--help` | D-04 makes the serve option guide's "Two GPUs" section the single full contract; D-05 keeps parity notes short. |
| Maintainer policy/authority rewrite | Maintainer docs (`docs/maintainer/tensor-parallel.md`, `engine-architecture.md`) | `docs/README.md` map; `docs/reports/` | D-05 requires the shipped policy, startup phrases, known findings, and report links to live in the maintainer authority; report convention already lives under `docs/reports/`. |
| Executable help text | Product apps (`apps/cli/options.cpp`, `src/serve/serve_options.cpp`, `apps/perplexity/options.cpp`) | Host option tests | D-06 requires concise flag/env/precedence/restart/timing wording in all three executables; tests assert presence/help listings. |
| Repository documentation/ratchet guards | Python tools (`tools/check_docs.py`, `tools/check_ratchets.py`) | Source env reads/allow list | Guards enforce documented `--no-tp-p2p`/`NINFER_TP_P2P` literals and per-file ratchets; no new getenv/stderr occurrences should be added. |
| Build configuration repair | CMake (`src/CMakeLists.txt`, `cmake/NinferTargets.cmake` if needed) | `build/` Ninja tree / CTest | D-07 makes the minimal whole-archive link-feature fix part of Phase 3 solely to unblock VER-02 verification. |
| Host/guarded test evidence | CTest tree / existing tests in `tests/` | `.planning/.../03-VERIFICATION.md` | Existing eight tests are the VER-01 evidence; D-08 says run them through the repaired tree and do not add test code unless a gap appears. |
| TP2 gate/measurement evidence | `tools/tp2/gate.sh` + available artifacts | `docs/reports/` measurement reports; GSD phase verification | D-09 runs available stages in three modes; D-10 says evidence goes to GSD phase verification and moved reports, not a new permanent summary doc. |

## Standard Stack

### Core
| Component | Version (verified this session) | Purpose | Why Standard |
|-----------|----------------------------------|---------|--------------|
| CMake | `cmake version 3.28.3` `[VERIFIED: session command cmake --version]` | Regenerate/repair `build/`, CTest tree | Repo requires CMake 3.28+ (`docs/maintainer/build-system.md:3`); host has 3.28.3. |
| Ninja | `1.11.1` `[VERIFIED: session command ninja --version]` | Build backend already configured in `build/` | Existing `build/CMakeCache.txt` generator is Ninja. |
| CUDA toolkit | `Cuda compilation tools, release 13.1, V13.1.115` `[VERIFIED: session command nvcc --version]` | Build `.cu`/device code for `sm_120a` | Project toolchain (`AGENTS.md:224`). |
| C++ compiler | `g++ (Ubuntu 13.3.0-6ubuntu2~24.04.2) 13.3.0` `[VERIFIED: session command g++ --version]` | Host C++20 build/tests | Matches existing build/Phase 2 evidence. |
| Python | `Python 3.12.3` `[VERIFIED: session command python3 --version]` | Run `tools/check_docs.py`, `tools/check_ratchets.py` | 3.11+ requirement (`AGENTS.md:223`); guard scripts are stdlib-only. |
| Git | `git version 2.56.1` `[VERIFIED: session command git --version]` | Working tree/report moves/diff checks | Existing repo workflow. |

### Supporting
| Component | Location | Purpose | When to Use |
|-----------|----------|---------|-------------|
| Guard scripts | `tools/check_docs.py`, `tools/check_ratchets.py`, `tools/ratchets/getenv.allow` | Enforce documented flags/env and per-file ratchets | Every documentation/help/source edit; final gate before verification. |
| Existing host/guarded tests | `tests/test_engine_options.cpp`, `test_cli_options.cpp`, `test_perplexity_options.cpp`, `test_serve_options.cpp`, `test_tp2_eager_transport.cpp`, `test_pretty_logging.cpp`, `test_peer_access_policy.cpp`, `tests/ops/test_peer_access_policy_cuda.cpp` | VER-01 coverage | Run via CTest after CMake regeneration/build (D-08). |
| TP2 gate | `tools/tp2/gate.sh`, `tools/tp2/reference/`, `tools/tp2/README.md` | Behavior-preservation stages and evidence | Run available stages in three invocations per D-09. |
| Golden generator | `tools/golden/README.md`, `tools/golden/record.sh`, test binary `ninfer_qwen3_5_text_context_tp2_test` (`write DIR` mode) | Generate synthetic model for gate `golden` stage | After build; `write DIR` creates `DIR/model.ninfer`. |
| Measurement reports | root `P2P_PREFILL_DECODE_COMPARISON.md`, `P2P_TOGGLE_REGRESSION_SUMMARY.md`, `QWEN4_DECODE_INVESTIGATION.md` → `docs/reports/` | Authoritative 2× RTX 5060 Ti evidence | Move/link per D-02; keep content unchanged. |

### Alternatives Considered
| Instead of | Could Use | Tradeoff |
|------------|-----------|----------|
| Full canonical contract in every guide | Repeat the full contract in CLI/perplexity/diagnostics/README | Rejected by D-04/D-05: duplication drifts; use canonical section + concise parity/cross-links. |
| `$<LINK_LIBRARY:WHOLE_ARCHIVE,...>` with `LINK_LIBRARY_OVERRIDE` | Resolve feature conflict via override property | Fails at link in a minimal CMake 3.28.3 reproduction: `liba.a` appears twice inside `--whole-archive` → multiple definition. Do not use alone. |
| `LINK_LIBRARY:WHOLE_ARCHIVE` on target names plus target-file path workaround | One raw target-file whole-archive group + normal archive targets for transitive deps | Configure verified on the real tree; minimal CMake link verified; full project link must be confirmed during execution. |
| `--record` a new gate reference on this board | Re-record `tools/tp2/reference` from 5060 Ti | Forbidden by D-09: investigate/report board/context mismatch; do not silently override tracked reference. |
| New permanent verification summary doc | Add `docs/reports/...verification.md` | D-10: repository convention puts per-change verification in GSD phase verification; do not add a permanent per-change doc. |

**Installation:** No package installation. No external Python/C++ packages are added or upgraded. The Package Legitimacy Gate is not triggered; no `npm`/`pip`/`cargo` additions, and `pytest` is absent from system Python but is not needed for the stdlib guard scripts or C++ tests.

## Package Legitimacy Audit

None — this phase installs or upgrades no packages and adds no external dependencies. The guard scripts use the Python standard library; C++ tests use existing in-repo targets and local CUDA/system libraries.

## Architecture Patterns

### System Architecture Diagram

```text
                    +---------------------------------------------+
                    |  Source-of-truth code facts (Phase 1-2)     |
                    |  engine_options.cpp | startup_log.cpp     |
                    |  allreduce.h/policy | types.h LoadSummary |
                    |  cli/serve/perplexity option parsers       |
                    +---------------------+-----------------------+
                                          |
             +----------------------------+-----------------------------+
             |                                                          |
             v                                                          v
  +---------------------------+                        +--------------------------------+
  | docs/serving/options.md   |                        | Executable --help strings      |
  | "Two GPUs" CANONICAL      |                        | ninfer / ninfer-serve /        |
  | full contract (D-04)      |                        | ninfer-perplexity (D-06)       |
  +-------------+-------------+                        +----------------+---------------+
                | cross-links/parity                                    | presence checks
                v                                                       v
  +-------------------+  +------------------+  +--------------------+  +-------------------+
  | docs/cli.md       |  | docs/perplexity  |  | diagnostics.md     |  | test_*_options    |
  | Two GPUs note     |  | Two GPUs note    |  | NINFER_TP_P2P row  |  | help assertions   |
  +-------------------+  +------------------+  +--------------------+  +-------------------+
                |                 |                     |
                +-----------------+---------------------+
                                  |
                                  v
  +---------------------------+        +-----------------------------------+
  | Maintainer authorities    |        | Moved reports                     |
  | tensor-parallel.md        | <----> | docs/reports/p2p-*.md,            |
  | engine-architecture.md    | links  | qwen4-decode-investigation.md     |
  +-------------+-------------+        +------------------+----------------+
                |                                         |
                v                                         v
  +---------------------------+                  +------------------------+
  | tools/check_docs.py       |                  | docs/README.md map     |
  | tools/check_ratchets.py   |                  | Measurement links      |
  +---------------------------+                  +------------------------+

  Verification flow:
  CMake fix (src/CMakeLists.txt)
      -> regenerate build/ (CMake) -> build targets (Ninja)
      -> CTest: 8 named P2P tests
      -> tools/tp2/gate.sh stages available (shards, ctest?, golden?, ppl?)
         x default | --no-tp-p2p | NINFER_TP_P2P=off
      -> record results + artifact/reference gaps in 03-VERIFICATION.md (no new doc)
```

### Recommended Project Structure

```text
docs/
├── README.md                         # Measurements table: add 3 report links
├── serving/
│   ├── options.md                    # CANONICAL "Two GPUs" full contract (D-04)
│   └── capy-flash.md                 # concise P2P toggle link/note if relevant
├── cli.md                            # option row + concise "Two GPUs" parity
├── perplexity.md                     # concise existing paragraph update
├── capy-flash/
│   └── diagnostics.md                # NINFER_TP_P2P row parity + canonical link
├── maintainer/
│   ├── tensor-parallel.md            # shipped policy, phrases, known finding, report links
│   └── engine-architecture.md        # peer-access sentence update
└── reports/
    ├── p2p-prefill-decode-comparison.md   # moved, content intact (D-02)
    ├── p2p-toggle-regression-summary.md   # moved, content intact
    └── qwen4-decode-investigation.md      # moved, content intact
apps/cli/options.cpp                  # concise help wording (D-06)
apps/perplexity/options.cpp           # concise help wording (D-06)
src/serve/serve_options.cpp           # concise help wording (D-06)
src/CMakeLists.txt                    # minimal WHOLE_ARCHIVE fix (D-07)
```

### Pattern 1: Canonical + parity documentation (D-04/D-05/D-06)

**What:** Put every contract element in one place (`docs/serving/options.md` "Two GPUs"), then make the other user/maintainer surfaces short notes that cross-link to it. Use exact code phrases and literals.

**Required canonical contract checklist** (all from D-04; facts verified in code):

| Element | Exact/source fact |
|---------|-------------------|
| Flag | `--no-tp-p2p` is disable-only; accepted by `ninfer`, `ninfer-serve`, `ninfer-perplexity`; mapped to `EngineOptions::allow_peer_access=false` only at final `tp == 2`; ignored/unrecorded at `tp 1`. `[VERIFIED: apps/cli/options.cpp:187-188,242] [VERIFIED: src/serve/serve_options.cpp:1260-1261,1377] [VERIFIED: apps/perplexity/options.cpp:88-89,110]` |
| Env values | `NINFER_TP_P2P`: unset, empty, or `auto` → automatic; `off` → disabled; else throws `NINFER_TP_P2P must be auto or off, got '<value>'`. `[VERIFIED: src/runtime/engine/engine_options.cpp:53-62]` |
| Default | automatic driver-gated detection (`allow_peer_access` unset; normalization resolves true at tp 2 when no explicit option/env). `[VERIFIED: src/runtime/engine/engine_options.cpp:53-58]` |
| Precedence | explicit `EngineOptions::allow_peer_access` / `--no-tp-p2p` > `NINFER_TP_P2P` > automatic. When explicit is set, env is not read or validated (malformed env skipped). `[VERIFIED: src/runtime/engine/engine_options.cpp:53] [VERIFIED: tests/test_engine_options.cpp:155-190]` |
| No `on`/`force` | No `--tp-p2p` parser; env rejects `on`/`force`/case variants; CLI flag with value rejected. `[VERIFIED: tests/test_cli_options.cpp:210-224] [VERIFIED: src/runtime/engine/engine_options.cpp:53-62]` |
| `tp 1` | accepts and ignores all P2P configuration; env never read/validated; parser does not record flag on options; Engine never applies policy (`execution.tp == 2` guard). `[VERIFIED: src/runtime/engine/engine_options.cpp:53] [VERIFIED: src/runtime/engine/engine.cpp:26-34]` |
| Fixed for Engine lifetime | one startup decision in `initialize_execution`; changing requires restart; peer access is CUDA-context/process-wide with one resident Engine per device pair assumed; sequential unload/reload works because a later allowing Engine re-enables. `[VERIFIED: src/runtime/engine/engine.cpp:26-34] [VERIFIED: include/ninfer/ops/allreduce.h:117-124]` |
| Disable semantics | configured disable never probes capability and never enables P2P; saves current device, synchronizes both devices, disables peer access both directions, treats `PeerAccessNotEnabled` as success and clears sticky error, restores device; failures are non-fatal best-effort warnings. `[VERIFIED: include/ninfer/ops/allreduce.h:107-115] [VERIFIED: src/ops/common/peer_access_policy.h:146-195]` |
| Timing-only/token-equivalence + hardware scope | state timing-only with token-equivalent outputs; verified by 2× RTX 5060 Ti driver-level runs with P2P enabled/disabled across all six models plus controlled Qwen4 greedy A/B/B/A and `NINFER_TP_P2P=off`; retain only maintainer 2× RTX 5070 Ti lacks P2P and other boards remain unverified. `[VERIFIED: .planning/phases/03-documentation-guards-and-verification-evidence/03-CONTEXT.md:24-30]` |
| Three startup phrases | exact strings from `startup_log.cpp`: `"p2p on"`, `"p2p off (disabled by configuration; host-staged copies)"`, `"p2p off (host-staged copies)"`; tp 2 line gated on `load.devices.size() > 1`; warning rendered at `warn` when `peer_access_warning` nonempty. `[VERIFIED: src/product/logging/startup_log.cpp:307-316]` |
| Mapping-failure stderr | enablement mapping/allocation/too-many-peers errors set `peer_access.mapping_failed` / `failure_status` and print stderr: `tensor parallel: peer access between devices %d and %d failed (%s); using the host-staged path (p2p off). Under VFIO, grow the GPUs' BAR1 on the host (see docs/serving.md)`; `peer_access_disabled` remains false; `peer_access_warning` is separate (cleanup failures can still be present). `[VERIFIED: src/ops/common/allreduce.cu:101-110,251-263] [VERIFIED: include/ninfer/types.h:1822-1840]` |
| Active-disable warning behavior | unexpected sync/disable/clear/device-restore failures during configured disable append warnings (`PeerAccessResult::warning`) and render as `tensor parallel | <warning>` at warn level; driver failures never fail startup. `[VERIFIED: include/ninfer/ops/allreduce.h:110-115] [VERIFIED: src/product/logging/startup_log.cpp:313-316]` |
| Single resident Engine assumption | peer access is CUDA-context/process-wide; one resident Engine per device pair assumed; active disable runs at every disabled Engine startup. `[VERIFIED: include/ninfer/ops/allreduce.h:117-121]` |
| Mailbox independence / diagnostics | pinned-host mailbox used with and without P2P; `--no-tp-mailbox` keeps copies; existing `--elastic`, `NINFER_TP_HOST_EXCHANGE`, `NINFER_TP_PEER_OVERLAP`, `NINFER_TP_XIN_KERNEL` keep documented semantics subordinate to effective `peer_access`. `[VERIFIED: docs/serving/options.md:309-315] [VERIFIED: tests/test_tp2_eager_transport.cpp:1-150]` |

**Guidance for wording:** Keep backticked literals (`--no-tp-p2p`, `NINFER_TP_P2P`, the three exact phrases); do not add a blanket "P2P-capable hardware equivalence is untested/unverified" sentence (D-01). The Qwen4 report's older section 6 sentence ("Direct-P2P behavior ... remains unverified until tested on a P2P-capable pair") is part of the dated measurement report and must remain intact per D-02; do not copy it into the guides, where D-01 controls.

### Pattern 2: Documentation edit map (per surface)

| Surface | Current state verified this session | Required change |
|---------|--------------------------------------|-----------------|
| `docs/serving/options.md` | Option row `--no-tp-p2p` at line 77 already has flag/default/precedence/tp1; "Two GPUs" starts line 289 and transport paragraphs 309-315/365-373 describe transports, mailbox, two old phrases, mapping failure `#41`. | Add the complete D-04 contract in the "Two GPUs" section (near transport/startup paragraphs). Update startup phrase paragraph to list all three exact phrases, mapping-failure stderr, active-disable warning behavior, single-resident-Engine assumption, mailbox independence and diagnostic-switch semantics. Keep table row backticked for `check_docs.py`. Optionally link reports/known finding. |
| `docs/cli.md` | Option table lines 200-214 has `--no-tp-mailbox` but no `--no-tp-p2p` row; "Two GPUs" line 295; line 311-315 says direct P2P used when driver grants it, otherwise staged, "slower but equivalent". | Add `--no-tp-p2p` option table row (backticked literal, default auto). Add concise parity note in "Two GPUs": flag/env values/precedence, tp1 no-op, fixed for Engine lifetime/restart, timing-only/token-equivalent, link to `serving/options.md#two-gpus`. |
| `docs/perplexity.md` | Lines 70-74 already describe flag, default, precedence, strict values, tp1 ignore, fixed lifetime; no timing-only/evidence/hardware-scope wording. | Add concise timing-only/token-equivalence contract + 2× RTX 5060 Ti evidence scope + cross-link canonical section; keep paragraph concise (D-05). |
| `docs/capy-flash/diagnostics.md` | `NINFER_TP_P2P` row line 197 already documents values, strict validation, precedence, tp1 ignore, production/timing. | Add concise restart/fixed-lifetime and timing-only phrasing and cross-link canonical section; preserve `NINFER_TP_P2P` literal (check_docs requirement). |
| `docs/serving/capy-flash.md` | Line 256 bullet describes two-GPU P2P use; links to options#two-gpus elsewhere (e.g. line 266). | If relevant, add short toggle note/cross-link (`--no-tp-p2p`/`NINFER_TP_P2P=off`, timing-only, canonical section); do not duplicate full contract. |
| `docs/maintainer/tensor-parallel.md` | Lines 38-46 stale: says `initialize_execution` calls removed `ops::enable_peer_access`; line 388 mentions only `p2p on` / `p2p off (host-staged copies)`; lines 729-730 say "P2P-capable pairs and other boards are untested by the maintainers." | Rewrite stale peer-access paragraph to shipped policy: `ops::apply_peer_access`/`peer_access_policy.h`, `ExecutionContext::peer_access`, active-disable cleanup best-effort semantics, existing transports; update reporting lines to all three phrases + warning; update known limits with D-01 scope note and D-03 known finding + links to the three reports. |
| `docs/maintainer/engine-architecture.md` | Lines 686-689 say Engine "enables peer access when the driver allows it" — implies enable-on-startup wording only. | Update the short sentence to the shipped resolved-policy behavior (default driver-gated; configured disable disables/clears best-effort; mailbox independent). |
| `docs/README.md` | Measurements table lines 28-34 lists PDFs and `agentic-bench.md`; no P2P reports. | Add three rows linking `reports/p2p-prefill-decode-comparison.md`, `reports/p2p-toggle-regression-summary.md`, `reports/qwen4-decode-investigation.md` with short purpose descriptions. |
| `README.md` | Line 90 hardware bullet: "Peer-to-peer is not needed." Known limits section starts line 922. | Add a short parity note (e.g. flag/env can disable P2P when present; link `docs/serving/options.md#two-gpus`); optionally a concise known-limits pointer to the reports/finding per D-03 while keeping detail in maintainer known-limits. |
| `apps/cli/options.cpp` | Lines 100-101 current help: `--no-tp-p2p disables direct peer access at --tp 2 (automatic driver-gated detection otherwise); it takes precedence over NINFER_TP_P2P and is ignored at --tp 1.` | Add concise `NINFER_TP_P2P` values (`auto|off`), fixed for Engine lifetime (restart to change), and disabling changes transport/timing only. Keep line-wrapped string style. |
| `src/serve/serve_options.cpp` | Lines 476-478 same help wording in option list; line 212 synopsis already lists `--no-tp-p2p`. | Same concise addition; preserve the `  --no-tp-p2p` line syntax required by `test_serve_options.cpp:55-80`. |
| `apps/perplexity/options.cpp` | Lines 41-42 same concise help wording; synopsis line 35 lists flag. | Same concise addition. |

### Pattern 3: Minimal CMake whole-archive repair

**What goes wrong:** On this host (CMake 3.28.3, Ninja), a fresh configure fails at `src/CMakeLists.txt:25`:

```text
CMake Error at src/CMakeLists.txt:25 (add_library):
  Impossible to link target 'ninfer_shared' because the link item
  'ninfer_text', specified without any feature or 'DEFAULT' feature, has
  already occurred with the feature 'WHOLE_ARCHIVE', which is not allowed.
```

**Why:** `ninfer_static_libraries(${PROJECT_SOURCE_DIR} archives)` returns every static archive under `src/` and `third_party/`; `target_link_libraries(ninfer_shared PRIVATE "$<LINK_LIBRARY:WHOLE_ARCHIVE,${whole}>")` (`src/CMakeLists.txt:20-33`) conflicts with each archive's transitive default link feature through the static archives' `INTERFACE_LINK_LIBRARIES`. `[VERIFIED: src/CMakeLists.txt:20-33] [VERIFIED: temporary CMake configure probe]`

**Fix shape that was verified (configure + minimal link):** Build one whole-archive list from raw target file paths (`$<TARGET_FILE:lib>`) so it has no transitive expansion, and keep the normal `${archives}` link to supply external/transitive dependencies (all objects are already loaded by the whole group, so the default archive pass extracts nothing extra):

```cmake
  ninfer_static_libraries(${PROJECT_SOURCE_DIR} archives)
  set(whole_files "")
  foreach(lib IN LISTS archives)
    list(APPEND whole_files "$<TARGET_FILE:${lib}>")
  endforeach()
  list(JOIN whole_files "," whole)
  # A shared library needs a source of its own; all of its code comes from the archives.
  file(CONFIGURE OUTPUT ninfer_shared.cpp CONTENT "// Code from the archives linked whole.\n")
  add_library(ninfer_shared SHARED ${CMAKE_CURRENT_BINARY_DIR}/ninfer_shared.cpp)
  target_link_libraries(ninfer_shared
    PRIVATE "$<LINK_LIBRARY:WHOLE_ARCHIVE,${whole}>" ${archives}
    # Engine headers expose the CUDA runtime API, which tests and benchmarks call directly.
    INTERFACE CUDA::cudart)
```

**Evidence:** In a temporary copy of the repository, this exact change configured successfully (`EXIT=0`, `-- Configuring done (2.2s)`) and generated one `--push-state,--whole-archive` group with each archive once, followed by the normal archive closure providing CUDA/FFmpeg/curl/system dependencies. `[VERIFIED: temporary CMake configure probe /tmp/opencode/capy-cmake-probe-src, build2]` In a minimal CMake 3.28.3 project with interdependent static libs `a`/`b`, the same pattern linked `libshared.so` successfully (`build=0`), while `LINK_LIBRARY_OVERRIDE "WHOLE_ARCHIVE,..."` configured but failed at link with `multiple definition of 'fa()'` because it emitted `liba.a` twice inside `--whole-archive`. `[VERIFIED: temporary CMake link probe /tmp/opencode/cmake-link-test]` The full project build/link is not run in this research session; execution must verify it (`cmake --build build -j`).

**Constraint:** Keep `NINFER_ARCHIVES "${archives}"` and `NINFER_DEVICE_CODE ON` (`src/CMakeLists.txt:31-33`) so `ninfer_link_engine`/`ninfer_check_engine_links` still replace engine archives with `ninfer_shared` and keep one device-code copy (`cmake/NinferTargets.cmake:68-153`, `docs/maintainer/build-system.md:121-153`). Do not create a second build directory unless necessary; D-07 says regenerate the existing `build/` tree.

### Pattern 4: Verification evidence workflow

**Step 1 — Repair/regenerate/build:**
- Apply minimal CMake fix; run configure against existing `build/` (`cmake -S . -B build` preserves `build/CMakeCache.txt`: Ninja, Release, `BUILD_TESTING=ON`, `NINFER_BUILD_APPS=ON`, `NINFER_BUILD_BENCHMARKS=ON`). `[VERIFIED: session build/CMakeCache.txt]`
- Build (`cmake --build build -j`; AGENTS default). Current tree has 439 CTest entries and only the 8 Phase 2 test executables built (`build/apps/{ninfer,ninfer-serve,ninfer-perplexity}` exist; `build/tests/ninfer_qwen3_5_text_context_tp2_test` and `build/apps/ninfer-tp1-golden` do not exist yet). `[VERIFIED: session commands ctest --test-dir build -N; find build/tests]`
- Build at least the eight named tests plus `ninfer_qwen3_5_text_context_tp2_test` and `ninfer-tp1-golden` before gate stages; full build is required for gate `ctest` stage. `[VERIFIED: tests/models/qwen3_5/tests.cmake:292-301] [VERIFIED: apps/CMakeLists.txt:11-12]`

**Step 2 — Host/guarded CTest evidence (D-08):** Run the eight named tests through CTest, default environment; optionally repeat with `NINFER_TP_P2P=off` for the env path. The guarded CUDA test will run (not skip) on this machine because `nvidia-smi topo -p2p r` reports `OK` in both directions. `[VERIFIED: session nvidia-smi topo -p2p r; tests/ops/test_peer_access_policy_cuda.cpp:29-90]` Note the CUDA test ends with a cleanup `apply_peer_access(ec, false)` (`...cuda.cpp:79-82`); that is process-local and does not disable the driver capability for later gate processes.

**Step 3 — TP2 gate three invocations (D-09):** Generate synthetic golden model via `./build/tests/ninfer_qwen3_5_text_context_tp2_test write <dir>` (creates `<dir>/model.ninfer`; `tools/golden/README.md:20-27`, `tests/models/qwen3_5/test_text_context_tp2.cpp:1043-1050`). Run available stages (likely `shards,golden,ppl`; see artifact pitfalls for `ctest` and `greedy`/`dflash2`) in:
1. default;
2. `GATE_EXTRA_FLAGS="--no-tp-p2p"`;
3. `NINFER_TP_P2P=off` environment.
Use `GATE_ARTIFACT=/data/work/capy-swap/models/27b/qwen3_8_27b_quasar_nvfp4.ninfer` and `GATE_CORPUS=eval/corpora/perplexity-1m/manifest.json` (both exist), `GATE_GOLDEN_MODEL=<dir>/model.ninfer`, `--out <phase evidence dir/build-gate-dir>`, `<build-dir> = build`, `<reference-dir> = tools/tp2/reference`. `gate.sh` defaults stages to `shards,ctest,golden,ppl,greedy,dflash2`; `GATE_EXTRA_FLAGS` is appended only to golden/ppl/greedy/dflash2 (`tools/tp2/gate.sh:29-30,57,128,143-144,218-220`). `NINFER_TP_P2P=off` in the environment reaches all child processes (including ctest). Verify output `summary.txt` per invocation; do not silently use `--record`.

**Step 4 — Record:** Capture commands, hardware (2× RTX 5060 Ti 16 GB, driver 615.71.09, CUDA 13.1.115, P2P OK), stage verdicts, artifact-derived skips/gaps, and any 5070 Ti-reference mismatch in the GSD phase verification artifact/summary. No new permanent verification doc (D-10).

### Anti-Patterns to Avoid

- **Repeating the whole contract in every guide:** violates D-04/D-05; canonical section + cross-links only.
- **Using `LINK_LIBRARY_OVERRIDE` alone for CMake:** configures then fails link with duplicate whole-archive members (verified reproduction). Also do not abandon whole-archive linking; that would leave `ninfer_shared` exporting nothing.
- **Silently overwriting `tools/tp2/reference` with `--record` on the 5060 Ti machine:** D-09 requires recording hardware/context and investigating mismatch; `tools/tp2/README.md:82` says another board has other texts and must record its own reference rather than compare against this one — this is an investigation/evidence gap, not permission to rewrite the tracked reference.
- **Treating missing gate artifacts as passes:** record `greedy`/`dflash2` (missing `_mtpnv`/`_df2nv`) and any missing synthetic golden model as explicit artifact-missing gaps (D-09).
- **Copying the Qwen4 report's old "direct-P2P unverified" section-6 sentence into the guides:** D-01 controls; keep report content unchanged per D-02 and state the timing-only contract + maintainer-pair/other-board scope in docs.
- **Adding new source `getenv`/`stderr`/dated comments while editing help/docs:** ratchets fail or counts conflict; only edit prose/help strings and leave `getenv.allow` entry intact.
- **Committing planning docs or unrelated `a.out`:** `commit_docs: false`; AGENTS commits only on request; root reports move to `docs/reports/` while `a.out` is unrelated.

## Don't Hand-Roll

| Problem | Don't Build | Use Instead | Why |
|---------|-------------|-------------|-----|
| Documentation/flag/env guard | A new documentation lint script | `tools/check_docs.py`, `tools/check_ratchets.py` | Existing pre-commit guards already encode serve flags, env literals, recipes and ratchets; D-10 requires them passing. |
| CMake whole-archive linking | A custom archive-merging step or removing whole-archive | Minimal `$<LINK_LIBRARY:WHOLE_ARCHIVE,...>` target-file list plus `${archives}` normal link in `src/CMakeLists.txt` | Preserves one device-code copy and existing `ninfer_link_engine`/`ninfer_check_engine_links` contracts; verified configure shape. |
| TP2 gate | A new ad-hoc verification script/report | `tools/tp2/gate.sh` with `GATE_*`/`GATE_EXTRA_FLAGS`/env | D-09 fixes the gate and three invocation modes; gate emits stage verdicts and `summary.txt`. |
| Measurement report summarization | Rewriting/editing the moved reports or adding another summary doc | Move files unchanged; link from `docs/README.md` and maintainer authority; summarize evidence in GSD verification | D-02 keeps report content/scope intact; D-10 says no new permanent per-change summary doc. |
| Synthetic golden model | Hand-crafting an artifact | `ninfer_qwen3_5_text_context_tp2_test write <dir>` | Existing deterministic generator (`tools/golden/README.md`). |
| P2P option/env validation | Re-documenting or changing behavior in docs/help | Cite existing `engine_options.cpp`, policy header, and tests; docs describe shipped facts only | Phase 3 delivers no behavior change; D-06 says update help wording only. |

**Key insight:** This phase's complexity is evidence integrity and consistency, not code: one canonical contract, unchanged measurement reports, one minimal build fix, and explicit recording of what the gate could and could not verify.

## Runtime State Inventory

Not applicable — this is a documentation, guard, CMake-repair, and verification-evidence phase. No runtime identifiers, data stores, services, OS registrations, secrets/env keys, or installed packages are renamed or migrated. Only tracked documentation files move from the repository root into `docs/reports/` (D-02); no runtime system caches the old root path.

## Common Pitfalls

### Pitfall 1: CMake feature override duplicates whole-archive archives
**What goes wrong:** Using `LINK_LIBRARY_OVERRIDE "WHOLE_ARCHIVE,..."` resolves the configure error but CMake emits each archive multiple times inside `--whole-archive` groups, causing `multiple definition` at link. The earlier configure failure is pre-existing, not caused by Phase 2 source files, and `build/` currently has only 8 test executables built despite 439 registered CTest entries.
**Why it happens:** All archives have transitive `INTERFACE_LINK_LIBRARIES`; the feature override makes transitive occurrences whole-archive too.
**How to avoid:** Use the target-file whole-archive list plus normal `${archives}` link (Pattern 3); verify configure and `cmake --build build -j`; preserve `NINFER_ARCHIVES`/`NINFER_DEVICE_CODE`.
**Warning signs:** Linker multiple-definition errors, or a link line with repeated archive paths inside one `--whole-archive` region; `cmake --build` failing before any test runs.

### Pitfall 2: Gate reference/hardware mismatch (5070 Ti reference vs 5060 Ti candidate)
**What goes wrong:** `tools/tp2/reference/summary.txt` and stage data were recorded on two RTX 5070 Ti without P2P (`tools/tp2/README.md:68-82`); this machine is 2× RTX 5060 Ti with driver-level P2P `OK`. `tools/tp2/README.md:82` says "Another board has other texts: record its own reference (`--record`) rather than comparing against this one." Default gate comparison may therefore FAIL on `golden`/`ppl` texts/values or `ctest`/gate timing, even with unchanged behavior.
**Why it happens:** Per-GPU tuning/schedules and board-dependent text/timing; also active P2P vs reference's no-P2P context.
**How to avoid:** Record hardware/context in evidence; run all three invocations; compare default vs `--no-tp-p2p` vs `NINFER_TP_P2P=off`; investigate whether a mismatch is confined to board/reference differences; do not silently override the tracked reference. Report mismatches as gaps per D-09/AGENTS.
**Warning signs:** Consistent differences in reference-text/golden/ppl across all three invocations but stable default-vs-disabled outputs; different timings/ms-per-round.

### Pitfall 3: Missing gate artifacts and non-skipping missing paths
**What goes wrong:** Default `GATE_ARTIFACT` is `$HOME/ninfer-artifacts/qwen3_8_27b_quasar_nvfp4_mtpnv.ninfer` (`gate.sh:37`) and default `GATE_DF2_ARTIFACT`/`GATE_TEST_ARTIFACT` is `_df2nv` (`gate.sh:39-40`); both are absent on this machine (`$HOME/ninfer-artifacts` does not exist). Real-artifact tests only skip if `NINFER_TEST_ARTIFACT` is null/empty, not if the path is nonexistent (`tests/models/qwen3_5/test_text_context_tp2.cpp:993-998`), so gate's `ctest` stage with default `TEST_ARTIFACT` can fail opening the artifact.
**Why it happens:** Gate expects the full artifact set; this machine has `/data/work/capy-swap/models/27b/qwen3_8_27b_quasar_nvfp4.ninfer` (17.4 GB) and `eval/corpora/perplexity-1m/manifest.json`, but no `_mtpnv`/`_df2nv` artifacts and no synthetic golden at default path.
**How to avoid:** Generate the synthetic golden model into an explicit `GATE_GOLDEN_MODEL`; use `GATE_ARTIFACT`/`GATE_CORPUS` overrides; for `ctest`, set `GATE_TEST_ARTIFACT` to an available artifact if compatible and/or use `GATE_CTEST_EXCLUDE` for tests whose required component/artifact is absent, recording remaining tests as artifact-missing gaps; omit `greedy`/`dflash2` from stages and record them as artifact-missing gaps (never pass). `[VERIFIED: tools/tp2/gate.sh:36-42,50-57] [VERIFIED: session file existence probes]`
**Warning signs:** `ctest` failures mentioning `Reader`/missing file or `missing component dflash2`; `greedy`/`dflash2` server dying with missing artifact.

### Pitfall 4: D-01 vs older ROADMAP/REQUIREMENTS/PROJECT wording
**What goes wrong:** ROADMAP SC5 and VER-02 still say "Any P2P-capable hardware equivalence remains explicitly documented as an unverified gap rather than claimed", and `PROJECT.md:41` says full-model direct-P2P equivalence on maintainer hardware remains an explicit unverified gap. If the plan copies that blanket statement into docs, it contradicts D-01 and the 2× RTX 5060 Ti evidence. Conversely, if it overclaims exhaustive bit-identity, AGENTS evidence rules are violated.
**Why it happens:** Context was gathered after roadmap wording; D-01 deliberately replaces the blanket claim with a timing-only/token-equivalence contract verified by 5060 Ti active/inactive-P2P runs plus controlled Qwen4 greedy A/B/B/A and env-off runs, while retaining only "maintainer 2× RTX 5070 Ti pair lacks P2P and other boards remain unverified."
**How to avoid:** Follow D-01 verbatim in docs; cite the three reports; do not copy the dated Qwen4 report's older "direct-P2P remains unverified" section-6 sentence into guides; leave report content intact per D-02. Note in phase evidence the precedence of CONTEXT over older roadmap wording.
**Warning signs:** Docs saying "P2P-capable hardware untested by maintainers" or "bit-identical/fully verified equivalence".

### Pitfall 5: Guard failures from editing docs/help
**What goes wrong:** `check_docs.py` fails if `--no-tp-p2p` is removed from serving option-table rows or `NINFER_TP_P2P` backticked literal is dropped from diagnostics/serving docs; `check_ratchets.py` fails if source edits add `getenv`/`stderr`/dated comments or change getenv counts; `test_serve_options` fails if help option lines are reformatted away from `  --flag` syntax; typos/ruff/clang-format pre-commit hooks may flag new prose/code.
**Why it happens:** Guards are line/regex based (`tools/check_docs.py:24-40`, `tools/check_ratchets.py:32-58`), and `test_serve_options.cpp:55-80` parses `"  --"` help lines.
**How to avoid:** Keep backticked literals and table rows; keep help entries as `"  --no-tp-p2p\n"` followed by description lines; do not add source comments with dates/versions; do not touch env/allow lists; run `python3 tools/check_docs.py`, `python3 tools/check_ratchets.py`, `git diff --check`, and relevant host tests after edits. Current guards pass: `check_docs: 126 flags, 69 variables, 22 recipes documented`; ratchets exit 0.
**Warning signs:** Guard output naming missing flags/env; help test "serve help has no entry for --no-tp-p2p"; ratchet count mismatch.

### Pitfall 6: Build time/parallelism and GPU state during gate
**What goes wrong:** `build/` is 1.9 GB with 800 object files but only 8 test executables; a full build for gate `ctest` may compile many CUDA/test targets and take a long time; running gate while another GPU process exists makes `gate.sh` serve stages fail (`gpu_busy` check at `gate.sh:85,183`); one Flash-Next process pins 64.6 GiB host RAM (`AGENTS.md:228-229`); the guarded CUDA test and gate stages touch process-global P2P state, so avoid concurrent GPU jobs.
**Why it happens:** Gate `ctest` stage runs all registered tests (excluding attention tests by default), and `gate.sh` checks idle GPUs before serve stages.
**How to avoid:** Run with idle GPUs; use `cmake --build build -j` with reasonable parallelism (avoid resource-pressure failures); build the eight P2P tests and synthetic golden/runner first, then full build before gate ctest; run gate stages sequentially; use explicit `--out` dirs; note `GATE_JOBS` for build stage if used. `[VERIFIED: session build state; tools/tp2/gate.sh:26,85,93-99,181-194]`
**Warning signs:** `GPU not empty` gate message; out-of-memory builds; test timeouts (gate ctest has `--timeout 900`).

### Pitfall 7: Accidental gate/reference/evidence mutation
**What goes wrong:** Using `gate.sh --record` with available artifacts overwrites `tools/tp2/reference`; editing moved reports to fix wording violates D-02; creating a new permanent verification summary doc violates D-10; touching root `a.out` or reverting uncommitted Phase 2 fixes corrupts the working tree.
**How to avoid:** Never pass `--record`; move reports unchanged via file move; record evidence in plan/phase verification; leave `a.out` untouched; preserve working-tree Phase 2 review fixes and include them in regenerated build (`git status` shows modified include/src/tests files).
**Warning signs:** `git diff` under `tools/tp2/reference/` or moved reports; new docs/reports verification summary; `git status` missing Phase 2 modifications.

### Pitfall 8: Gate exact-output contract scope in `ppl`/golden
**What goes wrong:** `ppl` gate compares every printed digit against the 5070 Ti reference; if the 5060 Ti produces different rounding/table on unchanged behavior, a naive FAIL may be reported as regression. Also `GATE_PPL_PAIRED=1` only applies to intentional bit changes (not this phase); do not enable it to mask a mismatch.
**How to avoid:** Run default/disabled/env-off invocations and compare; if table differs identically across all three, investigate board/reference mismatch per D-09; record result honestly; do not use paired mode or re-record without understanding.
**Warning signs:** ppl table mismatch with identical values across modes; reference summary hardware line shows 2× RTX 5070 Ti.

## Code Examples

### Exact startup-log contract (docs must quote these phrases verbatim)

```cpp
// Source: src/product/logging/startup_log.cpp:307-316
const char* mode =
    load.peer_access
        ? "p2p on"
        : load.peer_access_disabled
              ? "p2p off (disabled by configuration; host-staged copies)"
              : "p2p off (host-staged copies)";
impl_->logger->info("tensor parallel | {}", mode);
if (!load.peer_access_warning.empty()) {
    impl_->logger->warn("tensor parallel | {}", load.peer_access_warning);
}
```

### Environment parsing / precedence to document

```cpp
// Source: src/runtime/engine/engine_options.cpp:53-62
if (options.tp == 2 && !options.allow_peer_access.has_value()) {
    const char* env = std::getenv("NINFER_TP_P2P");
    if (env == nullptr || *env == '\0' || std::string_view(env) == "auto") {
        options.allow_peer_access = true;
    } else if (std::string_view(env) == "off") {
        options.allow_peer_access = false;
    } else {
        throw std::invalid_argument("NINFER_TP_P2P must be auto or off, got '" +
                                    std::string(env) + "'");
    }
}
```

### Active-disable + single-Engine contract to document

```text
// Source: include/ninfer/ops/allreduce.h:107-124
* false: configured disable. Never probes capability and never enables peer access. Saves the
         current device, synchronizes both devices, then disables peer access in both
         directions. PeerAccessNotEnabled is success with its sticky error cleared.
...
Peer access is CUDA-context/process-wide, so one resident Engine per device pair is assumed:
active disable runs at every disabled Engine startup, and sequential unload/reload works
because a later allowing Engine re-enables.
Sets ec.peer_access to the effective result (true only when direct P2P is active).
```

### Help text shapes (concise addition; verify line width/wrapping)

```cpp
// apps/cli/options.cpp:100-101 (current baseline)
"--no-tp-p2p disables direct peer access at --tp 2 (automatic driver-gated detection "
"otherwise); it takes precedence over NINFER_TP_P2P and is ignored at --tp 1.\n"
// Add concisely: NINFER_TP_P2P values auto/off; fixed for the Engine lifetime (restart to
// change); disabling changes transport/timing only.
```

```cpp
// src/serve/serve_options.cpp:476-478 (current baseline; keep "  --no-tp-p2p\n" line)
"  --no-tp-p2p\n"
"    Disable direct peer access at --tp 2 (automatic driver-gated detection "
"otherwise); it takes precedence over NINFER_TP_P2P and is ignored at --tp 1.\n"
```

```cpp
// apps/perplexity/options.cpp:41-42 (current baseline)
"--no-tp-p2p disables direct peer access at --tp 2 (automatic driver-gated detection "
"otherwise); it takes precedence over NINFER_TP_P2P and is ignored at --tp 1.\n"
```

### Guard and verification commands

```bash
# Documentation/ratchet guards (must pass after edits)
python3 tools/check_docs.py
python3 tools/check_ratchets.py
git diff --check

# Regenerate/rebuild after CMake fix (existing build/ tree)
cmake -S . -B build
cmake --build build -j

# Eight P2P host/guarded tests via CTest (D-08)
ctest --test-dir build --output-on-failure -R '^(ninfer_engine_options_test|ninfer_cli_options_test|ninfer_perplexity_options_test|ninfer_serve_options_test|ninfer_tp2_eager_transport_test|ninfer_pretty_logging_test|ninfer_peer_access_policy_test|ninfer_peer_access_policy_cuda_test)$'

# Synthetic golden model (after building the test target)
./build/tests/ninfer_qwen3_5_text_context_tp2_test write /tmp/opencode/golden-sync/synthetic

# Gate template; repeat for default / --no-tp-p2p / NINFER_TP_P2P=off
GATE_ARTIFACT=/data/work/capy-swap/models/27b/qwen3_8_27b_quasar_nvfp4.ninfer \
GATE_CORPUS=eval/corpora/perplexity-1m/manifest.json \
GATE_GOLDEN_MODEL=/tmp/opencode/golden-sync/synthetic/model.ninfer \
tools/tp2/gate.sh --stages shards,golden,ppl --out build/gate/<run> build tools/tp2/reference
# second: add GATE_EXTRA_FLAGS="--no-tp-p2p"; third: prefix NINFER_TP_P2P=off
# ctest stage: only after full build; resolve missing _df2nv test artifact via
# GATE_TEST_ARTIFACT + GATE_CTEST_EXCLUDE and record remaining artifact gaps.
```

### Recorded findings wording (D-03; cite reports, do not edit them)

- P2P-enabled prefill regression: Qwen4-35B-A3B ~9–10 %, Inkling-2-Mini ~13 %, Muse-Glimmer ~34–35 % lower prompt throughput with P2P enabled than with `--no-tp-p2p`; Qwen4 also shows a smaller decode difference while other families' decode is unchanged. `[VERIFIED: P2P_PREFILL_DECODE_COMPARISON.md:20-38,64-73] [VERIFIED: P2P_TOGGLE_REGRESSION_SUMMARY.md:94-150]`
- Qwen4 investigation: no code bug / no `--no-tp-p2p`-induced throughput regression established; controlled greedy A/B/B/A + `NINFER_TP_P2P=off` runs produced exactly identical outputs (same response SHA); original difference explained by non-deterministic sampling/no seed; first-run warm-up outlier; prefill control difference +0.5 % within variation. `[VERIFIED: QWEN4_DECODE_INVESTIGATION.md:10-32,108-141,170-225]`

## State of the Art

| Old Approach | Current Approach | When Changed | Impact |
|--------------|------------------|--------------|--------|
| P2P enabled only, with no runtime disable control; `ops::enable_peer_access` called from Programs | One Engine-startup policy decision (`ops::apply_peer_access` / `peer_access_policy.h`), `ExecutionContext::peer_access`, active configured disable, three startup phrases | Phase 1–2 (shipped) | Docs/help must describe shipped policy, not old `enable_peer_access` wording. |
| Root `P2P_*.md`/`QWEN4_*.md` measurement reports untracked | Reports moved into `docs/reports/` and linked | Phase 3 (D-02) | Permanent measurement reports become discoverable and tracked. |
| `$<LINK_LIBRARY:WHOLE_ARCHIVE,${whole}>` with target names conflicts at configure | Minimal target-file whole-archive list + normal archive closure | Phase 3 (D-07) | Unblocks configure/build/CTest and gate evidence. |
| Blanket "P2P-capable hardware untested/unverified" claim | Timing-only/token-equivalence contract verified by 2× RTX 5060 Ti runs; maintainer 2× RTX 5070 Ti/other-board scope note | Phase 3 (D-01) | Honest, evidence-backed documentation without overclaiming bit-identity. |

**Deprecated/outdated:**
- `ops::enable_peer_access` wording in `docs/maintainer/tensor-parallel.md:38-46`: removed in Phase 2; rewrite.
- `p2p off (host-staged copies)`-only startup-phrase lists in `docs/serving/options.md:367-368` and `docs/maintainer/tensor-parallel.md:388`: must include the configured-disable phrase.
- Blanket P2P-capable hardware untested wording in `docs/maintainer/tensor-parallel.md:729-730`: replace with D-01 scope.
- `LINK_LIBRARY_OVERRIDE` alone as a CMake fix: verified to fail linking with duplicate `--whole-archive` entries.

## Assumptions Log

| # | Claim | Section | Risk if Wrong |
|---|-------|---------|---------------|
| A1 | The full project link will succeed with the target-file whole-archive + normal archive closure fix; only configure and a minimal CMake link were verified this session | Architecture Patterns / Pitfall 1 | Full build may expose another CMake/link issue; execution must verify and adjust minimally without abandoning whole-archive/device-code contract. |
| A2 | `/data/work/capy-swap/models/27b/qwen3_8_27b_quasar_nvfp4.ninfer` contains enough components for most real-artifact CTest entries; component-specific tests may need exclusion because the available artifact is not the `_mtpnv`/`_df2nv` variant | Verification workflow / Pitfall 3 | `ctest` stage could fail with missing component; exclude/report those as artifact gaps rather than claiming pass. |
| A3 | `golden`/`ppl` comparisons may match or mismatch the 2× RTX 5070 Ti reference on 2× RTX 5060 Ti; exact outcome is unmeasured until execution | Pitfall 2/8 | If mismatch occurs, record hardware/context and investigate; do not claim pass or re-record silently. |
| A4 | Existing moved report text will pass the repository's `typos` pre-commit hook without changes; only the move/link is performed | Document edit map | If typos flags a word, do not edit report content per D-02; resolve via typo configuration only if necessary/approved. |

**No other `[ASSUMED]` claims:** all code/guard/path/version facts above were read or probed this session. `pytest` is absent (session check), but no Python test suite is needed for D-08/D-09; if the plan adds Python checks, verify interpreter/dependencies first.

## Open Questions (RESOLVED)

1. **Which exact gate `ctest` artifact strategy should execution use? — RESOLVED**
   - **RESOLVED:** Per D-09 and 03-03 task 3, after the full build run the gate `ctest` stage with `GATE_TEST_ARTIFACT=/data/work/capy-swap/models/27b/qwen3_8_27b_quasar_nvfp4.ninfer`, inspect `ctest.log`, and re-run only with `GATE_CTEST_EXCLUDE` naming tests that fail solely because the available artifact lacks `_mtpnv`/`_df2nv` components; record the excluded set and remaining artifact gap, or record the `ctest`-stage result/gap honestly if the stage cannot run cleanly. Never report an excluded or missing-artifact test as a pass.
   - What we know: gate sets `NINFER_TEST_ARTIFACT=$TEST_ARTIFACT` by default to missing `_df2nv`; tests skip only on unset/empty, not missing file; available artifact is `qwen3_8_27b_quasar_nvfp4.ninfer`.
   - What's unclear: whether the available artifact includes MTP/DFlash2 components and which real tests then pass/skip/fail.
   - Recommendation: after full build, attempt `ctest` stage with `GATE_TEST_ARTIFACT=/data/work/capy-swap/models/27b/qwen3_8_27b_quasar_nvfp4.ninfer`; exclude only tests whose required component/artifact is absent using `GATE_CTEST_EXCLUDE`; record excluded/absent-artifact tests as explicit gaps. If the stage cannot run cleanly, record `ctest`-stage artifact gap and rely on D-08 host/guarded CTest evidence plus gate `shards`/`golden`/`ppl`.

2. **How will the 5060 Ti behave against the tracked 5070 Ti gate reference? — RESOLVED**
   - **RESOLVED:** Per D-09 and 03-03 task 3, run the three invocations, compare default against the disabled/env-off arms, and if the 5060 Ti result differs from the tracked 2× RTX 5070 Ti reference, record hardware/context and investigate/record the mismatch rather than overriding or re-recording it; `tools/tp2/reference` stays unchanged and `--record` is never used.
   - What we know: reference recorded on 2× RTX 5070 Ti without P2P; `tools/tp2/README.md:82` says another board has other texts and should record its own reference.
   - What's unclear: whether golden ids, ppl tables, or greedy texts match on 2× RTX 5060 Ti with active/disabled P2P.
   - Recommendation: run the three D-09 invocations; compare default vs disabled/env-off; if mismatch is stable and board-related, record hardware/context and gap per D-09 without modifying `tools/tp2/reference` or silently recording a replacement.

3. **Does running the eight existing tests expose a coverage gap requiring new test code? — RESOLVED**
   - **RESOLVED:** Per D-08 and 03-03 task 2, run the eight existing tests first; add no new test code unless the run fails or exposes a concrete coverage gap, and if it does, add only the minimal matching test update with recorded evidence.
   - What we know: existing tests cover the D-08/VER-01 matrix and help presence; D-08 says add no new test code unless a concrete gap is exposed.
   - What's unclear: none observed in source read; runtime result pending.
   - Recommendation: run first; only if a test fails or a required behavior is unasserted due to the new help wording, make the minimal matching update/add test with evidence.

*(All three questions are resolved to execution-time evidence handling rules; all decisions D-01–D-10 are locked.)*

## Environment Availability

| Dependency | Required By | Available | Version | Fallback |
|------------|------------|-----------|---------|----------|
| CMake | Regenerate build/CTest | ✓ | 3.28.3 | — (configure fails until fix; Pattern 3) |
| Ninja | Build backend | ✓ | 1.11.1 | — |
| nvcc/CUDA toolkit | C++/CUDA build and guarded tests | ✓ | 13.1.115 (`sm_120a`) | — |
| g++ | Host build/tests | ✓ | 13.3.0 | — |
| Python 3 | Guard scripts | ✓ | 3.12.3 | — (stdlib only) |
| pytest | Not needed by this phase's D-08/D-09 | ✗ | — | No Python test run required; do not add dependency |
| 2× CUDA GPUs | guarded CUDA test, gate, CTest GPU tests | ✓ | 2× NVIDIA GeForce RTX 5060 Ti 16 GB, driver 615.71.09 | — |
| Driver P2P capability | guarded CUDA test active path, gate default arm | ✓ | `nvidia-smi topo -p2p r`: `OK` both directions | Test skips 77 if unavailable; here active |
| Available 27B artifact | gate `ppl`/`golden`/possibly ctest | ✓ | `/data/work/capy-swap/models/27b/qwen3_8_27b_quasar_nvfp4.ninfer` (17.4 GB) | — |
| Perplexity corpus | gate `ppl` | ✓ | `eval/corpora/perplexity-1m/manifest.json` | — |
| `_mtpnv` artifact | gate `greedy` | ✗ | default `$HOME/ninfer-artifacts/..._mtpnv.ninfer` absent | Record `greedy` as artifact-missing gap (D-09) |
| `_df2nv` artifact | gate `dflash2` / default `TEST_ARTIFACT` | ✗ | default `$HOME/ninfer-artifacts/..._df2nv.ninfer` absent | Record `dflash2` gap; handle ctest as Open Question 1 |
| Synthetic golden model | gate `golden` | ✗ (generatable) | not present; generate via `ninfer_qwen3_5_text_context_tp2_test write <dir>` | Generate after build; record gap if generation not feasible |
| `build/` test binaries | gate `ctest`, D-08 | partial | 439 CTest entries registered; 8 test executables + 3 app binaries built; golden/test-helpers absent | Full/targeted `cmake --build build -j` after CMake fix |
| Disk/RAM | Build/gate | ✓ | `/data` 221 G free; `/tmp` separate; host 62 GiB RAM (58 GiB available) | Run one full Flash-Next process at a time; gate uses 27B |

**Missing dependencies with no fallback (blocking unless resolved):**
- None absolute: CMake configure is blocked until Pattern 3 fix; `_mtpnv`/`_df2nv` are recorded verification gaps, not blockers to the available stages.

**Missing dependencies with fallback:**
- Gate `greedy`/`dflash2` artifacts: record artifact-missing gaps; do not download/generate large external artifacts unless explicitly in scope.
- Synthetic golden model: generate via existing test binary (fallback: record `golden` as artifact-missing gap if generation fails).
- `pytest`: not required; use stdlib guard scripts/C++ tests.

## Security Domain

`security_enforcement: true` (`.planning/config.json`), ASVS level 1. This phase changes documentation, executable help prose, a CMake link expression, and verification artifacts; it does not add network/auth/session/storage or crypto code.

### Applicable ASVS Categories

| ASVS Category | Applies | Standard Control |
|---------------|---------|-----------------|
| V2 Authentication | no | No auth changes; existing serving auth untouched. |
| V3 Session Management | no | No session changes. |
| V4 Access Control | no | No access-control changes. |
| V5 Input Validation | yes (documentation/consistency only) | Preserve and accurately document existing strict `NINFER_TP_P2P` validation (`auto`/unset/empty/`off`, case-sensitive, startup error naming variable/values); no new parser/validation code. Keep `--no-tp-p2p` disable-only with no `on`/`force`. Keep `check_docs.py`/`check_ratchets.py` guards passing. |
| V6 Cryptography | no | No cryptographic changes; do not add any. |

### Known Threat Patterns for this documentation/build phase

| Pattern | STRIDE | Standard Mitigation |
|---------|--------|---------------------|
| Documentation/help claims behavior that differs from code (operator relies on wrong precedence/validation/restart semantics) | Spoofing/Repudiation | Copy exact values/phrases from `engine_options.cpp`, `startup_log.cpp`, `allreduce.h`, `types.h`; validate with host tests and guards; cite D-04 contract checklist. |
| Silent gate/reference/evidence manipulation | Tampering/Repudiation | Never use `--record` to overwrite tracked reference; record hardware/context and gaps honestly; retain exact command/output summaries; keep report content intact. |
| CMake fix accidentally drops whole-archive/device-code uniqueness or injects untrusted paths | Tampering / Denial of Service | Use explicit CMake target list from `ninfer_static_libraries`; preserve `NINFER_ARCHIVES`/`NINFER_DEVICE_CODE` and `ninfer_check_engine_links`; verify configure/build/link in execution. |
| Guard bypass by removing literals/env allow entries or adding source env reads | Tampering | Keep `NINFER_TP_P2P`/`--no-tp-p2p` documented literals and `getenv.allow` entry; do not add `getenv`/`stderr`; run both guard scripts. |
| Incorrect hardware equivalence disclosure | Repudiation | State D-01 timing-only/token-equivalence contract with 5060 Ti report citations; retain only maintainer 2× RTX 5070 Ti/other-board scope; disclose known regression and artifact/reference gaps. |

## Sources

### Primary (HIGH confidence — read/probed this session)
- `03-CONTEXT.md` (locked decisions D-01–D-10, discretion, deferred, canonical refs) — read verbatim.
- `AGENTS.md` — project instructions, verification/evidence, reporting, local operations, commit rules.
- `.planning/REQUIREMENTS.md`, `.planning/ROADMAP.md`, `.planning/STATE.md`, `.planning/PROJECT.md`, `.planning/config.json` — requirement/phase/config state.
- `src/runtime/engine/engine_options.cpp:53-62` — env values/error/validation; `include/ninfer/ops/allreduce.h:100-124` — policy-aware entry + single-Engine assumption; `src/ops/common/peer_access_policy.h:126-225` — policy behavior; `src/ops/common/allreduce.cu:101-110,231-263` — mapping stderr/CUDA binding; `src/runtime/engine/engine.cpp:26-34,140-149` — startup policy/LoadSummary; `src/product/logging/startup_log.cpp:307-316` — exact phrases/warning; `include/ninfer/types.h:1822-1840` — LoadSummary fields.
- `apps/cli/options.cpp:82,100-101,187-188,242`; `src/serve/serve_options.cpp:212,476-478,1260-1261,1377`; `apps/perplexity/options.cpp:35,41-42,88-89,110`; `src/product/engine_options.h:84-86`.
- `tools/check_docs.py:24-52`, `tools/check_ratchets.py:32-84,136-160`, `tools/ratchets/getenv.allow:32`; `tools/tp2/gate.sh` (full), `tools/tp2/README.md`, `tools/golden/README.md`, `tools/golden/record.sh`, `tools/tp2/reference/summary.txt`.
- `src/CMakeLists.txt:18-34`, `cmake/NinferTargets.cmake`, `CMakeLists.txt`, `CMakePresets.json`, `docs/maintainer/build-system.md`.
- Docs surfaces: `docs/serving/options.md` (table row 77; Two GPUs 289-390), `docs/cli.md` (table 200-214; Two GPUs 295-360), `docs/perplexity.md:50-80`, `docs/capy-flash/diagnostics.md:193-200`, `docs/serving/capy-flash.md:252-306`, `docs/maintainer/tensor-parallel.md:38-46,385-395,727-755`, `docs/maintainer/engine-architecture.md:681-693`, `docs/README.md:28-48`, `README.md:83-95,920-950`.
- Reports read intact: `P2P_PREFILL_DECODE_COMPARISON.md`, `P2P_TOGGLE_REGRESSION_SUMMARY.md`, `QWEN4_DECODE_INVESTIGATION.md`.
- Tests/registrations: `tests/test_engine_options.cpp`, `tests/test_cli_options.cpp:180-260`, `tests/test_perplexity_options.cpp:78-137`, `tests/test_serve_options.cpp:1621-1680`, `tests/test_tp2_eager_transport.cpp:1-150`, `tests/test_pretty_logging.cpp:180-231`, `tests/test_peer_access_policy.cpp:280-300`, `tests/ops/test_peer_access_policy_cuda.cpp:29-90`, `tests/cmake/{RuntimeTests,ProductTests,TestLabels}.cmake`, `tests/ops/tests.cmake:91-96`, `tests/models/qwen3_5/tests.cmake:292-301`, `tests/CMakeLists.txt`, `tests/README.md`.
- Session probes: `cmake --version`, `ninja --version`, `nvcc --version`, `g++ --version`, `python3 --version`, `git --version`, `nvidia-smi -q` queries/topo `-p2p r`, `free -g`, `df -h`, `git status --short`, `ctest --test-dir build -N`, `python3 tools/check_docs.py`, `python3 tools/check_ratchets.py`, temp CMake configure probe `/tmp/opencode/capy-cmake-probe-src` and minimal CMake link probe `/tmp/opencode/cmake-link-test`.

### Secondary (MEDIUM confidence)
- `tools/tp2/README.md` and `docs/maintainer/two-gpu-layer.md` gate/reference recording conventions; `tools/golden/README.md` synthetic model instructions.
- Current CMake feature behavior (CMake 3.28.3) verified in temporary probes; full project link pending execution verification.

### Tertiary (LOW confidence / execution-time observations)
- Exact outcome of 5060 Ti gate comparisons against the 2× RTX 5070 Ti reference; exact component availability of `/data/work/capy-swap/models/27b/qwen3_8_27b_quasar_nvfp4.ninfer` for all real tests; full build duration/link success. These are explicitly recorded as execution-time verification outcomes and gaps, not assumed pass results.

## Metadata

**Confidence breakdown:**
- Standard stack: HIGH — toolchain/version/artifact/environment probed this session; no external dependencies.
- Architecture/docs patterns: HIGH — all documentation surfaces, guards, exact code phrases and contract facts read from the working tree this session; CMake configure fix verified in a temporary probe, full link pending.
- Pitfalls: HIGH for repository/guard/CMake/artifact risks; MEDIUM for 5060 Ti gate/reference behavior (depends on executing gate against 5070 Ti reference).
- Hardware-equivalence claim: follows locked D-01; report contents read and cited; older report/roadmap wording deliberately flagged.

**Research date:** 2026-12-26
**Valid until:** 2026-12-28 for the repository state (fast-moving working tree with uncommitted Phase 2 fixes); re-check `git status`/guard output and artifact availability at execution start.
