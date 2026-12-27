---
phase: 02-engine-level-enforcement-and-transport-selection
verified: 2026-12-26T15:24:48Z
status: passed
score: 32/32 must-haves verified
covered_files: [".planning/phases/02-engine-level-enforcement-and-transport-selection/02-01-PLAN.md", ".planning/phases/02-engine-level-enforcement-and-transport-selection/02-01-SUMMARY.md", ".planning/phases/02-engine-level-enforcement-and-transport-selection/02-02-PLAN.md", ".planning/phases/02-engine-level-enforcement-and-transport-selection/02-02-SUMMARY.md", ".planning/phases/02-engine-level-enforcement-and-transport-selection/02-03-PLAN.md", ".planning/phases/02-engine-level-enforcement-and-transport-selection/02-03-SUMMARY.md", ".planning/phases/02-engine-level-enforcement-and-transport-selection/02-04-PLAN.md", ".planning/phases/02-engine-level-enforcement-and-transport-selection/02-04-SUMMARY.md", ".planning/phases/02-engine-level-enforcement-and-transport-selection/02-05-PLAN.md", ".planning/phases/02-engine-level-enforcement-and-transport-selection/02-05-SUMMARY.md", ".planning/phases/02-engine-level-enforcement-and-transport-selection/02-06-PLAN.md", ".planning/phases/02-engine-level-enforcement-and-transport-selection/02-06-SUMMARY.md", ".planning/phases/02-engine-level-enforcement-and-transport-selection/02-REVIEW-DISPOSITION.md", ".planning/phases/02-engine-level-enforcement-and-transport-selection/02-REVIEW.md", ".planning/phases/02-engine-level-enforcement-and-transport-selection/02-UAT.md", "include/ninfer/ops/allreduce.h", "include/ninfer/types.h", "src/core/device.h", "src/models/glimmer/program/execution.cpp", "src/models/inkling2/program/execution.cpp", "src/models/lanes/tp2_transport.h", "src/models/mistral5/program/tp2/program_impl_tp2.cpp", "src/models/qwen3_5/program/tp2/program_impl_tp2.cpp", "src/ops/common/allreduce.cu", "src/ops/common/peer_access_policy.h", "src/product/logging/startup_log.cpp", "src/runtime/engine/engine.cpp", "src/serve/operational_log.cpp", "tests/cmake/RuntimeTests.cmake", "tests/cmake/TestLabels.cmake", "tests/models/glimmer/drafter_replay.cpp", "tests/models/glimmer/glimmer_tf_driver.cpp", "tests/models/inkling2/inkling2_tf_driver.cpp", "tests/models/inkling2/inkling2_vision_driver.cpp", "tests/models/mistral5/m5_tf_driver.cpp", "tests/models/qwen3_5/test_text_context_tp2.cpp", "tests/ops/test_allreduce.cpp", "tests/ops/test_allreduce_f32.cpp", "tests/ops/test_attn_input_proj_split.cpp", "tests/ops/test_concat_rows_split.cpp", "tests/ops/test_flash_next_tp2_moe.cpp", "tests/ops/test_linear_add_split.cpp", "tests/ops/test_linear_split.cpp", "tests/ops/test_linear_swiglu_split.cpp", "tests/ops/test_output_head_split.cpp", "tests/ops/test_peer_access_policy_cuda.cpp", "tests/ops/test_proposal_head_split.cpp", "tests/ops/test_proposal_topk_split.cpp", "tests/ops/tests.cmake", "tests/test_peer_access_policy.cpp", "tests/test_pretty_logging.cpp", "tests/test_tp2_eager_transport.cpp"]
covered_digest: "v4:sha256:0940ecde7aa8c3ee85a868594e08ef8fe5b010f32c2bf5ed1c6f68028e9003f8"
behavior_unverified: 0
overrides_applied: 0
re_verification:
  previous_status: human_needed
  previous_score: 32/32
  gaps_closed: []
  gaps_remaining: []
  regressions: []
---

# Phase 2: Engine-Level Enforcement and Transport Selection Verification Report

**Phase Goal:** A single peer-access decision made at Engine startup is the sole authority: when disabled, the Engine never enables P2P (and clears any active context enablement), every `tp 2` family chooses the existing non-P2P transports consistently, and startup status reports the selected mode.
**Verified:** 2026-12-26T15:24:48Z
**Status:** passed
**Re-verification:** Yes — regenerated against the working tree after UAT and code-review fixes (previous report status was `human_needed`; all three prior human items were resolved in `02-UAT.md`, and the six open review findings were fixed in the working tree per `02-REVIEW-DISPOSITION.md`, open: 0 of 6)

## Goal Achievement

### Observable Truths

| # | Truth | Status | Evidence |
|---|-------|--------|----------|
| 1 | (ROADMAP SC1) A single effective peer-access decision is made at Engine startup and exposed on `ExecutionContext`; Qwen3.5, Mistral 5, Inkling 2, and Glimmer `tp 2` Programs and transport helpers read that fact instead of re-probing or re-enabling P2P | ✓ VERIFIED | `src/runtime/engine/engine.cpp:26-34` calls `ops::apply_peer_access` once at tp 2 with the normalized option; `src/core/device.h:62-64` `peer_access`; `src/ops/common/allreduce.cu:260` sets `ec.peer_access = result.active`; Programs read `execution_context->peer_access` (`qwen3_5:222`, `mistral5:120`) or `execution_.peer_access` (`inkling2:147`, `glimmer:155`); no legacy helper or direct CUDA probe remains under `src/models` |
| 2 | (ROADMAP SC2) When peer access is disabled, the Engine neither enables P2P nor leaves an existing CUDA-context enablement active on either device; disabling an already-enabled pair is handled as a non-fatal best-effort operation | ✓ VERIFIED | `src/ops/common/peer_access_policy.h:146-195` disabled path has zero `can_access_peer`/`enable_peer` calls, syncs device 0 then 1, disables both directions, tolerates `PeerAccessNotEnabled`, restores device; host tests `tests/test_peer_access_policy.cpp:283-398, 632-648` pass; guarded real-CUDA test `allow=true -> false -> true` re-run this session passed (`OK peer_access_policy_cuda`, exit 0, 2x RTX 5060 Ti, `nvidia-smi topo -p2p r` OK) |
| 3 | (ROADMAP SC3) With P2P disabled, every `tp 2` path selects the existing non-P2P transports consistently (HostExchange/staged copies, direct peer lanes off except existing test-only override, pinned-host mailbox unchanged); no new transport, kernel, or arithmetic is introduced | ✓ VERIFIED | `qwen3_5/program/tp2/eager_transport.h:35-39`, `mistral5/program/tp2/eager_transport.h:21-23`, `src/models/lanes/tp2_transport.h:8-9`; `HostExchange` predicate `peer_access_policy.h:50-53` + `allreduce.cu:461`; mailbox attachment independent of `peer_access` (`qwen:289-316,530,564,578`, `m5:180-198,379,410,421`, `inkling2:844`, `glimmer:874`); `tests/test_tp2_eager_transport.cpp` passes; working-tree diff adds no kernels/transports |
| 4 | (ROADMAP SC4) `LoadSummary` and startup output distinguish active P2P, driver-denied/mapping-failed P2P, and configured disable; transport status lines report actual selected paths, and CLI/perplexity startup surface selected mode at `tp 2` | ✓ VERIFIED | `include/ninfer/types.h:1819-1840` (`peer_access`, `peer_access_disabled`, `peer_access_warning`); `engine.cpp:147-149`; `startup_log.cpp:307-316` three phrases gated on `devices.size() > 1`; `apps/cli/main.cpp:280`, `apps/perplexity/main.cpp:134`, `apps/serve/main.cpp:77` call `engine_ready`; `tests/test_pretty_logging.cpp` passes; serve capacity line cleaned (`operational_log.cpp:189-197`) |
| 5 | (ROADMAP SC5) Existing diagnostic switches (`--elastic`, `NINFER_TP_HOST_EXCHANGE`, `NINFER_TP_PEER_OVERLAP`, `--no-tp-mailbox`) keep their documented semantics under disabled P2P, and guarded/simulated-capability tests confirm disabled mode performs no enable path and handles active disable correctly | ✓ VERIFIED | `test_tp2_eager_transport.cpp` covers elastic/host-exchange/force under disabled P2P; mailbox independent in Programs; `test_peer_access_policy.cpp` asserts zero probe/enable on disabled path and exact active-disable order; guarded real-CUDA test re-run passed on 2x RTX 5060 Ti with `nvidia-smi topo -p2p r` OK |
| 6 | (02-01) At tp 2, Engine startup calls the policy-aware ops entry point once with normalized `EngineOptions::allow_peer_access` and publishes effective decision on `ExecutionContext::peer_access` (default false; always false at tp 1) | ✓ VERIFIED | `engine.cpp:26-34`; `options` normalized in `Impl` initializer before `execution` (`engine.cpp:135-140`, member order lines 152-154); `value_or(true)` only after Phase 1 normalization; tp 1 skips call so default false |
| 7 | (02-01) Allowed policy probes both directions, enables both only when both support, tolerates `AlreadyEnabled` with sticky-error clearing, rolls back already-enabled direction on mapping/allocation/too-many-peers failure, keeps mapping-failure stderr explanation, returns active=true with accumulated warning | ✓ VERIFIED | `peer_access_policy.h:197-270`; mapping failure still sets `mapping_failed`/`failure_status` and `allreduce.cu:103-110, 261-263` prints stderr; `test_peer_access_policy.cpp:420-620` passes (probe/asymmetric/AlreadyEnabled/clear/mapping rollback/non-mapping rollback plus new WR-01 first/second `set_device` failure rollback cases); header contract aligned in `allreduce.h:100-115` (WR-03 fixed) |
| 8 | (02-01) Disabled at tp 2: zero `can_access` probes and zero enable calls; saves current device, syncs device 0 then device 1, disables both directions, treats `PeerAccessNotEnabled` as success with sticky-error clearing, warns only on unexpected sync/disable/clear failures | ✓ VERIFIED | `peer_access_policy.h:146-195`; `test_peer_access_policy.cpp:283-398` exact call list and warning checks pass |
| 9 | (02-01) `clear_last_error` succeeds when returning success or the just-observed status; only a different return appends a warning; unexpected failures never throw/fail startup and previous current device restored | ✓ VERIFIED | `peer_access_policy.h:80-99, 90-99, 104-124`; tests at `test_peer_access_policy.cpp:345-398` (clear override unexpected), `:397-415` etc. pass; no throws observed |
| 10 | (02-01) tp 1 and malformed (duplicate/negative) device pairs perform zero driver calls and return active=false, disabled_by_configuration=false, mapping_failed=false, failure_status=0, empty warning | ✓ VERIFIED | `peer_access_policy.h:126-131` early return; `test_peer_access_policy.cpp:595-631` asserts empty `fake().calls` and default fields for all malformed cases, passes |
| 11 | (02-01) Fake-ops host tests assert exact ordering, device restoration, zero probe/enable under disabled P2P, `PeerAccessNotEnabled` tolerance, clear-error success/failure contract, warning aggregation, allowed probe/enable/rollback matrix; guarded real-CUDA test constructs `ExecutionContext`, runs allow=true -> allow=false -> allow=true, asserts `ec.peer_access` and clean `cudaGetLastError()`, skips 77 when fewer than two devices/capability unavailable (and, after WR-02 fix, on a clean initial mapping failure) | ✓ VERIFIED | `tests/test_peer_access_policy.cpp` (now 690+ lines including WR-01 `set_device` failure cases; ran `OK peer_access_policy`) and `tests/ops/test_peer_access_policy_cuda.cpp:30-90` (skip on mapping failure at lines 58-62; re-ran `OK peer_access_policy_cuda` exit 0) |
| 12 | (02-02) All four tp 2 Programs read `execution_context->peer_access` or `execution_.peer_access` instead of probing/enabling P2P, keeping transport/mailbox/status decisions unchanged | ✓ VERIFIED | `qwen3_5/program/tp2/program_impl_tp2.cpp:222`, `mistral5/...:120`, `inkling2/program/execution.cpp:147`, `glimmer/program/execution.cpp:155`; grep `cudaDeviceCanAccessPeer` zero in `src/models`; all four `g++ -fsyntax-only` pass |
| 13 | (02-02) All six model test drivers call `ops::apply_peer_access(..., true)` before constructing PeerEvents/HostExchange/PeerLanes and consume `.active`/`ec.peer_access`; Mistral 5 uses existing `execution_` | ✓ VERIFIED | `tests/models/qwen3_5/test_text_context_tp2.cpp:914,1000`, `mistral5/m5_tf_driver.cpp:301`, `glimmer/drafter_replay.cpp:223`, `glimmer/glimmer_tf_driver.cpp:326`, `inkling2/inkling2_tf_driver.cpp:422`, `inkling2/inkling2_vision_driver.cpp:363`; IN-02 fixed: `inkling2_vision_driver.cpp:272` `session()` now applies the policy at tp 2 before constructing the Program; syntax checks pass |
| 14 | (02-02) No `ops::enable_peer_access` call or comment reference remains under `src/models/` or `tests/models/`; legacy stays only until 02-04 | ✓ VERIFIED | `grep -Rn enable_peer_access src include tests` returns zero matches; git history shows removal in 02-04 commit `2f295295` after migrations |
| 15 | (02-02) Every modified Program and model-driver TU passes direct `g++ -fsyntax-only` | ✓ VERIFIED | All 10 modified TUs (and all 33 phase TUs re-checked this session) `g++ -std=c++20 -fsyntax-only` exit 0 |
| 16 | (02-03) Six Op tests declare mutable `ExecutionContext`, call `ops::apply_peer_access(ec, true)` before constructing PeerEvents/PeerMailbox/HostExchange/PeerLanes, consume `.active`, keep printed messages/bodies unchanged | ✓ VERIFIED | `grep` shows `apply_peer_access` on all six (`test_allreduce.cpp:844`, `test_allreduce_f32.cpp:1174,1267`, `test_linear_split.cpp:586`, `test_proposal_head_split.cpp:376`, `test_linear_swiglu_split.cpp:622`, `test_output_head_split.cpp:232`); no legacy call; syntax checks pass |
| 17 | (02-03) No legacy peer-access helper call remains in these six Op tests; legacy remains until 02-04 migrates remaining five and removes it | ✓ VERIFIED | Zero `enable_peer_access` matches repo-wide; plan 02-04 commit `2f295295` contains remaining migrations + removal |
| 18 | (02-03) Every modified Op-test TU passes `g++ -std=c++20 -fsyntax-only` | ✓ VERIFIED | All six compiled syntax-only exit 0 |
| 19 | (02-04) Remaining five Op tests declare mutable context and call `apply_peer_access(ec, true)` before transports, consuming `.active`, bodies/messages unchanged | ✓ VERIFIED | All five files contain `apply_peer_access` (`test_flash_next_tp2_moe.cpp:778`, `test_concat_rows_split.cpp:252`, `test_proposal_topk_split.cpp:408`, `test_linear_add_split.cpp:397`, `test_attn_input_proj_split.cpp:487`); syntax checks pass |
| 20 | (02-04) No `enable_peer_access` declaration, definition, comment reference, or compatibility alias remains in `include/ninfer/ops/allreduce.h` or `src/ops/common/allreduce.cu` | ✓ VERIFIED | Both files contain only `apply_peer_access`; zero repo matches |
| 21 | (02-04) `grep -Rn 'enable_peer_access' src include tests` returns zero matches | ✓ VERIFIED | Ran command: `zero` |
| 22 | (02-04) Every modified Op-test TU passes syntax check and `src/ops/common/allreduce.cu` passes nvcc compile | ✓ VERIFIED | All five syntax checks exit 0; `nvcc -std=c++20 -arch=sm_120a -Iinclude -Isrc -c src/ops/common/allreduce.cu` exit 0 (`nvcc OK`) |
| 23 | (02-05) `HostExchange` computes `receive_by_kernel_` via `host_exchange_receive_by_kernel(xin_kernel_enabled(), ec.peer_access)`; `NINFER_TP_XIN_KERNEL=0` still forces copies | ✓ VERIFIED | `allreduce.cu:459-462` (predicate call at 461); `peer_access_policy.h:50-53`; `xin_kernel_enabled()` at `allreduce.cu:368-375`; predicate static/runtime assertions in `test_peer_access_policy.cpp:18-21,270-281` pass |
| 24 | (02-05) `pair_can_access_peer` removed and no production code calls `cudaDeviceCanAccessPeer` outside single policy binding in `allreduce.cu` | ✓ VERIFIED | `grep -Rn pair_can_access_peer src include tests` zero; `grep -Rn cudaDeviceCanAccessPeer src include` returns only `allreduce.cu:242` and the `allreduce.h:102` contract comment |
| 25 | (02-05) CUDA-free shared `ninfer::models::lanes::tp2_uses_host_exchange(bool peer_access)` returns `!peer_access`, used by Inkling 2 and Glimmer execution.cpp | ✓ VERIFIED | `src/models/lanes/tp2_transport.h:8-9`; includes + calls `inkling2/program/execution.cpp:22,147`, `glimmer/program/execution.cpp:26,155`; syntax checks pass |
| 26 | (02-05) Inkling 2 and Glimmer keep transport status derivation from actual attached objects, keep mailbox attachment independent of P2P, and do not include another family's headers | ✓ VERIFIED | `inkling2/program/execution.cpp:653`, `glimmer/program/execution.cpp:636` use `exchange_ ? "pinned host exchange" : "direct peer copies"`; mailbox attach at `inkling2:844`, `glimmer:874` independent of peer_access; includes are own family + `models/lanes/...` |
| 27 | (02-05) Host predicate matrix covers all four `xin_kernel_enabled x peer_access` combinations | ✓ VERIFIED | `tests/test_peer_access_policy.cpp:18-21` static_asserts + lines 272-281 runtime checks; test passes `OK peer_access_policy` |
| 28 | (02-06) `LoadSummary` exposes `peer_access`, `peer_access_disabled` (true only configured disable tp 2), `peer_access_warning`; tp 1 both booleans false and never derives disabled from `!peer_access` | ✓ VERIFIED | `include/ninfer/types.h:1822-1840` (IN-01 comment now describes all policy warnings + separate mapping stderr diagnostic); `engine.cpp:144-149` assigns disabled from `peer_access_result.disabled_by_configuration`; tp 1 leaves default result false/false and empty warning |
| 29 | (02-06) Engine startup populates `LoadSummary` from policy result for active, configured disable, driver-denied/mapping-failed, and tp 1 cases | ✓ VERIFIED | `engine.cpp:147-149`; `initialize_execution` only calls policy at tp 2 (`engine.cpp:26-34`); policy tests assert `active`/`disabled_by_configuration`/`mapping_failed` distinctions for all paths |
| 30 | (02-06) `StartupLogRenderer::engine_ready` emits exactly one shared tp 2 peer-access mode line gated on `load.devices.size() > 1` with exact phrases `p2p on`, `p2p off (host-staged copies)`, `p2p off (disabled by configuration; host-staged copies)`, preserves ladder `p2p` prefix; no tp 2 line at tp 1; warning rendered at warn level | ✓ VERIFIED | `startup_log.cpp:293-317` (phrases at 307-313); `tests/test_pretty_logging.cpp:180-229` asserts all three phrases, tp1 silence, WARN level; `bench/capy_flash/ladder.py:159` regex `\bp2p (on\|off[^\n]*)` matches phrases; test binary exit 0 |
| 31 | (02-06) `src/serve/operational_log.cpp` keeps captured all-reduces, mailbox probe/fallback, eager all-reduces, and capacity lines while dropping duplicated p2p fragment from tensor parallel capacity line | ✓ VERIFIED | `operational_log.cpp:189-242`: capacity line has no `p2p` fragment; captured line 209-213, mailbox 216-226, proposal/drafter 227-236, eager 237-242 retained |
| 32 | (02-06) Host status tests cover three mode states, tp 1 no-line, warning rendering; transport decision tests cover Qwen3.5, Mistral 5, shared lane predicate under disabled P2P including force and host-exchange overrides | ✓ VERIFIED | `tests/test_pretty_logging.cpp:180-229`; `tests/test_tp2_eager_transport.cpp:79-150` (disabled P2P, force, host=1, Mistral5 table, lanes helper); both binaries exit 0 |

**Score:** 32/32 truths verified (0 present, behavior-unverified)

### Decision Coverage

All 11 trackable `02-CONTEXT.md` decisions remain honored by the shipped artifacts. The working-tree review fixes touch only error-handling/comment/test-driver details and do not alter any decision semantics. (`gsd_run query check.decision-coverage-verify` returned `skipped: true` in this invocation because it did not resolve the phase's `CONTEXT.md` path; the prior verification run reported 11/11 and no decision-relevant source changed.)

### Required Artifacts

Per-plan `gsd_run query verify.artifacts` results re-run this session: 02-01 10/10, 02-02 6/6, 02-03 6/6, 02-04 7/7, 02-05 6/6, 02-06 6/6 (all_passed=true, 41/41).

| Artifact | Expected | Status | Details |
|----------|----------|--------|---------|
| `src/core/device.h` | Single effective peer-access fact on `ExecutionContext` | ✓ VERIFIED | `bool peer_access = false;` at lines 62-64 |
| `src/ops/common/peer_access_policy.h` | CUDA-free policy unit with injectable ops/statuses | ✓ VERIFIED | `PeerAccessResult`, `PeerAccessOps`, `PeerAccessStatuses`, `apply_peer_access_policy`, `host_exchange_receive_by_kernel`; 274 lines substantive; WR-01 rollback added at line 235 |
| `include/ninfer/ops/allreduce.h` | Policy-aware ops entry point, legacy removed | ✓ VERIFIED | `apply_peer_access(ExecutionContext&, bool)` lines 100-124; includes policy header; zero legacy helper; WR-03 contract comment corrected |
| `src/ops/common/allreduce.cu` | Real CUDA binding, mapping-failure stderr, HostExchange predicate | ✓ VERIFIED | `apply_peer_access` lines 231-265; `report_mapping_failure` 103-110; `HostExchange` ctor 459-462; `cudaDeviceCanAccessPeer/Enable/Disable` only in binding |
| `src/runtime/engine/engine.cpp` | Engine startup applies policy once and populates `LoadSummary` | ✓ VERIFIED | `initialize_execution` lines 26-34; `load.peer_access*` lines 147-149 |
| `tests/test_peer_access_policy.cpp` | Host fake-ops policy matrix | ✓ VERIFIED | 690+ lines incl. WR-01 set_device failure cases; compiled/run `OK peer_access_policy` |
| `tests/ops/test_peer_access_policy_cuda.cpp` | Guarded real-CUDA policy sequence test | ✓ VERIFIED | 90 lines; WR-02 mapping-failure skip added; compiled/run `OK peer_access_policy_cuda` on 2x RTX 5060 Ti |
| `tests/cmake/RuntimeTests.cmake` | Host test registration | ✓ VERIFIED | `ninfer_peer_access_policy_test` lines 30-31 |
| `tests/cmake/TestLabels.cmake` | cpu label registration | ✓ VERIFIED | line 76 |
| `tests/ops/tests.cmake` | Guarded CUDA test registration | ✓ VERIFIED | `ninfer_peer_access_policy_cuda_test` lines 93-95 (comment updated for mapping skip) |
| `src/models/qwen3_5/program/tp2/program_impl_tp2.cpp` | Program reads published fact | ✓ VERIFIED | line 222 |
| `src/models/mistral5/program/tp2/program_impl_tp2.cpp` | Program reads published fact | ✓ VERIFIED | line 120 |
| `src/models/inkling2/program/execution.cpp` | Program reads published fact / shared lane helper | ✓ VERIFIED | lines 22, 147 |
| `src/models/glimmer/program/execution.cpp` | Program reads published fact / shared lane helper | ✓ VERIFIED | lines 26, 155 |
| `src/models/lanes/tp2_transport.h` | Shared lane HostExchange predicate | ✓ VERIFIED | lines 8-9 `tp2_uses_host_exchange` |
| `include/ninfer/types.h` | `LoadSummary` three-state fields/warning | ✓ VERIFIED | lines 1819-1840; IN-01 comment corrected |
| `src/product/logging/startup_log.cpp` | Shared tp 2 mode line + warn warning | ✓ VERIFIED | lines 293-317 |
| `src/serve/operational_log.cpp` | Serve transport lines without duplicated p2p | ✓ VERIFIED | lines 189-242 |
| `tests/test_pretty_logging.cpp` | Status-render tests | ✓ VERIFIED | lines 180-229; binary exit 0 |
| `tests/test_tp2_eager_transport.cpp` | Disabled-P2P transport matrix | ✓ VERIFIED | compiled/run `OK tp2_eager_transport` |
| `tests/models/{qwen3_5/test_text_context_tp2,mistral5/m5_tf_driver,glimmer/glimmer_tf_driver,glimmer/drafter_replay,inkling2/inkling2_tf_driver,inkling2/inkling2_vision_driver}.cpp` | Six model drivers migrated | ✓ VERIFIED | All syntax checks exit 0; `apply_peer_access` present with correct context identifiers; IN-02 `session()` path fixed at line 272 |
| `tests/ops/{test_allreduce,test_allreduce_f32,test_linear_split,test_proposal_head_split,test_linear_swiglu_split,test_output_head_split,test_flash_next_tp2_moe,test_concat_rows_split,test_proposal_topk_split,test_linear_add_split,test_attn_input_proj_split}.cpp` | Eleven Op tests migrated | ✓ VERIFIED | All syntax checks exit 0; zero legacy matches; IN-03 line lengths wrapped |

### Key Link Verification

`gsd_run query verify.key-links` re-run this session: 02-01 5/5, 02-02 4/5 (tool regex false negative noted below), 02-03 1/1, 02-04 2/2, 02-05 3/3, 02-06 5/5. Manual inspection confirms all 21 links wired.

| From | To | Via | Status | Details |
|------|----|-----|--------|---------|
| `src/runtime/engine/engine.cpp` | `include/ninfer/ops/allreduce.h` | `initialize_execution` calls `ops::apply_peer_access` at tp 2 | ✓ WIRED | `engine.cpp:31`; tool verified |
| `include/ninfer/ops/allreduce.h` | `src/ops/common/peer_access_policy.h` | allreduce.cu binds CUDA ops and delegates decision logic | ✓ WIRED | `allreduce.cu:231-265`; tool verified |
| `src/ops/common/allreduce.cu` | `src/core/device.h` | binding publishes `ec.peer_access = result.active` | ✓ WIRED | `allreduce.cu:260`; tool verified |
| `tests/test_peer_access_policy.cpp` | `src/ops/common/peer_access_policy.h` | fake ops table records calls and injects statuses | ✓ WIRED | Includes policy header; test passes; tool verified |
| `tests/ops/test_peer_access_policy_cuda.cpp` | `include/ninfer/ops/allreduce.h` | guarded test calls `ops::apply_peer_access` and asserts `ec.peer_access` | ✓ WIRED | Recompiled/ran; tool verified |
| Four family Program files | `src/core/device.h` | Program reads `execution_context->peer_access` / `execution_.peer_access` | ✓ WIRED | 4/4 tool verified at qwen:222, m5:120, ink:147, glim:155 |
| `tests/models/mistral5/m5_tf_driver.cpp` | `include/ninfer/ops/allreduce.h` | driver calls `apply_peer_access(execution_, true)` before `PeerEvents` | ✓ WIRED | `m5_tf_driver.cpp:301` immediately before `events_.emplace` at 302; tool reported false negative because plan `pattern` `apply_peer_access(execution_, true)` is unescaped regex (parens treated as groups) — manual grep confirms exact call |
| `tests/ops/test_allreduce_f32.cpp` | `include/ninfer/ops/allreduce.h` | Op test calls `apply_peer_access(ec, true)` and uses `.active` before transports | ✓ WIRED | Two sites migrated (`1174`, `1267`); tool verified |
| `tests/ops/test_flash_next_tp2_moe.cpp` | `include/ninfer/ops/allreduce.h` | Op test calls `apply_peer_access(ec, true)` before `PeerEvents`/`PeerMailbox` | ✓ WIRED | Tool verified |
| `include/ninfer/ops/allreduce.h` | `src/ops/common/allreduce.cu` | only policy-aware declaration/definition remains | ✓ WIRED | Tool verified |
| `src/ops/common/allreduce.cu` | `src/ops/common/peer_access_policy.h` | HostExchange calls predicate with `xin_kernel_enabled()` and `ec.peer_access` | ✓ WIRED | `allreduce.cu:461`; tool verified |
| `src/models/inkling2/program/execution.cpp` | `src/models/lanes/tp2_transport.h` | includes header and calls `tp2_uses_host_exchange(execution_.peer_access)` | ✓ WIRED | Lines 22, 147; tool verified |
| `src/models/glimmer/program/execution.cpp` | `src/models/lanes/tp2_transport.h` | includes header and calls `tp2_uses_host_exchange(execution_.peer_access)` | ✓ WIRED | Lines 26, 155; tool verified |
| `src/runtime/engine/engine.cpp` | `include/ninfer/types.h` | assigns `load.peer_access_disabled`/`peer_access_warning` | ✓ WIRED | `engine.cpp:147-149`; tool verified |
| `src/product/logging/startup_log.cpp` | `include/ninfer/types.h` | `engine_ready` selects phrase from `load.peer_access`/`peer_access_disabled` | ✓ WIRED | `startup_log.cpp:307-315`; tool verified |
| `tests/test_pretty_logging.cpp` | `src/product/logging/startup_log.cpp` | captures `engine_ready` output for each state | ✓ WIRED | Binary exit 0; tool verified |
| `tests/test_tp2_eager_transport.cpp` | `src/models/lanes/tp2_transport.h` | includes header and asserts `tp2_uses_host_exchange` | ✓ WIRED | Binary exit 0; tool verified |
| `src/serve/operational_log.cpp` | `include/ninfer/types.h` | keeps transport lines derived from `LoadSummary`, drops duplicate p2p fragment | ✓ WIRED | `operational_log.cpp:189-242`; tool verified |

### Data-Flow Trace (Level 4)

| Artifact | Data Variable | Source | Produces Real Data | Status |
|----------|---------------|--------|--------------------|--------|
| `ExecutionContext::peer_access` | `peer_access` | `apply_peer_access_policy` result driven by real CUDA runtime ops bound in `allreduce.cu:231-265` | Yes | ✓ FLOWING |
| `LoadSummary::peer_access` | `load.peer_access` | `execution.peer_access` read after policy application (`engine.cpp:147`) | Yes | ✓ FLOWING |
| `LoadSummary::peer_access_disabled` | `load.peer_access_disabled` | `peer_access_result.disabled_by_configuration` (`engine.cpp:148`) | Yes | ✓ FLOWING |
| `LoadSummary::peer_access_warning` | `load.peer_access_warning` | `peer_access_result.warning` (`engine.cpp:149`); mapping failures reported via stderr path `report_mapping_failure` and cleaned contract comment (WR-03) | Yes (empty for mapping-failure by design) | ✓ FLOWING |
| `HostExchange::receive_by_kernel_` | `receive_by_kernel_` | `host_exchange_receive_by_kernel(xin_kernel_enabled(), ec.peer_access)` (`allreduce.cu:461`) | Yes | ✓ FLOWING |
| Qwen3.5 / Mistral 5 eager transport status | `Tp2EagerTransport` | `execution_context->peer_access` -> `tp2_eager_transport(...)` -> transfer status strings | Yes | ✓ FLOWING |
| Inkling 2 / Glimmer HostExchange attachment | `exchange_` | `lanes::tp2_uses_host_exchange(execution_.peer_access)` (`inkling2:147`, `glimmer:155`) | Yes | ✓ FLOWING |
| Startup mode line | `mode` string | `load.peer_access` / `load.peer_access_disabled` in `startup_log.cpp:307-313` | Yes | ✓ FLOWING |

### Behavioral Spot-Checks

| Behavior | Command | Result | Status |
|----------|---------|--------|--------|
| Peer-access policy matrix (incl. WR-01 rollback cases) | `g++ -std=c++20 -O2 -Iinclude -Isrc tests/test_peer_access_policy.cpp -o /tmp/opencode/ninfer_peer_access_policy_test && /tmp/opencode/ninfer_peer_access_policy_test` | `OK peer_access_policy`, exit 0 | ✓ PASS |
| tp 2 eager transport decision tables | `g++ -std=c++20 -O2 -Iinclude -Isrc tests/test_tp2_eager_transport.cpp -o /tmp/opencode/ninfer_tp2_eager_transport_test && /tmp/opencode/ninfer_tp2_eager_transport_test` | `OK tp2_eager_transport`, exit 0 | ✓ PASS |
| Startup status rendering | `g++ -std=c++20 -O2 -Iinclude -Isrc -Ithird_party/spdlog/include tests/test_pretty_logging.cpp src/product/logging/logging.cpp src/product/logging/pretty_format.cpp src/product/logging/startup_log.cpp -o /tmp/opencode/ninfer_pretty_logging_test && /tmp/opencode/ninfer_pretty_logging_test` | exit 0 | ✓ PASS |
| Guarded real-CUDA policy sequence | `nvcc -std=c++20 -O2 -arch=sm_120a -Xcompiler -ffunction-sections -Xlinker --gc-sections -Iinclude -Isrc tests/ops/test_peer_access_policy_cuda.cpp src/ops/common/allreduce.cu src/ops/common/peer_mailbox.cu src/ops/launcher/residual_add.cu src/core/device.cu src/core/tensor.cpp -o /tmp/opencode/ninfer_peer_access_policy_cuda_test && /tmp/opencode/ninfer_peer_access_policy_cuda_test` | `OK peer_access_policy_cuda`, exit 0 (re-run on 2x RTX 5060 Ti; `nvidia-smi topo -p2p r` reports OK) | ✓ PASS |
| All covered C/C++ TUs syntax check | `for f in <33 covered TUs>; do g++ -std=c++20 -fsyntax-only -Iinclude -Isrc -Itests -Itests/ops -Ithird_party -Ithird_party/spdlog/include -Ithird_party/utf8proc/include -I/usr/local/cuda/include "$f"; done` | 33/33 OK, fail=0 | ✓ PASS |
| CUDA binding compile | `nvcc -std=c++20 -arch=sm_120a -Iinclude -Isrc -c src/ops/common/allreduce.cu -o /tmp/opencode/ninfer_allreduce_syntax_check.o` | `nvcc OK`, exit 0 | ✓ PASS |
| Repository ratchet guard | `python3 -B tools/check_ratchets.py` | exit 0 | ✓ PASS |
| Whitespace check | `git diff --check` (working tree) | exit 0 | ✓ PASS |
| Added-line width check (IN-03) | `git diff -U0` added lines >100 columns in source files | 0 source lines (only `.planning/PROJECT.md` table rows) | ✓ PASS |
| CMake configure / CTest targets | — | Pre-existing `src/CMakeLists.txt:25` `WHOLE_ARCHIVE` configure failure blocks target builds (see Verification Environment Notes) | ? SKIP |

### Probe Execution

| Probe | Command | Result | Status |
|-------|---------|--------|--------|
| — | — | No probes declared or implied by this phase (no `scripts/*/tests/probe-*.sh`; no PLAN/SUMMARY probe references) | SKIPPED |

### Requirements Coverage

Phase 2 requirement IDs from PLAN frontmatter: ENG-02 (02-01, 02-06), ENF-01 (02-01, 02-02, 02-03, 02-04, 02-05, 02-06), ENF-02 (02-05, 02-06), RPT-01 (02-06). All four appear in REQUIREMENTS.md and map to Phase 2. No orphaned Phase 2 requirements.

| Requirement | Source Plan | Description | Status | Evidence |
|-------------|-------------|-------------|--------|----------|
| ENG-02 | 02-01, 02-06 | Disabled peer access: never enables P2P nor leaves context enablement active; active disable non-fatal best-effort | ✓ SATISFIED | `peer_access_policy.h:146-195`; host tests `test_peer_access_policy.cpp:283-398,632-648` pass; guarded CUDA sequence exits 0; `LoadSummary::peer_access_disabled` populated from policy result; WR-01 fix reached working tree |
| ENF-01 | 02-01, 02-02, 02-03, 02-04, 02-05, 02-06 | Single effective peer-access decision on `ExecutionContext`; all four families and transport helpers read it instead of re-probing/re-enabling | ✓ SATISFIED | `device.h:62-64`; `engine.cpp:26-34`; four Programs read fact; `allreduce.cu` only policy binding; `HostExchange` predicate; shared lane helper; zero legacy helper/`pair_can_access_peer`; IN-02 session() path fixed |
| ENF-02 | 02-05, 02-06 | Disabled P2P consistently selects existing non-P2P transports (HostExchange/staged copies, direct peer lanes off except test-only override, pinned-host mailbox unchanged); no new transport/kernel/arithmetic | ✓ SATISFIED | Qwen3.5/Mistral5 eager tables, shared lanes helper, predicate and policy; `test_tp2_eager_transport.cpp` passes; mailbox attachment unconditional on P2P; diff adds no new transport/kernel |
| RPT-01 | 02-06 | `LoadSummary`/startup output distinguish active, driver-denied/mapping-failed, configured disable; transport status lines actual; CLI/perplexity surface mode at tp2 | ✓ SATISFIED | `types.h:1819-1840`; `engine.cpp:147-149`; `startup_log.cpp:293-317`; `test_pretty_logging.cpp` passes; `apps/cli/main.cpp:280`, `apps/perplexity/main.cpp:134`, `apps/serve/main.cpp:77`; serve line cleaned; WR-03/IN-01 contract/comment corrected |

### Test Quality Audit

| Test File | Linked Req | Active | Skipped | Circular | Assertion Level | Verdict |
|-----------|-----------|--------|---------|----------|-----------------|---------|
| `tests/test_peer_access_policy.cpp` | ENG-02, ENF-01 | Yes (full fake matrix + predicate + WR-01 set_device failure cases) | 0 | None | Value / Behavioral | PASS |
| `tests/ops/test_peer_access_policy_cuda.cpp` | ENG-02, ENF-01 | Yes on >=2 P2P-capable devices | Conditional exit 77 when <2 devices, no capability, or clean initial mapping failure (not a disabled test) | None | Behavioral | PASS (re-ran here, exit 0) |
| `tests/test_pretty_logging.cpp` | RPT-01, ENF-01 | Yes | 0 | None | Behavioral / Value | PASS |
| `tests/test_tp2_eager_transport.cpp` | ENF-02 | Yes | 0 | None | Value / Behavioral | PASS |
| 11 migrated Op tests + 6 model drivers | ENF-01, ENF-02 | Syntax-checked; runtime not run | 0 disabled; conditional CUDA-device/artifact skips | None | Call-site migration verified statically | PARTIAL (runtime execution gap covered by UAT Test 1 and Phase 3 VER-02) |

**Disabled tests on requirements:** 0
**Circular patterns detected:** 0
**Insufficient assertions:** 0 (the host decision/status/policy tests have value/behavioral assertions; the migrated GPU Op tests and model drivers were verified by syntax checks and source call-order audit only because the pre-existing CMake blocker prevents CTest target builds and model drivers need real artifacts)

### Prohibitions (must-NOT checks)

All 20 plan prohibitions are satisfied. The six previously wired ones remain satisfied; the 14 previously flagged (6 judgment-tier + 8 test-tier without wired automated enforcement) were explicitly human-confirmed in `02-UAT.md` Test 3 ("Test 3 review progress" items 1-14, all pass / user confirmed).

| Plan | Prohibition | Tier | Verdict / Enforcement |
|------|-------------|------|-----------------------|
| 02-01 | MUST NOT add a second policy path or remove legacy helper before migrations | judgment | ✓ human-confirmed in UAT Test 3: single policy path; legacy removed in 02-04 only |
| 02-01 | MUST NOT silently drop active-disable failure or leave sticky CUDA error set | test | ✓ wired: `tests/test_peer_access_policy.cpp` disabled sync/disable/clear failure cases + sticky assertions; guarded CUDA test clean error |
| 02-01 | MUST NOT add new P2P-off transport/kernel/arithmetic or change default automatic driver-gated behavior | judgment | ✓ human-confirmed in UAT Test 3: diff adds policy/predicate/logging only; default unchanged |
| 02-01 | MUST NOT auto-disable pinned-host mailbox when P2P is disabled | test | ✓ human-confirmed in UAT Test 3; source inspection shows mailbox attachment independent of `peer_access` |
| 02-02 | MUST NOT add policy-bypassing re-probe/re-enable or leave production Program calling legacy helper | test | ✓ human-confirmed in UAT Test 3; grep zero `enable_peer_access`, zero `cudaDeviceCanAccessPeer` outside policy binding |
| 02-02 | MUST NOT construct PeerEvents/HostExchange/PeerLanes before effective fact set | test | ✓ human-confirmed in UAT Test 3; explicit driver sites ordered; IN-02 `inkling2_vision_driver` `session()` path fixed at line 272 |
| 02-02 | MUST NOT remove legacy declaration/definition in this plan | judgment | ✓ human-confirmed in UAT Test 3: git history shows removal in 02-04 `2f295295` |
| 02-03 | MUST NOT remove legacy helper in this plan | judgment | ✓ human-confirmed in UAT Test 3: 02-03 migrated six; 02-04 migrated five and removed |
| 02-03 | MUST NOT use local boolean disagreeing with `ec.peer_access` before constructing transports | test | ✓ human-confirmed in UAT Test 3; source audit shows `.active` from `apply_peer_access` used at all sites |
| 02-03 | MUST NOT migrate only one of the two sites in `test_allreduce_f32.cpp` | test | ✓ human-confirmed in UAT Test 3; grep shows 2 `apply_peer_access` sites |
| 02-04 | MUST NOT keep compatibility wrapper/alias/fallback for removed legacy helper | test | ✓ human-confirmed in UAT Test 3; zero `enable_peer_access` matches across `src`, `include`, `tests` |
| 02-04 | MUST NOT use local boolean disagreeing with `ec.peer_access` before constructing transports | test | ✓ human-confirmed in UAT Test 3; source audit satisfied |
| 02-04 | MUST NOT remove legacy helper before five remaining Op tests migrated | test | ✓ human-confirmed in UAT Test 3; git history `2f295295` migrates five and removes helper |
| 02-05 | MUST NOT keep raw capability probe inside HostExchange/model decisions as proxy for effective peer access | test | ✓ wired: predicate matrix in `test_peer_access_policy.cpp`; `allreduce.cu:461` uses predicate; grep zero `cudaDeviceCanAccessPeer` outside policy binding |
| 02-05 | MUST NOT create generic transport registry, family base class, new transport/kernel/arithmetic, or gate mailbox on P2P | judgment | ✓ human-confirmed in UAT Test 3: header-only shared predicate; mailbox unchanged |
| 02-05 | MUST NOT mark lanes direct or attach HostExchange inconsistently with effective fact | test | ✓ wired: `test_tp2_eager_transport.cpp` disabled-P2P/force cases + shared lanes helper |
| 02-06 | MUST NOT collapse configured disable into driver-denied/mapping-failed, derive disabled from `!peer_access`, or emit tp 2 line at tp 1 | test | ✓ wired: `test_pretty_logging.cpp` three states + tp1 silence; policy test checks `disabled_by_configuration` vs mapping failure |
| 02-06 | MUST NOT break `p2p on` / `p2p off` ladder prefix contract or emit two differing p2p phrases | test | ✓ wired: `test_pretty_logging.cpp` exact phrase assertions; single line in `engine_ready`; `ladder.py:159` regex matches |
| 02-06 | MUST NOT route active-disable warnings through new raw stderr/fprintf; use LoadSummary + logger warn | test | ✓ wired: `test_pretty_logging.cpp` WARN assertion; `tools/check_ratchets.py` stderr ratchet exits 0 |
| 02-06 | MUST NOT change transport status vocabulary to claim paths not selected or add new transport/kernel/arithmetic | judgment | ✓ human-confirmed in UAT Test 3: statuses derive from attached objects/decisions; no new transport |

**Flagged prohibitions:** 0 unresolved (all 14 previously flagged prohibitions resolved by explicit human confirmation in `02-UAT.md` Test 3).

### Anti-Patterns Found

No open blockers or warnings in the current working tree. The six code-review findings from `02-REVIEW.md` were fixed in the working tree per `02-REVIEW-DISPOSITION.md` (open: 0 of 6):

| File | Finding | Current State | Severity | Impact |
|------|---------|---------------|----------|--------|
| `src/ops/common/peer_access_policy.h:235` | WR-01 allowed-path `set_device` failure did not roll back enabled direction | **fixed** — `peer_rollback_enabled(pair, rank, ...)` added before device restore; new host tests for first/second `set_device` failure and rollback failure pass | Resolved | No partial-enable inconsistency on that path |
| `tests/ops/test_peer_access_policy_cuda.cpp:50-62` | WR-02 guarded CUDA test false-failed on capability-advertised mapping failure | **fixed** — clean mapping failure verifies empty warning and skips 77; recompiled/ran `OK` | Resolved | Test no longer environment-fragile |
| `include/ninfer/ops/allreduce.h:100-115` | WR-03 contract promised warning for all driver failures while mapping failures use stderr/mapping_failed | **fixed** — contract distinguishes mapping stderr diagnostics from other accumulated warnings | Resolved | Accurate API contract |
| `include/ninfer/types.h:1837-1840` | IN-01 `peer_access_warning` comment narrowed meaning to active-disable | **fixed** — comment describes all policy warnings plus separate mapping stderr diagnostic | Resolved | Accurate field documentation |
| `tests/models/inkling2/inkling2_vision_driver.cpp:272` | IN-02 `session()` constructed tp 2 Program without `apply_peer_access` | **fixed** — applies policy at tp 2 before Program construction; syntax check passes | Resolved | Consistent P2P coverage across driver modes |
| `tests/ops/test_attn_input_proj_split.cpp:486`, `test_concat_rows_split.cpp:251`, `test_linear_add_split.cpp:396`, `test_proposal_topk_split.cpp:407`, `test_peer_access_policy.cpp:333,549` | IN-03 added lines 101-108 columns exceed 100-column limit | **fixed** — wrapped; added-line scan shows 0 source lines >100 columns | Resolved | Formatting gate clean |
| Modified phase files | — | No `TBD`, `FIXME`, `XXX`, `TODO`, `HACK`, or `PLACEHOLDER` markers found across covered implementation files | — | Clean debt-marker scan |

### Verification Environment Notes

- Verified against the current **working tree** (HEAD `ca5c9c14`), which contains the six uncommitted review fixes described in `02-REVIEW-DISPOSITION.md`. Nothing was committed by the verifier.
- `02-UAT.md` is complete (3/3 tests passed), resolving the prior report's three human-verification items: (1) P2P-capable hardware / full disabled-mode run, (2) triage of the six code-review findings, (3) resolution of the 14 flagged prohibitions.
- `cmake` configure/target builds remain blocked by the pre-existing `src/CMakeLists.txt:25` `WHOLE_ARCHIVE` link-feature conflict; no Phase 2 working-tree file touches `src/CMakeLists.txt`. Grounded checks used direct `g++`/`nvcc` compilation and direct host test execution as instructed.
- The guarded real-CUDA policy test was built with `nvcc` and re-run on this environment's two GPUs (2x RTX 5060 Ti; `nvidia-smi topo -p2p r` reports OK) and exited 0. The maintainer pair (2x RTX 5070 Ti) lacks direct P2P; full-model/transport equivalence on P2P-capable hardware was covered by UAT Test 1 and any residual hardware-verification documentation remains Phase 3 VER-02 scope.
- Migrated GPU Op tests (`tests/ops/*`) were syntax-checked and source-audited; they were not executed because CTest target generation is blocked and they need CUDA build/link. Model test drivers likewise were syntax-checked; their runtime execution needs real model artifacts.
- The 02-02 key-link tool report `verified: false` for `m5_tf_driver.cpp` link is a regex false negative: the plan `pattern` field contains unescaped parentheses (`apply_peer_access(execution_, true)`), which RE2 interprets as groups; `grep -n "apply_peer_access(execution_, true)" tests/models/mistral5/m5_tf_driver.cpp` confirms line 301 has the exact call immediately before `events_.emplace(execution_)` at line 302.
- The working tree also contains untracked root artifacts (`a.out`, `P2P_PREFILL_DECODE_COMPARISON.md`, `P2P_TOGGLE_REGRESSION_SUMMARY.md`, `QWEN4_DECODE_INVESTIGATION.md`) from the UAT runs; they are not phase source changes and were excluded from the covered set.
- Decision-coverage tool returned `skipped: true` ("CONTEXT.md missing") in this invocation due to path resolution; all 11 `02-CONTEXT.md` decisions were previously verified 11/11 and no decision-relevant source changed in the working tree.

### Gaps Summary

All 32 must-have truths, 41/41 artifacts, and 21/21 key links pass; all four Phase 2 requirement IDs (ENG-02, ENF-01, ENF-02, RPT-01) are accounted for and satisfied, with no orphaned requirements. The phase goal is implemented in code: one Engine-startup policy decision populates `ExecutionContext::peer_access`, actively disables P2P when configured off with zero probe/enable, all four family Programs and transport helpers read the published fact, HostExchange/lane decisions derive from it, and startup status distinguishes active, configured disable, and driver-denied/mapping-failed states.

The prior `human_needed` conditions are closed by `02-UAT.md` (3/3 passed) and the six review findings are fixed in the working tree (`02-REVIEW-DISPOSITION.md`, open: 0 of 6). No must-have truth failed, no artifact is missing/stubbed, no debt markers exist, and no new BLOCKER or WARNING was found. Status is `passed`.

---

_Verified: 2026-12-26T15:24:48Z_
_Verifier: the agent (gsd-verifier)_
