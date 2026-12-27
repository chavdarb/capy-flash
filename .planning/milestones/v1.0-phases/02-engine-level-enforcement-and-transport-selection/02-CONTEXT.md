# Phase 2: Engine-Level Enforcement and Transport Selection - Context

**Gathered:** 2026-12-25
**Status:** Ready for planning

<domain>
## Phase Boundary

Make one peer-access decision taken at Engine startup the sole authority for every `tp 2`
execution path. When configuration disables direct peer access, the Engine neither probes nor
enables P2P and actively clears any existing CUDA-context enablement on both devices (non-fatal
best-effort); every `tp 2` family Program and transport helper reads the single effective fact on
`ExecutionContext` instead of re-probing or re-enabling P2P; and startup status distinguishes
active P2P, driver-denied/mapping-failed P2P, and configured disable while transport status lines
report the actual selected paths. Existing host-staged/copy/mailbox transports, kernels, and
arithmetic are reused unchanged; documentation/guards/gate consolidation remain Phase 3.

</domain>

<decisions>
## Implementation Decisions

### Status shape and log phrases
- **D-01:** Keep the existing `LoadSummary::peer_access` boolean (active direct P2P) and add
  `bool peer_access_disabled` to `LoadSummary` in `include/ninfer/types.h`. Active P2P:
  `peer_access=true`; configured disable: `peer_access=false, peer_access_disabled=true`;
  driver-denied/mapping-failed: `peer_access=false, peer_access_disabled=false` (mapping failure
  keeps its existing startup stderr explanation). At tp 1 both fields are always `false`
  regardless of `--no-tp-p2p`/`allow_peer_access`/`NINFER_TP_P2P`, matching Phase 1 D-03.
- **D-02:** Configured disable uses the distinct phrase
  `p2p off (disabled by configuration; host-staged copies)`. Automatic/driver-denied off keeps
  `p2p off (host-staged copies)`; mapping failure keeps its current stderr explanation. Preserve
  the existing `p2p on` / `p2p off (...)` prefix because `bench/capy_flash/ladder.py` parses
  `\bp2p (on|off[^\n]*)` from server logs.

### CLI/perplexity startup surface
- **D-03:** Add one shared tp 2 peer-access mode line in
  `StartupLogRenderer::engine_ready(const LoadSummary&)` (called by `ninfer`, `ninfer-perplexity`,
  and `ninfer-serve`). The shared line reports only the P2P mode phrase — not the detailed
  capture/eager transport lines. `src/serve/operational_log.cpp` keeps its captured all-reduce,
  mailbox probe, eager transport, and capacity lines but drops the duplicated `p2p ...` text from
  its `tensor parallel` capacity line. No tp 2 line at tp 1.

### Active-disable contract
- **D-04:** When configured disabled at tp 2, do not call `cudaDeviceCanAccessPeer` and never call
  `cudaDeviceEnablePeerAccess`. Synchronize both devices first, then call
  `cudaDeviceDisablePeerAccess` in both directions; treat `cudaErrorPeerAccessNotEnabled` as
  success and clear the sticky CUDA error.
- **D-05:** Unexpected failures during active disable (sync, disable, or sticky-error clearing)
  never fail startup, but emit a clear warning naming the device(s) and CUDA error rather than
  silently reporting P2P off while direct peer access might still be active.
- **D-06:** Peer access is CUDA-context/process-wide. Document the existing one-resident-Engine-per-
  device-pair assumption instead of adding a registry/refcount; active disable applies at every
  Engine startup, sequential unload/reload works (a later Engine with policy allowing P2P
  re-enables), and tests cover Engine A enabled followed by Engine B disabled in one process.

### Test seam and ops boundary
- **D-07:** Put peer-access policy application in a CUDA-free unit whose driver operations (sync,
  can-access, enable, disable, error get/clear) are supplied as a small injectable function
  table/interface. Production binds the real CUDA runtime functions in a `.cu` file; the host test
  binds fakes that record calls and verify disabled mode does no probe/enable, syncs then disables
  both directions, tolerates `NotEnabled`, and warns on other errors. Add a guarded real-CUDA/GPU
  test where available.
- **D-08:** Expose the single effective peer-access fact on `ExecutionContext`
  (`src/core/device.h`) and have every Program and transport helper read it; remove all
  `ops::enable_peer_access` re-probe/re-enable calls from production Programs. Replace
  `ops::enable_peer_access` with the policy-aware ops entry point backed by the injectable seam.
  `HostExchange::receive_by_kernel_` derives from the effective fact (`!ec.peer_access`) instead of
  `pair_can_access_peer`, so `NINFER_TP_XIN_KERNEL` keeps its documented non-P2P receive-kernel
  semantics on a capable pair whose peer access is configured off.
- **D-09:** Migrate GPU Op tests and model test drivers that need real direct P2P to the
  policy-aware ops helper with allow=true; host decision tests set the `ExecutionContext` fact
  directly. Remove the policy-bypassing `ops::enable_peer_access` helper.
- **D-10:** Host-test every family's eager transport decision under disabled P2P. Extend the
  Qwen3.5 and Mistral 5 `eager_transport.h` tests, and extract the identical Glimmer/Inkling lane
  HostExchange-vs-direct choice into a small CUDA-free helper (under `src/models/lanes/` or an
  equivalent shared location) used by both and host-tested. Keep transport selection
  family-explicit; the shared code only holds the identical lane-family decision.

### Transport semantics and reporting
- **D-11:** Keep the existing transport status vocabulary on `LoadSummary`
  (`tp_transport`, `tp_eager_transport`, `tp_prefill_overlap`: `mailbox`, `copies`,
  `pinned host exchange`, `direct peer copies`, `pinned host lanes + slices`, etc.) and ensure it
  reflects the actual selected paths under disabled P2P. Do not add a new transport, kernel, or
  arithmetic path; the pinned-host mailbox remains independent of the P2P toggle.

### Requirements locked by REQUIREMENTS.md / ROADMAP.md (not re-asked)
- **ENG-02:** When disabled, the Engine neither enables P2P nor leaves existing context
  enablement active on either device; disabling an enabled pair is non-fatal best-effort.
- **ENF-01:** One effective startup decision on `ExecutionContext`; Qwen3.5, Mistral 5, Inkling 2,
  and Glimmer `tp 2` Programs and transport helpers read it instead of re-probing/re-enabling.
- **ENF-02:** Disabled mode consistently selects existing non-P2P transports (HostExchange/staged
  copies, direct peer lanes off except the existing test-only override, pinned-host mailbox
  unchanged); no new transport/kernel/arithmetic.
- **RPT-01:** `LoadSummary`/startup output distinguish active P2P, driver-denied/mapping-failed
  P2P, and configured disable; transport status lines report actual paths; CLI/perplexity startup
  surfaces the selected mode at tp 2.
- **Diagnostic switches under disabled P2P (ROADMAP SC5):** `--elastic`,
  `NINFER_TP_HOST_EXCHANGE`, `NINFER_TP_PEER_OVERLAP` (`=force` still attaches only driver-staged,
  test-only lanes with `peer_lanes_direct=false`, never direct P2P), and `--no-tp-mailbox` keep
  their documented semantics subordinate to the P2P policy.

### Agent's Discretion
- Exact names/signatures of the policy-aware ops entry point, `ExecutionContext` field/accessor,
  injectable driver-operations type, and warning message/stream for disable failures.
- Exact placement/ordering of the shared tp 2 startup line relative to existing `engine_ready`
  lines, and whether the lane-family helper lives in `src/models/lanes/` or per-family headers.
- Test target/file names and how guarded real-CUDA tests are registered/skipped (repo convention:
  exit 77 when devices are missing).

</decisions>

<canonical_refs>
## Canonical References

**Downstream agents MUST read these before planning or implementing.**

### Product requirements and planning
- `.planning/PROJECT.md` — milestone goal, key decisions, constraints, P2P hardware gap.
- `.planning/REQUIREMENTS.md` — ENG-02, ENF-01, ENF-02, RPT-01; deferred v2 RPT-02/CLI-03 and out-of-scope list.
- `.planning/ROADMAP.md` — Phase 2 goal, five success criteria, and planned split (02-01 ops boundary/active disable, 02-02 family migration, 02-03 status/reporting/tests).
- `.planning/STATE.md` — current position, Phase 1 decisions, known CMake configure blocker, hardware gap.
- `.planning/phases/01-configurable-p2p-policy-surface-and-precedence/01-CONTEXT.md` — Phase 1 D-01–D-04 (precedence, strict env, tp1 no-op, normalized concrete permission).
- `.planning/research/SUMMARY.md` — recommended seams, pitfalls, status/log guidance, hardware-gap caveats.
- `.planning/research/PITFALLS.md` — pitfalls 1–5 (Program re-probe, context-sticky enable, capability probes, precedence, default noise/overclaim).
- `.planning/codebase/ARCHITECTURE.md` — Engine/Core/Ops/Models ownership and startup path.
- `.planning/codebase/STACK.md`, `.planning/codebase/TESTING.md` — build/test/toolchain and test conventions.

### Public API, Engine startup, and option resolution
- `include/ninfer/types.h` — `EngineOptions::allow_peer_access` (~568), `LoadSummary` (~1783, `peer_access`, `tp_transport`, `tp_eager_transport`, `tp_prefill_overlap`); add `peer_access_disabled`.
- `include/ninfer/engine.h` — public Engine facade and `load_summary()`.
- `src/runtime/engine/engine_options.h`, `src/runtime/engine/engine_options.cpp` — `normalize_engine_options` resolves `allow_peer_access` to concrete bool at tp 2 (Phase 1).
- `src/runtime/engine/engine.cpp` — `initialize_execution` (~25) and `Engine::Impl` (~132) own startup policy application and populate `LoadSummary`.
- `src/core/device.h` — `ExecutionContext` struct (`dev[2]`, `tp`, ~59) where the effective fact is exposed.
- `src/core/device.cu` — `ExecutionContext` constructor (~88), `memcpy_device_async` (~61, uses `cudaMemcpyPeerAsync`; do not change to break VMM paths).

### Ops boundary and transports
- `include/ninfer/ops/allreduce.h` — `enable_peer_access` declaration/comments (~99–107), `PeerEvents`, `HostExchange`, `PeerLanes`.
- `src/ops/common/allreduce.cu` — `enable_peer_access` (~220), `pair_can_access_peer` (~376), `HostExchange` constructor `receive_by_kernel_` (~467), `pull_peer` (~73).
- `include/ninfer/ops/peer_mailbox.h`, `src/ops/common/peer_mailbox.cu` — pinned-host mailbox transport, independent of P2P; unchanged semantics.

### Model Programs and transport decisions
- `src/models/qwen3_5/program/tp2/program_impl_tp2.cpp` — `construct_tensor_parallel` calls `ops::enable_peer_access` (~221) and `tp2_eager_transport` (~223), reports `eager_transport`/`prefill_overlap` (~272–280).
- `src/models/qwen3_5/program/tp2/eager_transport.h` — CUDA-free Qwen3.5 eager decision table (peer access, elastic KV, env switches).
- `src/models/mistral5/program/tp2/program_impl_tp2.cpp` — `construct_tensor_parallel` calls `ops::enable_peer_access` (~119) and `tp2_eager_transport` (~120), reports `eager_transport` (~174).
- `src/models/mistral5/program/tp2/eager_transport.h` — CUDA-free Mistral 5 eager decision table.
- `src/models/inkling2/program/execution.cpp` — inline `ops::enable_peer_access` / `if (!peer_access)` HostExchange branch (~145–165), `tp_transport()` status (~635–665).
- `src/models/glimmer/program/execution.cpp` — inline `ops::enable_peer_access` / `if (!peer_access)` HostExchange branch (~153–170), `tp_transport()` status (~620–645).
- `src/models/context/program.h` — `TpTransportStatus` (~577–604); `src/models/lanes/program.h` — lanes `TpTransportStatus` (~34–45).
- `src/models/qwen3_5/instance.cpp`, `src/models/mistral5/instance.cpp`, `src/models/lanes/instance.h` — copy program transport status into `LoadSummary`.

### Startup status and product surfaces
- `src/product/logging/startup_log.h`, `src/product/logging/startup_log.cpp` — `StartupLogRenderer::engine_ready(const LoadSummary&)` (~284), shared by CLI/perplexity/serve.
- `src/serve/operational_log.cpp` — `log_tensor_parallel` (~181–246) emits `tensor parallel | ... | p2p ...` and transport lines; remove duplicated p2p text.
- `apps/cli/main.cpp`, `apps/perplexity/main.cpp`, `apps/serve/main.cpp` — call `startup_log.engine_ready(...)`; perplexity result header prints `tp 2 on devices A,B`.
- `bench/capy_flash/ladder.py` — parses `p2p (on|off...)` from server startup log (~159).

### Tests, guards, and verification
- `tests/test_engine_options.cpp` — Phase 1 precedence matrix; sets/restores `NINFER_TP_P2P`.
- `tests/test_tp2_eager_transport.cpp` — CUDA-free Qwen3.5 eager decision matrix.
- `tests/cmake/RuntimeTests.cmake` — host test registration (e.g., `ninfer_tp2_eager_transport_test`).
- `tests/ops/test_allreduce.cpp` (~844) and `tests/ops/test_allreduce_f32.cpp` + other split Op tests — call `ops::enable_peer_access`.
- `tests/models/qwen3_5/test_text_context_tp2.cpp`, `glimmer_tf_driver.cpp`, `inkling2_tf_driver.cpp`, `inkling2_vision_driver.cpp`, `m5_tf_driver.cpp`, `drafter_replay.cpp` — model test drivers call `ops::enable_peer_access`.
- `tools/tp2/gate.sh` — TP2 behavior-preservation gate (default and with extra flags in Phase 3).
- `tools/check_docs.py`, `tools/check_ratchets.py`, `tools/ratchets/getenv.allow` — guards owed in Phase 3.

### Maintainer and user authorities
- `docs/maintainer/tensor-parallel.md` §1, §4.3, §4.6 — current P2P probing/enable behavior, eager transport decision, reporting.
- `docs/maintainer/engine-architecture.md` — Engine/Core/Ops/Models ownership boundaries.
- `docs/serving/options.md` — Two GPUs section and documented `p2p on`/`p2p off (host-staged copies)` startup line (~360–375).
- `docs/capy-flash/diagnostics.md` — `NINFER_TP_P2P` row (~197), `NINFER_TP_XIN_KERNEL` row (~82).
- `docs/cli.md`, `docs/perplexity.md` — user docs for `--no-tp-p2p` (full updates Phase 3).

</canonical_refs>

<code_context>
## Existing Code Insights

### Reusable Assets
- `ExecutionContext` (`src/core/device.h`) is already passed to every Program and transport Op; adding the effective fact there reaches Qwen3.5, Mistral 5, Inkling 2, Glimmer, `HostExchange`, and test drivers without new option plumbing.
- `StartupLogRenderer::engine_ready(const LoadSummary&)` is already called by all three entry points, making it the single place for the shared tp 2 P2P mode line.
- Existing CUDA-free decision headers (`qwen3_5/program/tp2/eager_transport.h`, `mistral5/program/tp2/eager_transport.h`) and the exhaustive host matrix in `tests/test_tp2_eager_transport.cpp` are the pattern to extend for disabled P2P.
- `runtime::normalize_engine_options` already yields a concrete `allow_peer_access` bool at tp 2, so Engine startup can tell configured disable without re-reading env.
- `LoadSummary` is patched in `Engine::Impl` after `family->load_summary()` (e.g., `load.peer_access`, `load.cuda_sync_mode`), so the new status fields attach at the same point.
- Link-time wrapper test pattern (`PeerMailbox::hang_reported()` used by `ninfer_serve_tp_transport_recovery_real_test`) exists if a guarded real-path test needs injection.

### Established Patterns
- Family transport decisions are explicit per family; shared code lives only where behavior is identical (`src/models/lanes/` for the lane families).
- Option/override precedence resolves once at the Engine boundary; strict invalid configuration throws and names the variable/values; startup-only best-effort operations warn rather than abort.
- Startup status lines keep stable prefixes for tools (`p2p on`/`p2p off...`); detailed transport lines live in `operational_log.cpp` for serve.
- Host tests are pure C++ (CUDA-free) and manipulated env/argv directly; GPU tests skip with exit 77 when devices are missing.

### Integration Points
- `Engine::Impl` constructor: replace `initialize_execution(options, peer_access)` bool out-param flow with policy-aware application that sets the `ExecutionContext` fact and returns/records whether P2P is active; then set `load.peer_access` and `load.peer_access_disabled`.
- `ExecutionContext::ExecutionContext(...)` currently sets only devices/tp; ensure the fact has a safe default (`false`) until Engine startup/test setup sets it.
- Four Program construction sites (`qwen3_5`, `mistral5`, `inkling2`, `glimmer`) must stop calling `ops::enable_peer_access` and read `execution.peer_access`.
- `HostExchange` constructor must replace `pair_can_access_peer` with the `ExecutionContext` fact; `pair_can_access_peer` has no other production caller.
- `memcpy_device_async`/`pull_peer` rely on the CUDA context state; active disable makes the driver stage them through host memory — do not change their APIs or replace `cudaMemcpyPeerAsync`.
- `ops::enable_peer_access` call sites in Op tests and model test drivers must move to the new policy-aware helper (allow=true) or set the fact directly in host tests.
- `LoadSummary` fields are copied/consumed by `src/serve/operational_log.cpp`, `src/product/logging/startup_log.cpp`, `apps/perplexity/main.cpp`, and tests; update comments/existing assertions accordingly.
- `bench/capy_flash/ladder.py` regex constrains the configured-disable phrase to start with `p2p off`.

</code_context>

<specifics>
## Specific Ideas

- The user chose the minimal public status representation: keep `peer_access`, add `peer_access_disabled`; no enum/mode vocabulary.
- The user explicitly chose to preserve the existing "driver-denied/mapping-failed" phrase and only add a distinct phrase for configured disable, matching RPT-01's example wording.
- The user chose `StartupLogRenderer::engine_ready` as the single shared surface for CLI/perplexity/serve mode reporting, with serve-specific transport detail staying in `operational_log.cpp`.
- The user chose a deliberately strong active-disable path: no capability probe in disabled mode, sync both devices first, disable both directions, tolerate `NotEnabled`, warn on unexpected failures, and document the single-resident-Engine assumption.
- The user chose an injectable CUDA-free driver-operations seam for deterministic host tests over a link-time wrapper or GPU-only coverage.
- The user chose host-level decision coverage for every family, including extracting the identical Glimmer/Inkling lane choice into a shared CUDA-free helper.

</specifics>

<deferred>
## Deferred Ideas

- No new deferred ideas from this discussion. Existing REQUIREMENTS.md v2/out-of-scope items remain deferred: machine-readable P2P mode/reason fields in `server_start` JSONL (RPT-02), value-form `--tp-p2p auto|off` (CLI-03), runtime/mid-service P2P toggling, new P2P-off transports/kernels/arithmetic, per-family/per-transport flags, auto-disabling the pinned-host mailbox, and forcing P2P on when unsupported.
- Documentation updates, `tools/check_docs.py`/`tools/check_ratchets.py` guard compliance, and `tools/tp2/gate.sh` evidence consolidation belong to Phase 3.

</deferred>

---

*Phase: 02-Engine-Level Enforcement and Transport Selection*
*Context gathered: 2026-12-25*
