# Phase 2: Engine-Level Enforcement and Transport Selection - Discussion Log

> **Audit trail only.** Do not use as input to planning, research, or execution agents.
> Decisions are captured in CONTEXT.md — this log preserves the alternatives considered.

**Date:** 2026-12-25
**Phase:** 2-Engine-Level Enforcement and Transport Selection
**Areas discussed:** Status shape and phrases, CLI/perplexity startup surface, Active-disable contract, Test seam and coverage

---

## Status shape and phrases

| Option | Description | Selected |
|--------|-------------|----------|
| Bool + disabled flag (Recommended) | Keep `LoadSummary::peer_access`; add `peer_access_disabled`; driver reason remains in existing stderr line | ✓ |
| Mode enum/reason | New `PeerAccessStatus` enum or mode string with active/driver_denied/mapping_failed/disabled | |
| Bool + reason string | `peer_access` + `peer_access_disabled` + `peer_access_reason` string | |

**User's choice:** Bool + disabled flag (Recommended)
**Notes:** Active = `peer_access=true`; configured disable = `peer_access=false, peer_access_disabled=true`; driver-denied/mapping-failed = both flags false (reason stays stderr).

| Option | Description | Selected |
|--------|-------------|----------|
| Distinct config phrase only (Recommended) | `p2p off (disabled by configuration; host-staged copies)`; auto denial keeps `p2p off (host-staged copies)` | ✓ |
| Reason word in every phrase | Separate driver-denied and mapping-failed phrases in the main line | |
| Separate disable line | Existing line unchanged, extra line for configured disable | |

**User's choice:** Distinct config phrase only (Recommended)
**Notes:** Preserve `p2p on` / `p2p off (...)` prefix parsed by `bench/capy_flash/ladder.py`.

| Option | Description | Selected |
|--------|-------------|----------|
| Both false at tp 1 (Recommended) | `peer_access=false` and `peer_access_disabled=false` regardless of P2P config | ✓ |
| Reflect config flag at tp 1 | `peer_access_disabled=true` at tp 1 when disable configured | |

**User's choice:** Both false at tp 1 (Recommended)
**Notes:** Consistent with Phase 1 D-03 (tp 1 skips P2P configuration entirely).

---

## CLI/perplexity startup surface

| Option | Description | Selected |
|--------|-------------|----------|
| Shared startup line (Recommended) | Shared tp 2 mode line in `StartupLogRenderer::engine_ready`; remove duplicate p2p text from serve operational log | ✓ |
| Per-app output | Add mode line separately in CLI/perplexity apps, serve unchanged | |
| Shared phrase helper | Shared phrase formatter called at each app's current output location | |

**User's choice:** Shared startup line (Recommended)
**Notes:** All three entry points call `StartupLogRenderer::engine_ready`.

| Option | Description | Selected |
|--------|-------------|----------|
| P2P mode only (Recommended) | Shared line reports only P2P mode phrase; detailed transport lines stay in serve `operational_log.cpp` | ✓ |
| Mode plus transport paths | Shared renderer also emits captured/eager transport status lines for all entry points | |

**User's choice:** P2P mode only (Recommended)
**Notes:** Serve keeps captured all-reduce, mailbox probe, eager transport, and capacity lines.

---

## Active-disable contract

| Option | Description | Selected |
|--------|-------------|----------|
| Sync both devices first (Recommended) | `cudaDeviceSynchronize` both ranks before `cudaDeviceDisablePeerAccess` both directions | ✓ |
| Disable without sync | Call disable directly assuming prior work idle | |

**User's choice:** Sync both devices first (Recommended)
**Notes:** Startup-only cost; drains prior Engine/embedded caller work before context-level change.

| Option | Description | Selected |
|--------|-------------|----------|
| Warn but continue (Recommended) | Non-fatal; warn with device(s) and CUDA error on unexpected failures | ✓ |
| Silent best-effort | Ignore all unexpected sync/disable errors after clearing sticky error | |

**User's choice:** Warn but continue (Recommended)
**Notes:** `cudaErrorPeerAccessNotEnabled` treated as success; unexpected failures visible but never fail startup.

| Option | Description | Selected |
|--------|-------------|----------|
| Document single-Engine assumption (Recommended) | No registry/refcount; document process-wide context nature; tests sequential Engine A (enabled) then Engine B (disabled) | ✓ |
| Guard concurrent Engines | Process-wide registry/refcount to reject or track concurrent Engines | |

**User's choice:** Document single-Engine assumption (Recommended)
**Notes:** Keeps existing one-resident-Engine product model and avoids process-global mutable state.

| Option | Description | Selected |
|--------|-------------|----------|
| No probe, always disable (Recommended) | Skip `cudaDeviceCanAccessPeer` in disabled mode; always sync + disable both directions | ✓ |
| Probe before disable | Only call disable when both directions report capability | |

**User's choice:** No probe, always disable (Recommended)
**Notes:** Guarantees stale enablement is cleared regardless of capability reporting.

---

## Test seam and coverage

| Option | Description | Selected |
|--------|-------------|----------|
| Injectable driver seam (Recommended) | CUDA-free policy unit with driver-operation function table; production binds CUDA runtime, host test binds recording fakes; plus guarded real-CUDA test | ✓ |
| Link-time wrapper hook | Keep direct CUDA calls; test via wrapper/interposition like mailbox hang hook | |
| Guarded GPU test only | Test only against real CUDA APIs with skip 77 without devices | |

**User's choice:** Injectable driver seam (Recommended)
**Notes:** Host test proves no probe/enable when disabled, sync+disable both, NotEnabled tolerance, warning on errors.

| Option | Description | Selected |
|--------|-------------|----------|
| Host-test every family decision (Recommended) | Extend Qwen3.5/Mistral 5 headers/tests; extract identical Glimmer/Inkling lane choice into CUDA-free helper and host-test | ✓ |
| Existing headers + Engine tests | Keep inline Glimmer/Inkling branches; cover via guarded/Engine tests | |
| Per-family headers | Extract separate CUDA-free decision headers for Glimmer and Inkling 2 | |

**User's choice:** Host-test every family decision (Recommended)
**Notes:** Shared helper may live under `src/models/lanes/` or equivalent shared location.

| Option | Description | Selected |
|--------|-------------|----------|
| Migrate all to policy helper (Recommended) | Replace `ops::enable_peer_access` with policy-aware helper; Engine and GPU Op tests/model drivers call it (allow=true); host decision tests set fact directly | ✓ |
| Keep enable helper for tests | Retain policy-bypassing `enable_peer_access` only for tests | |
| Set fact directly in tests | Test drivers assign fact without enabling real P2P | |

**User's choice:** Migrate all to policy helper (Recommended)
**Notes:** Removes the policy-bypassing enable helper from production headers.

---

## Agent's Discretion

- Exact API names/signatures for the policy-aware ops entry point, `ExecutionContext` fact accessor, and injectable driver-operations type.
- Exact warning text/stream for unexpected active-disable failures.
- Placement/ordering of shared tp 2 startup line; exact location of lane-family decision helper.
- Test target/file naming and guarded real-CUDA test registration.

## Deferred Ideas

- No new deferred ideas from discussion; existing v2/out-of-scope items in REQUIREMENTS.md remain deferred (RPT-02 JSONL fields, CLI-03 value flag, runtime toggle, new transports, per-family flags, mailbox auto-disable).
- Documentation updates and guard/gate evidence remain Phase 3.
