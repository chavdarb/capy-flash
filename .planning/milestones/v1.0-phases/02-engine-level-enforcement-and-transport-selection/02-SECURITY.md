---
phase: "02"
slug: "engine-level-enforcement-and-transport-selection"
status: verified
threats_open: 0
asvs_level: 1
created: "2026-12-25"
---

# Phase 02 — Security

> Per-phase security contract: threat register, accepted risks, and audit trail.

---

## Trust Boundaries

| Boundary | Description | Data Crossing |
|----------|-------------|---------------|
| `EngineOptions::allow_peer_access` -> ops policy seam | The Phase 1 resolved policy boolean crosses into the single ops entry point that changes CUDA context state. | Process/Engine configuration |
| Ops policy seam -> CUDA runtime / device pair | Context-level peer enablement and active disable cross into driver state shared process-wide and sticky across Engine lifetimes. | CUDA driver state changes |
| Engine-published `ExecutionContext::peer_access` -> four family Programs | Production transport decisions read the single published fact. | Effective peer-access fact |
| `ExecutionContext::peer_access` -> HostExchange and lane-family Programs | The Engine-published effective fact drives transport selection for ops and model Programs. | Effective peer-access fact |
| Ops/model transport helpers -> CUDA transport paths | Selected transports (kernel receive vs copy receive; HostExchange vs direct lanes; mailbox) execute cross-device transfers on the device pair. | Device-to-device transfer mode |
| Model Programs and tests -> `ExecutionContext::peer_access` | The single effective fact is published here for Programs, transport helpers, and test drivers. | Effective peer-access fact |
| Op tests -> `ops::apply_peer_access` and `ExecutionContext::peer_access` | GPU qualification tests need direct P2P and must set the effective fact before constructing transports. | Test-local device setup |
| Ops API header/binding -> callers | The policy-aware entry point is the sole peer-access setup API after the legacy declaration/definition is removed. | Public ops API |
| Engine policy result -> `LoadSummary` status | Startup status fields cross from runtime to product log renderers and tools (bench ladder parser, tests). | Operator-visible status |
| `LoadSummary` -> CLI/perplexity/serve startup output | Shared `engine_ready` and serve capacity renderers turn status fields into operator-visible log text. | Log text |
| Effective `peer_access` -> model transport decision tables | Family decision tables and diagnostic env switches select transports from the startup fact. | Transport selection |

---

## Threat Register

| Threat ID | Category | Component | Severity | Disposition | Mitigation | Status |
|-----------|----------|-----------|----------|-------------|------------|--------|
| T-02-01 | Tampering / Elevation of Privilege | Policy-aware ops entry point and Engine startup wiring (`allreduce.cu`, `engine.cpp`) | high | mitigate | `initialize_execution` calls `ops::apply_peer_access` once at tp 2 with the normalized option; the CUDA binding sets `ec.peer_access = result.active`; host fake-ops tests and guarded real-CUDA test assert the effective fact. | closed |
| T-02-02 | Tampering / Repudiation | Active context disable in `src/ops/common/allreduce.cu` + `peer_access_policy.h` | high | mitigate | Disabled branch makes zero probe/enable calls, saves current device, syncs both devices, disables both directions, tolerates `PeerAccessNotEnabled` with sticky-error clearing, restores device; guarded real-CUDA test runs allow=true -> false -> true. | closed |
| T-02-03 | Denial of Service / Tampering | Unexpected sync/disable/clear failures during active disable | high | mitigate | CUDA-free policy never throws; aggregates warning naming devices and error name/string, continues best-effort on the other direction, restores device; host test injects each failure class. | closed |
| T-02-04 | Tampering | Clear-last-error status classification | medium | mitigate | `peer_clear_after` treats a clear returning success or the just-observed status as success and warns only on a different status; host tests cover tolerated and unexpected clear returns. | closed |
| T-02-05 | Repudiation | Device restoration and startup error handling | medium | mitigate | `peer_restore_device` restores the saved current device on every returning path; fake-ops test asserts restoration and no thrown exception on injected failures. | closed |
| T-02-06 | Tampering / Elevation of Privilege | `HostExchange::HostExchange` in `src/ops/common/allreduce.cu` | high | mitigate | `receive_by_kernel_` computed via `detail::host_exchange_receive_by_kernel(xin_kernel_enabled(), ec.peer_access)`; `pair_can_access_peer` removed; host predicate matrix covers all four combinations. | closed |
| T-02-07 | Tampering | Inkling 2 and Glimmer `tp 2` constructor HostExchange branch | medium | mitigate | Both families call shared CUDA-free `lanes::tp2_uses_host_exchange(execution_.peer_access)` in `src/models/lanes/tp2_transport.h`; host test covers disabled/force decision matrix. | closed |
| T-02-08 | Tampering | Shared lanes header and family boundaries | low | mitigate | Helper lives in `src/models/lanes/`; no family base class, generic transport registry, new transport/kernel/arithmetic, or P2P-gated mailbox behavior; ratchets pass. | closed |
| T-02-09 | Repudiation | `LoadSummary` status fields and `StartupLogRenderer::engine_ready` | high | mitigate | `peer_access_disabled` populated from `peer_access_result.disabled_by_configuration` (never `!peer_access`); configured-disable phrase is distinct; status tests cover three states, tp 1 silence, and warning. | closed |
| T-02-10 | Repudiation | Active-disable warning delivery | high | mitigate | Policy warning carried in `LoadSummary::peer_access_warning` and rendered via `logger->warn` in `engine_ready`; no new direct stderr occurrence (ratchet 3/3 unchanged); tests assert warning and warn level. | closed |
| T-02-11 | Tampering | P2P startup phrase contract and bench ladder parser | medium | mitigate | Shared line preserves `p2p on` / `p2p off (...)` prefix, serve duplicate removed, host tests assert the exact three phrases. | closed |
| T-02-12 | Repudiation | Transport decision matrix and status strings | medium | mitigate | Status strings remain derived from actual attached transports; host matrix covers disabled P2P, elastic KV, force, and host-exchange overrides with no new transport. | closed |
| T-02-13 | Tampering | Public `LoadSummary` field additions in `include/ninfer/types.h` | medium | mitigate | Added only the specified boolean `peer_access_disabled` and string `peer_access_warning`; existing transport fields and tp 1 false/false contract preserved and tested. | closed |
| T-02-14 | Tampering / Elevation of Privilege | Four `tp 2` Program transport decisions and six model test drivers | high | mitigate | Zero legacy helper calls under `src/models` and `tests/models`; Programs read `execution_context->peer_access` / `execution_.peer_access`; drivers call `ops::apply_peer_access(..., true)` before constructing transports; syntax checks pass. | closed |
| T-02-15 | Tampering / Elevation of Privilege | Six Op-test setup sites (allreduce, allreduce_f32, linear_split, linear_swiglu_split, proposal_head_split, output_head_split) | high | mitigate | All six use mutable `ExecutionContext` and `ops::apply_peer_access(ec, true)` before constructing transports; host checks and syntax-only compilation pass. | closed |
| T-02-16 | Tampering / Elevation of Privilege | Five remaining Op-test setup sites and the legacy ops helper declaration/definition | high | mitigate | All five Op tests migrated; legacy `ops::enable_peer_access` declaration/definition and comment references removed; `grep -Rn 'enable_peer_access' src include tests` returns zero matches; syntax checks pass. | closed |
| T-02-SC | Tampering | Package-manager installs | high | mitigate | Phase installs no packages and adds no dependencies; package-legitimacy gate not triggered. | closed |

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
| 2026-12-25 | 17 | 17 | 0 | orchestrator (ASVS L1) |

---

## Sign-Off

- [x] All threats have a disposition (mitigate / accept / transfer)
- [x] Accepted risks documented in Accepted Risks Log
- [x] `threats_open: 0` confirmed
- [x] `status: verified` set in frontmatter

**Approval:** verified 2026-12-25
