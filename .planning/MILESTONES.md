# Milestones

## v1.0 P2P Policy (Shipped: 2026-12-27)

**Delivered:** Configurable Engine-level CUDA direct-P2P policy for `tp 2` with tri-state option/env/CLI precedence, authoritative startup enforcement, truthful status reporting, canonical documentation, and host/guarded-CUDA verification evidence.

**Phases completed:** 1-3 (3 phases, 16 plans, 33 tasks)

**Key accomplishments:**
- Added tri-state EngineOptions::allow_peer_access and strict tp-2 NINFER_TP_P2P resolution before the cache early return, with host smoke coverage, getenv allowlist, and diagnostics row.
- Added disable-only `--no-tp-p2p` to `ninfer` and `ninfer-perplexity` with tp-2 gating, help/docs coverage, and shared `apply_allow_peer_access` EngineOptions mapping.
- Added disable-only `--no-tp-p2p` to `ninfer-serve` with tp-2 gating, help/docs coverage, and `to_engine_options` mapping through the shared `apply_allow_peer_access` helper.
- Expanded host tests now cover the full option/environment/tp/cache resolution matrix, `--no-tp-p2p` parser/help/mapping behavior across CLI, perplexity, and serve, and isolated environment restoration.
- Engine startup now applies one CUDA-free peer-access policy through ops::apply_peer_access, actively disables context P2P when configured off, and publishes ExecutionContext::peer_access with host and guarded real-CUDA coverage.
- Four family tp 2 Programs now read ExecutionContext::peer_access, and six model test drivers set it via ops::apply_peer_access(..., true) before constructing any transport.
- Six GPU Op tests now set ExecutionContext::peer_access through ops::apply_peer_access(ec, true) before constructing any transport.
- All eleven GPU Op tests now set the effective peer-access fact through `ops::apply_peer_access(ec, true)`, and the policy-bypassing `ops::enable_peer_access` helper is fully removed from the ops header and CUDA binding.
- HostExchange now selects its receive kernel from the effective peer-access fact through a host-tested predicate, the raw capability probe is removed, and Inkling 2 and Glimmer share one CUDA-free HostExchange attachment predicate.
- Startup status now distinguishes active P2P, configured disable, and driver-denied/mapping-failed P2P through one shared tp 2 mode line and warning channel, with the duplicated serve p2p fragment removed and disabled-P2P transport decisions host-tested across Qwen3.5, Mistral 5, and the shared lane helper.
- Moved three 2x RTX 5060 Ti P2P reports into docs/reports and made docs/serving/options.md the canonical --no-tp-p2p/NINFER_TP_P2P contract, with concise parity notes in cli.md, perplexity.md, diagnostics.md, README, and ninfer help
- Completed the P2P-policy documentation and help contract with concise guide parity, a shipped-policy maintainer authority rewrite, hardware-scope and known-regression disclosures, and concise serve/perplexity help
- Repaired the ninfer_shared whole-archive CMake blocker, rebuilt the working tree with all eight D-08 P2P tests green, generated the synthetic golden model, ran three TP2 gate invocations with explicit artifact-missing and tool gaps recorded, and consolidated the evidence in the GSD phase verification artifact
- Corrected the canonical and parity P2P-disable documentation to separate the timing-only/token-equivalent contract from what the 2x RTX 5060 Ti runs measured, qualify expert-offload token-equivalence on unchanged expert residency, record exact direct-P2P-on/off equivalence as unverified remaining work, and state the shipped diagnostic-switch override semantics and device-to-device copy scope
- Accepted `--no-tp-p2p` as a tp 1 golden-runner no-op, eliminated the disk-KV test's concurrent filesystem-stat race, and re-ran the disabled-mode TP2 gate to an honest RESULT PASS with the prior failing summary preserved

**Stats:**
- 69 files changed (+2,590 / −151 lines)
- 3 phases, 16 plans, 33 tasks
- 3 days from start to ship (2026-12-25 → 2026-12-27)
- 35 commits in the milestone range

**Git range:** `8d11569a` (feat 01-01) → `0db91576` (docs 03-06)

**Verification overrides:**
- Known verification overrides: 0 newly acknowledged, 0 carried forward
- Closeout type: `override_closeout` — no `v1.0-MILESTONE-AUDIT.md` existed; Phase 1 verification was stale after later Phase 3 documentation changes (Phase 2 and Phase 3 verification passed). User confirmed proceeding with these overrides.
- Known gaps: exact full-model direct-P2P-on/off equivalence remains unverified on maintainer hardware (2× RTX 5070 Ti lacks P2P); advisory Phase 3 review warnings remain open (0 critical).

**What's next:** Start the next milestone via `/gsd-new-milestone` — candidates include deferred RPT-02/CLI-03 requirements and the direct-P2P hardware equivalence gap.

---
