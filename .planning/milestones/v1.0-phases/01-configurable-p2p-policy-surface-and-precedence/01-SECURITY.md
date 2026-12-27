---
phase: "01"
slug: "configurable-p2p-policy-surface-and-precedence"
status: verified
threats_open: 0
asvs_level: 1
created: "2026-12-25"
---

# Phase 01 — Security

> Per-phase security contract: threat register, accepted risks, and audit trail.

---

## Trust Boundaries

| Boundary | Description | Data Crossing |
|----------|-------------|---------------|
| Process environment -> Engine normalization | Ambient `NINFER_TP_P2P` text crosses into `normalize_engine_options` at Engine construction. | Untrusted environment text |
| Embedder `EngineOptions` -> normalization | Explicit in-process configuration crosses into the same resolver and must outrank the environment. | Explicit typed option |
| CLI/serve parsers -> `EngineOptions` mapping | Parser options cross into `EngineOptions` and serve unload/reload input. | Typed option |
| Test environment mutation | Host tests manipulate `NINFER_TP_P2P` process state. | Test-local env |

---

## Threat Register

| Threat ID | Category | Component | Severity | Disposition | Mitigation | Status |
|-----------|----------|-----------|----------|-------------|------------|--------|
| T-01-01 | Tampering | `src/runtime/engine/engine_options.cpp` environment parse | high | mitigate | Exact byte comparison against null/empty/`auto`/`off`; any other value throws `std::invalid_argument` naming `NINFER_TP_P2P`, `auto`, and `off`; no silent fallback. | closed |
| T-01-02 | Tampering / Repudiation | `normalize_engine_options` explicit-option precedence | medium | mitigate | `allow_peer_access.has_value()` skips the environment read and validation; explicit values stay authoritative over malformed inherited variables. | closed |
| T-01-03 | Elevation of Privilege | `Engine` peer-access permission publication | medium | mitigate | At tp 2 normalization publishes one concrete effective boolean; Phase 1 tests assert resolution only, Phase 2 enforces no-enable/active-clear. | closed |
| T-01-04 | Tampering | `apps/cli/options.cpp`, `apps/perplexity/options.cpp` | high | mitigate | Disable-only `--no-tp-p2p` with no value; unknown flags and trailing value tokens reach existing unknown-argument paths; no `--tp-p2p`/`on`/`force`. | closed |
| T-01-05 | Tampering | `src/serve/generation_service.cpp::to_engine_options` | high | mitigate | Shared `apply_allow_peer_access` copies the optional into `EngineOptions` stored as `engine_input_` for unload/reload. | closed |
| T-01-06 | Repudiation | `ninfer` and `ninfer-perplexity` help text and `docs/perplexity.md` | low | mitigate | Help lists `--no-tp-p2p`; host option tests assert usage/help and documentation presence. | closed |
| T-01-07 | Tampering | Host test environment isolation (`tests/test_engine_options.cpp`) | medium | mitigate | RAII guard saves/unsets/restores `NINFER_TP_P2P`; cells assert `has_value()` and values; invalid cells assert exception substrings. | closed |
| T-01-08 | Repudiation | Parser and mapping regression coverage | medium | mitigate | Tests cover both flag orders, tp 1 no-op, rejected unknown/value forms, help text, shared-helper mapping, and `to_engine_options`. | closed |
| T-01-09 | Tampering | `ninfer_serve_options_test` source-scan help check | low | mitigate | Existing source scan requires a two-space help line for parsed flags; assertions keep branch and help aligned. | closed |
| T-01-10 | Tampering | `src/serve/serve_options.cpp` and `docs/serving/options.md` | high | mitigate | Disable-only flag with no value; unknown/trailing tokens rejected; source-scan help test and `check_docs.py` enforce help and option table row. | closed |
| T-01-SC | Tampering | Package-manager installs | high | mitigate | Phase 1 installs no packages and adds no dependencies. | closed |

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
| 2026-12-25 | 11 | 11 | 0 | orchestrator (ASVS L1) |

---

## Sign-Off

- [x] All threats have a disposition (mitigate / accept / transfer)
- [x] Accepted risks documented in Accepted Risks Log
- [x] `threats_open: 0` confirmed
- [x] `status: verified` set in frontmatter

**Approval:** verified 2026-12-25
