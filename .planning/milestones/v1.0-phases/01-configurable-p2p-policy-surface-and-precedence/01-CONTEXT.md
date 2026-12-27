# Phase 1: Configurable P2P Policy Surface and Precedence - Context

**Gathered:** 2026-12-25
**Status:** Ready for planning

<domain>
## Phase Boundary

Expose the Engine-level direct peer-to-peer (P2P) disable policy through the public
`EngineOptions`, the `ninfer`, `ninfer-serve`, and `ninfer-perplexity` command lines, and the
`NINFER_TP_P2P` environment variable, with strict validation and deterministic precedence.
Automatic driver-gated P2P detection remains the default; no enforcement, transport change, status
reporting, or full user documentation is delivered in this phase (Phases 2 and 3).

</domain>

<decisions>
## Implementation Decisions

### Policy resolution and precedence
- **D-01:** Explicit configuration wins and skips the environment: when
  `EngineOptions::allow_peer_access` is set or `--no-tp-p2p` is passed, normalization does not read
  or validate `NINFER_TP_P2P`; a malformed environment value is ignored because explicit config has
  precedence.
- **D-02:** `NINFER_TP_P2P` parsing is strict and case-sensitive: unset or empty string means
  automatic, exactly `auto` means automatic, exactly `off` means disabled. Leading/trailing
  whitespace, uppercase variants, `on`, `force`, and every other value fail startup with an error
  naming the variable and the accepted values (`auto`, `off`). No parser accepts `on`/`force`.
- **D-03:** At `--tp 1` all P2P configuration is ignored: normalization skips reading and validating
  `NINFER_TP_P2P`, and `--no-tp-p2p` is accepted without being recorded on the parser options struct.
  An explicit `EngineOptions::allow_peer_access` supplied by an embedder at tp 1 is accepted and
  ignored by execution. This clarifies the scope of ENV-01: its "any other value fails startup"
  validation applies when P2P configuration is relevant (tp 2).
- **D-04:** At tp 2, `runtime::normalize_engine_options` resolves `EngineOptions::allow_peer_access`
  to a concrete `bool`: `true` for automatic/unset, empty environment, `NINFER_TP_P2P=auto`, or
  explicit `true`; `false` for explicit `false` or `NINFER_TP_P2P=off`. Therefore
  `Engine::options().allow_peer_access` reports the effective permission (the distinction between
  automatic and explicit `true` is not retained after normalization). At tp 1 no environment
  resolution is performed.

### Requirements locked by REQUIREMENTS.md (not re-asked)
- **ENG-01:** Public `EngineOptions::allow_peer_access` is `std::optional<bool>`: unset consults
  the environment then automatic detection, `true` permits driver-gated P2P, `false` disables direct
  P2P; accepted and ignored at tp 1.
- **ENV-01:** `NINFER_TP_P2P` is read once during option normalization, including for causal
  scoring through `ninfer-perplexity` (the normalization seam's disabled-context-cache early return
  must not bypass resolution at tp 2).
- **PREC-01:** Precedence is explicit Engine option/CLI flag > `NINFER_TP_P2P` > automatic default.
  Explicit allow/auto never forces P2P when the driver reports it unsupported; no parser accepts
  `on`/`force`.
- **CLI-01 / CLI-02:** `ninfer`, `ninfer-serve`, and `ninfer-perplexity` accept `--no-tp-p2p`,
  document it in `--help` and usage text (`docs/perplexity.md` for perplexity), propagate explicit
  disable to `EngineOptions` (including across serve unload/reload via `to_engine_options`), and
  accept it as a no-op at `--tp 1`.

</decisions>

<canonical_refs>
## Canonical References

**Downstream agents MUST read these before planning or implementing.**

### Product requirements and planning
- `.planning/PROJECT.md` — milestone goal, key decisions, constraints, hardware gap.
- `.planning/REQUIREMENTS.md` — ENG-01, CLI-01, CLI-02, ENV-01, PREC-01 and out-of-scope/v2 items.
- `.planning/ROADMAP.md` — Phase 1 goal, success criteria, and planned split (01-01 resolver, 01-02 CLI plumbing, 01-03 host tests).
- `.planning/STATE.md` — current position and milestone decisions.
- `.planning/research/SUMMARY.md` — recommended seams, precedence/validation design, pitfalls.
- `.planning/codebase/ARCHITECTURE.md` — Engine/Options ownership and startup path.
- `.planning/codebase/STACK.md` — build/toolchain, test and guard infrastructure.
- `.planning/codebase/INTEGRATIONS.md` — environment variable and serving option surfaces.

### Public API and Engine option resolution
- `include/ninfer/types.h` — `EngineOptions`, `LoadSummary`, existing optional override fields.
- `src/runtime/engine/engine_options.h` — `normalize_engine_options` contract.
- `src/runtime/engine/engine_options.cpp` — normalization seam, including the `!cache.enabled` early return before which tp 2 env resolution must occur.
- `src/runtime/engine/engine.cpp` — `Engine::Impl` normalizes options once and publishes `Engine::options()`; `initialize_execution()` consumes policy in Phase 2.
- `src/product/engine_options.h` — shared command-line option parsing/name helpers.
- `src/product/tensor_parallel_options.h` — `parse_tp`, `parse_device_id`, `resolve_tensor_parallel_devices` and existing `--tp`/`--devices` semantics.

### Entry points and CLI plumbing
- `apps/cli/options.h`, `apps/cli/options.cpp`, `apps/cli/main.cpp` — `ninfer` flag parsing, usage text, and `EngineOptions` mapping.
- `src/serve/serve_options.h`, `src/serve/serve_options.cpp` — `ninfer-serve` flag parsing, usage text, option struct.
- `src/serve/generation_service.h`, `src/serve/generation_service.cpp` — `to_engine_options()` mapping used at startup and across unload/reload.
- `apps/perplexity/options.h`, `apps/perplexity/options.cpp`, `apps/perplexity/main.cpp` — `ninfer-perplexity` flag parsing, help text, and causal-scoring `EngineOptions` mapping.
- `docs/perplexity.md` — required documentation surface for CLI-02.
- `docs/cli.md`, `docs/serving/options.md`, `docs/capy-flash/diagnostics.md` — user-facing flag/env documentation surfaces (full guide updates are Phase 3; guard requirements affect this phase's code changes).

### Guards and tests
- `tools/check_docs.py` — every serve flag parsed as `arg == "--..."` must appear in a serving option table; every `getenv("NINFER_...")` literal under `src/` must appear in diagnostics/serving docs.
- `tools/check_ratchets.py`, `tools/ratchets/getenv.allow` — new `getenv` occurrences require a deliberate allowlist update.
- `tests/test_cli_options.cpp` — host parser/help tests for `ninfer`.
- `tests/test_serve_options.cpp` — host parser/help tests for `ninfer-serve`.
- `tests/test_perplexity_options.cpp` — host parser/help tests for `ninfer-perplexity`.
- `tests/README.md`, `tools/tp2/gate.sh` — test labels/commands and TP2 gate contract.

### Maintainer authorities
- `docs/maintainer/engine-architecture.md` — Gateway/Engine/Program ownership boundaries.
- `docs/maintainer/tensor-parallel.md` — current P2P probing/enable behavior and transport decision context.

</canonical_refs>

<code_context>
## Existing Code Insights

### Reusable Assets
- `runtime::normalize_engine_options` — single Engine-option normalization seam; place tp 2 `NINFER_TP_P2P` resolution/validation at the top before the disabled-context-cache early return (causal scoring disables the cache).
- `product::parse_tp` / `product::resolve_tensor_parallel_devices` — shared `--tp`/`--devices` validation used by all three entry points; reuse to decide tp-1 no-op handling.
- `to_engine_options()` in `src/serve/generation_service.cpp` — copies `ServeOptions` into `EngineOptions` for initial load and unload/reload; add `allow_peer_access` there alongside `tp_mailbox`.
- Host parser test pattern in `tests/test_cli_options.cpp`, `tests/test_perplexity_options.cpp`, `tests/test_serve_options.cpp` (`parse`, `rejects`, `check` helpers, no GPU required).

### Established Patterns
- Option-first environment fallback: existing helpers such as `staging_region_tokens_override` and `host_pinned_limit` check the explicit option first and only read the environment when unset; aligns with D-01.
- Empty environment values are commonly treated as unset/default (e.g. `NINFER_KVRAM_REGION_TOKENS`, `NINFER_HOST_ISA`); D-02 adopts this for empty only, while keeping case-sensitive exact literals.
- Strict environment errors throw `std::invalid_argument` at the Engine boundary and name the variable and accepted values (e.g. `NINFER_HOST_ISA`).
- `EngineOptions`/`ServeOptions` use `std::optional` for explicit overrides (e.g. `vision_device`, `max_vision_tokens`) and normalization fills resolved defaults (devices, context cache capacities).
- Pure-host option tests manipulate/clear environment variables directly per case and build `argv` vectors in-process.

### Integration Points
- Public field: `EngineOptions::allow_peer_access` in `include/ninfer/types.h` (optional bool input, normalized concrete bool at tp 2 per D-04).
- Parsers: `apps/cli/options.cpp`, `src/serve/serve_options.cpp`, `apps/perplexity/options.cpp` add `--no-tp-p2p` handling and usage/help text.
- Mappings: `apps/cli/main.cpp`, `apps/perplexity/main.cpp`, `src/serve/generation_service.cpp` (`to_engine_options`) propagate explicit disable to `EngineOptions`.
- Guard feedback loop: adding `getenv("NINFER_TP_P2P")` in `src/runtime/engine/engine_options.cpp` requires documenting it in `docs/capy-flash/diagnostics.md` or serving docs and updating `tools/ratchets/getenv.allow`; adding `--no-tp-p2p` in `serve_options.cpp` requires a serving option-table row for `tools/check_docs.py`.

</code_context>

<specifics>
## Specific Ideas

- User explicitly chose strict, case-sensitive environment literals with empty string treated as automatic, and rejected the looser case-insensitive/trimmed option.
- User explicitly chose to insulate tp 1 from all P2P configuration (including malformed `NINFER_TP_P2P` and flag recording), accepting that ENV-01 validation is scoped to when P2P settings are relevant (tp 2).
- User explicitly chose concrete effective permission in `Engine::options().allow_peer_access` at tp 2 rather than preserving the automatic-vs-explicit-true distinction.

</specifics>

<deferred>
## Deferred Ideas

- No new deferred ideas from this discussion. Existing REQUIREMENTS.md v2/out-of-scope items remain deferred: `--tp-p2p auto|off` value form (CLI-03), machine-readable P2P fields in `server_start` JSONL (RPT-02), runtime/mid-service P2P toggling, new P2P-off transports/kernels, per-family/per-transport flags, and auto-disabling the pinned-host mailbox.

</deferred>

---

*Phase: 01-Configurable P2P Policy Surface and Precedence*
*Context gathered: 2026-12-25*
