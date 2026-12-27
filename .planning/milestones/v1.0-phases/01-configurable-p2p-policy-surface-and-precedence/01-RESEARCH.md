<user_constraints>
## User Constraints (from CONTEXT.md)

### Locked Decisions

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

### the agent's Discretion
None separately recorded in `01-CONTEXT.md`; the policy semantics are fully locked above. Implementation mechanics (exact error string wording, helper placement, test file/target naming, and the minimal Phase 1 doc rows required by guards) are left to planning.

### Deferred Ideas (OUT OF SCOPE)
- No new deferred ideas from this discussion. Existing REQUIREMENTS.md v2/out-of-scope items remain deferred: `--tp-p2p auto|off` value form (CLI-03), machine-readable P2P fields in `server_start` JSONL (RPT-02), runtime/mid-service P2P toggling, new P2P-off transports/kernels, per-family/per-transport flags, and auto-disabling the pinned-host mailbox.

</user_constraints>

<phase_requirements>
## Phase Requirements

| ID | Description | Research Support |
|----|-------------|------------------|
| ENG-01 | Public `EngineOptions::allow_peer_access` is `std::optional<bool>`: unset consults the environment then automatic detection, `true` permits driver-gated P2P, `false` disables direct P2P; accepted and ignored at tp 1. | Add the field to `include/ninfer/types.h` near the TP fields; resolve it in `runtime::normalize_engine_options` at tp 2; no enforcement change in Phase 1 (Phase 2 consumes it). §Standard Stack, §Architecture Patterns. |
| ENV-01 | `NINFER_TP_P2P` is read once during option normalization: `auto`/unset automatic, `off` disabled, any other value fails startup naming variable + accepted values; applies to all entry points including causal scoring. | Single literal `std::getenv("NINFER_TP_P2P")` in `src/runtime/engine/engine_options.cpp` placed before the `!cache.enabled` early return; strict validation; covers `ninfer` (cache disabled), `ninfer-perplexity`/`CausalScoring` (cache disabled), and embedding. §Pitfalls 1, 4; §Code Examples. |
| CLI-01 | `ninfer` and `ninfer-serve` accept `--no-tp-p2p`, document it in `--help`/usage, propagate explicit disable to `EngineOptions`, and accept it as a no-op at `--tp 1`. | Add optional field + parser branch local flag applied only when final tp == 2; add help entries (serve help has an automated source scan); copy to `EngineOptions` in `apps/cli/main.cpp` and `to_engine_options`; add serving option table row for guard. §Architecture Patterns, §Code Examples. |
| CLI-02 | `ninfer-perplexity` accepts `--no-tp-p2p`, documents it in `--help` and `docs/perplexity.md`, and propagates explicit disable to `EngineOptions`. | Add optional field/parser branch/usage text in `apps/perplexity/options.{h,cpp}` and copy in `apps/perplexity/main.cpp`; update `docs/perplexity.md` Two GPUs section. §Architecture Patterns, §Code Examples. |
| PREC-01 | Precedence explicit Engine option/CLI flag > `NINFER_TP_P2P` > automatic default; explicit allow/auto never forces P2P when unsupported; no parser accepts `on`/`force`. | Env read/validation only inside the unset branch at tp 2; explicit `true`/`false` skips env entirely; disable-only flag/parser rejects unknown `--tp-p2p` and stray values; driver-unsupported fallback remains owned by `ops::enable_peer_access` (unchanged in Phase 1, defended in Phase 2). §Resolution pseudocode and test matrix. |
</phase_requirements>

## Summary

Phase 1 is a narrow, host-testable plumbing phase. It adds one tri-state public option (`EngineOptions::allow_peer_access`, `std::optional<bool>`) and resolves it once in `runtime::normalize_engine_options` at `tp 2`, before the function's `!cache.enabled` early return. It then wires a disable-only `--no-tp-p2p` flag into the three entry points' parser structs, help text, and `EngineOptions` mapping, including `to_engine_options()` used by serve unload/reload. No transport, enforcement, status/reporting, or external dependency changes belong to this phase.

The main traps are mechanical but decisive: the normalization seam returns early when the context cache is disabled — which both `CausalScoring` (`ninfer-perplexity`) and the `ninfer` CLI do — so P2P resolution must run before that return. The field must be `std::optional<bool>` (a defaulted `bool` cannot express explicit-`true` > env precedence). `--no-tp-p2p` at `tp 1` must be accepted **without recording it on the parser options struct**, which requires deciding the final `tp` after the parse loop (flags can appear in any order). Adding the literal env read and the serve flag triggers three existing guards: `tools/check_docs.py`, `tools/check_ratchets.py` (`getenv.allow`), and the source-scanning help check in `tests/test_serve_options.cpp`.

**Primary recommendation:** Add `EngineOptions::allow_peer_access`, resolve `NINFER_TP_P2P` at tp 2 at the top of `normalize_engine_options` (before the cache early return; skip entirely at tp 1 or when the option is set), carry `std::optional<bool>` through the three parser structs (recording `false` only at final tp 2), copy it into `EngineOptions` in all three mapping sites (`apps/cli/main.cpp`, `apps/perplexity/main.cpp`, `to_engine_options`), and cover the full option × env × tp × cache matrix plus parser/help/mapping tests on the host.

## Architectural Responsibility Map

| Capability | Primary Tier | Secondary Tier | Rationale |
|------------|-------------|----------------|-----------|
| Public tri-state policy surface (`EngineOptions::allow_peer_access`) | Public API / header (`include/ninfer/types.h`) | — | In-tree public option consumed by embedders and all entry points; `types.h` is the single public option authority (`AGENTS.md` public API boundary). |
| Environment precedence + strict validation (`NINFER_TP_P2P`) | Runtime / Engine option normalization (`src/runtime/engine/engine_options.cpp`) | — | Every entry point funnels `EngineOptions` through `runtime::normalize_engine_options`; single seam avoids per-product drift and covers embedding. |
| CLI flag parsing, help text, option structs | Product / entry-point parsers (`apps/cli`, `src/serve/serve_options.cpp`, `apps/perplexity`) | — | Product owns input acquisition and protocol translation (`AGENTS.md`); no env reads in parsers. |
| Option → `EngineOptions` mapping (incl. serve unload/reload) | Product entry points / service adapter (`apps/cli/main.cpp`, `apps/perplexity/main.cpp`, `src/serve/generation_service.cpp::to_engine_options`) | — | Product constructs `EngineOptions`; serve stores `engine_input_` for every load/reload. |
| Effective permission publication (`Engine::options()`) | Runtime / Engine (`src/runtime/engine/engine.cpp` `Engine::Impl`) | — | `Engine::Impl` normalizes once and publishes `Engine::options()`; Phase 2 `initialize_execution` consumes the policy. |
| Enforcement and transport selection (out of scope this phase) | Core / Ops (`ops::enable_peer_access`, `ExecutionContext`) | Models (four families) | Phase 2 owns the single effective fact and non-P2P transport choices. Phase 1 must not change `src/ops` or model transport code. |
| Documentation and guard compliance | Docs + tools guards (`docs/`, `tools/check_docs.py`, `tools/check_ratchets.py`, ratchet allowlist, help text) | Tests | Partial Phase 1 doc rows are required immediately by guards; full user/maintainer guide updates are Phase 3. |

## Standard Stack

This is an existing-toolchain C++20/CUDA 13.1 in-repo change. **No new libraries, packages, or test frameworks are installed.** The only new standard-library use is `std::optional<bool>` (already used throughout `types.h` and parser structs) and `std::getenv` (already used in the repo).

| Component | Version / Tool | Purpose | Why Standard |
|-----------|----------------|---------|--------------|
| Language / runtime | C++20, CUDA 13.1 (`sm_120a`) | Host option/normalization/parser code; no new CUDA code in Phase 1 | Project convention (`AGENTS.md`; CMake enforces `CMAKE_CUDA_ARCHITECTURES=120a`) |
| Build / test | CMake 3.28.3, CTest | Builds C++ tests; host tests labeled `cpu` (`tests/cmake/TestLabels.cmake`) | Existing harness; build dir must be configured (none present) |
| Guard scripts | Python 3.12.3 (`tools/check_docs.py`, `tools/check_ratchets.py`) | Enforce flag/env documentation and `getenv` allowlist/ratchet | Existing pre-commit/CI guards |
| Public option type | `std::optional<bool>` in `include/ninfer/types.h` | Distinguishes unset from explicit `true`/`false` for precedence | Repo's existing optional-override pattern (`RoutedExpertOptions::exclusive_layers`, Vision optionals, etc.) |

**Version verification:** Environment probe this session: `cmake 3.28.3`, `nvcc 13.1.115` (`/usr/local/cuda-13.1`), `python3 3.12.3`, `nvidia-smi` sees two GPUs (RTX 5060 Ti). No build directory exists yet; a configure step is required. Phase 1 tests are host-only (`cpu` label) and need no GPU.

**Installation:** None. Build and test with existing commands:
```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON \
  -DPython3_EXECUTABLE="$(command -v python3)"
cmake --build build --target ninfer_cli_options_test ninfer_serve_options_test \
  ninfer_perplexity_options_test ninfer_engine_options_test -j
ctest --test-dir build -R '^(ninfer_(cli|serve|perplexity|engine)_options_test)$' --output-on-failure
python3 -B tools/check_docs.py .
python3 -B tools/check_ratchets.py
```

## Package Legitimacy Audit

Not applicable: Phase 1 installs no external packages and adds no dependencies. All work is in-repo C++/C++ headers, CMake test registration, docs, and the existing Python guard allowlist.

## Architecture Patterns

### System Architecture Diagram

```
Embedder                       ninfer CLI            ninfer-serve                     ninfer-perplexity
(EngineOptions)                (apps/cli)            (src/serve)                      (apps/perplexity)
     |                              |                     |                                 |
     | optional<bool>               | --no-tp-p2p         | --no-tp-p2p                     | --no-tp-p2p
     | allow_peer_access            | parse -> optional   | parse -> optional               | parse -> optional
     |                              | (record only tp2)   | (record only tp2)               | (record only tp2)
     v                              v                     v                                 v
     +-------------------------- EngineOptions ------------------------ to_engine_options() ----+
                                         |  (optional<bool>; unset if flag absent or tp 1)
                                         v
                     runtime::normalize_engine_options(options)   [src/runtime/engine/engine_options.cpp]
                        1. validate purpose -> max_concurrency -> tp -> devices
                        2. if tp == 2:
                             if allow_peer_access is unset:
                                 read NINFER_TP_P2P ONCE
                                 null/""/"auto" -> true
                                 "off"          -> false
                                 anything else  -> throw std::invalid_argument
                                 (explicit true/false SKIPS env read/validation)
                             (tp 1: no env read/validation; option left as supplied)
                        3. context-cache validation / `!cache.enabled` EARLY RETURN
                           (P2P already resolved above, so CausalScoring + CLI still resolve)
                                         |
                                         v
                     Engine::Impl(options)  (options normalized once)
                        Engine::options().allow_peer_access = effective bool at tp 2
                                         |
                                         v
                     [Phase 2] initialize_execution / ops::enable_peer_access / families
                     (unchanged in Phase 1; never forces P2P when driver unsupported)
```

### Recommended Project Structure (files to touch)

| File | Change | Verified seam |
|------|--------|---------------|
| `include/ninfer/types.h` | Add `std::optional<bool> allow_peer_access;` to `EngineOptions` (near `tp`/`tp_mailbox`) with a comment stating unset = env then automatic; `true` permits driver-gated P2P; `false` disables; ignored at tp 1 | `EngineOptions` fields at `include/ninfer/types.h:492-611`; `tp_mailbox` at `:559-564` |
| `src/runtime/engine/engine_options.cpp` | Add `#include <cstdlib>` (and string_view if used); resolve/validate `NINFER_TP_P2P` at tp 2 after tp/devices validation and before the `!cache.enabled` early return; store concrete `bool` at tp 2 | Early return at `:74-89`; `CausalScoring` cache disable at `:27`; tp/devices validation at `:36-49` |
| `apps/cli/options.h` / `.cpp` / `main.cpp` | Add `std::optional<bool> allow_peer_access;`; parse `--no-tp-p2p` (local bool, assign only when final `tp == 2`); add synopsis + help text; copy to `EngineOptions` in `main.cpp` | `Options` at `apps/cli/options.h:14-53`; `--no-tp-mailbox` pattern at `apps/cli/options.cpp:182-183`; mapping at `apps/cli/main.cpp:253-276` |
| `src/serve/serve_options.h` / `.cpp` | Add `std::optional<bool> allow_peer_access;`; parse `--no-tp-p2p` (local bool, assign only when final `tp == 2`); add synopsis + `TP and devices:` help row; guard requires `arg == "--no-tp-p2p"` literal branch | `ServeOptions` at `src/serve/serve_options.h:29-184`; `--no-tp-mailbox` at `src/serve/serve_options.cpp:1251-1256`; tp resolve at `:1368-1369`; help at `:212, :473-474` |
| `src/serve/generation_service.cpp` | Copy `allow_peer_access` in `to_engine_options()` alongside `tp_mailbox` | `to_engine_options` at `src/serve/generation_service.cpp:402-463` (`tp_mailbox` copy at `:449`); `engine_input_` constructor/reload at `:489-490, :551-554` |
| `apps/perplexity/options.h` / `.cpp` / `main.cpp` | Add `std::optional<bool> allow_peer_access;`; parse `--no-tp-p2p` (record only when final `tp == 2`); add usage text; copy to `EngineOptions` in `run()` | `Options` at `apps/perplexity/options.h:14-30`; parse/tp resolve at `apps/perplexity/options.cpp:77-104`; usage at `:30-43`; mapping at `apps/perplexity/main.cpp:119-130` |
| `docs/serving/options.md` | Add a `--no-tp-p2p` table row (required immediately by `check_docs.py`) | table row pattern at `:76` (`--no-tp-mailbox`) |
| `docs/capy-flash/diagnostics.md` | Add a `NINFER_TP_P2P` row/mention (required immediately by `check_docs.py` env scan) | existing `NINFER_TP_*` rows at `:82, :100-102` |
| `docs/perplexity.md` | Document `--no-tp-p2p` in the Two GPUs section (CLI-02 requirement) | `## Two GPUs` at `docs/perplexity.md:50-74` |
| `tools/ratchets/getenv.allow` | Add `1 src/runtime/engine/engine_options.cpp` (sorted) for the single new `getenv` literal | file exists; no `src/runtime` entry currently |
| `tests/test_engine_options.cpp` (new) + CMake | Host matrix over `normalize_engine_options`; register in `tests/cmake/RuntimeTests.cmake` and `NINFER_CPU_TESTS` | `tests/cmake/RuntimeTests.cmake:1-26`, `tests/cmake/TestLabels.cmake:6-115` |
| `tests/test_cli_options.cpp`, `tests/test_serve_options.cpp`, `tests/test_perplexity_options.cpp` | Add flag/help/mapping cases, including tp 1 no-op and `to_engine_options` preservation | existing parse/check helpers at `test_cli_options.cpp:11-31`, `test_perplexity_options.cpp:11-31`, `test_serve_options.cpp:41-46` |

### Pattern 1: Single normalization seam with option-first env fallback

**What:** Existing helpers read env only when the explicit option is unset/zero; e.g. `staging_region_tokens_override` returns the explicit option immediately and only calls `std::getenv` otherwise. Adopt the same shape for `allow_peer_access`.

**Verified existing pattern:**
```cpp
// Source: src/models/qwen3_5/program/planning/startup.cpp:135-138
std::uint32_t staging_region_tokens_override(std::uint32_t option) {
    if (option != 0) { return option; }
    const char* env = std::getenv("NINFER_KVRAM_REGION_TOKENS");
    if (env == nullptr || *env == '\0') { return 0; }
```
```cpp
// Source: src/runtime/engine/engine_options.cpp:36-49 (placement target, before line 74 early return)
    if (options.tp != 1 && options.tp != 2) {
        throw std::invalid_argument("Engine tp must be 1 or 2");
    }
    if (options.devices.empty()) {
        if (options.tp != 1) {
            throw std::invalid_argument("Engine tp 2 requires one device id per rank in devices");
        }
        options.devices = {options.device};
    }
    if (options.devices.size() != static_cast<std::size_t>(options.tp) ||
        options.devices.front() != options.device) {
        throw std::invalid_argument(
            "Engine devices must list one id per tensor-parallel rank, starting with device");
    }
```
**When to use:** Always for `NINFER_TP_P2P`; do not duplicate parsing in CLI/serve/perplexity. Note the existing strict env error style (`NINFER_CUDA_SYNC`) throws `std::invalid_argument`, matching `engine_options.h`'s contract ("Throws std::invalid_argument on what no family accepts", `src/runtime/engine/engine_options.h:7-10`).

### Pattern 2: Optional-override fields and late validation of final `--tp`

**What:** Parser structs already use `std::optional` for explicit-override values. Because flags can appear in any order, apply `--no-tp-p2p` only after `product::resolve_tensor_parallel_devices` finalizes the rank list. The shared helper is verified:
```cpp
// Source: src/product/tensor_parallel_options.h:63-77
inline void resolve_tensor_parallel_devices(int tp, std::vector<int>& devices, int& device,
                                            bool device_explicit) {
    if (devices.empty()) {
        if (tp != 1) { throw std::invalid_argument("--tp 2 requires --devices A,B"); }
        devices = {device};
        return;
    }
    ...
    device = devices.front();
}
```
**When to use:** All three parsers. Store the flag in a local bool during the loop, then after `resolve_tensor_parallel_devices`, if `tp_p2p_disabled && options.tp == 2` set `options.allow_peer_access = false;`. At tp 1 leave it `std::nullopt` (D-03: accepted without being recorded on the parser options struct).

### Pattern 3: Disable-only flags and help/source guards

**What:** Existing boolean disable flags (`--no-tp-mailbox`, `--no-cuda-graph`) map to `false` on a parser field; profile expansion in serve inserts profile flags before user flags, and no profile sets P2P. The serve help test scans `serve_options.cpp` for every literal `arg == "--flag"` and requires a help line starting with two spaces:
```cpp
// Source: tests/test_serve_options.cpp:59-78
const std::string branch = "arg == \"--";
...
for (const std::string& flag : parsed) {
    if (!listed.contains(flag)) {
        std::cerr << "serve help has no entry for " << flag << '\n';
        ++failures;
    }
}
```
**When to use:** Add the parse branch as `} else if (arg == "--no-tp-p2p") {` so the source scans recognize it; add a help line `  --no-tp-p2p` (under `TP and devices:`) and the synopsis token. `tools/check_docs.py:24-32` similarly extracts serve flags from `src/serve/serve_options.cpp` and requires a backticked table row in `docs/serving.md` or `docs/serving/*.md`.

### Anti-Patterns to Avoid
- **Defaulted `bool` on `EngineOptions`/parser structs:** loses the distinction between absent (consult env) and explicit `true` (skip env); precedence becomes untestable and an embedder cannot override an inherited `NINFER_TP_P2P=off`.
- **Resolving env in each entry point or parser:** three copies of precedence/validation drift and embedding/causal-scoring miss it; also grows the `getenv` ratchet in unexpected files.
- **Placing resolution after the `!cache.enabled` return:** silently skips `ninfer-perplexity`, `CausalScoring`, and `ninfer` CLI (which all disable caching); explicit invalid-env tests would pass only in the cache-enabled path.
- **Recording `--no-tp-p2p` at tp 1:** violates D-03 and makes "tp 1 option ignored" indistinguishable from tp 2 semantics; decide after final `tp` resolution.
- **Forgetting `to_engine_options`:** `GenerationService` stores `engine_input_` and rebuilds the Engine on unload/reload; omitting the copy silently drops the flag after a reload.
- **Including Phase 2/3 scope here:** no changes to `ops::enable_peer_access`, `ExecutionContext`, family transport tables, `LoadSummary`, or startup log wording in Phase 1; no `--tp-p2p auto|off` value form (deferred CLI-03).

## Don't Hand-Roll

| Problem | Don't Build | Use Instead | Why |
|---------|-------------|-------------|-----|
| Tri-state option representation | Custom enum or sentinel `bool` | `std::optional<bool>` | Repo already uses optional overrides; directly expresses unset/true/false |
| TP/device validation and rank resolution | New `--tp`/`--devices` checks in each parser | `product::parse_tp`, `product::parse_devices`, `product::resolve_tensor_parallel_devices` (`src/product/tensor_parallel_options.h`) | Shared semantics and error messages across all three entry points |
| Environment parsing | Case-insensitive/trimming parser, regex, or a helper hiding the literal name | Exact `std::getenv("NINFER_TP_P2P")` literal + exact string comparisons in `engine_options.cpp` | `check_docs.py` and `check_ratchets.py` need the literal; D-02 requires exact case-sensitive literals |
| Guard/doc compliance | Custom script or bypassing allowlist | Existing `tools/check_docs.py`, `tools/check_ratchets.py` + one sorted line in `tools/ratchets/getenv.allow` + doc rows | Guards are CI/pre-commit contracts; comment_state/stderr ratchets also apply |
| Test harness | New test framework or GPU-dependent config tests | Existing host test pattern (`parse`/`check`/`rejects`, `setenv`/`unsetenv` RAII) + new host test in `RuntimeTests.cmake` | Everything in Phase 1 is CPU-only and deterministic |

**Key insight:** This phase has no algorithmic complexity; its value is one authoritative option/environment resolution rule and uniform plumbing, so any duplication or alternative parse path is a defect rather than a shortcut.

## Common Pitfalls

### Pitfall 1: The disabled-context-cache early return bypasses `NINFER_TP_P2P`
**What goes wrong:** `normalize_engine_options` returns at `:88` when `!cache.enabled`. `CausalScoring` sets `options.context_cache = ContextCacheOptions{.enabled = false}` at `:27`, and `apps/cli/main.cpp:273-275` disables the cache for `ninfer`. Resolution placed after `:74-89` shows as `allow_peer_access == nullopt` (no env effect) for `ninfer-perplexity`, causal scoring, and `ninfer`, and invalid env values fail to throw there.
**Why it happens:** The early return looks like cache cleanup rather than an argument-validation boundary.
**How to avoid:** Put the tp-2 P2P resolution block right after the tp/devices validation (`:36-49`), before the disk-cache/early-return block. Add tests specifically on `Generator` with `context_cache.enabled=false` and on `EnginePurpose::CausalScoring` with `off`, `auto`, and invalid env.
**Warning signs:** Matrix test passes only for cache-enabled Generation options; `ninfer-perplexity --tp 2` ignores `NINFER_TP_P2P=off`.

### Pitfall 2: Explicit configuration still reads/validates the environment
**What goes wrong:** A resolver like `if (!options.allow_peer_access) resolve_env()` (treating `false` as unset) or `resolve_env(); if (options.allow_peer_access) ...` lets `NINFER_TP_P2P=on` throw even when the embedder/CLI explicitly disabled P2P, or lets env override explicit `true`.
**Why it happens:** Confusing `optional<bool>` falsiness with presence.
**How to avoid:** Check `if (!options.allow_peer_access.has_value())` and only then call `std::getenv`; explicit `true` and `false` both skip env read and validation (D-01). Tests: explicit `false`/`true` with invalid env must not throw; explicit `true` with env `off` must stay `true`; explicit `false` with env `auto` must stay `false`.
**Warning signs:** Tests only mix explicit with valid env; no invalid-env-plus-explicit case.

### Pitfall 3: `--no-tp-p2p` recorded at `--tp 1`, or flag order dependence
**What goes wrong:** Parsing sets `options.allow_peer_access = false` immediately; then `--no-tp-p2p --tp 1` leaves a recorded `false` (violating D-03), and `--no-tp-p2p --tp 2 --devices 0,1` vs `--tp 2 --devices 0,1 --no-tp-p2p` could disagree if you branch on current `tp`.
**Why it happens:** `--tp` can appear after `--no-tp-p2p`; parser loops see flags sequentially.
**How to avoid:** Set a parser-local `tp_p2p_disabled` bool in the branch; after the loop and after `product::resolve_tensor_parallel_devices`, do `if (tp_p2p_disabled && options.tp == 2) options.allow_peer_access = false;`. Leave nullopt at tp 1. Test both flag orders and default-tp (`tp 1`) no-op for all three parsers.
**Warning signs:** CLI test asserts `allow_peer_access == false` with default `tp 1`; or a test with `--tp 1 --no-tp-p2p` sees a recorded value.

### Pitfall 4: Missing or wrong copy in entry-point mapping (especially unload/reload)
**What goes wrong:** `apps/cli/main.cpp`, `apps/perplexity/main.cpp`, and `generation_service.cpp::to_engine_options` each build `EngineOptions` field-by-field. Missing one leaves that entry point ignoring the flag; missing `to_engine_options` loses `--no-tp-p2p` on serve unload/reload because `GenerationService` stores `engine_input_ = to_engine_options(options_)` and rebuilds from it in `build_engine`.
**Why it happens:** No shared `EngineOptions` builder exists; mapping is duplicated.
**How to avoid:** Explicitly add `engine_options.allow_peer_access = <parser>.allow_peer_access;` in `apps/cli/main.cpp` and `apps/perplexity/main.cpp`, and `out.allow_peer_access = options.allow_peer_access;` in `to_engine_options`. Preserve `std::nullopt` (do not convert to `false`). Add tests: `to_engine_options` for absent flag (nullopt) and `--tp 2 --devices 0,1 --no-tp-p2p` (false); parser tests for CLI/perplexity; use the shared inline helper in `src/product/engine_options.h` at all mapping sites (resolved in Open Questions 2) so CLI/perplexity/tp-1 mapping is host-testable.
**Warning signs:** Only parser struct tests exist; no `to_engine_options` assertion; mapping uses `value_or(false)`.

### Pitfall 5: Guard failures from new `getenv` literal, serve flag, and comments
**What goes wrong:** CI/pre-commit fails on:
- `tools/check_ratchets.py` `getenv` rule: any new `getenv` in `src/`, `include/`, `apps/` not listed or exceeding allowance. `tools/ratchets/getenv.allow` currently has no `src/runtime/engine/engine_options.cpp` line.
- `tools/check_docs.py`: every `getenv("NINFER_...")` literal under `src/`/`include/` must appear as a backticked name in `docs/capy-flash/diagnostics.md` or serving docs; every `arg == "--..."` in `src/serve/serve_options.cpp` must appear in a serving option table row.
- `tests/test_serve_options.cpp`: every parsed serve flag needs a two-space help line.
- `comment_state` ratchet bans dates/version strings/measurement IDs in comments; `stderr` ratchet bans new `std::cerr`/`fprintf(stderr` in `src`/`include`/`apps`.
**How to avoid:** Keep the single literal call `std::getenv("NINFER_TP_P2P")` in `engine_options.cpp`; add `1 src/runtime/engine/engine_options.cpp` (sorted) to `tools/ratchets/getenv.allow`; add `NINFER_TP_P2P` backticked row/mention in `docs/capy-flash/diagnostics.md`; add `` `--no-tp-p2p` `` table row in `docs/serving/options.md`; add help entry in `serve_usage_text`; throw exceptions instead of printing to stderr; keep comments free of dates/versions.
**Warning signs:** `check_docs.py` reports missing env or serve flag; `check_ratchets.py` reports `engine_options.cpp has 1, not allowed` or a count mismatch. Note: `diagnostics.md` currently says `NINFER_TP_*` switches below apply to the Qwen models (`docs/capy-flash/diagnostics.md:70-75`); `NINFER_TP_P2P` is Engine-wide across all families, so place/annotate it without inheriting that mis-scoped note (Phase 3 may refine wording).

### Pitfall 6: Strict env parsing drift (accepting `on`/`force`/case/whitespace)
**What goes wrong:** Copying the older STACK.md suggestion (`auto`/`on`/`1`, `off`/`0`) contradicts locked D-02. Accepting uppercase/trimmed values or `on`/`force` violates PREC-01/D-02 and makes a malformed value silently enable/disable.
**How to avoid:** Compare exactly against `""`/null/`"auto"`/`"off"`; reject everything else (including `"ON"`, `"OFF"`, `" on"`, `"off "`, `"0"`, `"1"`, `"yes"`, `"true"`, `"force"`) with `std::invalid_argument` whose message contains `NINFER_TP_P2P`, `auto`, and `off`. Ensure the error is raised at Engine construction so all entry points fail startup (mains catch `std::exception` and return 1).
**Warning signs:** Error message lacks accepted values; tests omit `force`, uppercase, whitespace, or numeric values.

### Pitfall 7: Test environment leakage / vacuous default tests
**What goes wrong:** A developer shell exporting `NINFER_TP_P2P=off` flips the "unset means automatic" assertions; tests that set env and do not restore leak into later cases; tests asserting only no-throw miss the resolved value.
**Why it happens:** `setenv`/`unsetenv` mutate process-global state and tests run in one process.
**How to avoid:** Save the previous value and restore it via an RAII guard (pattern exists in `tests/models/qwen3_5/test_engine_qwen4_mtp.cpp:86-95`); explicitly `unsetenv("NINFER_TP_P2P")` before each case; assert both `has_value()` and value for every matrix cell.
**Warning signs:** Matrix tests not invoking `unsetenv` at start; no test for ambient `off` override behavior.

### Pitfall 8: Pulling Phase 2/3 work forward
**What goes wrong:** Adding `LoadSummary::peer_access_disabled`, changing startup log wording, modifying `ops::enable_peer_access`, or adding `--tp-p2p auto|off` exceeds Phase 1 scope and duplicates/contradicts later phases.
**How to avoid:** Keep Phase 1 limited to public option + normalization + parser/help/mapping + host tests + minimal guard docs. `Engine::options().allow_peer_access` is the only published effective value; `LoadSummary::peer_access` remains as-is (`include/ninfer/types.h:1815-1817`), and enforcement remains Phase 2.

## Code Examples

### Existing option-normalization seam and early return (verified)
```cpp
// Source: src/runtime/engine/engine_options.cpp:13-31, 74-89
EngineOptions normalize_engine_options(EngineOptions options) {
    switch (options.purpose) {
    ...
    case EnginePurpose::CausalScoring:
        ...
        options.context_cache  = ContextCacheOptions{.enabled = false};
        break;
    ...
    }
    ...
    if (!cache.enabled) {
        ...
        return options;
    }
```
### Proposed resolver (design, not yet in repo)
```cpp
// Proposed placement in src/runtime/engine/engine_options.cpp after the tp/devices checks
// (after line 49) and before context-cache validation/early return (line 51+).
if (options.tp == 2) {
    if (!options.allow_peer_access.has_value()) {
        const char* env = std::getenv("NINFER_TP_P2P");
        if (env == nullptr || *env == '\0' || std::string_view(env) == "auto") {
            options.allow_peer_access = true;
        } else if (std::string_view(env) == "off") {
            options.allow_peer_access = false;
        } else {
            throw std::invalid_argument(
                "NINFER_TP_P2P must be auto or off: " + std::string(env));
        }
    }
}
// tp 1: no env read/validation; option left as supplied and ignored by execution.
```
(Add `#include <cstdlib>` and `#include <string_view>` to `engine_options.cpp`; note exact wording is a planning choice, but it must contain the variable name and accepted values `auto`, `off`.)

### Proposed parser pattern (all three entry points)
```cpp
// Proposed: during parse loop
} else if (arg == "--no-tp-p2p") {
    tp_p2p_disabled = true;
}
// After product::resolve_tensor_parallel_devices(options.tp, options.devices, options.device,
//                                               device_explicit);
if (tp_p2p_disabled && options.tp == 2) { options.allow_peer_access = false; }
```
```cpp
// Proposed mapping lines:
// apps/cli/main.cpp and apps/perplexity/main.cpp
engine_options.allow_peer_access = cli.allow_peer_access;        // or options.allow_peer_access
// src/serve/generation_service.cpp::to_engine_options
out.allow_peer_access = options.allow_peer_access;
```
### Verified existing disable-only flag and mapping pattern
```cpp
// Source: apps/cli/options.cpp:180-185
} else if (arg == "--no-cuda-graph") {
    options.use_cuda_graph = false;
} else if (arg == "--no-tp-mailbox") {
    options.tp_mailbox = false;
} else if (arg == "--embedding-host") {
    options.embedding_host = true;
```
```cpp
// Source: apps/cli/main.cpp:268-270
engine_options.use_cuda_graph           = cli.use_cuda_graph;
engine_options.tp_mailbox               = cli.tp_mailbox;
engine_options.embedding_host           = cli.embedding_host;
```
```cpp
// Source: src/serve/generation_service.cpp:448-451
out.use_cuda_graph             = options.use_cuda_graph;
out.tp_mailbox                 = options.tp_mailbox;
out.embedding_host             = options.embedding_host;
out.host_pinned_max_bytes      = options.host_pinned_max_bytes;
```
### Verified public API publication
```cpp
// Source: src/runtime/engine/engine.cpp:134-142
    explicit Impl(EngineOptions engine_options)
        : options(runtime::normalize_engine_options(std::move(engine_options))),
          execution(initialize_execution(options, peer_access)) {
        ...
        load.peer_access    = peer_access;
```
`Engine::options()` returns the normalized options (`src/runtime/engine/engine.cpp:319-322`; declaration `include/ninfer/engine.h:128`), so at tp 2 it reports the resolved concrete `allow_peer_access` per D-04.

### Proposed host test matrix (`tests/test_engine_options.cpp`)

| Setup (tp) | Cache path | `allow_peer_access` input | `NINFER_TP_P2P` | Expected `normalize_engine_options` result |
|---|---|---|---|---|
| tp 2 | enabled (`Generation`) | unset | unset | `true` |
| tp 2 | enabled | unset | `""` | `true` |
| tp 2 | enabled | unset | `auto` | `true` |
| tp 2 | enabled | unset | `off` | `false` |
| tp 2 | enabled | unset | `on`, `force`, `ON`, `OFF`, ` off`, `off `, `0`, `1`, `yes` | throws `std::invalid_argument` naming `NINFER_TP_P2P`, `auto`, `off` |
| tp 2 | enabled | `true` | `off` | `true` (env skipped) |
| tp 2 | enabled | `true` | invalid (e.g. `force`) | `true`, **no throw** (env not validated) |
| tp 2 | enabled | `false` | `auto` | `false` |
| tp 2 | enabled | `false` | invalid | `false`, **no throw** |
| tp 2 | disabled (`context_cache.enabled=false`, CLI path) | unset | `off` | `false` |
| tp 2 | disabled | unset | `auto`/empty/unset | `true` |
| tp 2 | disabled | unset | invalid | throws (must not hit early return first) |
| tp 2 | `CausalScoring` (cache auto-disabled) | unset | `off` | `false` |
| tp 2 | `CausalScoring` | unset | invalid | throws |
| tp 2 | `CausalScoring` | `true` | `off` | `true` |
| tp 1 | any | unset | invalid (e.g. `force`) | **no throw** (env skipped); option untouched |
| tp 1 | any | explicit `false`/`true` | invalid | **no throw**, accepted |

Parser/help/mapping matrix (all three parsers at least):
- flag absent at tp 1 and tp 2 → `!allow_peer_access.has_value()`;
- `--tp 2 --devices 0,1 --no-tp-p2p` → `false`; reversed order (`--no-tp-p2p --tp 2 --devices 0,1`) also `false`;
- `--no-tp-p2p` with default tp 1 → accepted, still `!has_value()` (D-03);
- unknown/value forms rejected: `--tp-p2p`, `--no-tp-p2p on`, `--tp-p2p off` (CLI/serve/perplexity throw `std::invalid_argument`);
- `usage_text`/`serve_usage_text` contains `--no-tp-p2p`; serve help source-scan passes;
- `to_engine_options(parse(default))` → nullopt; `to_engine_options(parse(tp2 + flag))` → `false`; `to_engine_options(parse(tp1 + flag))` → nullopt;
- docs guard checks: `docs/serving/options.md` row and `docs/capy-flash/diagnostics.md` mention; `docs/perplexity.md` contains flag.

## State of the Art

| Old Approach | Current Approach | When Changed | Impact |
|--------------|------------------|--------------|--------|
| No Engine-level P2P toggle; `ops::enable_peer_access` enables direct P2P whenever both directions report support; `LoadSummary::peer_access` reports actual state | Tri-state `EngineOptions::allow_peer_access` + env/CLI precedence resolved once in `normalize_engine_options`; effective permission published on normalized options (enforcement/transport in Phase 2) | This milestone (Phase 1) | Embedders/operators can express disabled policy; automatic driver-gated detection remains default; no execution behavior change in Phase 1 |

**Deprecated/outdated:** Do not use the older research proposals that accepted `on`/`1`/`0` env values or named the field `peer_access` — locked CONTEXT decisions fix `EngineOptions::allow_peer_access`, strict `auto`/`off` (+ unset/empty as automatic), and no `on`/`force`.

## Assumptions Log

| # | Claim | Section | Risk if Wrong |
|---|-------|---------|---------------|
| A1 | RESOLVED: At tp 1, `normalize_engine_options` leaves `allow_peer_access` untouched (nullopt stays nullopt; caller-supplied value stays as supplied), with no env resolution or validation; execution ignores it at tp 1. Do not reset it. | Open Questions 1 (RESOLVED) / Architecture Patterns | None — resolved decision (D-03/D-04); tests must not expect a coerced tp-1 value |
| A2 | Exact `std::invalid_argument` message wording is not pinned beyond naming `NINFER_TP_P2P` and accepted values `auto`, `off` | Code Examples / Pitfall 6 | Low: tests should assert substrings, not exact full sentence |
| A3 | New host test target name `ninfer_engine_options_test` and registration in `tests/cmake/RuntimeTests.cmake` + `NINFER_CPU_TESTS` is a proposal | Recommended Project Structure | Low: naming/placement can vary; must stay host-only (`cpu` label) |
| A4 | RESOLVED: Minimal Phase 1 doc rows (`docs/serving/options.md` row + an Engine-level `NINFER_TP_P2P` row in `docs/capy-flash/diagnostics.md` near the Two-GPU transport section with explicit all-models/all-entry-points wording) satisfy `check_docs.py`; full documentation is Phase 3 | Open Questions 3 (RESOLVED) / Proposed file map | None — resolved placement; guard requires the literal presence now, Phase 3 expands |
| A5 | No hidden consumer relies on default-constructed `EngineOptions` field ordering (designated initializers used) | Standard Stack / `test_public_api` | Low: `test_public_api.cpp` default-constructs `EngineOptions`; searched repo shows no positional aggregate initialization |

**If this table is empty:** Not applicable — items above are planning choices or test-wording assumptions; all repository facts are cited below.

## Open Questions (RESOLVED)

1. **tp 1 normalized value of `allow_peer_access`**
   - What we know: D-03 says tp 1 skips reading/validating `NINFER_TP_P2P`; parser accepts `--no-tp-p2p` without recording it; embedder option accepted and ignored by execution. D-04 only promises a concrete bool at tp 2.
   - What's unclear: whether normalization should leave the field untouched at tp 1 or reset it to nullopt/true.
   - **RESOLVED:** Leave `allow_peer_access` untouched at tp 1 — nullopt stays nullopt; a caller-supplied value stays as supplied. Perform no environment resolution or validation at tp 1; execution ignores the option at tp 1. Do not reset it.

2. **Direct host coverage of CLI/perplexity option → `EngineOptions` mapping**
   - What we know: `apps/cli/main.cpp` and `apps/perplexity/main.cpp` build `EngineOptions` inline; existing parser tests only compile the `options.cpp` translation units, so `main()` mapping is not callable from host tests. Serve mapping is directly testable via exported `to_engine_options` in `generation_service.h`; `src/product/engine_options.h` already holds shared inline option helpers used by the product entry points.
   - What's unclear: whether success criterion "CLI/serve/perplexity flag mapping" requires a callable mapping helper or parser-struct assertions plus code review of the one-line copy.
   - **RESOLVED:** Add a small shared inline helper in `src/product/engine_options.h` that applies the parser's optional `allow_peer_access` to `EngineOptions` (identity copy preserving `nullopt`), use it at all mapping sites including `to_engine_options`, and add host tests asserting absent flag -> `nullopt`, tp 2 + flag -> `false`, and tp 1 + flag -> `nullopt`.

3. **Diagnostics doc placement for `NINFER_TP_P2P`**
   - What we know: `tools/check_docs.py` only needs the backticked variable name somewhere in `docs/capy-flash/diagnostics.md` or serving docs. Existing `docs/capy-flash/diagnostics.md:70-75` notes that `NINFER_TP_*` switches below apply to the Qwen models, while `NINFER_TP_P2P` is Engine-wide across all families and entry points.
   - What's unclear: the best table/section placement so Phase 1 doc wording does not contradict that note before Phase 3's broad doc update.
   - **RESOLVED:** Add an Engine-level `NINFER_TP_P2P` row in `docs/capy-flash/diagnostics.md` near the Two-GPU transport section, with explicit wording that it is Engine-level and applies to all models and entry points, not inheriting the Qwen-only `NINFER_TP_*` note.

## Environment Availability

| Dependency | Required By | Available | Version | Fallback |
|------------|------------|-----------|---------|----------|
| CMake | Configure/build/tests | ✓ | 3.28.3 | — |
| NVCC / CUDA toolkit | Project build (targets link engine/device code) | ✓ | 13.1.115 (`/usr/local/cuda-13.1`) | — |
| Python 3 | `check_docs.py`, `check_ratchets.py`, test interop | ✓ | 3.12.3 | — |
| Build directory | `cmake --build`, `ctest` | ✗ (none at `/data/projects/capy-flash/build`) | — | Configure with `cmake -S . -B build -DBUILD_TESTING=ON` |
| GPU | Not required for Phase 1 host tests; two GPUs visible (RTX 5060 Ti) | ✓ | — | Phase 1 tests are `cpu` label and pass with `CUDA_VISIBLE_DEVICES=` |

**Missing dependencies with no fallback:** None (build dir is created by configure, not a missing tool).

**Missing dependencies with fallback:** None material; build directory absent, configure is a required setup step for execution/verification.

## Security Domain

`security_enforcement` is enabled in `.planning/config.json` (`"security_enforcement": true`, ASVS level 1).

### Applicable ASVS Categories

| ASVS Category | Applies | Standard Control |
|---------------|---------|-------------------|
| V2 Authentication | No | Phase 1 adds no auth surface |
| V3 Session Management | No | Phase 1 adds no session surface |
| V4 Access Control | No | Local single-owner configuration surface; no remote access control |
| V5 Input Validation | Yes | Strict exact-match parsing of `NINFER_TP_P2P` (`auto`/`off`, unset/empty automatic); reject unknown values with a clear exception naming variable + accepted values; CLI parsers reject unknown flags/value forms; no secrets or filesystem/network I/O introduced |
| V6 Cryptography | No | No cryptographic behavior |

### Known Threat Patterns for C++/CUDA option stack

| Pattern | STRIDE | Standard Mitigation |
|---------|--------|---------------------|
| Malformed or spoofed `NINFER_TP_P2P` value (e.g. `on`, `force`, uppercase, whitespace, numeric) | Tampering | Exact literal comparison; throw `std::invalid_argument` at Engine normalization naming variable and accepted values; never silently fall back |
| Attempt to force P2P on via unsupported value/flag (`--tp-p2p on`, `NINFER_TP_P2P=on/force`) | Tampering | Disable-only `--no-tp-p2p`; unknown flags/values rejected; no force path; driver-gated detection remains required (PREC-01) |
| Explicit config accidentally overridden by a malformed inherited environment variable | Tampering / Repudiation | Option/flag presence skips env read and validation entirely (D-01); tests cover explicit option + invalid env |
| Configuration accidentally enabling/using direct P2P when disabled | Elevation of Privilege / Tampering | Phase 1 publishes the effective boolean; Phase 2 makes `ops::enable_peer_access` policy-aware and actively disables context peer access (residual risk owned by Phase 2; Phase 1 tests assert only option resolution, not GPU driver effects) |

## Sources

### Primary (HIGH confidence)
- Repository files read directly this session (line ranges quoted in sections above):
  - `include/ninfer/types.h` (`EngineOptions` at 492-611; `LoadSummary` at 1779-1847; `peer_access` at 1815-1817)
  - `src/runtime/engine/engine_options.h` (7-10), `src/runtime/engine/engine_options.cpp` (13-133), `src/runtime/engine/engine.cpp` (22-31, 132-151, 319-322), `include/ninfer/engine.h` (128)
  - `apps/cli/options.h` (14-53), `apps/cli/options.cpp` (66-264), `apps/cli/main.cpp` (253-276)
  - `src/serve/serve_options.h` (29-184), `src/serve/serve_options.cpp` (212, 473-474, 1251-1256, 1368-1369, 1427-1448), `src/serve/generation_service.h` (180-181), `src/serve/generation_service.cpp` (402-463, 489-506, 551-582)
  - `apps/perplexity/options.h` (14-30), `apps/perplexity/options.cpp` (30-106), `apps/perplexity/main.cpp` (115-132)
  - `src/product/tensor_parallel_options.h` (35-77), `src/product/engine_options.h` (15-82)
  - `src/models/qwen3_5/program/planning/startup.cpp` (132-159), `src/artifact/materializer.cpp` (76-88), `src/ops/host_moe/host_nvfp4.cpp` (210-232), `src/core/device.cu` (25-31)
  - `src/core/device.h` (56-67), `include/ninfer/ops/allreduce.h` (107), `src/models/qwen3_5/program/tp2/program_impl_tp2.cpp` (214-223)
  - `tools/check_docs.py` (1-52), `tools/check_ratchets.py` (1-164), `tools/ratchets/getenv.allow`, `tools/tp2/gate.sh` (1-80)
  - `tests/test_cli_options.cpp`, `tests/test_serve_options.cpp` (41-81, 1560-1618), `tests/test_perplexity_options.cpp`, `tests/test_public_api.cpp`, `tests/test_tp2_eager_transport.cpp`, `tests/test_sampling_defaults.cpp`
  - `tests/cmake/ProductTests.cmake`, `tests/cmake/RuntimeTests.cmake`, `tests/cmake/TestLabels.cmake`, `tests/CMakeLists.txt`
  - `docs/perplexity.md` (50-67), `docs/serving/options.md` (24-29, 70-78, 288-315), `docs/cli.md` (203-215), `docs/capy-flash/diagnostics.md` (1-104)
  - `.planning/phases/01-configurable-p2p-policy-surface-and-precedence/01-CONTEXT.md`, `.planning/REQUIREMENTS.md`, `.planning/ROADMAP.md`, `.planning/PROJECT.md`, `.planning/STATE.md`, `.planning/config.json`
- Environment probe: `cmake --version` (3.28.3), `nvcc --version` (13.1.115), `python3 --version` (3.12.3), `nvidia-smi -L` (2× RTX 5060 Ti).

### Secondary (MEDIUM confidence)
- `.planning/research/STACK.md`, `ARCHITECTURE.md`, `FEATURES.md`, `PITFALLS.md`, `SUMMARY.md` — prior project research used for seam orientation and pitfall cross-checks; where it conflicts with locked CONTEXT decisions (field name `peer_access` vs `allow_peer_access`; accepted env spellings `on`/`1`/`0`), CONTEXT wins.

### Tertiary (LOW confidence)
- None required for this phase; no external documentation or hardware-dependent P2P claim is needed for Phase 1.

## Metadata

**Confidence breakdown:**
- Standard stack: HIGH — no new dependencies; exact toolchain verified; all seams inspected in-repo.
- Architecture: HIGH — normalization, parser, mapping, and guard seams verified with line references; proposed placement/behavior follows locked decisions and existing repo patterns.
- Pitfalls: HIGH — early-return, tp-1 parser recording, guard, and test-isolation traps are grounded in inspected code; only exact error wording remains an assumption; tp-1 normalized behavior, mapping helper, and diagnostics placement are resolved in `## Open Questions (RESOLVED)`.

**Research date:** 2026-12-25
**Valid until:** 2027-01-24 (30 days; stable in-repo seams; re-check if Phase 1 changes touch `normalize_engine_options`, parser structs, or guard scripts)
