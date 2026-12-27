---
phase: 01-configurable-p2p-policy-surface-and-precedence
verified: 2026-12-25T15:24:41Z
status: passed
score: 25/25 must-haves verified
covered_files: [".planning/phases/01-configurable-p2p-policy-surface-and-precedence/01-01-PLAN.md", ".planning/phases/01-configurable-p2p-policy-surface-and-precedence/01-01-SUMMARY.md", ".planning/phases/01-configurable-p2p-policy-surface-and-precedence/01-02-PLAN.md", ".planning/phases/01-configurable-p2p-policy-surface-and-precedence/01-02-SUMMARY.md", ".planning/phases/01-configurable-p2p-policy-surface-and-precedence/01-03-PLAN.md", ".planning/phases/01-configurable-p2p-policy-surface-and-precedence/01-03-SUMMARY.md", ".planning/phases/01-configurable-p2p-policy-surface-and-precedence/01-04-PLAN.md", ".planning/phases/01-configurable-p2p-policy-surface-and-precedence/01-04-SUMMARY.md", "apps/cli/main.cpp", "apps/cli/options.cpp", "apps/cli/options.h", "apps/perplexity/main.cpp", "apps/perplexity/options.cpp", "apps/perplexity/options.h", "docs/capy-flash/diagnostics.md", "docs/perplexity.md", "docs/serving/options.md", "include/ninfer/types.h", "src/product/engine_options.h", "src/runtime/engine/engine_options.cpp", "src/serve/generation_service.cpp", "src/serve/serve_options.cpp", "src/serve/serve_options.h", "tests/cmake/RuntimeTests.cmake", "tests/cmake/TestLabels.cmake", "tests/test_cli_options.cpp", "tests/test_engine_options.cpp", "tests/test_perplexity_options.cpp", "tests/test_serve_options.cpp", "tools/ratchets/getenv.allow"]
covered_digest: "v4:sha256:ca9b96332a8f4ba1c33baba6d1bcdb8a55f915ffdb8724decb4dcdc42355e846"
behavior_unverified: 0
overrides_applied: 0
---

# Phase 1: Configurable P2P Policy Surface and Precedence Verification Report

**Phase Goal:** Operators and embedders can express a P2P disable policy through `EngineOptions`, CLI flags, and `NINFER_TP_P2P` with deterministic precedence, while automatic driver-gated detection remains the default.
**Verified:** 2026-12-25T15:24:41Z
**Status:** passed
**Re-verification:** No — initial verification

## Goal Achievement

### Observable Truths

| # | Truth | Status | Evidence |
|---|-------|--------|----------|
| 1 | At tp 2, `normalize_engine_options` resolves unset `allow_peer_access` to `true` when `NINFER_TP_P2P` is unset, empty, or exactly `auto` | ✓ VERIFIED | `src/runtime/engine/engine_options.cpp:53-63`; matrix cells in `tests/test_engine_options.cpp:128-140` execute and pass |
| 2 | At tp 2, unset `allow_peer_access` with `NINFER_TP_P2P=off` resolves to `false` | ✓ VERIFIED | `engine_options.cpp:57-58`; test cell lines 142-144 pass |
| 3 | At tp 2, any unsupported `NINFER_TP_P2P` value (`on`, `force`, uppercase, whitespace, numeric) throws `std::invalid_argument` naming `NINFER_TP_P2P`, `auto`, `off` | ✓ VERIFIED | `engine_options.cpp:59-62`; invalid literal set `{on, force, ON, OFF, " off", "off ", 0, 1, yes, true}` asserted with message-substring check in `throws_invalid_naming` and passes |
| 4 | An explicit `allow_peer_access` (`true` or `false`) at tp 2 skips reading/validating `NINFER_TP_P2P` | ✓ VERIFIED | Guard is `!options.allow_peer_access.has_value()`; explicit true/false with env `force` and `off` cells pass |
| 5 | Resolution runs before the disabled-context-cache early return (Generation `context_cache.enabled=false` and `CausalScoring`) | ✓ VERIFIED | Block sits at `engine_options.cpp:53` before `ContextCacheOptions& cache` (line 65) and the `!cache.enabled` return; disabled-cache and CausalScoring test cells pass |
| 6 | At tp 1, normalization leaves `allow_peer_access` untouched and reads/validates no environment variable | ✓ VERIFIED | TP-2 guard at `engine_options.cpp:53`; tp-1 cells with env `force` preserve nullopt/false/true and pass (`tp 1 never reads NINFER_TP_P2P` messages, lines 239-258) |
| 7 | The only `std::getenv` for `NINFER_TP_P2P` under `src/` is in `engine_options.cpp`, documented in `diagnostics.md`, allowlisted in `getenv.allow` | ✓ VERIFIED | `grep` shows single `std::getenv("NINFER_TP_P2P")` in `engine_options.cpp:54`; diagnostics row line 197; allowlist line `1 src/runtime/engine/engine_options.cpp`; `check_ratchets.py` and `check_docs.py` exit 0 |
| 8 | `ninfer` and `ninfer-perplexity` accept disable-only `--no-tp-p2p` and record `allow_peer_access=false` only at final resolved tp 2 | ✓ VERIFIED | `apps/cli/options.cpp:238-242`, `apps/perplexity/options.cpp:106-110`; parser tests pass |
| 9 | Absent flag or final tp 1 leaves `allow_peer_access` nullopt for CLI and perplexity (flag accepted as no-op at tp 1) | ✓ VERIFIED | Direct assignment only under `tp_p2p_disabled && tp == 2`; tests cover absent/tp-1 default/tp-1 explicit and pass |
| 10 | Flag order does not matter for CLI and perplexity (`--no-tp-p2p` before or after `--tp 2 --devices A,B`) | ✓ VERIFIED | Post-loop gating after `resolve_tensor_parallel_devices`; both-order parser tests pass |
| 11 | `ninfer` and `ninfer-perplexity` help/usage text lists `--no-tp-p2p` | ✓ VERIFIED | `apps/cli/options.cpp:99-101`, `apps/perplexity/options.cpp:31,40-42`; usage substring assertions pass |
| 12 | No CLI/perplexity parser accepts `--tp-p2p`, `--tp-p2p off`, `--no-tp-p2p on`, or on/force values; stray tokens rejected | ✓ VERIFIED | Unknown-argument paths; rejects tests pass for all three forms in both parsers |
| 13 | Shared `apply_allow_peer_access` preserves nullopt and copies false into `EngineOptions` at `apps/cli/main.cpp` and `apps/perplexity/main.cpp` | ✓ VERIFIED | Helper `src/product/engine_options.h:85-87`; call sites `apps/cli/main.cpp:271` and `apps/perplexity/main.cpp:131`; helper mapping tests pass |
| 14 | `docs/perplexity.md` documents `--no-tp-p2p` in the Two GPUs section | ✓ VERIFIED | `docs/perplexity.md:70-74` under `## Two GPUs` (line 50); `check_docs.py` exits 0 |
| 15 | `ninfer-serve` accepts disable-only `--no-tp-p2p` and records `allow_peer_access=false` only at final resolved tp 2 | ✓ VERIFIED | `src/serve/serve_options.cpp:1260-1261,1375-1377`; serve parser tests pass |
| 16 | Absent flag or final tp 1 leaves serve `allow_peer_access` nullopt | ✓ VERIFIED | Same post-loop gating; absent/default-tp-1/explicit-tp-1 tests pass |
| 17 | Flag order does not matter for serve (`--no-tp-p2p` before or after `--tp 2 --devices A,B`) | ✓ VERIFIED | Both-order serve parser tests pass |
| 18 | Serve help has two-space `--no-tp-p2p` entry, synopsis lists `[--no-tp-p2p]`, `docs/serving/options.md` has backticked table row | ✓ VERIFIED | `serve_options.cpp:212,476-478`; help entry + source-scan help test pass; `docs/serving/options.md:77`; `check_docs.py` exits 0 |
| 19 | No serve parser accepts `--tp-p2p`, `--tp-p2p off`, `--no-tp-p2p on`, or on/force values | ✓ VERIFIED | Rejects tests pass in `tests/test_serve_options.cpp` |
| 20 | Shared helper preserves nullopt and copies false into `EngineOptions` in `to_engine_options` (serve load and unload/reload) | ✓ VERIFIED | `src/serve/generation_service.cpp:451` inside `to_engine_options`; `engine_input_ = to_engine_options(options_)` (line 492) reused for load/reload (line 554); `to_engine_options` tests pass |
| 21 | `tests/test_engine_options.cpp` covers full option × environment × tp × cache matrix, including invalid values and explicit-option-with-invalid-env, asserting `has_value()` and resolved value | ✓ VERIFIED | `tests/test_engine_options.cpp` inspected; all cells present and binary prints `ok` |
| 22 | Every environment-driven test cell starts from known `NINFER_TP_P2P` state and restores previous value | ✓ VERIFIED | `ScopedTpP2pEnv` saves/unsets/restores (lines 40-67); per-cell `env.unset()`/`set()`; restoration test passes |
| 23 | `test_cli_options.cpp` and `test_perplexity_options.cpp` cover absent, both orders at tp 2, tp 1 no-op, rejected forms, usage text, shared-helper mapping | ✓ VERIFIED | Both files inspected; both binaries exit 0 |
| 24 | `test_serve_options.cpp` covers parser/help/mapping plus existing source-scan help test | ✓ VERIFIED | File inspected; binary prints `ok` (includes source-scan test reading `serve_options.cpp`) |
| 25 | All four host option test targets build and pass | ✓ VERIFIED | Compiled directly with `g++ -std=c++20` and executed: engine options (`ok`, exit 0), CLI (exit 0), perplexity (exit 0), serve (`ok`, exit 0). CMake/CTest target route is blocked by pre-existing repo configure error (see Verification Environment Notes); registrations verified statically |

**Score:** 25/25 truths verified (0 present, behavior-unverified)

### Decision Coverage

All trackable CONTEXT.md decisions are honored by shipped artifacts. (4/4 honored, 0 not honored; non-blocking gate.)

### Required Artifacts

| Artifact | Expected | Status | Details |
|----------|----------|--------|---------|
| `include/ninfer/types.h` | Public tri-state `EngineOptions::allow_peer_access` field | ✓ VERIFIED | `std::optional<bool> allow_peer_access;` at line 568 with unset/env/true/false/tp-1 contract comment; no default value |
| `src/runtime/engine/engine_options.cpp` | tp-2 `NINFER_TP_P2P` precedence resolution and strict validation before cache early return | ✓ VERIFIED | Includes `<cstdlib>`, `<string_view>`; resolution at lines 53-63 after tp/devices validation, before `ContextCacheOptions& cache` and `!cache.enabled` return |
| `tests/test_engine_options.cpp` | Host normalization matrix with RAII environment guard | ✓ VERIFIED | 281 lines; substantive assertions across matrix; compiles/runs `ok` |
| `tests/cmake/RuntimeTests.cmake` | `ninfer_engine_options_test` registration | ✓ VERIFIED | Lines 4-7 register test with `${CMAKE_CURRENT_LIST_DIR}/../test_engine_options.cpp` and `${PROJECT_SOURCE_DIR}/src/runtime/engine/engine_options.cpp`, `LIBRARIES ninfer_runtime_support` |
| `tests/cmake/TestLabels.cmake` | `cpu` label registration | ✓ VERIFIED | `ninfer_engine_options_test` at line 25 in alphabetical position between `ninfer_draft_policy_test` and `ninfer_expert_cache_policy_test` |
| `tools/ratchets/getenv.allow` | allowlist entry for `engine_options.cpp` | ✓ VERIFIED | Sorted entry `1 src/runtime/engine/engine_options.cpp` present; `check_ratchets.py` exits 0 |
| `docs/capy-flash/diagnostics.md` | Documented Engine-level `NINFER_TP_P2P` | ✓ VERIFIED | Backticked table row at line 197 under `## 8. Two-GPU transport`; states auto/off, strict case-sensitive, explicit precedence, tp-1 ignore, all models/entry points; class `production`; result `timing/transport selection (existing paths)` |
| `src/product/engine_options.h` | Shared `apply_allow_peer_access` helper | ✓ VERIFIED | Lines 85-87 assign optional unchanged |
| `apps/cli/options.h` | CLI parser field `allow_peer_access` | ✓ VERIFIED | `std::optional<bool> allow_peer_access;` line 39 |
| `apps/cli/options.cpp` | CLI `--no-tp-p2p` branch, post-loop tp gating, usage text | ✓ VERIFIED | `arg == "--no-tp-p2p"` branch; gating at line 242; synopsis and help text lines 83, 99-101 |
| `apps/cli/main.cpp` | CLI mapping into `EngineOptions` | ✓ VERIFIED | `apply_allow_peer_access(engine_options, cli.allow_peer_access)` at line 271 before `Engine` construction at 279 |
| `apps/perplexity/options.h` | Perplexity parser field | ✓ VERIFIED | `std::optional<bool> allow_peer_access;` line 29 |
| `apps/perplexity/options.cpp` | Perplexity branch, gating, help text | ✓ VERIFIED | `option == "--no-tp-p2p"` branch at line 97; gating at 110; usage lines 31, 40-42 |
| `apps/perplexity/main.cpp` | Perplexity mapping into `EngineOptions` | ✓ VERIFIED | `apply_allow_peer_access(engine_options, options.allow_peer_access)` line 131 before `Engine` construction at 132 |
| `docs/perplexity.md` | Perplexity documentation of `--no-tp-p2p` | ✓ VERIFIED | Lines 70-74 under `## Two GPUs` |
| `src/serve/serve_options.h` | Serve parser field | ✓ VERIFIED | `std::optional<bool> allow_peer_access;` line 75 |
| `src/serve/serve_options.cpp` | Serve branch, gating, synopsis, help entry | ✓ VERIFIED | `arg == "--no-tp-p2p"` line 1260; gating line 1377; synopsis line 212; two-space help entry lines 476-478 |
| `src/serve/generation_service.cpp` | Serve mapping including unload/reload input | ✓ VERIFIED | Includes `product/engine_options.h`; `apply_allow_peer_access(out, options.allow_peer_access)` line 451 in `to_engine_options`; `engine_input_` built from it line 492 and reused line 554 |
| `docs/serving/options.md` | Serving option table row | ✓ VERIFIED | Backticked `--no-tp-p2p` table row line 77 |
| `tests/test_cli_options.cpp` | CLI flag/help/mapping cases | ✓ VERIFIED | New cases lines 180-258; compiles and exits 0 |
| `tests/test_perplexity_options.cpp` | Perplexity flag/help/mapping cases | ✓ VERIFIED | New cases lines 78-136; compiles and exits 0 |
| `tests/test_serve_options.cpp` | Serve flag/help/mapping and `to_engine_options` cases | ✓ VERIFIED | New cases lines 1621-1681; compiles and prints `ok` |

`gsd_run query verify.artifacts` per plan: 01-01 7/7, 01-02 8/8, 01-03 4/4, 01-04 4/4 — all passed.

### Key Link Verification

| From | To | Via | Status | Details |
|------|----|-----|--------|---------|
| `include/ninfer/types.h` | `src/runtime/engine/engine_options.cpp` | `has_value()` check before `NINFER_TP_P2P` read | ✓ WIRED | `engine_options.cpp:53-63` reads `options.allow_peer_access`; tool query 3/3 links for 01-01 |
| `tests/test_engine_options.cpp` | `src/runtime/engine/engine_options.cpp` | Test calls `runtime::normalize_engine_options` | ✓ WIRED | Included via `runtime/engine/engine_options.h`; calls direct |
| `tools/ratchets/getenv.allow` | `src/runtime/engine/engine_options.cpp` | Allowlist entry matching single getenv | ✓ WIRED | Exact `1 src/runtime/engine/engine_options.cpp` line; ratchet passes |
| `apps/cli/options.cpp` | `apps/cli/options.h` | Post-loop tp gating assigns `options.allow_peer_access = false` at tp 2 | ✓ WIRED | `apps/cli/options.cpp:242` |
| `apps/cli/main.cpp` | `src/product/engine_options.h` | `apply_allow_peer_access` copies `cli.allow_peer_access` into `EngineOptions` | ✓ WIRED | `apps/cli/main.cpp:271` |
| `apps/perplexity/options.cpp` | `apps/perplexity/main.cpp` | Parser result mapped through `apply_allow_peer_access` | ✓ WIRED | `options.cpp:110` sets field; `main.cpp:131` maps it |
| `src/serve/serve_options.cpp` | `src/serve/serve_options.h` | Post-loop tp gating assigns `options.allow_peer_access = false` at tp 2 | ✓ WIRED | `serve_options.cpp:1377` |
| `src/serve/generation_service.cpp` | `src/product/engine_options.h` | `to_engine_options` calls `apply_allow_peer_access` | ✓ WIRED | `generation_service.cpp:451` |
| `tests/test_engine_options.cpp` | `src/runtime/engine/engine_options.cpp` | Calls `normalize_engine_options` across matrix | ✓ WIRED | Direct calls throughout test |
| `tests/test_cli_options.cpp` | `apps/cli/options.cpp` | Calls `parse_options` and applies `apply_allow_peer_access` | ✓ WIRED | `parse()` uses `parse_options`; mapping assertions lines 228-258; production call site separately verified at `main.cpp:271` |
| `tests/test_serve_options.cpp` | `src/serve/generation_service.cpp` | Asserts `to_engine_options` preserves nullopt/false | ✓ WIRED | Mapping assertions lines 1652-1679 |

All 11/11 key links passed `gsd_run query verify.key-links`.

### Data-Flow Trace (Level 4)

| Artifact | Data Variable | Source | Produces Real Data | Status |
|----------|---------------|--------|--------------------|--------|
| `include/ninfer/types.h` / `src/runtime/engine/engine_options.cpp` | `options.allow_peer_access` | `std::getenv("NINFER_TP_P2P")` or explicit option after normalization | Yes (resolved concrete bool at tp 2) | ✓ FLOWING |
| `src/runtime/engine/engine.cpp` | `Impl::options` | `runtime::normalize_engine_options(std::move(engine_options))` line 135; published by `Engine::options()` | Yes | ✓ FLOWING |
| `apps/cli/options.cpp` → `apps/cli/main.cpp` | `cli.allow_peer_access` | `parse_options` → `apply_allow_peer_access` → `EngineOptions` → `Engine` | Yes | ✓ FLOWING |
| `apps/perplexity/options.cpp` → `apps/perplexity/main.cpp` | `options.allow_peer_access` | `parse_options` → `apply_allow_peer_access` → `EngineOptions` → `Engine` | Yes | ✓ FLOWING |
| `src/serve/serve_options.cpp` → `src/serve/generation_service.cpp` | `options.allow_peer_access` | `parse_serve_options` → `to_engine_options` → `engine_input_`; reused for load/reload at line 554 | Yes | ✓ FLOWING |

### Behavioral Spot-Checks

| Behavior | Command | Result | Status |
|----------|---------|--------|--------|
| Engine options full matrix | `g++ -std=c++20 -O2 -Iinclude -Isrc tests/test_engine_options.cpp src/runtime/engine/engine_options.cpp -o /tmp/opencode/verif_engine_options_test && /tmp/opencode/verif_engine_options_test` | `ok`, exit 0 | ✓ PASS |
| CLI `--no-tp-p2p` parser/help/mapping | `g++ -std=c++20 -O2 -Iinclude -Isrc -Iapps/cli -Ithird_party/spdlog/include tests/test_cli_options.cpp apps/cli/options.cpp src/product/logging/logging.cpp -o /tmp/opencode/verif_cli_options_test && /tmp/opencode/verif_cli_options_test` | exit 0 | ✓ PASS |
| Perplexity `--no-tp-p2p` parser/help/mapping | `g++ -std=c++20 -O2 -Iinclude -Isrc -Iapps/perplexity -Ithird_party/spdlog/include tests/test_perplexity_options.cpp apps/perplexity/options.cpp src/product/logging/logging.cpp -o /tmp/opencode/verif_perplexity_options_test && /tmp/opencode/verif_perplexity_options_test` | exit 0 | ✓ PASS |
| Serve parser/help/source-scan/to_engine_options | `g++ -std=c++20 -O1 -ffunction-sections -fdata-sections -Iinclude -Isrc -Ithird_party -Ithird_party/spdlog/include -Ithird_party/nlohmann -Ithird_party/cpp-httplib -Ithird_party/utf8proc/include -I/usr/local/cuda-13.1/include -DNINFER_SOURCE_DIR="\"$(pwd)\"" tests/test_serve_options.cpp src/serve/serve_options.cpp src/serve/serve_profiles.cpp src/serve/translate.cpp src/serve/generation_service.cpp src/text/script_mask.cpp src/product/logging/logging.cpp src/artifact/*.cpp src/runtime/contract/sampling.cpp src/ops/host_moe/host_moe_executor.cpp src/core/weight_view.cpp -Wl,--gc-sections -o /tmp/opencode/verif_serve_options_test && /tmp/opencode/verif_serve_options_test` | `ok`, exit 0 | ✓ PASS |
| `ninfer` and `ninfer-perplexity` entry-point compilation | `g++ -std=c++20 -fsyntax-only ... apps/cli/main.cpp` and `... apps/perplexity/main.cpp` | both exit 0 | ✓ PASS |
| Documentation guard | `python3 -B tools/check_docs.py .` | `check_docs: 126 flags, 69 variables, 22 recipes documented`, exit 0 | ✓ PASS |
| Ratchet guard | `python3 -B tools/check_ratchets.py` | exit 0 | ✓ PASS |
| CMake configure / CTest targets | `cmake -S . -B /tmp/opencode/verify-cmake -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON -DPython3_EXECUTABLE=$(command -v python3)` | Fails at generate step with pre-existing `WHOLE_ARCHIVE` link-feature errors at `src/CMakeLists.txt:25` | ? SKIP (environment limitation, see notes) |
| Whitespace check | `git diff --check 9c79d144..HEAD` | exit 0 | ✓ PASS |
| Commit validity | `gsd-tools.cjs query verify.commits 8d11569a ... b792ef0d` | `all_valid: true`, 8/8 | ✓ PASS |

### Probe Execution

| Probe | Command | Result | Status |
|-------|---------|--------|--------|
| — | — | No probes declared or implied by this phase (no `scripts/*/tests/probe-*.sh`; not a migration/tooling phase) | SKIPPED |

### Requirements Coverage

Phase 1 requirement IDs from PLAN frontmatter: ENG-01 (01-01, 01-04), CLI-01 (01-02, 01-03, 01-04), CLI-02 (01-02, 01-04), ENV-01 (01-01, 01-04), PREC-01 (01-01, 01-02, 01-03, 01-04). All five appear in REQUIREMENTS.md and all map to Phase 1.

| Requirement | Source Plan | Description | Status | Evidence |
|-------------|-------------|-------------|--------|----------|
| ENG-01 | 01-01, 01-04 | Public `EngineOptions::allow_peer_access` optional bool: unset consults environment then automatic detection, `true` permits driver-gated P2P, `false` disables direct P2P; accepted and ignored at tp 1 | ✓ SATISFIED | Field in `include/ninfer/types.h:565-568`; resolution in `engine_options.cpp:53-63`; tp-1 preservation and tp-2 matrix tests pass; enforcement of disabled behavior is tracked as ENG-02 in Phase 2 per ROADMAP |
| CLI-01 | 01-02, 01-03, 01-04 | `ninfer` and `ninfer-serve` accept `--no-tp-p2p`, document in `--help`/usage, propagate explicit disable to `EngineOptions`, no-op at `--tp 1` | ✓ SATISFIED | Parser branches + post-loop tp-2 gating in `apps/cli/options.cpp`, `src/serve/serve_options.cpp`; help/synopsis entries; mapping at `apps/cli/main.cpp:271` and `to_engine_options` (`generation_service.cpp:451`) used for reload; tests pass |
| CLI-02 | 01-02, 01-04 | `ninfer-perplexity` accepts `--no-tp-p2p`, documents in `--help` and `docs/perplexity.md`, propagates explicit disable to `EngineOptions` | ✓ SATISFIED | Parser/gating `apps/perplexity/options.cpp`; usage text lines 31,40-42; `docs/perplexity.md:70-74`; mapping `apps/perplexity/main.cpp:131`; tests pass |
| ENV-01 | 01-01, 01-04 | Engine reads `NINFER_TP_P2P` once during option normalization: `auto`/unset automatic, `off` disabled, any other value fails startup naming variable and accepted values; all entry points including causal scoring | ✓ SATISFIED | Single `getenv` in `engine_options.cpp:54` before disabled-cache return; strict exact-byte validation; `CausalScoring` path tested; all three entry points construct `Engine` from options normalized by `normalize_engine_options` (`engine.cpp:135`) |
| PREC-01 | 01-01, 01-02, 01-03, 01-04 | Precedence explicit Engine option/CLI flag > `NINFER_TP_P2P` > automatic default; explicit allow/auto never forces P2P when unsupported; no parser accepts `on`/`force` | ✓ SATISFIED | `has_value()` check skips env; explicit true/false precedence tests; all parsers reject `--tp-p2p`, `--tp-p2p off`, `--no-tp-p2p on`, and env rejects `on`/`force`; `true` means permit driver-gated P2P only |

Orphaned requirements: none. REQUIREMENTS.md maps only ENG-01, CLI-01, CLI-02, ENV-01, PREC-01 to Phase 1, and all are claimed across the four plans.

### Test Quality Audit

| Test File | Linked Req | Active | Skipped | Circular | Assertion Level | Verdict |
|-----------|-----------|--------|---------|----------|-----------------|---------|
| `tests/test_engine_options.cpp` | ENG-01, ENV-01, PREC-01 | Yes (full matrix + guard) | 0 | None | Value / Behavioral | PASS |
| `tests/test_cli_options.cpp` | CLI-01, PREC-01 | Yes (parser, help, mapping) | 0 | None | Behavioral (parser output), Value | PASS |
| `tests/test_perplexity_options.cpp` | CLI-02, PREC-01 | Yes (parser, help, mapping) | 0 | None | Behavioral, Value | PASS |
| `tests/test_serve_options.cpp` | CLI-01, PREC-01 | Yes (parser, help, source-scan, `to_engine_options`) | 0 | None | Behavioral, Value | PASS |

**Disabled tests on requirements:** 0
**Circular patterns detected:** 0
**Insufficient assertions:** 0 (see IN-01 note below: mapping helper is tested directly rather than through entry-point `main`; production call sites verified by grep)

### Anti-Patterns Found

| File | Line | Pattern | Severity | Impact |
|------|------|---------|----------|--------|
| `tests/test_engine_options.cpp` | 15-24 | `throws_invalid` helper defined but unused; unused includes `<functional>`, `<vector>` (review IN-02) | ℹ️ Info | Dead test code only; no behavioral effect |
| `include/ninfer/types.h`, help/docs surfaces | 565-568 | New user-facing wording describes `--no-tp-p2p` / `NINFER_TP_P2P=off` as disabling direct P2P, while execution consumers are deferred to Phase 2 (`ops::enable_peer_access` still unconditional) — review WR-01 (open disposition) | ⚠️ Warning | Intentional Phase 1 scope boundary in ROADMAP/CONTEXT (ENG-02/ENF-01/ENF-02/RPT-01 are Phase 2); not a Phase 1 must-have failure |
| `tests/test_cli_options.cpp`, `tests/test_perplexity_options.cpp` | 228-258, 107-136 | Mapping tests call shared helper directly rather than entry-point `main.cpp` mapping (review IN-01) | ℹ️ Info | Production call sites at `apps/cli/main.cpp:271` and `apps/perplexity/main.cpp:131` verified by inspection; no automatic test guards their removal |

No `TBD`, `FIXME`, `XXX`, `TODO`, `HACK`, or `PLACEHOLDER` markers in any phase-modified file.

### Verification Environment Notes

- `cmake -S . -B /tmp/opencode/verify-cmake -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON ...` fails during the generate step with pre-existing `WHOLE_ARCHIVE` link-item feature errors at `src/CMakeLists.txt:25`. No phase commit touches `src/CMakeLists.txt`.
- Because of that pre-existing configure failure, the four host test targets were verified by direct `g++ -std=c++20` compilation against their real source translation units (equivalent include/lib inputs) rather than by `cmake --build`/`ctest`. All four compiled and exited 0. CMake target registrations (`tests/cmake/RuntimeTests.cmake`, `ProductTests.cmake`, `TestLabels.cmake`) were verified statically.
- `ninfer` and `ninfer-perplexity` entry-point translation units also passed `g++ -fsyntax-only`.

### Human Verification Required

None — all Phase 1 must-haves are programmatically verified. Enforcement/transport behavior and full documentation remain explicitly scheduled in Phases 2 and 3 per ROADMAP.

### Gaps Summary

No gaps. All 25 plan truths, 23 artifacts, and 11 key links pass; all 4 CONTEXT decisions are honored; all five Phase 1 requirement IDs are accounted for and satisfied. The only open items are the documented code-review observations (WR-01: enforcement is Phase 2 scope; IN-01: CLI/perplexity mapping test depth; IN-02: dead test helper/includes) and the pre-existing CMake configure failure, none of which block the Phase 1 goal.

---

_Verified: 2026-12-25T15:24:41Z_
_Verifier: the agent (gsd-verifier)_
