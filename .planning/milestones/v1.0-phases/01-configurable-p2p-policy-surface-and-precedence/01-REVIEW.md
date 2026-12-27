---
phase: 01-configurable-p2p-policy-surface-and-precedence
reviewed: 2026-12-25T15:44:09Z
depth: standard
files_reviewed: 22
files_reviewed_list:
  - apps/cli/main.cpp
  - apps/cli/options.cpp
  - apps/cli/options.h
  - apps/perplexity/main.cpp
  - apps/perplexity/options.cpp
  - apps/perplexity/options.h
  - docs/capy-flash/diagnostics.md
  - docs/perplexity.md
  - docs/serving/options.md
  - include/ninfer/types.h
  - src/product/engine_options.h
  - src/runtime/engine/engine_options.cpp
  - src/serve/generation_service.cpp
  - src/serve/serve_options.cpp
  - src/serve/serve_options.h
  - tests/cmake/RuntimeTests.cmake
  - tests/cmake/TestLabels.cmake
  - tests/test_cli_options.cpp
  - tests/test_engine_options.cpp
  - tests/test_perplexity_options.cpp
  - tests/test_serve_options.cpp
  - tools/ratchets/getenv.allow
findings:
  critical: 0
  warning: 2
  info: 3
  total: 5
  necessity: 0
status: issues_found
---

# Phase 01: Code Review Report

**Reviewed:** 2026-12-25T15:44:09Z
**Depth:** standard
**Files Reviewed:** 22
**Status:** issues_found

## Summary

The phase adds `EngineOptions::allow_peer_access` as an optional bool, resolves `NINFER_TP_P2P` for `tp 2` inside `runtime::normalize_engine_options` before the disabled-context-cache early return, and wires a disable-only `--no-tp-p2p` flag through `ninfer`, `ninfer-perplexity`, and `ninfer-serve` (including `to_engine_options()` for serve unload/reload). The parser behavior is order-independent, tp-1 flags are accepted without being recorded, invalid environment values fail with a message naming the variable and accepted values, and explicit configuration skips environment validation as specified by the phase decisions. `tools/check_docs.py` and `tools/check_ratchets.py` pass, and `tests/test_engine_options.cpp` builds and passes standalone.

The main defect is that the new user-facing documentation, help text, and public-field comment describe P2P disabling as effective behavior, while `Engine::initialize_execution()` still enables P2P unconditionally through `ops::enable_peer_access(execution)`; the flag only reaches option storage. Enforcement is planned for Phase 2, but the Phase 1 surface advertises it as working. I also found two input-validation/documentation gaps and two test-quality gaps. Necessity review was performed against `necessity-review.md`; no necessity findings were identified. No structural findings were supplied.

## Warnings

### WR-01: Documented P2P disable policy is not consumed by execution yet

**File:** `include/ninfer/types.h:565-568` (also `apps/cli/options.cpp:100-101`, `apps/perplexity/options.cpp:41-42`, `src/serve/serve_options.cpp:476-478`, `docs/capy-flash/diagnostics.md:197`, `docs/perplexity.md:70-74`, `docs/serving/options.md:77`)
**Severity:** WARNING
**Category:** bug / documentation
**Issue:** The new field comment and all new user-facing text state that `--no-tp-p2p` and `NINFER_TP_P2P=off` disable direct peer access. At this commit `allow_peer_access` is only normalized and stored: `src/runtime/engine/engine.cpp:25-29` still calls `ops::enable_peer_access(execution)` unconditionally, and model programs re-call `ops::enable_peer_access` themselves (`src/models/qwen3_5/program/tp2/program_impl_tp2.cpp:221`, `src/models/mistral5/program/tp2/program_impl_tp2.cpp:119`, `src/models/inkling2/program/execution.cpp:145`, `src/models/glimmer/program/execution.cpp:153`). An operator passing `--no-tp-p2p` on a P2P-capable pair therefore still gets direct P2P while the help and docs say it is disabled. Enforcement is mapped to Phase 2 (ENF-01/ENF-02), but the Phase 1 help/docs/public comment present the behavior as already active.
**Fix:** Either consume the resolved value in `initialize_execution` / `ops::enable_peer_access` and stop model programs from re-enabling P2P (the Phase 2 work), or qualify the Phase 1 help, docs, and field comment to say the policy is recorded here and enforced in a later phase. Add a test that the resolved value reaches the effective execution decision, not only `Engine::options()`.

### WR-02: `ninfer-perplexity` accepts negative `--device` values

**File:** `apps/perplexity/options.cpp:77-79` (with `parse_integer` at `apps/perplexity/options.cpp:18-26`)
**Severity:** WARNING
**Category:** bug / input validation
**Issue:** `--device` is parsed with `parse_integer<int>`, which uses `std::from_chars` for signed `int` and therefore accepts `"-1"`. After `resolve_tensor_parallel_devices` the `Options` value contains `device == -1` and `devices == {-1}`; `parse_options` returns normally even though `apps/perplexity/options.h:35` documents that it throws `std::invalid_argument` for a malformed command line. The invalid device only fails later inside `ExecutionContext`/`DeviceContext` (`src/core/device.cu:137`, `throw std::runtime_error("invalid CUDA device id")`), after Engine setup. Both other entry points reject negative device ids (`apps/cli/options.cpp:29-35` via `parse_u64`; `src/serve/serve_options.cpp:32-40` via `parse_nonnegative_int`). Verified: parsing `ninfer-perplexity model.ninfer --text a.txt --device -1` returns `device=-1`.
**Fix:** Parse `--device` with the shared `ninfer::product::parse_device_id(value("--device"))` (already available through `product/tensor_parallel_options.h`), which rejects signs and out-of-range values, or make `parse_integer` reject negative values for this argument. Add a negative-device case to `tests/test_perplexity_options.cpp`.

## Info

### IN-01: CLI and perplexity mapping tests do not exercise the production wiring

**File:** `tests/test_cli_options.cpp:228-258`, `tests/test_perplexity_options.cpp:107-136`
**Severity:** INFO
**Category:** code quality / test gap
**Issue:** Both tests construct a fresh `EngineOptions` and call `apply_allow_peer_access` directly. The production mappings are inline in `apps/cli/main.cpp:271` and `apps/perplexity/main.cpp:131`; deleting either call would leave every new test green. Only `tests/test_serve_options.cpp` exercises a real mapping function (`to_engine_options`).
**Fix:** Extract the CLI and perplexity `EngineOptions` assembly into testable mapping functions (as serve has), or add a source-level assertion that those entry points call `apply_allow_peer_access` with the parsed option field.

### IN-02: Dead helper and unused includes in the new engine-options test

**File:** `tests/test_engine_options.cpp:3,11,21-26`
**Severity:** INFO
**Category:** code quality / dead code
**Issue:** `throws_invalid` is defined but never used (all invalid cases use `throws_invalid_naming`), and `<functional>` (line 3) and `<vector>` (line 11) are included but not used.
**Fix:** Remove `throws_invalid` and the unused `<functional>` and `<vector>` includes.

### IN-03: Perplexity documentation omits the tp-1 environment-ignore rule and env-off case

**File:** `docs/perplexity.md:70-74`
**Severity:** INFO
**Category:** documentation
**Issue:** The new paragraph says `NINFER_TP_P2P` "stops startup on any other value" and that without the flag "the Engine automatically uses driver-gated P2P when both GPUs support it", qualifying only the flag as ignored at `--tp 1`. In the implementation, `normalize_engine_options` skips reading and validating `NINFER_TP_P2P` entirely when `tp != 2` (`src/runtime/engine/engine_options.cpp:53-62`), so a malformed variable does not stop startup at `--tp 1`; and without the flag an `NINFER_TP_P2P=off` value still disables P2P. `docs/capy-flash/diagnostics.md:197` states the tp-1 rule correctly. The wording can mislead readers comparing the two tables.
**Fix:** State explicitly that `NINFER_TP_P2P` is ignored (not read or validated) at `--tp 1`, and that automatic detection applies without the flag only when the environment does not set `off`.

---

_Reviewed: 2026-12-25T15:44:09Z_
_Reviewer: the agent (gsd-code-reviewer)_
_Depth: standard_
