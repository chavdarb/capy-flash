---
phase: 03-documentation-guards-and-verification-evidence
reviewed: 2026-12-27T16:52:23Z
depth: standard
files_reviewed: 19
files_reviewed_list:
  - README.md
  - apps/cli/options.cpp
  - apps/perplexity/options.cpp
  - docs/README.md
  - docs/capy-flash/diagnostics.md
  - docs/cli.md
  - docs/maintainer/engine-architecture.md
  - docs/maintainer/tensor-parallel.md
  - docs/perplexity.md
  - docs/reports/p2p-prefill-decode-comparison.md
  - docs/reports/p2p-toggle-regression-summary.md
  - docs/reports/qwen4-decode-investigation.md
  - docs/serving/capy-flash.md
  - docs/serving/options.md
  - src/CMakeLists.txt
  - src/serve/serve_options.cpp
  - tests/test_disk_kv_cache.cpp
  - tools/golden/README.md
  - tools/golden/tp1_golden.cpp
findings:
  critical: 0
  warning: 6
  info: 4
  total: 10
  necessity: 0
status: issues_found
---

# Phase 03: Code Review Report

**Reviewed:** 2026-12-27T16:52:23Z
**Depth:** standard
**Files Reviewed:** 19
**Status:** issues_found

## Summary

Re-review after gap-closure plans 03-04, 03-05 and 03-06, against the current working tree (`0db91576`). All 19 listed files were re-read and the six prior findings (`WR-01`..`WR-04`, `IN-01`..`IN-02`) re-verified at their live locations.

Verified resolved by the gap-closure plans:
- **WR-03** (expert-residency freeze recipe): resolved by `9e80327f` (`docs/serving/options.md:354-359`, `docs/maintainer/tensor-parallel.md:765-768`). The recipe is now limited to Qwen3.8-Flash-Next, and NemoChonk Nano's lack of a server-side freeze switch (`ValidationOptions::expert_freeze` is validation-driver only) is stated accurately against `include/ninfer/types.h:471-490` and `src/models/mistral5/program/validation_hooks.cpp:41-66`.
- **WR-04** (tp 2 Host tiers): resolved by `0db91576` (`docs/maintainer/tensor-parallel.md:71-74`, `:550-559`, `docs/maintainer/engine-architecture.md:702-705`). The stale rejection row and the "no rank 1 copy / capacity 0" claims are gone and now match `src/serve/serve_options.cpp:1383-1395` and `docs/serving/options.md:374-384`.
- The 03-05 code fixes (`tools/golden/tp1_golden.cpp:61-63`, `tools/golden/README.md:21-23`, `tests/test_disk_kv_cache.cpp:43-61`) are correct: the tp 1 golden runner treats `--no-tp-p2p` as a no-op as tp 1 ignores P2P configuration, and `directory_bytes` uses error-code iterator/stat overloads so vanished temporary files no longer throw.

Four prior findings are still open and are re-reported below with their original IDs: **WR-01**, **WR-02**, **IN-01**, **IN-02**. Six additional defects are reported: an inaccurate `NINFER_TP_*` scope sentence in the environment-variable reference (WR-05), an evidence overclaim about "host-staged runs matched ... golden output" introduced by 03-04 (WR-06), non-strict/overflowing float option parsing in `ninfer-serve` with undefined behavior on `inf`/`1e100` budgets (WR-07), and a wrong `--turn-anchors` default in the help/options contract for Mistral 5 and Muse Glimmer (WR-08), plus two informational parser/wording items (IN-03, IN-04). Necessity review was performed against `necessity-review.md`; no necessity findings were identified. No structural-findings block was supplied.

## Warnings

### WR-01: `--host-pinned-max-gib` help still says "Same results" although paged-out experts can change tokens

**File:** `src/serve/serve_options.cpp:462`
**Severity:** WARNING
**Category:** documentation / incorrect help text
**Issue:** Still present after the gap-closure plans. The help block ends with "Same results, slower where pageable", contradicting the shipped guides and behavior: `docs/serving/options.md:79` says on long prompts the tokens can differ from a fully pinned run because the CPU computes those layers' experts instead of streaming them; `docs/capy-flash/diagnostics.md:40` marks the result as numerics on prompts that stream experts; `docs/serving/capy-flash.md:170-175` and `README.md:99-103` say the same. Since the executable `--help` is the exact option contract (`docs/README.md:26`), this line tells users the setting is token-preserving when it is not.

**Fix:** Rewrite the line to match the guides, e.g. "Pageable layers compute missing experts on the CPU instead of streaming them, so long prompts can produce different tokens than a fully page-locked run; slower where pageable; the Host KV planes of --kv-ram-active count in N (NINFER_HOST_PINNED_MAX_GIB also sets it)."

### WR-02: Perplexity guide still says tp 2 Main KV is `bf16`/`int8` only, omitting supported `nvfp4`

**File:** `docs/perplexity.md:83-84`
**Severity:** WARNING
**Category:** documentation / behavior mismatch
**Issue:** Still present after the gap-closure plans. The paragraph states "As for every `--tp 2` run, the Main KV types are `bf16` and `int8` only, so the default `fp8` is rejected at startup." Shipped tp 2 validation accepts `nvfp4` too (`src/models/qwen3_5/instance.cpp:35-40`, error text "Engine tp 2 supports only bf16, int8 and nvfp4 KV caches"), and the same phase's executable help says so (`apps/perplexity/options.cpp:38-39`: "it needs --kv-dtype bf16|int8|nvfp4"; `docs/cli.md:326-327`, `docs/serving/options.md:54`, `docs/capy-flash/diagnostics.md:197` also list `nvfp4`). The guide can steer users away from a supported KV format and contradicts its own tool's `--help`.

**Fix:** Change to "As for every `--tp 2` run, the Main KV types are `bf16`, `int8` and `nvfp4` only, so the default `fp8` (and `k8v4`) is rejected at startup."

### WR-05: Environment-variable reference says all `NINFER_TP_*` switches apply only to the Qwen models

**File:** `docs/capy-flash/diagnostics.md:58-60`
**Severity:** WARNING
**Category:** documentation / behavior mismatch
**Issue:** The sentence "Mistral 5 (NemoChonk Nano) reads none of these variables: ... and the `NINFER_TP_*` switches below apply to the Qwen models" is contradicted elsewhere in the same file and by source. `NINFER_TP_P2P` is Engine-level for every model and entry point (`src/runtime/engine/engine_options.cpp:52-63`; the file's own table at `docs/capy-flash/diagnostics.md:197` says "for all models and entry points"), and `NINFER_TP_XIN_KERNEL` is read by the common `ops::HostExchange` path (`src/ops/common/allreduce.cu:365-372, 460-462`) used by every tp 2 family, not only Qwen; the file's own row at `docs/capy-flash/diagnostics.md:82` explicitly names NemoChonk for it. A reader administering NemoChonk Nano, Inkling 2 Mini or Muse Glimmer can wrongly conclude that `NINFER_TP_P2P=off` or `NINFER_TP_XIN_KERNEL=0` do not apply to those families.

**Fix:** Name the actual scope: most `NINFER_TP_*` switches (`NINFER_TP_MAILBOX_*`, `NINFER_TP_HOST_EXCHANGE`, `NINFER_TP_PEER_OVERLAP`, `NINFER_TP_AR_PAYLOAD`, `NINFER_TP_EXCHANGE_PREFETCH_KIB`, `NINFER_TP_SELECTOR`, `NINFER_TP_RANK_PROBE`) are implemented in the Qwen models, while `NINFER_TP_P2P` is Engine-level for all models and `NINFER_TP_XIN_KERNEL` applies to every family that uses the host-staged `HostExchange` (including NemoChonk).

### WR-06: P2P evidence prose claims "host-staged runs matched ... golden output", but the golden gate is tp 1 and ignores P2P

**File:** `docs/serving/options.md:353`; also `docs/maintainer/tensor-parallel.md:754-763` and `docs/perplexity.md:78-79`
**Severity:** WARNING
**Category:** documentation / evidence scope mismatch
**Issue:** The 03-04 rewording states "the host-staged runs matched the perplexity and golden output" (canonical guide), "with host-staged runs matching the perplexity and golden output" (tensor-parallel.md, linked only to the P2P reports), and "host-staged runs matched the perplexity and golden output" (perplexity.md). The perplexity half is supported by the tp 2 `--no-tp-p2p` gate ppl stage, but the golden stage runs `ninfer-tp1-golden` on one device with no `--tp 2` (`tools/tp2/gate.sh:128` sets a single visible device and passes no `--tp`), and `tools/golden/README.md:21-23` states that tp 1 ignores P2P configuration and `--no-tp-p2p` is a no-op there. The three linked reports under `docs/reports/` contain no golden or perplexity measurements either (`grep -i "golden\|perplexity"` returns none). The docs therefore attribute tp 2 host-staged verification coverage to a tp 1 gate that never exercises the transport.

**Fix:** Restrict the claim to what the evidence shows, e.g. "the host-staged `--no-tp-p2p` perplexity runs matched the reference (the tp 1 golden gate is unaffected because P2P is a tp 2 policy)" in all three files, and keep the report links for the throughput/smoke evidence.

### WR-07: `ninfer-serve` float option parsing accepts trailing garbage and can convert infinity/out-of-range doubles to `size_t` (undefined behavior)

**File:** `src/serve/serve_options.cpp:798-809, 1003-1012, 1063-1074, 1157-1165`
**Severity:** WARNING
**Category:** input validation / undefined behavior
**Issue:** The float options use `std::stod`/`std::stof` without checking how many characters were consumed, unlike `parse_float_in` (line 42). Thus `--decode-share 0.5junk`, `--expert-half-life 128x` and `--rope-yarn-factor 2abc` are silently accepted as valid values. Worse, `--kv-budget-gib` checks only `!(gib > 0.0)`: `--kv-budget-gib inf` (and finite but out-of-range values such as `1e100`) passes that check, and `static_cast<std::size_t>(gib * 1073741824.0)` is undefined behavior when the truncated value cannot be represented in `size_t` (C++ [conv.fpint]), yielding an arbitrary budget. `--decode-share`/`--expert-half-life` reject NaN/inf via their range/isfinite checks, but still accept trailing text.

**Fix:** Parse these values with `std::strtod`/`std::strtof` and require `end != text`, `*end == '\0'`, `errno != ERANGE`, and `std::isfinite(value)`; for `--kv-budget-gib`, also bound the value, e.g. `gib <= static_cast<double>(std::numeric_limits<std::size_t>::max()) / 1073741824.0`, before casting. A shared strict float helper could mirror `parse_float_in`.

### WR-08: `--turn-anchors` help and options table state the wrong default for NemoChonk Nano and Muse Glimmer at tp 1

**File:** `src/serve/serve_options.cpp:369`; `docs/serving/options.md:97`
**Severity:** WARNING
**Category:** documentation / help default mismatch
**Issue:** Both the executable help and the options table say the default is "`0` at tp 2, on the Qwen4 models and on Inkling 2, `1` otherwise". The actual `LoadSummary::turn_anchors` default is 0 for every family except dense Qwen3.5: `src/models/lanes/instance.h:148` sets `summary.turn_anchors = 0` for Inkling 2 and Muse Glimmer, `src/models/mistral5/instance.cpp:164` sets it to 0 for Mistral 5 (NemoChonk Nano), and only the `Qwen3_5ForCausalLM` registry row is 1 (`src/models/registry.cpp:13-16`; Qwen4Exp is 0). `resolve_turn_anchors` (`src/serve/serve_options.cpp:92-100`) returns that model default at tp 1, so Mistral 5 on one GPU and Muse Glimmer at tp 1 default to 0, not 1 as the contract states.

**Fix:** Update both the help string and the table row to list all models whose default is 0 (e.g., "`0` at tp 2, on the Qwen4 models, Inkling 2, NemoChonk Nano and Muse Glimmer; `1` on Qwen3.8-27B at tp 1"), or derive the text from the families' `LoadSummary` defaults.

## Info

### IN-01: Docs index still labels the controlled Qwen4 runs "A/B/B/A" and omits their host-staged scope

**File:** `docs/README.md:37` (the frozen report repeats the label at `docs/reports/qwen4-decode-investigation.md:24`)
**Severity:** INFO
**Category:** documentation / evidence characterization
**Issue:** Still present. The Measurements row describes "controlled Qwen4-35B-A3B greedy A/B/B/A and `NINFER_TP_P2P=off` runs". The report's run table (`docs/reports/qwen4-decode-investigation.md:108-116`) is `A1/A2/A3` (default), `B1/B2/B3` (disabled), then `C1` (`NINFER_TP_P2P=off`) — three repeats per arm plus the environment arm, not an alternating A/B/B/A order — and the exact-output runs were on a host where `nvidia-smi topo -p2p r` reported `GNS`, so direct P2P never activated (`qwen4-decode-investigation.md:217-223`). The canonical and parity guides now describe this correctly; the index row still carries the narrower/incorrect label and omits the host-staged scope.

**Fix:** Reword the row to "three repeated greedy default and `--no-tp-p2p` runs plus an `NINFER_TP_P2P=off` arm on a host where direct P2P did not activate (host-staged): exact-output comparison and conclusion".

### IN-02: Moved Qwen4 report cites stale source line numbers

**File:** `docs/reports/qwen4-decode-investigation.md:38,42`
**Severity:** INFO
**Category:** documentation / stale references
**Issue:** Still present. The frozen report cites `src/serve/serve_options.cpp:1260-1261, 1377` for `--no-tp-p2p` parsing and `options.allow_peer_access = false`; those statements are now at `src/serve/serve_options.cpp:1262-1263, 1379`, and `src/ops/common/peer_access_policy.h:126-225` no longer matches the current `apply_peer_access_policy` span (`126-274`). The report is byte-identical per D-02, and no note outside it records that its source line numbers are a `ca5c9c14` snapshot.

**Fix:** Keep the report byte-identical and add a note in `docs/README.md` (or the report index description) that its source line references are as of `ca5c9c14`; otherwise refresh the two references on the next report revision.

### IN-03: P2P override paragraph mislabels production/performance options as "diagnostic switches"

**File:** `docs/serving/options.md:368-372`; `docs/maintainer/tensor-parallel.md:56-60`
**Severity:** INFO
**Category:** documentation accuracy
**Issue:** The paragraphs introduced by 03-04 begin "The diagnostic switches read the effective `peer_access` fact..." and then list `--elastic` (a serving feature, not diagnostic), `NINFER_TP_HOST_EXCHANGE=1` (classified *production* in `docs/capy-flash/diagnostics.md:101`) and `NINFER_TP_XIN_KERNEL` (classified *performance*, diagnostics line 82), alongside `NINFER_TP_PEER_OVERLAP=force` (diagnostic) and `--no-tp-mailbox`. The override semantics stated are correct, but the collective label is wrong and can mislead readers about which settings are test-only.

**Fix:** Replace "The diagnostic switches" with "The P2P-related options" (or separate the diagnostic switches from production/performance overrides) in both documents.

### IN-04: `ninfer-perplexity --device` accepts negative device ids unlike the other entry points

**File:** `apps/perplexity/options.cpp:79-81`
**Severity:** INFO
**Category:** input validation / inconsistent argument handling
**Issue:** `parse_integer<int>` uses `std::from_chars` on a signed type, so `--device -1` parses successfully and `resolve_tensor_parallel_devices` (`src/product/tensor_parallel_options.h:63-67`) accepts it as the single rank; the failure surfaces later as a generic `std::runtime_error("invalid CUDA device id")` from `ExecutionContext` (`src/core/device.cu:137`) instead of a usage error. Both `ninfer` (`apps/cli/options.cpp:29-35`) and `ninfer-serve` (`src/serve/serve_options.cpp:1150-1152`) reject negative device ids at parse time.

**Fix:** Reject negative values in the `--device` branch (or parse the id as unsigned / with `product::parse_device_id`) and raise `usage_error("invalid device: ...")` consistently with the other CLIs.

---

_Reviewed: 2026-12-27T16:52:23Z_
_Reviewer: the agent (gsd-code-reviewer)_
_Depth: standard_
