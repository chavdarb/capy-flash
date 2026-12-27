---
phase: 02-engine-level-enforcement-and-transport-selection
reviewed: 2026-12-25T18:33:53Z
depth: standard
files_reviewed: 37
files_reviewed_list:
  - include/ninfer/ops/allreduce.h
  - include/ninfer/types.h
  - src/core/device.h
  - src/models/glimmer/program/execution.cpp
  - src/models/inkling2/program/execution.cpp
  - src/models/lanes/tp2_transport.h
  - src/models/mistral5/program/tp2/program_impl_tp2.cpp
  - src/models/qwen3_5/program/tp2/program_impl_tp2.cpp
  - src/ops/common/allreduce.cu
  - src/ops/common/peer_access_policy.h
  - src/product/logging/startup_log.cpp
  - src/runtime/engine/engine.cpp
  - src/serve/operational_log.cpp
  - tests/cmake/RuntimeTests.cmake
  - tests/cmake/TestLabels.cmake
  - tests/models/glimmer/drafter_replay.cpp
  - tests/models/glimmer/glimmer_tf_driver.cpp
  - tests/models/inkling2/inkling2_tf_driver.cpp
  - tests/models/inkling2/inkling2_vision_driver.cpp
  - tests/models/mistral5/m5_tf_driver.cpp
  - tests/models/qwen3_5/test_text_context_tp2.cpp
  - tests/ops/test_allreduce.cpp
  - tests/ops/test_allreduce_f32.cpp
  - tests/ops/test_attn_input_proj_split.cpp
  - tests/ops/test_concat_rows_split.cpp
  - tests/ops/test_flash_next_tp2_moe.cpp
  - tests/ops/test_linear_add_split.cpp
  - tests/ops/test_linear_split.cpp
  - tests/ops/test_linear_swiglu_split.cpp
  - tests/ops/test_output_head_split.cpp
  - tests/ops/test_peer_access_policy_cuda.cpp
  - tests/ops/test_proposal_head_split.cpp
  - tests/ops/test_proposal_topk_split.cpp
  - tests/ops/tests.cmake
  - tests/test_peer_access_policy.cpp
  - tests/test_pretty_logging.cpp
  - tests/test_tp2_eager_transport.cpp
findings:
  critical: 0
  warning: 3
  info: 3
  total: 6
  necessity: 0
status: issues_found
---

# Phase 02: Code Review Report

**Reviewed:** 2026-12-25T18:33:53Z
**Depth:** standard
**Files Reviewed:** 37
**Status:** issues_found

## Summary

The phase moves the tp 2 peer-access decision to a single Engine-startup policy call (`ops::apply_peer_access` → CUDA-free `apply_peer_access_policy`), publishes the effective fact on `ExecutionContext::peer_access` and `LoadSummary`, removes the four family Programs' re-probes/re-enables, derives `HostExchange`'s receive-kernel choice from the published fact, and reports the three startup states from `engine_ready`. The host tests `test_peer_access_policy`, `test_tp2_eager_transport`, and `test_pretty_logging` were compiled and run from the tree and pass; `tools/check_ratchets.py` exits 0.

The main defect is in the allowed-path error handling of the policy: a `set_device` failure after the first direction was enabled returns with `active=false` without rolling back the already-enabled direction, leaving CUDA context state inconsistent with the published `ExecutionContext::peer_access`. I also found a reliability problem in the new real-CUDA test (it fails, rather than skips, on capability-advertised pairs whose peer mapping is rejected) and a contract-comment mismatch around mapping failures and the warning channel. Network/hardware coverage remains unverified on a P2P-capable pair; the maintainer GPUs have no P2P. Necessity review was performed against `necessity-review.md`; no necessity findings were identified, and no structural findings block was supplied.

## Warnings

### WR-01: Allowed-path `set_device` failure does not roll back the direction already enabled

**File:** `src/ops/common/peer_access_policy.h:227-238`
**Severity:** WARNING
**Category:** bug / error handling
**Issue:** In the `allow == true` loop, rank 0 can successfully call `enable_peer(pair[1])`; the next iteration can then fail `ops.set_device(pair[1])`. That branch warns, clears the error, restores the previous device, and returns `active == false` without calling `peer_rollback_enabled(pair, rank, ...)`. Device 0→1 therefore remains peer-enabled in the CUDA context while `result.active` and `ec.peer_access` say direct P2P is inactive, violating the invariant stated in `include/ninfer/ops/allreduce.h:104-106` that an enable path rolls back the directions it enabled. The subsequent Engine then selects host-staged transports while the context still has partial P2P enabled, and the host matrix does not cover this branch (`tests/test_peer_access_policy.cpp` only injects failures in `enable_peer`, not `set_device`).
**Fix:** Roll back enabled directions before restoring the device in that branch:
```cpp
if (set_status != statuses.success) {
    peer_append_warning(warning, mode + ": set_device " +
                                     peer_device_label(pair[rank]) + " failed: " +
                                     peer_error_text(ops, set_status));
    peer_clear_after(ops, statuses, set_status, peer_device_label(pair[rank]),
                     mode.c_str(), warning);
    peer_rollback_enabled(pair, rank, ops, statuses, mode, warning);
    peer_restore_device(previous, saved, ops, statuses, mode, warning);
    result.warning = std::move(warning);
    return result;
}
```
Add a fake-ops case with `set_device_status[1] = kUnexpected` (rank 0 enable succeeds) asserting `disable_peer_access:0->1` is called and `fake().enabled[0][1]` is cleared.

### WR-02: Real-CUDA policy test false-fails on capability-advertised pairs that cannot map peer memory

**File:** `tests/ops/test_peer_access_policy_cuda.cpp:38-56`
**Severity:** WARNING
**Category:** test reliability
**Issue:** The test skips only when `cudaDeviceCanAccessPeer` reports no capability. The production code and its comments explicitly document that a driver may advertise peer access and still reject `cudaDeviceEnablePeerAccess` with `cudaErrorMapBufferObjectFailed` / `cudaErrorMemoryAllocation` / `cudaErrorTooManyPeers` (e.g. a VM with a 256 MiB BAR1; see `src/ops/common/allreduce.cu:102-109` and `246-263`). On such a pair this test proceeds to `check(allowed.active, ...)` and fails even though the production fallback (`mapping_failed == true`, host-staged path) is correct. That makes the test hardware/environment-fragile in the very configuration the policy handles.
**Fix:** After `const ops::PeerAccessResult allowed = ops::apply_peer_access(ec, true);`, skip when capability was reported but the enable could not be established, for example:
```cpp
if (!allowed.active && allowed.mapping_failed) {
    std::cout << "SKIP: peer access enable unavailable (mapping failure)\n";
    return 77;
}
```
(or skip whenever `!allowed.active`, and guard the later enabled/disabled assertions accordingly).

### WR-03: `apply_peer_access` contract promises a warning for every driver failure, but mapping failures return an empty warning

**File:** `include/ninfer/ops/allreduce.h:110-114`
**Severity:** WARNING
**Category:** documentation / API contract
**Issue:** The new contract comment states: "Every driver failure on either path warns through the returned PeerAccessResult::warning naming the affected device(s) and driver error." For `map_failed`, `memory_allocation` and `too_many_peers` failures, `apply_peer_access_policy` deliberately appends no warning and instead sets `result.mapping_failed` / `failure_status` (`src/ops/common/peer_access_policy.h:246-263`); `tests/test_peer_access_policy.cpp:549` even asserts `result.warning.empty()` for these cases. The CUDA binding prints the mapping failure directly to stderr (`report_mapping_failure`, `src/ops/common/allreduce.cu:103-110, 261-263`), so `Engine`'s `load.peer_access_warning` (`src/runtime/engine/engine.cpp:149`) stays empty for a mapping failure. A caller following the header comment will falsely assume the warning channel covers mapping failures.
**Fix:** Align the contract with the implementation: state that mapping/allocation/too-many-peers failures are reported through `mapping_failed`/`failure_status` plus the existing stderr diagnostic, and that `warning` carries the other driver/clear/rollback/restore failures. Alternatively, append a warning for mapping failures too, but then update `report_mapping_failure` deduplication and the host test expectation.

## Info

### IN-01: `LoadSummary::peer_access_warning` comment describes only the active-disable path, while the Engine stores all policy warnings

**File:** `include/ninfer/types.h:1837-1839`
**Severity:** INFO
**Category:** documentation
**Issue:** The field comment says "a failure warning from actively disabling direct peer access". `src/runtime/engine/engine.cpp:149` assigns `peer_access_result.warning` unconditionally, so with `allow == true` this field also carries probe failures, already-enabled sticky-clear failures, enable/rollback failures and restore failures (and `startup_log.cpp:314-316` renders all of them as warnings). The behavior is useful, but the comment incorrectly narrows the field's meaning.
**Fix:** Describe it as the aggregated warning from applying the peer-access policy (active-disable failures or allowed-path probe/enable/clear/rollback/restore failures), empty when no warning was produced; note mapping failures keep their stderr explanation.

### IN-02: `inkling2_vision_driver` `session()` constructs a tp 2 Program without setting the published peer-access fact

**File:** `tests/models/inkling2/inkling2_vision_driver.cpp:268-294` (compare `359-362`)
**Severity:** INFO
**Category:** test consistency / coverage
**Issue:** `splice()` calls `ops::apply_peer_access(execution, true)` before constructing events/transports, but `session()` constructs `ExecutionContext execution(devices)` and then `make_program_execution(..., execution)` with no policy call. Before this phase the Inkling 2 `ForwardExecution` constructor called `ops::enable_peer_access` itself; now it reads `execution_.peer_access` (`src/models/inkling2/program/execution.cpp:147`), which stays at the default `false`. On a P2P-capable pair, a `--tp 2` `session` run therefore silently takes the HostExchange path (and allocates pinned host buffers) instead of exercising the P2P path used by `splice()`. Results remain correct, but the driver's behavior is inconsistent across its modes and P2P coverage silently shifts.
**Fix:** In `session()`, when `options.tp == 2`, call `(void)ops::apply_peer_access(execution, true);` after constructing `execution` (or otherwise set `execution.peer_access` through the policy helper) before constructing the Program.

### IN-03: Added lines exceed the 100-column format limit and will be rewritten by the pre-commit `clang-format` hook

**File:** `tests/ops/test_attn_input_proj_split.cpp:486`, `tests/ops/test_concat_rows_split.cpp:251`, `tests/ops/test_linear_add_split.cpp:396`, `tests/ops/test_proposal_topk_split.cpp:407`, `tests/test_peer_access_policy.cpp:333,549`
**Severity:** INFO
**Category:** code quality / CI lint
**Issue:** These added lines are 101–108 characters while `.clang-format` sets `ColumnLimit: 100`, and `.github/workflows/lint.yml` runs `pre-commit` (including `clang-format`) over changed files. Sibling files in the same change already use the wrapped three-line layout, so these lines are inconsistent and likely to fail the formatting gate.
**Fix:** Run `clang-format` over the changed files (or wrap the `std::cout` expression and the `check_fields` / `check` calls as in `tests/ops/test_linear_split.cpp:586-587`).

---

_Reviewed: 2026-12-25T18:33:53Z_
_Reviewer: the agent (gsd-code-reviewer)_
_Depth: standard_
