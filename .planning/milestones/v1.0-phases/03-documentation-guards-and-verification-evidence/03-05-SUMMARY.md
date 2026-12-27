---
phase: 03-documentation-guards-and-verification-evidence
plan: 05
subsystem: verification
tags: [p2p, verification, tp2-gate, golden, disk-kv-cache, gap-closure]
requires:
  - phase: 03-documentation-guards-and-verification-evidence
    provides: host/gate evidence and recorded --no-tp-p2p golden/ctest gaps from 03-03, plus scoped doc wording from 03-04
provides:
  - tp 1 golden runner accepts --no-tp-p2p as a documented no-op, matching the packed reference golden output
  - race-safe directory_bytes helper in the disk-KV cache test using error_code filesystem overloads
  - passing --no-tp-p2p TP2 gate summary (RESULT PASS) with the prior failing summary preserved
affects: []
actuals:
  tokens: 757
  tasks: 3
  commits: 2
  plan_head_before: 3effcfa150765c10e890b5feb26a4bda49a8588b
  plan_head_after: a3541696bf11b613bb83974c61786a4a56816205
tech-stack:
  added: []
  patterns:
    - error_code-safe directory iteration skipping entries that vanish during concurrent mutation
    - documented no-op option forwarding for tp 1 golden stage under GATE_EXTRA_FLAGS
key-files:
  created: []
  modified:
    - tools/golden/tp1_golden.cpp
    - tools/golden/README.md
    - tests/test_disk_kv_cache.cpp
key-decisions:
  - "Accepted --no-tp-p2p in the tp 1 golden runner as a no-op with no EngineOptions peer-access field set, matching the shipped tp 1 ignore contract."
  - "Fixed the directory_bytes race at its root with std::error_code iterator/stat overloads; no retry, sleep, disabled test, or weakened assertion was added."
  - "Preserved the prior failing --no-tp-p2p gate summary as summary.pre-fix.txt and re-ran the gate over shards,ctest,golden,ppl with the recorded artifact overrides and six DFlash2 exclusions; never used --record and left tools/tp2/reference unchanged."
patterns-established:
  - "Gate evidence records the verbatim summary, exact command, hardware/toolchain context, and artifact-forced exclusions."
requirements-completed: [VER-02]
coverage:
  - id: D1
    description: "ninfer-tp1-golden accepts --no-tp-p2p as a tp 1 no-op, README documents it, and record.sh with GOLDEN_FLAGS=--no-tp-p2p matches tools/tp2/reference/golden."
    requirement: VER-02
    verification:
      - kind: unit
        ref: "tools/golden/record.sh build/apps/ninfer-tp1-golden /tmp/opencode/phase3-golden/synthetic/model.ninfer /tmp/opencode/phase3-golden/no-tp-p2p && diff -r tools/tp2/reference/golden /tmp/opencode/phase3-golden/no-tp-p2p"
        status: pass
    human_judgment: false
  - id: D2
    description: "tests/test_disk_kv_cache.cpp directory_bytes tolerates concurrent temp-file rename/removal and ninfer_disk_kv_cache_test passes a 50-run CTest stress loop."
    requirement: VER-02
    verification:
      - kind: unit
        ref: "50 consecutive ctest --test-dir build --output-on-failure -R '^ninfer_disk_kv_cache_test$' runs"
        status: pass
    human_judgment: false
  - id: D3
    description: "GATE_EXTRA_FLAGS=--no-tp-p2p gate over shards,ctest,golden,ppl passes with RESULT PASS and all stage verdicts PASS; prior failing summary preserved; reference unchanged."
    requirement: VER-02
    verification:
      - kind: integration
        ref: "build/gate/phase3-no-tp-p2p/summary.txt (gate CHECK, RESULT PASS, shards/ctest/golden/ppl-64k/ppl-4k PASS)"
        status: pass
      - kind: other
        ref: "git status --porcelain -- tools/tp2/reference (empty)"
        status: pass
    human_judgment: false
duration: 49 min
completed: 2026-12-26
status: complete
---

# Phase 03 Plan 05: Disabled-P2P Gate Closure Summary

**Accepted `--no-tp-p2p` as a tp 1 golden-runner no-op, eliminated the disk-KV test's concurrent filesystem-stat race, and re-ran the disabled-mode TP2 gate to an honest RESULT PASS with the prior failing summary preserved**

## Performance

- **Duration:** 49 min
- **Started:** 2026-12-26T20:46:00Z
- **Completed:** 2026-12-26T21:35:00Z
- **Tasks:** 3
- **Files modified:** 3 (`tools/golden/tp1_golden.cpp`, `tools/golden/README.md`, `tests/test_disk_kv_cache.cpp`; plus planning evidence files)

## Accomplishments

- Added an `--no-tp-p2p` no-op branch to the tp 1 golden runner argument loop and `[--no-tp-p2p]` to its usage string; documented the accepted tp 1 no-op in `tools/golden/README.md`. No EngineOptions field is set for the flag.
- Rewrote `directory_bytes` in `tests/test_disk_kv_cache.cpp` to use `std::error_code` construction/increment and `is_regular_file`/`file_size` error-code overloads, skipping entries that vanish between iteration and stat; 50/50 repeated CTest runs passed.
- Preserved the prior failing summary as `build/gate/phase3-no-tp-p2p/summary.pre-fix.txt`, rebuilt (`cmake --build build -j`: no work needed), and ran the `GATE_EXTRA_FLAGS="--no-tp-p2p"` gate over `shards,ctest,golden,ppl` to `RESULT PASS` with every stage PASS.
- Updated `deferred-items.md` to mark the two fixed rows resolved; `tools/tp2/reference` is unchanged and no `--record` run was used.

## Task Commits

1. **Task 1: Accept --no-tp-p2p as a tp 1 no-op in the golden runner and verify the golden stage output against the reference** - `7675d1b1` (fix)
2. **Task 2: Fix the disk-KV test directory_bytes race and verify the test under repeated CTest runs** - `a3541696` (fix)
3. **Task 3: Re-run the --no-tp-p2p TP2 gate invocation, assert RESULT PASS, and record evidence** - no tracked commit (only `.planning/...` files; `commit_docs: false`)

**Plan metadata:** skipped (`commit_docs: false`; SUMMARY/STATE/ROADMAP/REQUIREMENTS not committed)

## Files Created/Modified

- `tools/golden/tp1_golden.cpp` - accepts and ignores `--no-tp-p2p`; usage lists `[--no-tp-p2p]`
- `tools/golden/README.md` - documents the tp 1 no-op flag for `GOLDEN_FLAGS` forwarding
- `tests/test_disk_kv_cache.cpp` - race-safe `directory_bytes` helper
- `.planning/phases/03-documentation-guards-and-verification-evidence/deferred-items.md` - both 03-05 rows marked resolved
- `build/gate/phase3-no-tp-p2p/summary.txt` - new passing summary (generated, untracked)
- `build/gate/phase3-no-tp-p2p/summary.pre-fix.txt` - preserved prior failing summary (generated, untracked)

## Decisions Made

- Accepted `--no-tp-p2p` as a documented tp 1 no-op without touching any Engine option, matching the shipped contract that tp 1 accepts and ignores all P2P configuration.
- Fixed the test race at its root with error-code filesystem overloads instead of retries, sleeps, disabling, or weakening assertions.
- Reused the D-09 artifact overrides and exactly the six recorded artifact-forced DFlash2 `GATE_CTEST_EXCLUDE` entries; no new exclusion, no `--record`, no reference change.

## Deviations from Plan

None - plan executed exactly as written.

## Issues Encountered

None. The prior failing summary was copied to `summary.pre-fix.txt` before the re-run; `cmake --build build -j` reported no remaining work because task 1 and task 2 had already built their targets.

## Verification Evidence

### Preserved prior failing summary

- Path: `build/gate/phase3-no-tp-p2p/summary.pre-fix.txt` (copied from the 03-03 invocation 2 `summary.txt`, 5733 bytes).

### Hardware and toolchain context

- GPUs: **2x RTX 5060 Ti 16 GB** (`NVIDIA GeForce RTX 5060 Ti`, 16311 MiB each)
- Driver: `615.71.09`
- GPU P2P topology: `nvidia-smi topo -p2p r` reports `OK` in both directions (`GPU0 -> GPU1`, `GPU1 -> GPU0`)
- CUDA toolkit: `Cuda compilation tools, release 13.1, V13.1.115` (`sm_120a`)
- Host compiler: `g++ (Ubuntu 13.3.0-6ubuntu2~24.04.2) 13.3.0`
- CMake: `cmake version 3.28.3`; Ninja: `1.11.1`; Python: `3.12.3`
- Gate source state: HEAD `a3541696`, `dirty=9` (planning files/untracked workspace files; the built tree includes the two fixes committed at `7675d1b1` and `a3541696`).

### Six artifact-forced DFlash2 exclusions

The gate `ctest` stage used `GATE_CTEST_EXCLUDE` naming exactly the six tests that fail solely because the available QUASAR artifact lacks the DFlash2 (`_df2nv`) component:

```bash
GATE_CTEST_EXCLUDE='^(ninfer_qwen3_5_dflash2_real_test|ninfer_qwen3_5_dflash_prefill_real_test|ninfer_qwen3_5_engine_tp2_real_test|ninfer_qwen3_5_engine_dflash2_tp2_real_test|ninfer_qwen3_5_engine_dflash2_tp2_eager_real_test|ninfer_qwen3_5_engine_vision_tp2_dflash2_real_test)$'
```

### Exact gate command

```bash
GATE_ARTIFACT=/data/work/capy-swap/models/27b/qwen3_8_27b_quasar_nvfp4.ninfer \
GATE_CORPUS=eval/corpora/perplexity-1m/manifest.json \
GATE_GOLDEN_MODEL=/tmp/opencode/phase3-golden/synthetic/model.ninfer \
GATE_TEST_ARTIFACT=/data/work/capy-swap/models/27b/qwen3_8_27b_quasar_nvfp4.ninfer \
GATE_CTEST_EXCLUDE='^(ninfer_qwen3_5_dflash2_real_test|ninfer_qwen3_5_dflash_prefill_real_test|ninfer_qwen3_5_engine_tp2_real_test|ninfer_qwen3_5_engine_dflash2_tp2_real_test|ninfer_qwen3_5_engine_dflash2_tp2_eager_real_test|ninfer_qwen3_5_engine_vision_tp2_dflash2_real_test)$' \
GATE_EXTRA_FLAGS="--no-tp-p2p" \
tools/tp2/gate.sh --stages shards,ctest,golden,ppl --out build/gate/phase3-no-tp-p2p build tools/tp2/reference
```

### Verbatim `build/gate/phase3-no-tp-p2p/summary.txt`

```text
[2026-12-26 22:52:06] gate CHECK | build /data/projects/capy-flash/build | ref /data/projects/capy-flash/tools/tp2/reference | out /data/projects/capy-flash/build/gate/phase3-no-tp-p2p | src a3541696 dirty=9 | stages shards,ctest,golden,ppl
[2026-12-26 22:52:06] clocks 2647 MHz 2647 MHz 
[2026-12-26 22:52:06] extra flags: --no-tp-p2p
[2026-12-26 22:52:06] shards   PASS  shard sources: OK (4 translation units)
[2026-12-26 23:30:29] ctest    PASS  100% tests passed, 0 tests failed out of 420; tp2 tests passed: 12; 2303 s
[2026-12-26 23:31:03] golden   PASS  3/3 identical (6a252462)
[2026-12-26 23:32:53] ppl-64k  PASS  4.133481, 5 lines identical (110 s)
[2026-12-26 23:34:49] ppl-4k   PASS  4.385905, 5 lines identical (116 s)
[2026-12-26 23:34:49] RESULT PASS
```

### Reference integrity (T-03-16)

- `git status --porcelain -- tools/tp2/reference` is empty; `tools/tp2/reference` is unchanged.
- No `--record` run was used; the summary starts with `gate CHECK`.
- `grep -q -F 'gate CHECK' ... && grep -q -F 'RESULT PASS' ... && ! grep -q -F 'RESULT FAIL' ...` passed.

### Task 1 and Task 2 checks

- `grep -c -F 'arg == "--no-tp-p2p"' tools/golden/tp1_golden.cpp` -> 1; `[--no-tp-p2p]` usage token -> 1; `--no-tp-p2p` in README -> 2; no `allow_peer_access` in the runner.
- `cmake --build build --target ninfer-tp1-golden -j` exit 0; `GOLDEN_FLAGS=--no-tp-p2p tools/golden/record.sh ...` exit 0 and `diff -r tools/tp2/reference/golden ...` empty.
- No `item.file_size()` or `item.is_regular_file()` throws remain; `std::error_code` (3 occurrences) and `recursive_directory_iterator` (4) present; `cmake --build build --target ninfer_disk_kv_cache_test -j` exit 0; 50/50 CTest stress runs passed (`50/50 ninfer_disk_kv_cache_test passed`).

## Next Phase Readiness

- Phase 03 gap 3 (`VER-02` disabled-mode gate) is closed with a real `RESULT PASS` summary; the prior failing summary is preserved for audit.
- Remaining recorded gaps are unchanged: `greedy`/`dflash2` stages require absent `_mtpnv`/`_df2nv` artifacts, and the six DFlash2-component ctest exclusions remain artifact-forced.

---

*Phase: 03-documentation-guards-and-verification-evidence*
*Completed: 2026-12-26*

## Self-Check: PASSED
