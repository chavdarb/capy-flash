# Phase 03 Deferred Items

Out-of-scope discoveries from 03-03 execution (not fixed per scope boundary):

| Item | Location | Status | Notes |
|---|---|---|---|
| `ninfer_disk_kv_cache_test` transient failure in `test_free` `free_bytes` callback (`directory_bytes()` calls `file_size()` on a `.nkvb.tmp.<pid>` file concurrently renamed/removed by the cache worker) | `tests/test_disk_kv_cache.cpp:43-58,372-399` | resolved | Fixed at the root in 03-05 (`a3541696`): `directory_bytes` now iterates/increments and calls `is_regular_file`/`file_size` with `std::error_code` overloads, skipping vanished entries; 50/50 CTest stress runs passed and the `--no-tp-p2p` gate ctest stage passed 420/420. |
| `build/apps/ninfer-tp1-golden` does not accept `--no-tp-p2p`, so gate `golden` stage fails in the `GATE_EXTRA_FLAGS="--no-tp-p2p"` invocation (usage exit 2) | `tools/golden/tp1_golden.cpp:43-73` | resolved | Fixed in 03-05 (`7675d1b1`): the tp 1 golden runner accepts `--no-tp-p2p` as a documented no-op; `record.sh` with `GOLDEN_FLAGS=--no-tp-p2p` matches `tools/tp2/reference/golden` and the `--no-tp-p2p` gate golden stage passed 3/3 identical. |
