# Code review: device-hosted P2P mailbox

## 1. Standalone Qwen4 Program construction can fail after enabling P2P

In [`program_impl_tp2.cpp:223–225`](src/models/qwen3_5/program/tp2/program_impl_tp2.cpp#L223-L225), an unset `ExecutionContext::peer_access` is resolved by calling `ops::enable_peer_access()`, but the result is kept in a local variable.

On a P2P pair, a standalone Qwen4 Program with unset `peer_access` can select the direct eager route and then construct `HostExchange` with `Route::DirectColumns`. The constructor checks `ec.peer_access.value_or(false)` in [`allreduce.cu:449`](src/ops/common/allreduce.cu#L449), still sees `false`, and throws `HostExchange: DirectColumns requires effective peer access`.

The Engine path sets the optional explicitly. Store the standalone enablement result in `ExecutionContext::peer_access` so downstream decisions use the same value.

## 2. Device-mailbox failure paths skip the existing host mailbox

The branch goes straight to copies when [device mailbox setup fails](src/models/qwen3_5/program/tp2/program_impl_tp2.cpp#L479-L497), when [the startup probe rejects the device mailbox](src/models/qwen3_5/program/tp2/program_impl_tp2.cpp#L772-L794), or when [a device mailbox times out without speculative decoding](src/models/qwen3_5/program/tp2/program_impl_tp2.cpp#L836-L859). The last path only creates a host replacement when MTP or DFlash2 is active.

These paths lose the pinned-host transport that a P2P Qwen4 pair used before this branch. The [serving guide](docs/serving/options.md#L329-L332) and [maintainer step-down table](docs/maintainer/tensor-parallel.md#L433-L435) also conflict on whether a device mailbox always steps down to host storage first.

Define one fallback chain and document its exceptions. At minimum, try the host mailbox after a recoverable device setup or probe failure: a failure specific to peer VRAM does not imply the host mailbox will fail.

## 3. Ignored P2P-attribute errors can leave a sticky CUDA error

[`probe_peer_mailbox()`](src/models/qwen3_5/program/tp2/program_impl_tp2.cpp#L512-L519) ignores both `cudaDeviceGetP2PAttribute()` statuses and checks only the output values. A failed runtime call can leave a thread-local CUDA error that a later `CUDA_CHECK(cudaGetLastError())` observes, aborting startup even though the attribute is diagnostic. Check the return statuses and clear handled CUDA errors.

The [setup exception handler](src/models/qwen3_5/program/tp2/program_impl_tp2.cpp#L479-L487) also ignores `cudaDeviceSynchronize()` failures despite its comment that a sticky device failure must abort startup. Distinguish recoverable setup errors from device failures before continuing on copies.

## 4. The transport-status contract is implemented only for Qwen

[`LoadSummary::tp_mailbox_storage`](include/ninfer/types.h#L1868-L1870) is documented as `"host"` or `"device"` whenever a mailbox is active. Only Qwen populates the field; Mistral, Glimmer, and Inkling leave it empty with an active host mailbox.

The shared [`Program::tp_transport()` contract](src/models/context/program.h#L818-L820) also promises a snapshot safe to read while serving. Qwen publishes one atomically, but [Mistral copies worker-mutated state](src/models/mistral5/program/program_impl.h#L108-L110) without synchronization, and Engine refresh is Qwen-only. Implement the contract across the affected families or scope the field and thread-safety guarantee to Qwen.

## 5. Tests no longer check the one-kernel-per-device invariant

The branch removes mailbox graph node-count assertions from [`test_allreduce.cpp`](tests/ops/test_allreduce.cpp) and [`test_allreduce_f32.cpp`](tests/ops/test_allreduce_f32.cpp). The exchange counter checks routing, but cannot detect additional graph nodes per exchange. The [maintainer guide](docs/maintainer/tensor-parallel.md#L797) still says the suite checks that invariant. Restore the assertions or document why the invariant changed.

## 6. The replay shows a combined P2P gain; the mailbox contribution remains unmeasured

The [Qwen4-35B-A3B agentic replay report](../../plans/qwen4-35b-a3b-p2p-vs-no-p2p-agentic-replay-report.md) supplies end-to-end evidence. It compares P2P with a device mailbox and direct eager exchange against `--no-tp-p2p` with a pinned-host mailbox and pinned eager exchange. On two RTX 5060 Ti GPUs reporting native peer atomics `0`, the greedy `35b-a3b` profile completed 24 runs of the session replay (six paired runs per concurrency, one or two sessions, up to 256 generated tokens per turn). All 684 turns completed without errors, and the startup logs confirmed the expected routes.

| Replay metric (median across runs) | C=1, host → device configuration | C=2, host → device configuration |
|---|---:|---:|
| Workload wall time | 31.83 → 30.91 s (−2.9%) | 57.30 → 55.69 s (−2.8%) |
| Server prefill rate | 4713.9 → 4946.7 tok/s (+4.9%) | 4668.7 → 4896.9 tok/s (+4.9%) |
| Server decode rate | 271.4 → 274.0 tok/s (+1.0%) | 182.4 → 182.9 tok/s (+0.3%) |
| Median client time to first token | 0.745 → 0.711 s | 0.728 → 0.704 s |
| Median client total latency | 1.460 → 1.430 s | 2.664 → 2.709 s (+45 ms) |

At C=1, five of six pairs finished 0.88–0.96 s sooner; the first P2P run took 1.03 s longer and lost 6.7 decode tok/s. At C=2 all six pairs finished 0.61–3.34 s sooner, but decode rate fell in two pairs (worst: −1.3 tok/s), median queue wait rose 1.31 ms across runs, and individual paired turns took up to 2.806 s longer. Completion lengths varied on 34 of 38 turn keys at C=2, including within arms, so output length and batch composition affect those comparisons. At C=1 the token counts matched; this does not establish bit-identical outputs.

The replay changes both the captured mailbox and the eager transport. It supports a benefit for the combined configuration on this pair and workload. To attribute a decode gain to mailbox storage, keep P2P, the eager route, and the workload fixed while comparing host and device storage; `--mailbox-matrix` can isolate the collective-level effect. The replay does not exercise forced fallback or recovery.

## 7. Device storage still pins the optional gather slab

[`peer_mailbox.cu:11`](src/ops/common/peer_mailbox.cu#L11) and the [maintainer guide](docs/maintainer/tensor-parallel.md#L300-L302) say only the hang word stays pinned with device storage. `PeerMailbox::reserve_gather()` still allocates a separate pinned slab. Clarify that the hang word is the only pinned allocation for the exchange slot sets.

## Verification

- `git diff --check` passed.
- `ninfer_peer_mailbox_alloc_test` passed, including device allocation cleanup.
- `ninfer_peer_epoch_test` passed.
- `ninfer_allreduce_test` passed, including the BF16 device-mailbox path on two RTX 5060 Ti GPUs.
- The end-to-end replay results above come from the supplied report. The full suite, FP32 device-mailbox suite, and real Qwen4-35B-A3B recovery test were not run during the review.
