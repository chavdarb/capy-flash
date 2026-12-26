# Qwen4-35B-A3B `--no-tp-p2p` decode investigation

Date: 2026-12-26  
Repository: `/data/projects/capy-flash` at `ca5c9c14`  
Build: `/data/projects/capy-flash/build/apps/ninfer-serve` (Release/dev, CMake 3.31.10, CUDA 13.1, `sm_120a`)  
Model: `/data/work/capy-swap/models/qwen4-35b/qwen4_35b_a3b_nvfp4_a16_vision.ninfer`  
Original results: `/data/work/capy-swap/bench/results/p2p-toggle-20261226-1310/`  
New controlled results: `/data/work/capy-swap/bench/results/qwen4-p2p-toggle-investigation-20261226-1209/`

## Conclusion

**No code bug was found and no `--no-tp-p2p`-induced throughput regression is established.**
In this GNS environment both arms select the same effective transport (`ec.peer_access == false`).
The only difference propagated past startup is the logged status `peer_access_disabled`; no Qwen4
decode path reads the configured-disable flag.

The original Qwen4 result (unweighted mean decode −6.5% for disabled, token-weighted decode +8.0%,
generated tokens 13,379 vs 16,265, draft acceptance 58.4% vs 66.3%) is explained by non-deterministic
sampling/output generation: `bench_agent.sh --server-defaults` omitted sampling fields, leaving Qwen4
in its non-greedy thinking preset (temperature 1.0, top_k 20, top_p 0.95) with a fresh random seed
assigned per request. Output length and draft acceptance varied per turn, and per-turn decode rate
correlates strongly with acceptance (r = 0.855 default, 0.945 disabled).

In a controlled greedy A/B/B/A comparison plus an extra `NINFER_TP_P2P=off` arm, all seven fresh
server processes produced **exactly identical outputs** for all 19 replay turns (same token counts,
finish reasons, accepted drafts, and response SHA-256), and later default vs disabled runs were
within measurement noise of each other (token-weighted decode 294.54–294.62 default vs
294.66–294.71 disabled; mean 273.51–273.84 vs 273.77–273.89 tok/s). One first-run default run (A1)
was ~1.6% slower than all later runs, including later default runs; it also had a 17.7 s engine
startup versus 14.6–15.0 s for every other run. This is a first-run/warm-up effect, not a flag
effect (unresolved cause, most consistent with cold OS/page-cache or machine warm-up; the original
default arm also ran first and showed the same 17.7 s vs 14.9 s startup pattern).

## 1. Code-path trace for `--no-tp-p2p`

| Stage | Location | What happens | Difference between default and disabled on this host |
|---|---|---|---|
| CLI parse | `src/serve/serve_options.cpp:1260-1261, 1377` | `--no-tp-p2p` sets `tp_p2p_disabled`; at `--tp 2` sets `options.allow_peer_access = false` | Disabled has `false`; default leaves it unset (`nullopt`) |
| Serve → Engine option | `src/serve/generation_service.cpp:451`; `src/product/engine_options.h:85-86` | `apply_allow_peer_access` copies the optional into `EngineOptions::allow_peer_access` | Same value carried |
| Normalization | `src/runtime/engine/engine_options.cpp:53-63` | At tp 2, unset reads `NINFER_TP_P2P` (`auto`/unset → `true`, `off` → `false`); explicit `--no-tp-p2p` takes precedence and skips env | Default normalizes to `allow=true`; disabled stays `false`; `NINFER_TP_P2P=off` normalizes to `false` exactly like the flag |
| Engine startup | `src/runtime/engine/engine.cpp:26-35, 140-149` | `initialize_execution` constructs `ExecutionContext` and calls `ops::apply_peer_access(execution, allow_peer_access.value_or(true))`; `load.peer_access = execution.peer_access`, `load.peer_access_disabled = result.disabled_by_configuration` | Policy differs during startup (below); effective fact stored in both cases is `execution.peer_access == false` |
| Peer-access policy | `src/ops/common/peer_access_policy.h:126-225` | Allowed path: probes `cudaDeviceCanAccessPeer` both directions; only a symmetric pair is enabled. Disabled path: synchronizes both devices, calls `cudaDeviceDisablePeerAccess` both directions, tolerates/clears `PeerAccessNotEnabled`, restores previous device | On GNS both probe results are 0, so allowed path returns `active=false`. Disabled path returns `active=false, disabled_by_configuration=true`. It performs only startup device sync/disable-not-enabled calls; no enablement or persistent scheduling state remains |
| Publish effective fact | `src/ops/common/allreduce.cu:231-264`, especially `:260` | `ec.peer_access = result.active` | `false` in both arms; `result.disabled_by_configuration` is not copied to `ExecutionContext` |
| Logged status | `src/product/logging/startup_log.cpp:305-316`; `include/ninfer/types.h:1822-1825` | Chooses `p2p on`, `p2p off (disabled by configuration; host-staged copies)`, or `p2p off (host-staged copies)` from `load.peer_access` / `load.peer_access_disabled` | Only observable consumer of `peer_access_disabled` in the entire tree (verified by grep) |
| Qwen4 lazy/eager transport | `src/models/qwen3_5/program/tp2/program_impl_tp2.cpp:220-226`; `src/models/qwen3_5/program/tp2/eager_transport.h:31-40` | Reads `execution_context->peer_access`; selects `host_exchange = !peer_access || elastic_kv`, `peer_lanes`, `peer_lanes_direct` | Same values: `host_exchange=true`, `peer_lanes=false`; logs `eager all-reduces: pinned host exchange` |
| HostExchange receive path | `src/ops/common/allreduce.cu:421-479`, especially `:460-462`; `peer_access_policy.h:48-53` | `receive_by_kernel_ = xin_kernel_enabled() && !ec.peer_access` | Same kernel/copy selection and stream priorities because `ec.peer_access=false` both |
| Captured mailbox | `src/models/qwen3_5/program/tp2/program_impl_tp2.cpp:286-318, 428-532`; `src/ops/common/allreduce.cu:112-181`; `include/ninfer/ops/allreduce.h:140-195`; `src/ops/common/peer_mailbox.cu` | Mailbox is selected by `plan.inputs.tp_mailbox`, capture state, slot size/alignment, and startup probe timing; `PeerEvents`/`PeerMailbox` do not branch on `allow_peer_access` or `peer_access_disabled` | Both arms log `captured all-reduces: mailbox | slot 128 KiB | mailbox probe 0.03 ms`; mailbox probe uses captured `allreduce_sum`, not peer-access policy |
| Other families (for completeness) | `src/models/lanes/tp2_transport.h:8-10`, `mistral5/program/tp2/eager_transport.h` | Also consume only effective `peer_access` | Same effective value; not relevant to Qwen4 |

**Answer to question 1:** `--no-tp-p2p` reaches only the startup `peer_access_policy` decision
(probe vs configured disable, the latter doing startup synchronization and best-effort disabling)
and the logged `peer_access_disabled` status. It does not reach Qwen4 decode scheduling, graph
capture, mailbox attachment/probe selection, eager transport selection, or any per-round code
through a separate configured-disable branch. On a P2P-capable host, the default arm would
enable direct P2P and change transports; on this GNS pair it cannot.

## 2. Why the original run diverged without a code difference

`bench_agent.sh` always passes `--server-defaults` (`bench/bench_agent.sh:35-37`). In
`bench/capy_flash/replay.py:7,162-164` and `request_options.py:74-91`, `--server-defaults` omits
`temperature`, `top_p`, `top_k`, etc. unless explicitly overridden. The original commands had no
sampling override (`agent.jsonl.meta.json`: `"sampling_overrides": {}`).

For Qwen4 thinking mode, the model defaults are (`src/models/qwen3_5/frontend/frontend.cpp:631-645`):

- thinking: temperature 1.0, top_k 20, top_p 0.95, min_p 0, penalties 0
- non-thinking: temperature 0.7, top_k 20, top_p 0.8, presence_penalty 1.5

Both original server logs show `thinking template default`, i.e. the thinking preset. More
importantly, an omitted request seed is replaced by a **fresh random seed per request**
(`src/serve/translate.cpp:40-41, 73-79`; confirmed in `request_log.cpp:592-598` as
`"omitted_seed": "random"`). The original replay was therefore not greedy and not even seeded
identically across requests or runs. Small numerical/run differences plus different sampled tokens
change continuation lengths, which changes draft acceptance, 4,096-token caps reached, and which
short high-acceptance turns exist in the 19-turn mean.

Original per-turn evidence (`p2p-toggle-20261226-1310/Qwen4-35B-A3B/{default,disabled}/agent.jsonl`):

| Arm | Tokens | Draft accepted/drafted | Acceptance | Unweighted mean tok/s | Token-weighted tok/s | Per-turn rate range | corr(acceptance, rate) |
|---|---:|---:|---:|---:|---:|---:|---:|
| default | 13,379 | 7,841 / 13,428 | 58.39% | 249.84 | 234.45 | 217.2–409.6 | 0.855 |
| disabled | 16,265 | 9,955 / 15,024 | 66.26% | 233.50 | 253.25 | 189.3–331.5 | 0.945 |

The two aggregate metrics point in opposite directions, which is already inconsistent with a
transport regression. In the disabled arm the long turns happened to have higher acceptance
(e.g. turns 5 and 13 hit 4,096 tokens at 290 tok/s), raising weighted throughput; the default arm
had more short high-rate turns, inflating the unweighted per-turn mean. The original client only
saved counts/rates, not generated text, so exact original output comparison is unavailable;
the controlled experiment holds outputs fixed instead.

## 3. Controlled measurements

Setup: same build, model artifact, flags from the original `cmd.txt`, one Qwen4 server at a time,
no other GPU process (`nvidia-smi --query-compute-apps` empty), same `nvidia-smi topo -p2p r` GNS.
Each arm used a fresh process. The command differs only by `--no-tp-p2p` (disabled arms) or
`NINFER_TP_P2P=off` (C1); all runs added identical observation flags
`--request-log-jsonl ... --log-speculation-detail` and `NINFER_QWEN4_ROUND_LOG=...`.
Requests explicitly used `temperature: 0`, `seed: 0` (verified in `request_start`: resolved
sampling `temperature=0.0, seed=0`), 19-turn first agent replay session, `max_tokens=4096`.
Qwen4-35B-A3B runs with all routed experts resident in VRAM (`routed experts: resident, every
expert of each GPU's partition in VRAM`), so there is no offload expert cache/residency to freeze
(`NINFER_QWEN4_EXPERT_FREEZE` affects `Qwen4OffloadExperts` only); holding greedy outputs fixed
holds routing/windows fixed as well. Raw per-turn server records are in each run's `agent.jsonl`
and `request.jsonl`; per-round records are in `rounds.log`.

### Run summary (agent replay, greedy, identical outputs)

| Run | Arm / setting | Startup transport log | Engine ready | Decode mean tok/s | Weighted decode tok/s | Agent computed-prompt tok/s | Tokens | Accepted/drafted | Output SHA (combined) |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| A1 | default | `p2p off (host-staged copies)` | 17.7 s | 268.98 | 291.51 | 4,024.4 | 19,381 | 12,555/13,621 (92.17%) | `0eb1a386…5ec6353` |
| A2 | default | same | 14.7 s | 273.84 | 294.62 | 4,157.1 | 19,381 | same | same |
| A3 | default | same | 15.0 s | 273.51 | 294.54 | 4,155.3 | 19,381 | same | same |
| B1 | disabled (`--no-tp-p2p`) | `p2p off (disabled by configuration; host-staged copies)` | 14.6 s | 273.77 | 294.66 | 4,154.3 | 19,381 | same | same |
| B2 | disabled (`--no-tp-p2p`) | same | 14.7 s | 273.82 | 294.68 | 4,154.7 | 19,381 | same | same |
| B3 | disabled (`--no-tp-p2p`) | same | 14.8 s | 273.89 | 294.71 | 4,152.4 | 19,381 | same | same |
| C1 | `NINFER_TP_P2P=off` (no flag) | same disabled wording | 14.6 s | 273.73 | 294.59 | 4,152.0 | 19,381 | same | same |

Exact-output evidence: canonical `agent.jsonl.responses.jsonl` SHA-256 is identical across all seven
runs (`a6f1ed4561abb376904ed1413615403f5c1bd489b0f5d751c8e70da80af36dd9`); per-turn completion
tokens, prompt/cached tokens, finish reasons, acceptance counts, and response hashes are identical.
Total decode rounds from `request.jsonl`: 6,814 per run throughout; round-log `m` entries: 6,815
(C1 logged one extra entry with identical output/tokens, no throughput effect). Total predicted
decode time was 65,783.2 ms (A2) vs 65,775.0 ms (B1), a 0.01% difference.

The A1 default outlier is worth noting: it was the first fresh process after the previous workload
and was ~1.6% slower in both prefill and decode across all turns, with a 17.7 s engine-ready time
versus 14.6–15.0 s later. Later default runs A2/A3 match B1–B3/C1 within ~0.15% mean / ~0.03%
weighted. The cause is not proven, but it is not arm-specific: the original run also had default
first at 17.7 s and disabled second at 14.9 s. No setting-induced regression is supported.

### Cold 32K prefill control (`bench_prefill.sh`, identical prompt seed)

Both fresh servers used `--sizes 32000 --passes 3 --max-tokens 256 --seed-base 20261226
--temperature 0 --seed 0`:

| Run | Arm | Prompt tokens | Cold prefill median tok/s (all passes) | Server log p2p |
|---|---|---:|---|---|
| PA | default | 31,645 | 4,343.5 (4315.8, 4343.5, 4352.5) | `p2p off (host-staged copies)` |
| PB | disabled | 31,645 | 4,365.2 (4357.2, 4365.2, 4365.9) | `p2p off (disabled by configuration; host-staged copies)` |

Difference is +0.5%, within run-to-run variation and same direction/size as decode noise.

### Per-request server timings (representative matched pair A2 default / B1 disabled)

Shared identical work; token/acceptance columns are identical for every run. Full per-round data
are in the raw logs.

| Turn | Prompt | Tokens | Accepted/Drafted | A2 decode ms | A2 tok/s | B1 decode ms | B1 tok/s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 10,330 | 199 | 119/160 | 747.3 | 264.9 | 747.3 | 265.0 |
| 1 | 12,452 | 245 | 142/204 | 952.9 | 256.1 | 952.8 | 256.1 |
| 2 | 13,644 | 143 | 83/120 | 561.8 | 252.7 | 561.8 | 252.7 |
| 3 | 16,173 | 180 | 106/146 | 682.8 | 262.2 | 684.0 | 261.7 |
| 4 | 20,326 | 290 | 170/240 | 1,137.1 | 254.2 | 1,136.6 | 254.3 |
| 5 | 27,047 | 4,096 | 2,692/2,805 | 13,465.9 | 304.1 | 13,444.0 | 304.6 |
| 6 | 28,527 | 225 | 136/176 | 835.8 | 268.0 | 835.5 | 268.1 |
| 7 | 36,200 | 183 | 105/154 | 732.6 | 248.4 | 732.0 | 248.6 |
| 8 | 39,569 | 244 | 144/198 | 946.8 | 256.7 | 946.9 | 256.6 |
| 9 | 42,318 | 108 | 71/72 | 348.8 | 306.7 | 348.6 | 306.9 |
| 10 | 45,364 | 4,096 | 2,703/2,782 | 13,421.6 | 305.1 | 13,428.0 | 305.0 |
| 11 | 51,968 | 180 | 112/136 | 653.5 | 273.9 | 654.3 | 273.6 |
| 12 | 60,175 | 4,096 | 2,711/2,766 | 13,512.5 | 303.1 | 13,511.8 | 303.1 |
| 13 | 61,331 | 4,096 | 2,658/2,872 | 13,919.0 | 294.2 | 13,920.0 | 294.2 |
| 14 | 66,605 | 108 | 71/72 | 352.4 | 303.7 | 352.5 | 303.5 |
| 15 | 70,987 | 205 | 123/162 | 786.2 | 259.5 | 787.0 | 259.2 |
| 16 | 73,378 | 165 | 97/134 | 650.6 | 252.1 | 652.6 | 251.3 |
| 17 | 76,146 | 104 | 70/70 | 347.7 | 296.2 | 347.5 | 296.4 |
| 18 | 82,471 | 418 | 242/352 | 1,727.7 | 241.4 | 1,731.8 | 240.8 |

## 4. Fix recommendation

**None justified in product code.** There is no setting-induced throughput defect in the inspected
path to fix. For future regression measurement, improve the benchmark protocol rather than the
engine: use greedy (`--temperature 0`) or fixed-seed/fixed-output replay, match continuation
lengths/draft acceptance, warm the server/OS page cache before the first measured arm, alternate
A/B order, and report both unweighted mean and token-weighted decode plus token/acceptance counts.
If the intent is to benchmark P2P on/off, run on a P2P-capable host; this host cannot exercise
the P2P-on path. No source files were modified.

## 5. Reproduction commands and raw results

Raw results:
`/data/work/capy-swap/bench/results/qwen4-p2p-toggle-investigation-20261226-1209/`
containing `A1/A2/A3/B1/B2/B3/C1/` (controlled agent runs) and `PA/PB/` (prefill controls), plus
`run_arm.py`, `run_prefill_arm.py`, and `controlled_replay.py`. Each run directory has `cmd.txt`,
`server.log`, `request.jsonl`, `rounds.log`, `agent.jsonl`, `agent.jsonl.responses.jsonl`,
`agent.jsonl.meta.json`, `client.log`, and `prefill.json` where applicable.

Representative commands (default arm; disabled adds `--no-tp-p2p`; C1 instead sets
`NINFER_TP_P2P=off` and omits the flag):

```sh
python3 /data/work/capy-swap/bench/results/qwen4-p2p-toggle-investigation-20261226-1209/run_arm.py \
  --arm default \
  --outdir /data/work/capy-swap/bench/results/qwen4-p2p-toggle-investigation-20261226-1209/A2 \
  --temperature 0 --seed 0 --max-tokens 4096 --session-limit 1
python3 /data/work/capy-swap/bench/results/qwen4-p2p-toggle-investigation-20261226-1209/run_arm.py \
  --arm disabled \
  --outdir /data/work/capy-swap/bench/results/qwen4-p2p-toggle-investigation-20261226-1209/B1 \
  --temperature 0 --seed 0 --max-tokens 4096 --session-limit 1
python3 /data/work/capy-swap/bench/results/qwen4-p2p-toggle-investigation-20261226-1209/run_prefill_arm.py \
  --arm default \
  --outdir /data/work/capy-swap/bench/results/qwen4-p2p-toggle-investigation-20261226-1209/PA
```

Equivalent client via the shipped wrapper (server started from the `cmd.txt` flags plus
`--request-log-jsonl ... --log-speculation-detail`):

```sh
/data/work/capy-swap/bench/bench_agent.sh Qwen4-35B-A3B --url http://127.0.0.1:18080 \
  --out <file>.jsonl --session-limit 1 --max-tokens 4096 \
  --temperature 0 --seed 0
```

## 6. Remaining hardware/P2P limitations

- `nvidia-smi topo -p2p r` still reports `GNS` in both directions. The default arm never enables
  direct P2P here, so this investigation verifies only the non-P2P host-staged path. Direct-P2P
  behavior (transport selection, numerical equivalence, throughput, and the skipped
  `ninfer_peer_access_policy_cuda_test`) remains unverified until tested on a P2P-capable pair.
- The controlled greedy runs prove exact output equality for this 19-turn workload on this host
  and build; they do not establish bit/token equivalence for all prompts or for P2P-on vs P2P-off.
- The A1 first-run slowdown (~1.6%, with 17.7 s vs ~14.7 s startup) remains unexplained beyond
  being order/warm-up related and not arm-specific; uncertainty is roughly ±1–2% for un-warmed
  fresh-process measurements, much smaller (~0.1%) for warmed matched runs.
