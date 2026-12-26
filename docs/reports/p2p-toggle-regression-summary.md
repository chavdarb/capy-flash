# P2P-disable toggle inference regression summary

Date: 2026-12-26  
Repository: `/data/projects/capy-flash` @ `ca5c9c14`  
Artifacts: `/data/work/capy-swap/models`

Raw results:

- P2P driver state inactive (`GNS`): `/data/work/capy-swap/bench/results/p2p-toggle-20261226-1310`
- P2P driver state active (`OK`): `/data/work/capy-swap/bench/results/p2p-toggle-active-20261226-1437`
- Active-P2P repeat for Qwen4/Inkling/Muse: `/data/work/capy-swap/bench/results/p2p-toggle-active-repeat-20261226`

## Scope

All six capy-swap models were tested in two arms against the same build:

- **default (P2P enabled when driver allows)**: no P2P option, no `NINFER_TP_P2P`
- **disabled**: same command plus `--no-tp-p2p`

The matrix was first run while the driver reported P2P unavailable (`GNS`), then again
after P2P was activated (`nvidia-smi topo -p2p r` reports `OK` in both directions).
Each arm is a fresh server process, one model at a time, using the launch options
from `/data/work/capy-swap/config/llama-swap.yaml` with model paths mapped to
`/data/work/capy-swap/models` and repository chat templates.

Workloads:

1. Smoke requests: text `Reply with exactly READY.` for all six models; red-circle
   image request for Inkling-2-Mini and Mistral-5-Nano.
2. Cold-prefill ladder: `bench_prefill.sh MODEL --sizes 32000 --passes 3`.
   Reported **P** is the median of three uncached ~32K passes.
3. Agent-history replay: `bench_agent.sh MODEL --session-limit 1 --max-tokens 4096`.
   Reported **M** is the mean server-side decode rate over 19 turns (capy-swap
   README metric). **W** is weighted decode (`completion tokens / sum predicted_ms`),
   included because the natural replay output length/acceptance varies between runs.

## Environment and build

- 2 × NVIDIA GeForce RTX 5060 Ti 16 GB, driver 615.71.09, 16 GB VRAM each
- Host RAM: 62 GiB (`MemTotal` 65,752,600 kB)
- CUDA 13.1.115, `sm_120a`, GCC 13.3.0, Python 3.12.3
- Build: Release/dev, CMake 3.31.10; binaries in `/data/projects/capy-flash/build/apps/`
- Focused CTest selection after P2P activation: **8/8 passed**, including
  `ninfer_peer_access_policy_cuda_test` (previously skipped while `GNS`)

## Startup and transport evidence (P2P active)

Every default arm logged:

```text
tensor parallel | p2p on
```

Every disabled arm logged:

```text
tensor parallel | p2p off (disabled by configuration; host-staged copies)
```

Selected transports with P2P active:

| Model | Default (P2P on) | Disabled (`--no-tp-p2p`) |
|---|---|---|
| Qwen3.8-27B | captured all-reduces: mailbox; eager all-reduces: direct peer copies; prefill overlap: direct peer lanes + slices | mailbox; eager: pinned host exchange; prefill overlap: pinned host lanes + slices |
| Qwen4-35B-A3B | mailbox; eager: direct peer copies | mailbox; eager: pinned host exchange |
| Qwen3.8-Flash-Next | mailbox; eager: pinned host exchange (unchanged; `--elastic` requests it) | mailbox; eager: pinned host exchange |
| Inkling-2-Mini | mailbox; eager: direct peer copies | mailbox; eager: pinned host exchange |
| Mistral-5-Nano | mailbox; eager: direct peer copies | mailbox; eager: pinned host exchange |
| Muse-Glimmer-1.5 | mailbox; eager: direct peer copies | mailbox; eager: pinned host exchange |

No P2P warnings or server errors occurred. Mistral logged the same benign
`CUDA Graph update rejected, re-instantiating` message in both arms.

## Results across all four driver/arm conditions

Cells are `P / M / W` (prompt tok/s / decode mean tok/s / weighted decode tok/s).

| Model | P2P inactive default | P2P inactive disabled | P2P active default | P2P active disabled |
|---|---|---|---|---|
| Qwen3.8-27B | 4270.2 / 87.7 / 83.8 | 4310.3 / 94.3 / 83.4 | 4319.5 / 111.3 / 108.3 | 4287.1 / 112.5 / 109.5 |
| Qwen4-35B-A3B | 4348.6 / 249.8 / 234.4 | 4351.5 / 233.5 / 253.2 | 3940.0 / 293.3 / 355.1 | 4369.9 / 315.7 / 373.4 |
| Qwen3.8-Flash-Next | 2785.1 / 112.5 / 109.4 | 2799.7 / 110.2 / 108.5 | 2883.2 / 118.8 / 117.5 | 2828.6 / 121.5 / 119.5 |
| Inkling-2-Mini | 3819.9 / 72.7 / 71.2 | 3819.4 / 73.8 / 69.7 | 3316.9 / 87.5 / 85.0 | 3821.0 / 87.3 / 84.8 |
| Mistral-5-Nano | 3554.0 / 82.3 / 82.7 | 3568.6 / 83.3 / 83.7 | 3584.9 / 89.9 / 90.4 | 3559.5 / 87.0 / 87.5 |
| Muse-Glimmer-1.5 | 3393.2 / 124.1 / 116.3 | 3395.1 / 128.0 / 115.3 | 2223.4 / 128.9 / 119.0 | 3394.7 / 128.4 / 118.6 |

Reference values from the capy-swap README: prompt/decode
27B 4272.3 / 87.8, Qwen4 4334.0 / 218.9, Flash-Next 2794.6 / 105.2,
Inkling 3644.2 / 71.2, Mistral 3111.6 / 83.2, Muse 3256.7 / 119.8.

All smoke checks passed in both active-P2P arms (text READY; image `red`/`Red`).
Every benchmark arm completed 19/19 turns with zero errors.

## Active-P2P default vs disabled comparison

| Model | Prompt default → disabled | Δ prompt | Decode mean default → disabled | Δ mean | Weighted decode default → disabled | Δ weighted |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3.8-27B | 4319.5 → 4287.1 | -0.8% | 111.3 → 112.5 | +1.0% | 108.3 → 109.5 | +1.2% |
| Qwen4-35B-A3B | 3940.0 → 4369.9 | **+10.9%** | 293.3 → 315.7 | +7.6% | 355.1 → 373.4 | +5.2% |
| Qwen3.8-Flash-Next | 2883.2 → 2828.6 | -1.9% | 118.8 → 121.5 | +2.3% | 117.5 → 119.5 | +1.6% |
| Inkling-2-Mini | 3316.9 → 3821.0 | **+15.2%** | 87.5 → 87.3 | -0.2% | 85.0 → 84.8 | -0.2% |
| Mistral-5-Nano | 3584.9 → 3559.5 | -0.7% | 89.9 → 87.0 | -3.2% | 90.4 → 87.5 | -3.2% |
| Muse-Glimmer-1.5 | 2223.4 → 3394.7 | **+52.7%** | 128.9 → 128.4 | -0.3% | 119.0 → 118.6 | -0.3% |

### Repeat check (A/B/B/A) for the three large prompt differences

The three affected models were rerun in a second results directory with the same
workloads. The prompt results reproduced tightly:

| Model | Run | Default prompt | Disabled prompt | Default Δ vs disabled | Default vs reference |
|---|---|---:|---:|---:|---:|
| Qwen4-35B-A3B | first | 3940.0 | 4369.9 | -9.8% | -9.1% |
| Qwen4-35B-A3B | repeat | 3937.4 | 4363.6 | -9.8% | -9.1% |
| Inkling-2-Mini | first | 3316.9 | 3821.0 | -13.2% | -9.0% |
| Inkling-2-Mini | repeat | 3314.9 | 3818.7 | -13.2% | -9.0% |
| Muse-Glimmer-1.5 | first | 2223.4 | 3394.7 | -34.5% | -31.7% |
| Muse-Glimmer-1.5 | repeat | 2223.6 | 3393.8 | -34.5% | -31.7% |

Decode behavior in the repeat:

- Qwen4 weighted decode was again lower with P2P enabled: 334.9 vs 367.0
  (-8.7% default relative to disabled; first run 355.1 vs 373.4, -4.9%). Generated
  tokens/acceptance differed between arms (19,330 / 79.8% default vs 15,415 / 87.4%
  disabled in the repeat).
- Inkling and Muse had identical token counts and acceptance in both arms and
  essentially identical decode rates (Inkling 85.0 vs 84.8; Muse 119.0 vs 118.6),
  showing their regression is in the prefill/direct-peer path rather than decode.

## Findings

1. **The toggle works as configured with active P2P.** Default arms report
   `p2p on` and use direct peer transports where the family selects them; disabled
   arms report the configured-disable message and select pinned-host/staged
   transports. The active-disable CUDA policy test passes.

2. **Reproducible prefill regression with P2P enabled for three models**:
   - Qwen4-35B-A3B: ~9.1% below the capy-swap reference and ~10% slower than the
     disabled arm; disabled matches baseline.
   - Inkling-2-Mini: ~9.0% below reference and ~13% slower than disabled.
   - Muse-Glimmer-1.5: ~31.7% below reference and ~34.5% slower than disabled.
   - Qwen3.8-27B (+0.8% default vs disabled), Mistral (+0.7%) and Flash-Next
     (-1.9%, same pinned-host transport due `--elastic`) show no comparable prefill
     regression. This points to the P2P-enabled direct-peer prefill path in the
     Qwen4/Inkling/Glimmer families, not the `--no-tp-p2p` disable implementation.

3. **Qwen4 decode also needs investigation**: weighted decode is 5-10% lower with
   P2P enabled than disabled in both runs (with output/acceptance variation), while
   the other families show no consistent decode regression. This is separate from
   the earlier inactive-P2P question, where both arms used host-staged transport.

4. **Observation on absolute decode levels**: active-P2P disabled runs were faster
   in decode than the earlier inactive-P2P disabled runs for several models (e.g.
   Qwen3.8-27B weighted 109.5 vs 83.4, Inkling 84.8 vs 69.7). Because both used
   configured-disable host-staged transports, this is an environment/run-level
   difference (driver P2P state, clocks, or different generated histories), not
   evidence of a toggle defect. It is recorded for transparency.

## Artifacts

Per model/arm under each results directory:

- `server.log`, `smoke.json`, `prefill.json`, `prefill.client.log`
- `agent.jsonl`, `agent.jsonl.meta.json`, `agent.client.log`
- `cmd.txt`, `done.json`

## Remaining work

- Investigate the P2P-enabled prefill regression for Qwen4-35B-A3B, Inkling-2-Mini,
  and Muse-Glimmer-1.5 (direct-peer eager exchange vs pinned-host exchange), and
  the smaller Qwen4 decode difference.
- Run exact token/logit equivalence checks between `p2p on` and `--no-tp-p2p` on
  fixed-input deterministic workloads; the current smoke and benchmark runs verify
  completion and aggregate rates, not bit-identical token sequences across all
  requests.
