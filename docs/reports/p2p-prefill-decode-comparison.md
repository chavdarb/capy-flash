# P2P prefill and decode comparison

Date: 2026-12-26  
Repository: `/data/projects/capy-flash` @ `ca5c9c14`  
Artifacts: `/data/work/capy-swap/models`

All figures in tok/s. **P2P inactive** = driver reported `GNS`; **P2P active** =
driver reports `OK` in both directions. Prefill is the 32K median of three
uncached passes; decode mean is the capy-swap 19-turn agent replay metric;
weighted decode is completion tokens divided by summed `predicted_ms`.

Raw results:

- P2P inactive: `/data/work/capy-swap/bench/results/p2p-toggle-20261226-1310`
- P2P active: `/data/work/capy-swap/bench/results/p2p-toggle-active-20261226-1437`
- Active-P2P repeat: `/data/work/capy-swap/bench/results/p2p-toggle-active-repeat-20261226`

## Prefill processing

| Model | README ref | P2P inactive default | P2P inactive disabled | P2P active enabled | P2P active disabled | Active enabled vs disabled |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3.8-27B | 4272.3 | 4270.2 | 4310.3 | 4319.5 | 4287.1 | +0.8% |
| Qwen4-35B-A3B | 4334.0 | 4348.6 | 4351.5 | 3940.0 | 4369.9 | **−9.8%** |
| Qwen3.8-Flash-Next | 2794.6 | 2785.1 | 2799.7 | 2883.2 | 2828.6 | +1.9% |
| Inkling-2-Mini | 3644.2 | 3819.9 | 3819.4 | 3316.9 | 3821.0 | **−13.2%** |
| Mistral-5-Nano | 3111.6 | 3554.0 | 3568.6 | 3584.9 | 3559.5 | +0.7% |
| Muse-Glimmer-1.5 | 3256.7 | 3393.2 | 3395.1 | 2223.4 | 3394.7 | **−34.5%** |

## Decode mean

| Model | README ref | P2P inactive default | P2P inactive disabled | P2P active enabled | P2P active disabled | Active enabled vs disabled |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3.8-27B | 87.8 | 87.7 | 94.3 | 111.3 | 112.5 | −1.1% |
| Qwen4-35B-A3B | 218.9 | 249.8 | 233.5 | 293.3 | 315.7 | **−7.1%** |
| Qwen3.8-Flash-Next | 105.2 | 112.5 | 110.2 | 118.8 | 121.5 | −2.2% |
| Inkling-2-Mini | 71.2 | 72.7 | 73.8 | 87.5 | 87.3 | +0.2% |
| Mistral-5-Nano | 83.2 | 82.3 | 83.3 | 89.9 | 87.0 | +3.3% |
| Muse-Glimmer-1.5 | 119.8 | 124.1 | 128.0 | 128.9 | 128.4 | +0.4% |

## Weighted decode

| Model | P2P inactive default | P2P inactive disabled | P2P active enabled | P2P active disabled | Active enabled vs disabled |
|---|---:|---:|---:|---:|---:|
| Qwen3.8-27B | 83.8 | 83.4 | 108.3 | 109.5 | −1.1% |
| Qwen4-35B-A3B | 234.4 | 253.2 | 355.1 | 373.4 | **−4.9%** |
| Qwen3.8-Flash-Next | 109.4 | 108.5 | 117.5 | 119.5 | −1.7% |
| Inkling-2-Mini | 71.2 | 69.7 | 85.0 | 84.8 | +0.2% |
| Mistral-5-Nano | 82.7 | 83.7 | 90.4 | 87.5 | +3.3% |
| Muse-Glimmer-1.5 | 116.3 | 115.3 | 119.0 | 118.6 | +0.3% |

## Active-P2P repeat runs for the affected models

Cells are `Prefill / Decode mean / Weighted decode`.

| Model | Arm | Run 1 | Run 2 |
|---|---|---:|---:|
| Qwen4-35B-A3B | enabled | 3940.0 / 293.3 / 355.1 | 3937.4 / 300.2 / 334.9 |
| Qwen4-35B-A3B | disabled | 4369.9 / 315.7 / 373.4 | 4363.6 / 305.5 / 367.0 |
| Inkling-2-Mini | enabled | 3316.9 / 87.5 / 85.0 | 3314.9 / 87.5 / 85.0 |
| Inkling-2-Mini | disabled | 3821.0 / 87.3 / 84.8 | 3818.7 / 87.3 / 84.8 |
| Muse-Glimmer-1.5 | enabled | 2223.4 / 128.9 / 119.0 | 2223.6 / 128.9 / 119.0 |
| Muse-Glimmer-1.5 | disabled | 3394.7 / 128.4 / 118.6 | 3393.8 / 128.4 / 118.6 |

## Notes

- “Active enabled vs disabled” is `(enabled − disabled) / disabled`; negative
  means the enabled/P2P path is slower.
- The prefill regression for Qwen4, Inkling, and Muse reproduced tightly in the
  repeat runs.
- Inkling and Muse decode results are nearly identical across arms and repeat
  runs; their regression is specifically in prefill.
- Qwen4 also shows a smaller decode regression (weighted decode −4.9% / −8.7%
  in the two runs), though generated lengths and draft acceptance differed.
