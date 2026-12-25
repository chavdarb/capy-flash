# capy-flash

## What This Is

capy-flash is a C++/CUDA inference engine and server for running six supported models across four families on one or two 16 GB NVIDIA `sm_120a` GPUs. It exposes an OpenAI- and Anthropic-compatible HTTP API, a one-request CLI, and offline causal scoring, with two-GPU tensor parallelism (`--tp 2`) tuned for consumer boards without requiring peer-to-peer access.

## Core Value

Run the supported models correctly and fast on one or two 16 GB RTX 50-series GPUs while preserving the public Engine/API and serving contracts.

## Requirements

### Validated

- ✓ Public in-tree Engine facade and CLI, HTTP server, and perplexity entry points — existing
- ✓ Four model families covering Qwen3.8-27B, Qwen3.8-Flash-Next, Qwen4-35B-A3B, Inkling 2 Mini, NemoChonk Nano, and Muse Glimmer 1.5 — existing
- ✓ Two-GPU tensor parallelism over PCIe on `sm_120a` boards, including host-staged paths when peer access is unavailable — existing
- ✓ OpenAI and Anthropic compatible serving with streaming, context/KV cache, serve profiles, telemetry, and request logging — existing
- ✓ `.ninfer` v3 artifact conversion, validation, materialization, and host-resident expert offload — existing
- ✓ Python desktop app, installer, release packaging, and reference/conversion tooling — existing
- ✓ CTest, pytest, and unittest suites plus pre-commit documentation/ratchet guards — existing

### Active

- [ ] P2P control is configurable: keep automatic peer-access detection and enablement as the default, but allow explicitly disabling P2P for all `tp 2` execution paths so the Engine consistently uses the existing host-staged/copy transport.
- [ ] The disable toggle is exposed through public `EngineOptions`, CLI flags for `ninfer` and `ninfer-serve`, and an environment variable, with startup status and documentation reflecting the selected mode.

### Out of Scope

- Forcing direct P2P on when the driver reports it unavailable — automatic detection remains required for direct peer access.
- Changing P2P numerical results or adding new transport algorithms — disabling P2P should reuse the existing host-staged and mailbox paths with their documented semantics.
- Adding model families, GPUs/architectures, or unrelated serving features — outside this milestone's P2P configuration goal.

## Context

capy-flash is a brownfield repository with a complete codebase map under `.planning/codebase/`. The public Engine lives in `include/ninfer/engine.h` and `src/runtime/engine/engine.cpp`; tensor-parallel peer access is probed and enabled in `initialize_execution()` via `ops::enable_peer_access()` in `src/ops/common/allreduce.cu`. `LoadSummary::peer_access` reports whether direct P2P is active.

Today `enable_peer_access()` enables direct peer access whenever `cudaDeviceCanAccessPeer` succeeds in both directions, and only falls back to host-staged copies when the driver denies support or mapping fails. Existing `NINFER_TP_HOST_EXCHANGE` and `NINFER_TP_PEER_OVERLAP` switches select specific eager transports; they do not disable direct peer access at the Engine level. Model programs, including Qwen3.5 and Mistral 5 TP2 programs, decide transports from the reported peer-access state.

The project is developed and tested on 2× RTX 5070 Ti 16 GB boards without P2P, Ryzen 9 9900X, 96 GB DDR5, CUDA 13.1. P2P-capable hardware behavior is documented as untested by maintainers, so verification must use host-side unit coverage and clearly state any hardware-bound gaps.

## Constraints

- **Tech stack**: C++20 and CUDA 13.1 targeting `CMAKE_CUDA_ARCHITECTURES=120a` only; CMake/CTest build.
- **Public API**: `include/ninfer/engine.h` and `include/ninfer/types.h` are the in-tree public API; option changes must preserve existing entry points and documented behavior.
- **Serving compatibility**: CLI and server flags, startup logs, and documentation must stay consistent; `tools/check_docs.py` enforces flag and diagnostic documentation.
- **Verification**: Follow `AGENTS.md`; transport selection changes must preserve the existing result-equivalence contract between direct P2P and host-staged paths and add focused tests for the configuration precedence and decision logic.
- **Hardware**: Maintainer hardware lacks P2P, so direct-P2P execution cannot be assumed to be exercised locally; configuration and fallback behavior must be testable without a P2P-capable pair.

## Key Decisions

| Decision | Rationale | Outcome |
|----------|-----------|---------|
| Keep P2P auto-enabled by default and add an explicit disable toggle rather than replacing detection | Preserves current fast behavior on P2P-capable boards while enabling safe fallback and comparison | — Pending |
| Apply the disable toggle to all `tp 2` P2P paths at the Engine level | Avoids inconsistent per-transport switches and guarantees the host-staged transport is used consistently by every family and entry point | — Pending |
| Expose the toggle through `EngineOptions`, CLI flags, and an environment variable | Supports embedding, CLI/server users, launchers, and diagnostics with one underlying option | — Pending |
| Do not support forcing P2P on when unsupported | The hardware/driver cannot provide direct peer access; failing or falling back is the correct behavior | — Pending |

## Evolution

This document evolves at phase transitions and milestone boundaries.

**After each phase transition** (via `/gsd-transition`):
1. Requirements invalidated? → Move to Out of Scope with reason
2. Requirements validated? → Move to Validated with phase reference
3. New requirements emerged? → Add to Active
4. Decisions to log? → Add to Key Decisions
5. "What This Is" still accurate? → Update if drifted

**After each milestone** (via `/gsd-complete-milestone`):
1. Full review of all sections
2. Core Value check — still the right priority?
3. Audit Out of Scope — reasons still valid?
4. Update Context with current state

---
*Last updated: 2026-12-25 after initialization*
