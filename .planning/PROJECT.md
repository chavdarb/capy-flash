# capy-flash

## What This Is

capy-flash is a C++/CUDA inference engine and server for running six supported models across four families on one or two 16 GB NVIDIA `sm_120a` GPUs. It exposes an OpenAI- and Anthropic-compatible HTTP API, a one-request CLI, and offline causal scoring, with two-GPU tensor parallelism (`--tp 2`) tuned for consumer boards without requiring peer-to-peer access.

## Core Value

Run the supported models correctly and fast on one or two 16 GB RTX 50-series GPUs while preserving the public Engine/API and serving contracts.

## Requirements

### Validated

- ✓ P2P control is configurable: automatic peer-access detection and enablement remains the default, and explicit disable makes every `tp 2` execution path use the existing host-staged/copy transport — v1.0 (Phase 2)
- ✓ The disable toggle is exposed through public `EngineOptions`, CLI flags for `ninfer`, `ninfer-perplexity`, and `ninfer-serve`, and `NINFER_TP_P2P`, with startup status and logs reflecting the selected mode — v1.0 (Phase 1–2)
- ✓ Public in-tree Engine facade and CLI, HTTP server, and perplexity entry points — existing
- ✓ Four model families covering Qwen3.8-27B, Qwen3.8-Flash-Next, Qwen4-35B-A3B, Inkling 2 Mini, NemoChonk Nano, and Muse Glimmer 1.5 — existing
- ✓ Two-GPU tensor parallelism over PCIe on `sm_120a` boards, including host-staged paths when peer access is unavailable — existing
- ✓ OpenAI and Anthropic compatible serving with streaming, context/KV cache, serve profiles, telemetry, and request logging — existing
- ✓ `.ninfer` v3 artifact conversion, validation, materialization, and host-resident expert offload — existing
- ✓ Python desktop app, installer, release packaging, and reference/conversion tooling — existing
- ✓ CTest, pytest, and unittest suites plus pre-commit documentation/ratchet guards — existing
- ✓ Documentation for the P2P disable toggle describes the flag, environment variable, default, precedence, restart requirement, timing-only/token-equivalence contract, and hardware-verification gap; repository guards pass — v1.0 (Phase 3, DOC-01, VER-01, VER-02)

### Active

*(none)*

### Out of Scope

- Forcing direct P2P on when the driver reports it unavailable — automatic detection remains required for direct peer access.
- Changing P2P numerical results or adding new transport algorithms — disabling P2P should reuse the existing host-staged and mailbox paths with their documented semantics.
- Adding model families, GPUs/architectures, or unrelated serving features — outside this milestone's P2P configuration goal.

## Context

capy-flash is a brownfield repository with a complete codebase map under `.planning/codebase/`. The public Engine lives in `include/ninfer/engine.h` and `src/runtime/engine/engine.cpp`; tensor-parallel peer access is decided once in `initialize_execution()` via `ops::apply_peer_access`, backed by the CUDA-free policy in `src/ops/common/peer_access_policy.h`. The effective decision is published on `ExecutionContext::peer_access` and `LoadSummary` (`peer_access`, `peer_access_disabled`, `peer_access_warning`).

Every `tp 2` family reads the published fact instead of probing or enabling peer access. Configured disable clears any existing CUDA-context peer enablement best-effort and reuses the existing non-P2P transports; the pinned-host mailbox stays independent of P2P. Existing `NINFER_TP_HOST_EXCHANGE` and `NINFER_TP_PEER_OVERLAP` switches continue to select specific eager transports.

The project is developed and tested on 2× RTX 5070 Ti 16 GB boards without P2P, Ryzen 9 9900X, 96 GB DDR5, CUDA 13.1. The guarded CUDA policy sequence passed on a P2P-capable 2× RTX 5060 Ti environment, but full-model direct-P2P equivalence on maintainer hardware remains an explicit unverified gap documented in Phase 3.

## Current State

**Shipped:** v1.0 — P2P Policy (2026-12-27)

- 3 phases, 16 plans, 33 tasks across 35 commits; 69 files changed (+2,590 / −151 lines)
- Public P2P policy surface (`EngineOptions::allow_peer_access`, `--no-tp-p2p`, `NINFER_TP_P2P`) with deterministic precedence and strict validation
- Single Engine-startup enforcement and truthful startup status across all four model families and CLI/serve/perplexity entry points
- Canonical documentation, passing docs/ratchet guards, and host/guarded-CUDA verification evidence
- Known open concerns: exact full-model direct-P2P-on/off equivalence remains unverified on maintainer hardware; advisory review warnings in `03-REVIEW.md` remain open (0 critical)

## Next Milestone Goals

- Candidate (deferred from v1.0 requirements): machine-readable P2P mode/reason fields in `server_start` JSONL (RPT-02)
- Candidate (deferred from v1.0 requirements): value-form `--tp-p2p auto|off` to override an inherited environment disable (CLI-03)
- Resolve the documented direct-P2P equivalence verification gap on P2P-capable hardware when available
- Address or triage the Phase 3 advisory review warnings as part of the next milestone's scope

## Constraints

- **Tech stack**: C++20 and CUDA 13.1 targeting `CMAKE_CUDA_ARCHITECTURES=120a` only; CMake/CTest build.
- **Public API**: `include/ninfer/engine.h` and `include/ninfer/types.h` are the in-tree public API; option changes must preserve existing entry points and documented behavior.
- **Serving compatibility**: CLI and server flags, startup logs, and documentation must stay consistent; `tools/check_docs.py` enforces flag and diagnostic documentation.
- **Verification**: Follow `AGENTS.md`; transport selection changes must preserve the existing result-equivalence contract between direct P2P and host-staged paths and add focused tests for the configuration precedence and decision logic.
- **Hardware**: Maintainer hardware lacks P2P, so direct-P2P execution cannot be assumed to be exercised locally; configuration and fallback behavior must be testable without a P2P-capable pair.

## Key Decisions

| Decision | Rationale | Outcome |
|----------|-----------|---------|
| Keep P2P auto-enabled by default and add an explicit disable toggle rather than replacing detection | Preserves current fast behavior on P2P-capable boards while enabling safe fallback and comparison | Phase 1–2: tri-state option and `NINFER_TP_P2P` precedence implemented; Engine enforcement and startup reporting shipped — ✓ Good |
| Apply the disable toggle to all `tp 2` P2P paths at the Engine level | Avoids inconsistent per-transport switches and guarantees the host-staged transport is used consistently by every family and entry point | Phase 2: single startup policy; all four families and transports read the published fact; disabled mode clears context enablement and reuses existing non-P2P paths — ✓ Good |
| Expose the toggle through `EngineOptions`, CLI flags, and an environment variable | Supports embedding, CLI/server users, launchers, and diagnostics with one underlying option | Phase 1–2: surface and precedence shipped for `EngineOptions`, `NINFER_TP_P2P`, and `--no-tp-p2p`; startup status/log reporting shipped; docs/guards in Phase 3 — ✓ Good |
| Do not support forcing P2P on when unsupported | The hardware/driver cannot provide direct peer access; failing or falling back is the correct behavior | Phase 1–2: only allow/auto/disable accepted; `on`/`force` rejected; driver-denied or mapping-failed pair falls back to host-staged copies — ✓ Good |
| Centralize peer-access decisions in a CUDA-free policy with injectable CUDA ops and a guarded real-CUDA test | Makes rollback, active-disable and warning semantics host-testable while preserving the existing transport and kernel set | Phase 2: host policy matrix and guarded CUDA sequence passed (2× RTX 5060 Ti); review findings fixed; hardware equivalence gap remains for Phase 3 — ✓ Good |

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
*Last updated: 2026-12-27 after v1.0 milestone*
