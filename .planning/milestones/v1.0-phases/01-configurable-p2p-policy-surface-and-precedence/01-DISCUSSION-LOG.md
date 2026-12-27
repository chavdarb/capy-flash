# Phase 1: Configurable P2P Policy Surface and Precedence - Discussion Log

> **Audit trail only.** Do not use as input to planning, research, or execution agents.
> Decisions are captured in CONTEXT.md — this log preserves the alternatives considered.

**Date:** 2026-12-25
**Phase:** 1-Configurable P2P Policy Surface and Precedence
**Areas discussed:** Explicit override vs bad env, Env literal strictness, tp 1 scope, Resolved option visibility

---

## Explicit override vs bad env

| Option | Description | Selected |
|--------|-------------|----------|
| Explicit wins, skip env (Recommended) | Normalization only reads/validates NINFER_TP_P2P when allow_peer_access is unset; an explicit option or flag overrides even an invalid environment value, matching existing repo helpers (option checked before env) and research recommendation. | ✓ |
| Always validate env | Normalization reads and validates NINFER_TP_P2P on every startup even when an explicit option/flag is present; any invalid value still fails startup naming the variable and accepted values. | |

**User's choice:** Explicit wins, skip env (Recommended)
**Notes:** Explicit `EngineOptions::allow_peer_access` or `--no-tp-p2p` skips reading/validating `NINFER_TP_P2P`.

---

## Env literal strictness

| Option | Description | Selected |
|--------|-------------|----------|
| Strict lowercase, empty invalid (Recommended) | Only unset, exactly `auto`, or exactly `off` are accepted. Empty string `""`, whitespace, uppercase variants (`AUTO`/`OFF`), `on`, `force`, numbers, and everything else fail startup with an error naming the variable and accepted values (`auto`, `off`). Matches ENV-01's "any other value fails startup". | |
| Strict lowercase, empty means auto | Only exactly `auto` or `off` are accepted, case-sensitive; empty string is treated as unset/auto (matches existing repo env helpers like NINFER_HOST_ISA which treat empty as auto). Any other non-empty value fails. | ✓ |
| Case-insensitive, trimmed | Trim surrounding whitespace and accept `AUTO`/`OFF` case-insensitively; empty treated as auto. Still reject `on`/`force` and unknown values. | |

**User's choice:** Strict lowercase, empty means auto
**Notes:** Exact case-sensitive `auto`/`off`; unset or empty means automatic; no trimming; anything else fails naming the variable and accepted values.

---

## tp 1 scope

| Option | Description | Selected |
|--------|-------------|----------|
| Validate env, propagate explicit (Recommended) | Malformed NINFER_TP_P2P still fails startup at tp 1 (when allow_peer_access is unset); --no-tp-p2p still sets allow_peer_access=false in EngineOptions, which execution ignores at tp 1. Matches ENV-01 (reads once, invalid fails) and CLI propagation requirement; tp 1 ignores only the execution effect. | |
| Validate env, leave option unset at tp 1 | Malformed NINFER_TP_P2P still fails startup, but a CLI --no-tp-p2p at --tp 1 is dropped by parsers instead of setting allow_peer_access=false. | |
| Ignore all P2P config at tp 1 | At tp 1, skip NINFER_TP_P2P validation and accept --no-tp-p2p without recording it; single-GPU runs are completely insulated from P2P settings (relaxes ENV-01 at tp 1). | ✓ |

**User's choice:** Ignore all P2P config at tp 1
**Notes:** Single-GPU runs skip env read/validation and do not record the CLI flag; an explicit EngineOptions value is accepted and ignored by execution. ENV-01 validation is scoped to tp 2.

---

## Resolved option visibility

| Option | Description | Selected |
|--------|-------------|----------|
| Tri-state, env off -> false (Recommended) | Normalization reads NINFER_TP_P2P once: unset/empty/auto leaves `allow_peer_access` as nullopt (automatic), env off writes false, and explicit true/false stay as set. Engine::options() distinguishes automatic from explicit allow and shows an env-derived disable; execution treats nullopt/true as driver-gated allowed, false as disabled. | |
| Resolve to concrete bool | Normalization fills `allow_peer_access` with a concrete true (auto or explicit true) or false (env off or explicit false), so Engine::options() always shows the effective boolean permission and loses the automatic-vs-explicit-true distinction. | ✓ |
| Keep caller input exact | Normalization never mutates the public field: Engine::options().allow_peer_access mirrors only explicit input (nullopt even when NINFER_TP_P2P=off); the resolved effective decision is carried in internal Engine state instead. | |

**User's choice:** Resolve to concrete bool
**Notes:** At tp 2 normalization writes concrete `true`/`false` effective permission into `allow_peer_access`; `Engine::options()` reports the effective boolean. At tp 1 P2P config is ignored.

---

## the agent's Discretion

None — all four gray areas were explicitly decided by the user.

## Deferred Ideas

No new deferred ideas from this discussion; existing v2/out-of-scope items remain in REQUIREMENTS.md.
