# Phase 3: Documentation, Guards, and Verification Evidence - Pattern Map

**Mapped:** 2026-12-26
**Files analyzed:** 20 (13 modified, 3 moved, 3 conditional help-assertion tests, 1 GSD verification artifact)
**Analogs found:** 19 / 20 (one GSD artifact has no tracked code analog; moved reports keep content unchanged)

## File Classification

| New/Modified File | Role | Data Flow | Closest Analog | Match Quality |
|-------------------|------|-----------|----------------|---------------|
| `docs/serving/options.md` | documentation (canonical user guide) | static reference | same file, "Two GPUs" section + option table row | exact (self-edit) |
| `docs/cli.md` | documentation (user guide parity) | static reference | `docs/serving/options.md` "Two GPUs"; `docs/perplexity.md` lines 70-74 | role-match |
| `docs/perplexity.md` | documentation (user guide parity) | static reference | same file lines 70-74; `docs/serving/options.md` | exact (self-edit) |
| `docs/capy-flash/diagnostics.md` | documentation (env reference) | static reference | same file line 197 `NINFER_TP_P2P` row | exact (self-edit) |
| `docs/serving/capy-flash.md` | documentation (serving guide note) | static reference | same file line 256 bullet + line 266 cross-link | role-match |
| `docs/README.md` | documentation (navigation map) | static reference | same file Measurements table lines 28-34 | exact (self-edit) |
| `README.md` | documentation (project guide) | static reference | same file line 90 hardware bullet and line 920 report link | role-match |
| `docs/maintainer/tensor-parallel.md` | documentation (maintainer authority) | static reference | same file sections 4.6/11 plus `docs/serving/options.md` | exact (self-edit) |
| `docs/maintainer/engine-architecture.md` | documentation (maintainer authority) | static reference | same file §8.1 lines 681-693 | exact (self-edit) |
| `apps/cli/options.cpp` | CLI option parser / help text | request-response (argument parsing) | same file `usage_text` lines 96-101 | exact (self-edit) |
| `src/serve/serve_options.cpp` | serving option parser / help text | request-response (argument parsing) | same file `serve_usage_text` lines 465-478; `tests/test_serve_options.cpp:53-80` | exact (self-edit) |
| `apps/perplexity/options.cpp` | perplexity option parser / help text | request-response (argument parsing) | same file `usage_text` lines 30-45 | exact (self-edit) |
| `src/CMakeLists.txt` | build config (CMake target/link) | transform (archive list → shared lib) | same file lines 20-33 + `cmake/NinferTargets.cmake:75-106` contract | exact (self-edit) |
| `P2P_PREFILL_DECODE_COMPARISON.md` → `docs/reports/p2p-prefill-decode-comparison.md` | documentation (measurement report) | file move (unchanged content) | `docs/reports/agentic-bench.md` (placement/convention); `docs/README.md` measurements table | role-match |
| `P2P_TOGGLE_REGRESSION_SUMMARY.md` → `docs/reports/p2p-toggle-regression-summary.md` | documentation (measurement report) | file move (unchanged content) | `docs/reports/agentic-bench.md`; `docs/README.md` measurements table | role-match |
| `QWEN4_DECODE_INVESTIGATION.md` → `docs/reports/qwen4-decode-investigation.md` | documentation (measurement report) | file move (unchanged content) | `docs/reports/agentic-bench.md`; `docs/README.md` measurements table | role-match |
| `tests/test_cli_options.cpp` (conditional) | test (help assertion) | request-response | same file lines 225-227 | exact (self-edit) |
| `tests/test_perplexity_options.cpp` (conditional) | test (help assertion) | request-response | same file lines 105-106 | exact (self-edit) |
| `tests/test_serve_options.cpp` (conditional) | test (help assertion) | request-response | same file lines 53-81, 1656-1658 | exact (self-edit) |
| `.planning/phases/03-.../03-VERIFICATION.md` | verification artifact (GSD) | static evidence record | GSD phase-2 verification artifact (planning format, not tracked source) | no tracked code analog |

## Pattern Assignments

### `docs/serving/options.md` (documentation, canonical contract)

**Analog:** same file, "Two GPUs" section (lines 289-390) and `--no-tp-p2p` option row (line 77).
**Role:** single canonical full contract per D-04; every other guide links here.

**Existing option row** (line 77, keep backticked literal for `tools/check_docs.py`):
```markdown
| `--no-tp-p2p` | disable direct peer access at `--tp 2`; automatic driver-gated detection otherwise; takes precedence over `NINFER_TP_P2P`; ignored at `--tp 1`; see [Two GPUs](#two-gpus) | auto (P2P detected by driver) |
```

**Existing transport / mailbox paragraph** (lines 309-316):
```markdown
Every layer ends in two cross-device all-reduces. Prefill and eager decode move them with
stream-ordered device-to-device copies, which the driver stages through host memory when the GPUs
have no peer access. In CUDA Graph decode, an all-reduce of one request's activation (the hidden
state across the verified columns) instead runs one kernel per GPU that exchanges the two halves
through a small pinned host mailbox, which costs far less than the staged copies' event chain;
wider multi-request payloads keep the copies. Both transports give identical results.
The mailbox is used with or without direct P2P between the two GPUs. `--no-tp-mailbox` keeps every
all-reduce on the copies, for comparison.
```

**Existing startup-phrase paragraph** (lines 365-375, currently lists only two phrases):
```markdown
The startup log prints one
line per rank and a `tensor parallel` capacity line with the Device checkpoint pool and the
transfer path: `p2p on` when the driver grants direct peer access, `p2p off (host-staged copies)`
otherwise (GeForce boards). When the driver advertises peer access but cannot map the peer's
memory, the server prints why and starts with `p2p off` (#41). Under VFIO passthrough this happens
with the default 256 MiB BAR1 (`cudaErrorMapBufferObjectFailed`): QEMU exposes the size the host BAR
has, so grow it on the hypervisor with the VM off (for example
`echo 14 > /sys/bus/pci/devices/<gpu>/resource1_resize`, 16 GiB, with Above 4G Decoding and Resizable
BAR enabled in the BIOS) and `p2p on` follows.
```

**Required replacement/addition (D-04):** expand this section into the complete contract with exact facts from the shipped code:
- `--no-tp-p2p` is disable-only; accepted by `ninfer`, `ninfer-serve`, `ninfer-perplexity`; mapped to `EngineOptions::allow_peer_access=false` only at final `tp == 2`; ignored at `tp == 1`.
- `NINFER_TP_P2P`: unset, empty, or `auto` → automatic; `off` → disabled; any other value (including `on`/`force` and case variants) fails startup with `NINFER_TP_P2P must be auto or off, got '<value>'`.
- Default automatic driver-gated detection; no `on`/`force` flag; precedence explicit `EngineOptions::allow_peer_access` / `--no-tp-p2p` > `NINFER_TP_P2P` > automatic (explicit skips reading/validating env).
- `tp 1` accepts and ignores all P2P configuration; decision fixed for the Engine lifetime, restart required to change; single resident Engine per device pair assumed (CUDA-context/process-wide peer access).
- Timing-only/token-equivalent contract verified by the 2× RTX 5060 Ti driver-level runs across all six models plus controlled Qwen4 greedy A/B/B/A and `NINFER_TP_P2P=off`; retain only the maintainer 2× RTX 5070 Ti lacks-P2P / other boards unverified scope note; link `reports/p2p-prefill-decode-comparison.md`, `reports/p2p-toggle-regression-summary.md`, `reports/qwen4-decode-investigation.md`.
- Three exact startup phrases: `p2p on`, `p2p off (host-staged copies)`, `p2p off (disabled by configuration; host-staged copies)`; mapping-failure stderr; active-disable warning rendered at warn as `tensor parallel | <warning>`; driver failures never fail startup.
- Pinned-host mailbox independent of P2P; `--no-tp-mailbox`, `--elastic`, `NINFER_TP_HOST_EXCHANGE`, `NINFER_TP_PEER_OVERLAP`, `NINFER_TP_XIN_KERNEL` keep documented semantics subordinate to effective `peer_access`.

**Exact code sources to quote (do not invent wording or behavior):**
```cpp
// src/runtime/engine/engine_options.cpp:53-62
if (options.tp == 2 && !options.allow_peer_access.has_value()) {
    const char* env = std::getenv("NINFER_TP_P2P");
    if (env == nullptr || *env == '\0' || std::string_view(env) == "auto") {
        options.allow_peer_access = true;
    } else if (std::string_view(env) == "off") {
        options.allow_peer_access = false;
    } else {
        throw std::invalid_argument("NINFER_TP_P2P must be auto or off, got '" +
                                    std::string(env) + "'");
    }
}
```
```cpp
// src/product/logging/startup_log.cpp:307-316
const char* mode =
    load.peer_access
        ? "p2p on"
        : load.peer_access_disabled
              ? "p2p off (disabled by configuration; host-staged copies)"
              : "p2p off (host-staged copies)";
impl_->logger->info("tensor parallel | {}", mode);
if (!load.peer_access_warning.empty()) {
    impl_->logger->warn("tensor parallel | {}", load.peer_access_warning);
}
```
```text
// include/ninfer/ops/allreduce.h:107-124 (contract comment)
false: configured disable. Never probes capability and never enables peer access. Saves the
       current device, synchronizes both devices, then disables peer access in both
       directions. PeerAccessNotEnabled is success with its sticky error cleared.
...
Peer access is CUDA-context/process-wide, so one resident Engine per device pair is assumed:
active disable runs at every disabled Engine startup, and sequential unload/reload works
because a later allowing Engine re-enables.
Sets ec.peer_access to the effective result (true only when direct P2P is active).
```
Mapping-failure stderr (from `src/ops/common/allreduce.cu:101-110,251-263`):
`tensor parallel: peer access between devices %d and %d failed (%s); using the host-staged path (p2p off). Under VFIO, grow the GPUs' BAR1 on the host (see docs/serving.md)`.

---

### `docs/cli.md` (documentation, parity)

**Analog:** `docs/serving/options.md` "Two GPUs" (canonical) + `docs/perplexity.md:70-74` (short parity paragraph style).
**Current state:** option table lines 195-227 has no `--no-tp-p2p` row (`--no-tp-mailbox` is line 214); "Two GPUs" lines 295-316 says generic direct-P2P/staged wording.

**Current table excerpt** (lines 203-215):
```markdown
| `--tp 1\|2` | tensor-parallel width; see [Two GPUs](#two-gpus) | `1` |
| `--devices A,B` | one CUDA device per rank, rank 0 first; required with `--tp 2` | `--device` |
...
| `--no-tp-mailbox` | keep the captured `--tp 2` all-reduces on cross-device copies; see [Two GPUs](#two-gpus).... | mailbox on, probed at startup |
| `--embedding-host` | keep the token embedding table ... | off |
```
**Current "Two GPUs" excerpt** (lines 311-315):
```markdown
sizes it from the rank with less free memory. Direct peer access is used when the driver grants it;
otherwise the transfers are staged through host memory, which is slower but equivalent. In CUDA
Graph decode, a single request's all-reduces instead exchange through a small pinned host mailbox,
one kernel per GPU, with identical results, with or without peer access; `--no-tp-mailbox`
keeps them on the cross-device copies.
```

**Required change (D-05):** add a `--no-tp-p2p` option-table row (backticked literal, default auto) and a concise parity note in "Two GPUs": flag/env values, precedence, tp 1 no-op, fixed for Engine lifetime/restart, timing-only/token-equivalent, and link to `serving/options.md#two-gpus`. Do not repeat the full contract or the hardware detail.

---

### `docs/perplexity.md` (documentation, parity)

**Analog:** same file lines 70-74 (existing short flag/env paragraph).
**Baseline excerpt** (lines 70-74):
```markdown
`--no-tp-p2p` disables direct peer access at `--tp 2`, reusing the existing non-P2P transports.
Without the flag, the Engine automatically uses driver-gated P2P when both GPUs support it. The
flag takes precedence over `NINFER_TP_P2P`, which accepts the strict case-sensitive values `auto`
or `off` and stops startup on any other value. At `--tp 1` the flag is accepted and ignored. The
choice is fixed for the Engine's lifetime.
```
**Required change (D-05):** add concise timing-only/token-equivalence contract + 2× RTX 5060 Ti evidence scope and cross-link to `serving/options.md#two-gpus`; keep concise.

---

### `docs/capy-flash/diagnostics.md` (documentation, env reference)

**Analog:** same file `## 8. Two-GPU transport` table, row line 197.
**Baseline excerpt** (lines 193-197):
```markdown
| variable | values | effect | class | results |
|---|---|---|---|---|
| `NINFER_TP_MAILBOX_PROBE` | `off`, `fail` | Skip the startup mailbox probe, or force the fallback to copies. | diagnostic | timing |
| `NINFER_TP_MAILBOX_FAULT` | `draft`, `any` | Simulates a mailbox hang to test the degradation path. | diagnostic (test) | timing |
| `NINFER_TP_P2P` | `auto` (default) or unset/empty, `off` | Engine-level direct P2P policy for all models and entry points: `auto`, unset or empty keeps automatic driver-gated detection; `off` disables direct P2P. Parsing is strict and case-sensitive, and any other value stops startup naming the variable and the accepted values. An explicit `EngineOptions::allow_peer_access` or `--no-tp-p2p` takes precedence and skips the variable. Ignored at tp 1. | production | timing/transport selection (existing paths) |
```
**Required change (D-05):** add concise fixed-lifetime/restart and timing-only phrasing plus cross-link to the canonical section; preserve the backticked `NINFER_TP_P2P` literal (`tools/check_docs.py` requires it in diagnostics or serving docs).

---

### `docs/serving/capy-flash.md` (documentation, serving guide note; conditional if relevant)

**Analog:** same file lines 256-257 ("What the engine does" bullet) and line 266 cross-link style.
**Baseline excerpt** (lines 254-266):
```markdown
On Qwen3.8-Flash-Next:

- Tensor parallel over PCIe on two GPUs **without peer-to-peer** (pinned-host mailbox, FP32 partial sums); with P2P
  (for example two boards behind a PCIe switch) the prefill exchanges take the direct copy automatically (v0.6).
...
- KV of idle conversations in RAM (v0.6): ... ([Two GPUs](options.md#two-gpus)).
```
**Required change (D-05):** if the hardware/transport scope is stated here, add a short toggle note/cross-link (`--no-tp-p2p`/`NINFER_TP_P2P=off`, timing-only, canonical section); do not duplicate the full contract.

---

### `docs/README.md` (documentation, navigation map)

**Analog:** same file `## Measurements` table (lines 28-34).
**Baseline excerpt** (lines 28-34):
```markdown
## Measurements

| Document | Purpose |
|---|---|
| [Speed report, v0.16.6](reports/capy-flash-v0.16.6-speed-report.pdf) (PDF) | ... |
| [`--spec auto` report, v0.16.6](reports/capy-flash-v0.16.6-inkling-spec-auto-report.pdf) (PDF) | ... |
| [Agentic coding bench](reports/agentic-bench.md) | ... |
```
**Required change (D-02):** add three rows linking `reports/p2p-prefill-decode-comparison.md`, `reports/p2p-toggle-regression-summary.md`, `reports/qwen4-decode-investigation.md` with short purpose descriptions.

---

### `README.md` (documentation, project guide)

**Analog:** same file line 90 hardware bullet and line 920 report link + `## Known limits` (line 922 onward).
**Baseline excerpt** (lines 88-90):
```markdown
- An NVIDIA driver with CUDA 13.1 support (R580 or newer). The release needs no CUDA toolkit; building does (CUDA 13.1).
- `sm_120` GPUs with 16 GB: RTX 5060 Ti 16 GB, 5070 Ti, 5080 and 5090 are reported to work; a mixed pair runs at the
  pace of the slower card. Peer-to-peer is not needed.
```
**Baseline known-limits/report link pattern** (lines 918-923):
```markdown
The 9-task coding-agent bench (...): [agentic coding bench](docs/reports/agentic-bench.md).

## Known limits
- Flash-Next's profiles serve one request at a time ...
```
**Required change (D-03/D-05):** add a short parity note (flag/env can disable P2P when present; link `docs/serving/options.md#two-gpus`); optionally a concise known-limits pointer to the reports/finding while keeping detail in the maintainer known-limits.

---

### `docs/maintainer/tensor-parallel.md` (documentation, maintainer authority)

**Analog:** same file sections 4.6 (lines 383-398), 11 (lines 727-762), gate paragraph (lines 721-725), plus `docs/serving/options.md`.
**Stale peer-access paragraph** (lines 38-46, must be rewritten):
```markdown
**Peer access is not assumed.** `initialize_execution` ([`engine.cpp`](../../src/runtime/engine/engine.cpp))
calls `ops::enable_peer_access`, which enables P2P only when `cudaDeviceCanAccessPeer` holds in both
directions and otherwise returns false without failing (`LoadSummary::peer_access`). Every
cross-device transfer is a stream-ordered `cudaMemcpyAsync(..., cudaMemcpyDeviceToDevice)` over
unified virtual addresses: a direct PCIe copy with peer access, staged by the driver through host
memory without it, as on the GeForce boards the mode was verified on. `cudaMemcpyPeerAsync` is not
used because stream capture rejects it (`pull_peer` in
[`allreduce.cu`](../../src/ops/common/allreduce.cu)). Peer access does not change the captured
transport: the pinned-host mailbox (§4) is used with and without it.
```
**Stale reporting phrase list** (lines 385-390):
```markdown
`Program::tp_transport()` returns a `TpTransportStatus`, which `construct_model` copies into
`LoadSummary::tp_transport`, `tp_mailbox_probe_ms` and `tp_mailbox_fallback` ... `ninfer-serve` logs a `tensor parallel`
line with `p2p on` or `p2p off (host-staged copies)`, a `captured all-reduces: … | mailbox probe X ms`
line, and a warning whenever the mailbox was dropped or narrowed
```
**Stale known-limit wording** (lines 729-730):
```markdown
- **Two ranks, one verified pair.** Verified only on two RTX 5070 Ti 16 GB without P2P, Linux,
  CUDA 13.1. P2P-capable pairs and other boards are untested by the maintainers.
```
**Required change (D-05/D-03):**
- Rewrite the stale peer-access paragraph to the shipped policy: single startup decision via `ops::apply_peer_access` / `src/ops/common/peer_access_policy.h`, `ExecutionContext::peer_access`, active-disable cleanup best-effort semantics (saves current device, syncs both devices, disables both directions, tolerates `PeerAccessNotEnabled` with sticky-error clearing, warnings non-fatal), existing transport decisions, mailbox independent of P2P.
- Update reporting lines to all three exact phrases (`p2p on`, `p2p off (host-staged copies)`, `p2p off (disabled by configuration; host-staged copies)`) plus the active-disable warning behavior; mapping-failure stderr stays separate from `peer_access_warning`.
- Update known limits with the D-01 scope note (timing-only/token-equivalent contract verified on 2× RTX 5060 Ti; only maintainer 2× RTX 5070 Ti lacks P2P / other boards remain unverified) and the D-03 known finding: Qwen4-35B-A3B ~9–10 %, Inkling-2-Mini ~13 %, Muse-Glimmer ~34–35 % lower prefill throughput with P2P enabled than with `--no-tp-p2p`; Qwen4 smaller decode difference, other families' decode unchanged; Qwen4 investigation established no `--no-tp-p2p`-induced regression (exact identical outputs across greedy A/B/B/A and env-off runs; original difference sampling noise).
- Link the three moved reports from this authority; do not copy the old Qwen4 report section-6 "direct-P2P remains unverified" sentence into the guide (report content stays intact per D-02).

---

### `docs/maintainer/engine-architecture.md` (documentation, maintainer authority)

**Analog:** same file §8.1 lines 681-693.
**Baseline excerpt** (lines 686-689):
```markdown
With `EngineOptions.tp = 2`, Engine creates one `DeviceContext` for each rank in `devices`, forms
an `ExecutionContext` from them, and enables peer access when the driver allows it (otherwise
collectives copy via host staging; in CUDA Graphs, the all-reduce with a single active request is
exchanged through a pinned host mailbox).
```
**Required change (D-05):** update the short sentence to the shipped resolved-policy behavior (default driver-gated; configured disable disables/clears best-effort at startup; mailbox independent of P2P); keep the link to `tensor-parallel.md`.

---

### `apps/cli/options.cpp` (CLI help text)

**Analog:** same file `usage_text` synopsis line 82 and option explanation lines 96-101.
**Baseline excerpt** (lines 96-101):
```cpp
"--tp 2 --devices A,B splits the dense model across two GPUs (rank 0 on A);\n"
"tensor parallelism supports ordinary, --spec mtp and --spec dflash2 --lm-head-draft "
"decoding, with or without --vision, with bf16, int8 or nvfp4 KV only.\n"
"--no-tp-mailbox keeps the captured --tp 2 all-reduces on cross-device copies.\n"
"--no-tp-p2p disables direct peer access at --tp 2 (automatic driver-gated detection "
"otherwise); it takes precedence over NINFER_TP_P2P and is ignored at --tp 1.\n"
```
**Required change (D-06):** keep concise; add `NINFER_TP_P2P` values (`auto`/`off`), fixed for Engine lifetime (restart to change), and disabling changes transport/timing only. Preserve adjacent string-literal wrapping style. Existing test only checks `usage_text().find("--no-tp-p2p") != npos` (`tests/test_cli_options.cpp:225-227`).

---

### `src/serve/serve_options.cpp` (serving help text)

**Analog:** same file synopsis line 212 and help option block lines 465-478.
**Baseline excerpt** (lines 474-478):
```cpp
"  --no-tp-mailbox\n"
"    Keep the captured --tp 2 all-reduces on cross-device copies.\n"
"  --no-tp-p2p\n"
"    Disable direct peer access at --tp 2 (automatic driver-gated detection "
"otherwise); it takes precedence over NINFER_TP_P2P and is ignored at --tp 1.\n"
```
**Required change (D-06):** same concise addition. **Critical format constraint:** `tests/test_serve_options.cpp:53-81` parses `serve_usage_text("ninfer-serve")` and requires every parser flag to have a line starting `"  --"`; keep `"  --no-tp-p2p\n"` intact and wrap description lines. `tests/test_serve_options.cpp:1656-1658` also checks `find("--no-tp-p2p")`.

---

### `apps/perplexity/options.cpp` (perplexity help text)

**Analog:** same file `usage_text` lines 30-45.
**Baseline excerpt** (lines 41-42):
```cpp
"--no-tp-p2p disables direct peer access at --tp 2 (automatic driver-gated detection "
"otherwise); it takes precedence over NINFER_TP_P2P and is ignored at --tp 1.\n"
```
**Required change (D-06):** same concise addition. `tests/test_perplexity_options.cpp:105-106` only checks `find("--no-tp-p2p")`.

---

### `src/CMakeLists.txt` (build config, minimal CMake fix)

**Analog:** same file lines 20-33 (current failing configure) + `cmake/NinferTargets.cmake:53-106` (`ninfer_static_libraries` + `ninfer_link_engine` replacing engine archives with `ninfer_shared` using `NINFER_ARCHIVES` and `NINFER_DEVICE_CODE ON`).
**Current baseline** (lines 20-33):
```cmake
if(BUILD_TESTING OR NINFER_BUILD_BENCHMARKS)
  ninfer_static_libraries(${PROJECT_SOURCE_DIR} archives)
  list(JOIN archives "," whole)
  # A shared library needs a source of its own; all of its code comes from the archives.
  file(CONFIGURE OUTPUT ninfer_shared.cpp CONTENT "// Code from the archives linked whole.\n")
  add_library(ninfer_shared SHARED ${CMAKE_CURRENT_BINARY_DIR}/ninfer_shared.cpp)
  target_link_libraries(ninfer_shared
    PRIVATE "$<LINK_LIBRARY:WHOLE_ARCHIVE,${whole}>"
    # Engine headers expose the CUDA runtime API, which tests and benchmarks call directly.
    INTERFACE CUDA::cudart)
  target_link_options(ninfer_shared PRIVATE LINKER:--no-undefined)
  set_target_properties(ninfer_shared PROPERTIES
    NINFER_ARCHIVES "${archives}"
    NINFER_DEVICE_CODE ON)
endif()
```
**Failure:** CMake 3.28.3 configure error at line 25 — target link item `ninfer_text` appears both without feature and with `WHOLE_ARCHIVE` through transitive interface links.
**Verified minimal fix shape (RESEARCH Pattern 3):** build the whole-archive list from raw target file paths (`$<TARGET_FILE:lib>`) so it has no transitive expansion, and keep the normal `${archives}` link for external/transitive dependencies:
```cmake
  ninfer_static_libraries(${PROJECT_SOURCE_DIR} archives)
  set(whole_files "")
  foreach(lib IN LISTS archives)
    list(APPEND whole_files "$<TARGET_FILE:${lib}>")
  endforeach()
  list(JOIN whole_files "," whole)
  # A shared library needs a source of its own; all of its code comes from the archives.
  file(CONFIGURE OUTPUT ninfer_shared.cpp CONTENT "// Code from the archives linked whole.\n")
  add_library(ninfer_shared SHARED ${CMAKE_CURRENT_BINARY_DIR}/ninfer_shared.cpp)
  target_link_libraries(ninfer_shared
    PRIVATE "$<LINK_LIBRARY:WHOLE_ARCHIVE,${whole}>" ${archives}
    # Engine headers expose the CUDA runtime API, which tests and benchmarks call directly.
    INTERFACE CUDA::cudart)
```
**Constraints:** preserve `NINFER_ARCHIVES "${archives}"` and `NINFER_DEVICE_CODE ON` so `ninfer_link_engine`/`ninfer_check_engine_links` still replace engine archives with `ninfer_shared` and keep one device-code copy (`cmake/NinferTargets.cmake:75-153`, `docs/maintainer/build-system.md:122-153`). Do **not** use `LINK_LIBRARY_OVERRIDE` alone (verified to fail link with duplicate whole-archive members) and do not abandon whole-archive linking. Regenerate existing `build/` tree per D-07.

---

### Report moves: `P2P_*.md` / `QWEN4_*.md` → `docs/reports/*.md`

**Analog:** `docs/reports/agentic-bench.md` (tracked markdown report style in `docs/reports/`) and `docs/README.md` Measurements table.
**Current files (untracked at repo root, confirmed by `git ls-files` empty):**
- `P2P_PREFILL_DECODE_COMPARISON.md` → `docs/reports/p2p-prefill-decode-comparison.md`
- `P2P_TOGGLE_REGRESSION_SUMMARY.md` → `docs/reports/p2p-toggle-regression-summary.md`
- `QWEN4_DECODE_INVESTIGATION.md` → `docs/reports/qwen4-decode-investigation.md`
**Required change (D-02):** move files unchanged (content/scope intact; no edits), remove the untracked root copies, add links from `docs/README.md` and `docs/maintainer/tensor-parallel.md`. Existing report heading style is `# <Title>` (e.g. `docs/reports/agentic-bench.md:1`); do not rewrite report text even if it contains older "unverified" wording.

---

### Conditional help-assertion tests

Only update if help wording changes require it (D-06); otherwise leave them:
- `tests/test_cli_options.cpp:225-227` — asserts `usage_text("ninfer-cli").find("--no-tp-p2p") != npos`.
- `tests/test_perplexity_options.cpp:105-106` — asserts `usage_text().find("--no-tp-p2p") != npos`.
- `tests/test_serve_options.cpp:53-81` — scans `serve_options.cpp` parser branches and requires matching `"  --flag"` help line; `:1656-1658` asserts `find("--no-tp-p2p") != npos`. Keep the `"  --no-tp-p2p\n"` help line format.

Use the standard plain C++ `int main()` with `failures += check(...)` pattern already in these files.

## Shared Patterns

### Documentation/help guard compliance
**Source:** `tools/check_docs.py:24-52`
- Every `ninfer-serve` flag parsed as `arg == "--flag"` must appear backticked in a markdown table row in `docs/serving.md` or `docs/serving/*.md`: `if f"`{f}`" not in table_rows and f"`{f} " not in table_rows` (`check_docs.py:26-32`).
- Every `getenv("NINFER_*")` under `src`/`include` must appear as a backticked literal in `docs/capy-flash/diagnostics.md` or serving docs (`check_docs.py:34-40`).
- Every conversion recipe must appear backticked in `docs/weight-conversion.md` (`check_docs.py:42-46`).
**Source:** `tools/check_ratchets.py:18-59,136-160`
- Rules `getenv`, `source_include`, `comment_state`, `stderr`, `family_include` over `src`, `include`, `apps`; allow files under `tools/ratchets/<rule>.allow` with exact counts. Deliberate `NINFER_TP_P2P` allowance in `tools/ratchets/getenv.allow` for `src/runtime/engine/engine_options.cpp` must remain untouched.
- `comment_state` forbids dates/versions/measurement IDs in source comments: do not add dated comments while editing help strings/CMake.
**Apply to:** all docs/help edits. Commands:
```bash
python3 tools/check_docs.py
python3 tools/check_ratchets.py
git diff --check
```
Current guard pass: `check_docs: 126 flags, 69 variables, 22 recipes documented`; `check_ratchets` exit 0.

### Documentation style (user guides + maintainer authorities)
**Source:** existing `docs/serving/options.md`, `docs/perplexity.md`, `docs/README.md`, `docs/maintainer/tensor-parallel.md`.
- Clear concise prose; backticked flags/env/commands/phrases; markdown tables for options; markdown links between guides (`[Two GPUs](serving/options.md#two-gpus)`).
- One current authority per topic: canonical contract in `docs/serving/options.md`; other guides carry concise parity + cross-link (D-04/D-05). No parallel `final`/`v2` docs and no dated history in docs.
- Maintainer authorities record current contracts and known limits; link measurement reports in `docs/reports/`.
**Apply to:** all modified docs and README files.

### Exact startup-log / policy phrases (single source of truth)
**Source:** `src/product/logging/startup_log.cpp:307-316`; `include/ninfer/ops/allreduce.h:107-124`; `include/ninfer/types.h:1822-1840`; `src/runtime/engine/engine.cpp:26-34,140-149`; `src/ops/common/allreduce.cu:101-110,251-263`.
- Quote the three phrases verbatim and the env error verbatim; do not paraphrase behavior that tests/docs assert.
**Apply to:** `docs/serving/options.md`, all parity notes, `docs/maintainer/tensor-parallel.md`, help strings.

### Help text style
**Source:** `apps/cli/options.cpp:96-101`, `src/serve/serve_options.cpp:465-478`, `apps/perplexity/options.cpp:38-44`.
- Adjacent C++ string literals wrapped near the existing column width; option descriptions start with the flag behavior, then env/precedence, tp 1 no-op, restart/fixed lifetime, timing-only.
- Serve help must keep its `"  --flag\n"` + indented description format parsed by `tests/test_serve_options.cpp:53-81`.
**Apply to:** three option parser help strings and conditional test assertions.

### Verification evidence workflow (no new source behavior)
**Source:** `03-RESEARCH.md` Patterns 3-4, Pitfalls 1-8, Code Examples; `tools/tp2/gate.sh:1-80`; `tests/README.md`; `docs/maintainer/tensor-parallel.md:721-725`.
- Repair CMake minimally → regenerate existing `build/` (`cmake -S . -B build`) → build (`cmake --build build -j`) → run eight existing P2P tests through CTest (D-08) → generate synthetic golden model via `./build/tests/ninfer_qwen3_5_text_context_tp2_test write <dir>` → run `tools/tp2/gate.sh` available stages in three invocations (default, `GATE_EXTRA_FLAGS="--no-tp-p2p"`, `NINFER_TP_P2P=off`) with explicit `GATE_*` overrides (D-09). Never pass `--record`; record missing `_mtpnv`/`_df2nv`/synthetic artifacts and any 5070 Ti-reference mismatch as explicit gaps. Full build required for gate `ctest`; `ctest` with missing artifact path fails unless unset/empty (`tests/models/qwen3_5/test_text_context_tp2.cpp:993-998`), so resolve via `GATE_TEST_ARTIFACT` + `GATE_CTEST_EXCLUDE` or record gap.
- Evidence goes to the GSD phase verification artifact and moved reports; no new permanent verification-summary document (D-10).
**Apply to:** execution plans; no code change beyond CMake fix/help wording/docs/moves.

## No Analog Found

| File | Role | Data Flow | Reason |
|------|------|-----------|--------|
| `.planning/phases/03-documentation-guards-and-verification-evidence/03-VERIFICATION.md` | verification artifact (GSD) | static evidence record | No tracked code analog; it is a GSD phase verification artifact. Follow the GSD verification format used by `.planning/phases/02-engine-level-enforcement-and-transport-selection/02-VERIFICATION.md` (frontmatter, goal achievement truth table, required artifacts, gaps) and record consolidated host/gate evidence per D-10. |

## Metadata

**Analog search scope:** `docs/`, `docs/serving/`, `docs/capy-flash/`, `docs/maintainer/`, `docs/reports/`, `README.md`, `apps/cli/`, `apps/perplexity/`, `src/serve/`, `src/CMakeLists.txt`, `cmake/`, `tests/`, `tools/`, `tools/tp2/`, `tools/ratchets/`.
**Files scanned:** ~35 read/grep/probed; all named analog paths verified with `git ls-files` as tracked repository source (the three root reports are untracked move inputs, not analogs; `.planning/` files are GSD planning artifacts, not tracked source).
**Tracked-source gate:** Pass — every analog path named above (`docs/serving/options.md`, `docs/cli.md`, `docs/perplexity.md`, `docs/capy-flash/diagnostics.md`, `docs/serving/capy-flash.md`, `docs/README.md`, `README.md`, `docs/maintainer/tensor-parallel.md`, `docs/maintainer/engine-architecture.md`, `apps/cli/options.cpp`, `src/serve/serve_options.cpp`, `apps/perplexity/options.cpp`, `src/CMakeLists.txt`, `cmake/NinferTargets.cmake`, `docs/maintainer/build-system.md`, `docs/reports/agentic-bench.md`, `tests/test_*_options.cpp`, `tools/check_docs.py`, `tools/check_ratchets.py`, `tools/tp2/gate.sh`, `tools/tp2/README.md`) is git-tracked.
**Pattern extraction date:** 2026-12-26
