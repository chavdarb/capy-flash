# Phase 01: Configurable P2P Policy Surface and Precedence - Pattern Map

**Mapped:** 2026-12-25
**Files analyzed:** 22
**Analogs found:** 22 / 22

All analog paths below are git-tracked source (verified with `git ls-files -- <path>`).

## File Classification

| New/Modified File | Role | Data Flow | Closest Analog | Match Quality |
|-------------------|------|-----------|----------------|---------------|
| `include/ninfer/types.h` | config / public option struct | request-response (option publication) | same file: `EngineOptions` optional overrides (`vision_device`) and `tp_mailbox` block | exact (in-file) |
| `src/runtime/engine/engine_options.cpp` | service (option normalization) | transform | in-file normalization seam + `staging_region_tokens_override` env fallback | role-match |
| `src/product/engine_options.h` | utility (shared inline option helper) | transform | `apply_vram_headroom` inline helper (same file) | exact |
| `apps/cli/options.h` | config / parser options struct | request-response | existing `Options` fields (`vision_device`, `tp_mailbox`) | exact (in-file) |
| `apps/cli/options.cpp` | parser (route-like entry parsing) | request-response | `--no-tp-mailbox` branch + post-loop `resolve_tensor_parallel_devices` | exact |
| `apps/cli/main.cpp` | entry-point mapping | transform | field-by-field `EngineOptions` build (lines 253-276) | exact |
| `src/serve/serve_options.h` | config / parser options struct | request-response | existing optional fields + `tp_mailbox` | exact (in-file) |
| `src/serve/serve_options.cpp` | parser | request-response | `--no-tp-mailbox` branch, `TP and devices:` help, post-loop tp resolution | exact |
| `src/serve/generation_service.cpp` | adapter (option mapping) | transform | `to_engine_options()` (lines 402-463) | exact |
| `apps/perplexity/options.h` | config / parser options struct | request-response | `embedding_host` / optional fields | exact (in-file) |
| `apps/perplexity/options.cpp` | parser | request-response | `--embedding-host` branch + `usage_text()` + post-loop tp resolve | exact |
| `apps/perplexity/main.cpp` | entry-point mapping | transform | `run()` `EngineOptions` build (lines 119-130) | exact |
| `docs/serving/options.md` | docs (option table) | — | `--no-tp-mailbox` table row (line 76) | exact |
| `docs/capy-flash/diagnostics.md` | docs (env var table) | — | `NINFER_TP_*` rows (lines 100-102) | exact |
| `docs/perplexity.md` | docs (CLI guide) | — | `## Two GPUs` section (lines 50-74) | exact |
| `tools/ratchets/getenv.allow` | config (guard allowlist) | — | sorted `<count> <path>` entries | exact |
| `tests/test_engine_options.cpp` (new) | test (host option matrix) | transform | `tests/test_sampling_defaults.cpp` helpers + test isolation | role-match |
| `tests/test_cli_options.cpp` | test (parser/help) | request-response | existing `parse`/`rejects`/`check` helpers | exact |
| `tests/test_serve_options.cpp` | test (parser/help/mapping) | request-response | source-scan help test, env test, `to_engine_options` assertion | exact |
| `tests/test_perplexity_options.cpp` | test (parser/help) | request-response | existing `parse`/`rejects`/`check` helpers | exact |
| `tests/cmake/RuntimeTests.cmake` | config (test registration) | — | `ninfer_add_test` entries | exact |
| `tests/cmake/TestLabels.cmake` | config (test labels) | — | `NINFER_CPU_TESTS` list | exact |

## Pattern Assignments

### `include/ninfer/types.h` (config / public option struct, request-response)

**Analog:** `include/ninfer/types.h`, `EngineOptions` at lines 492-611 (optional override at 546, `tp_mailbox` comment block at 559-564).

**Imports/placement pattern** (lines 545-546, 559-564):
```cpp
    // CUDA device that holds the Vision tower and runs its encoder; empty selects `device`. It
    // must be one of `devices` and requires `enable_vision`. ...
    std::optional<int> vision_device;
    ...
    bool use_cuda_graph = true;
    // At tp 2 with CUDA Graphs, the captured decode all-reduces exchange through pinned host
    // memory (ops::PeerMailbox) instead of event-ordered cross-device copies, with or without
    // peer access; false keeps the copies. Both transports produce identical results. Unused at
    // tp 1.
    bool tp_mailbox = true;
```

**Pattern to copy:** Add `std::optional<bool> allow_peer_access;` adjacent to the tp fields (`tp`, `devices`, `tp_mailbox`). Comment must state: unset = environment then automatic driver-gated detection; `true` permits driver-gated P2P; `false` disables direct P2P; ignored at tp 1 (D-03/ENG-01). Keep it `std::optional<bool>` — do not default to a `bool` (precedence requires distinguishing unset from explicit `true`, Pitfall 2).

Note: `EngineOptions` is a plain struct with designated/aggregate initialization elsewhere; `tests/test_public_api.cpp:11` default-constructs it, so adding a field at/near `tp_mailbox` is safe (Assumption A5).

---

### `src/runtime/engine/engine_options.cpp` (service / normalization, transform)

**Analog:** same file's `normalize_engine_options` (lines 13-133), with env-fallback shape from `src/models/qwen3_5/program/planning/startup.cpp:135-145`.

**Imports pattern** (lines 1-11):
```cpp
#include "runtime/engine/engine_options.h"

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <string>
#include <system_error>

namespace ninfer::runtime {
```
Add `#include <cstdlib>` and `#include <string_view>` for `std::getenv` / exact comparisons.

**Placement target** (lines 36-49 — after tp/devices validation, BEFORE the `!cache.enabled` early return at 74-89):
```cpp
    if (options.tp != 1 && options.tp != 2) {
        throw std::invalid_argument("Engine tp must be 1 or 2");
    }
    if (options.devices.empty()) {
        if (options.tp != 1) {
            throw std::invalid_argument("Engine tp 2 requires one device id per rank in devices");
        }
        options.devices = {options.device};
    }
    if (options.devices.size() != static_cast<std::size_t>(options.tp) ||
        options.devices.front() != options.device) {
        throw std::invalid_argument(
            "Engine devices must list one id per tensor-parallel rank, starting with device");
    }
```

**Early-return trap** (lines 74-89): `return options;` at line 88 when `!cache.enabled`. `CausalScoring` disables the cache at line 27 and `apps/cli/main.cpp:273` disables it for `ninfer`. P2P resolution MUST sit before line 51/74.

**Option-first env fallback analog** (`src/models/qwen3_5/program/planning/startup.cpp:135-145`):
```cpp
std::uint32_t staging_region_tokens_override(std::uint32_t option) {
    if (option != 0) { return option; }
    const char* env = std::getenv("NINFER_KVRAM_REGION_TOKENS");
    if (env == nullptr || *env == '\0') { return 0; }
    ...
    throw std::invalid_argument("NINFER_KVRAM_REGION_TOKENS must be a positive token count");
}
```
Also `src/artifact/materializer.cpp:78-88` (`host_pinned_limit`) shows explicit-option-first then `std::getenv`, null/empty treated as default.

**Core pattern to implement** (design from RESEARCH, lines 320-337; D-01/D-02/D-04):
```cpp
if (options.tp == 2) {
    if (!options.allow_peer_access.has_value()) {
        const char* env = std::getenv("NINFER_TP_P2P");
        if (env == nullptr || *env == '\0' || std::string_view(env) == "auto") {
            options.allow_peer_access = true;
        } else if (std::string_view(env) == "off") {
            options.allow_peer_access = false;
        } else {
            throw std::invalid_argument(
                "NINFER_TP_P2P must be auto or off: " + std::string(env));
        }
    }
}
// tp 1: no env read/validation; leave field untouched (D-03, Open Question 1).
```
- Check presence with `has_value()`, never `if (!options.allow_peer_access)` (Pitfall 2).
- Error must name `NINFER_TP_P2P` and accepted values `auto`, `off`; tests assert substrings not exact sentence (Assumption A2).
- Single literal `std::getenv("NINFER_TP_P2P")` only here (guard: `tools/check_ratchets.py`, `tools/check_docs.py`).
- `normalize_engine_options` contract comment already says "Throws std::invalid_argument" (`src/runtime/engine/engine_options.h:7-10`).

---

### `src/product/engine_options.h` (utility / shared inline helper, transform)

**Analog:** `apply_vram_headroom` (lines 75-82 in the same file):
```cpp
// Applies `--vram-headroom-mib`, which only `--kv-capacity auto` takes.
inline void apply_vram_headroom(KvCapacityPolicy& capacity, std::optional<std::size_t> mib) {
    if (!mib) { return; }
    if (capacity.mode != KvCapacityMode::Automatic) {
        throw std::invalid_argument("--vram-headroom-mib requires --kv-capacity auto");
    }
    capacity = KvCapacityPolicy::automatic(*mib << 20);
}
```
Header already includes `<optional>`, `<stdexcept>`, `<string>`, `<string_view>` (lines 5-13) and is included by `apps/cli/options.cpp:2`, `apps/perplexity/options.cpp:2`, and serve code.

**Pattern to copy:** Add a small shared inline helper (resolved Open Question 2) that copies a parser's `std::optional<bool> allow_peer_access` into `EngineOptions` preserving `std::nullopt` (e.g. `apply_allow_peer_access(EngineOptions& options, std::optional<bool> allow_peer_access)`). Use it in `apps/cli/main.cpp`, `apps/perplexity/main.cpp`, and `src/serve/generation_service.cpp::to_engine_options`. Do NOT `value_or(false)`.

---

### `apps/cli/options.h` / `.cpp` / `main.cpp` (parser + mapping)

**Analog:** `apps/cli` `--no-tp-mailbox` / optional fields / post-loop resolution.

**Options struct pattern** (`apps/cli/options.h:26-38`):
```cpp
    int device                   = 0;
    int tp                       = 1;
    std::vector<int> devices; // One id per tensor-parallel rank; {device} at tp 1.
    ...
    std::optional<int> vision_device;
    ...
    bool tp_mailbox     = true;
```
Add `std::optional<bool> allow_peer_access;` near `tp_mailbox` (or after `devices`).

**Parse branch pattern** (`apps/cli/options.cpp:180-185`):
```cpp
        } else if (arg == "--no-cuda-graph") {
            options.use_cuda_graph = false;
        } else if (arg == "--no-tp-mailbox") {
            options.tp_mailbox = false;
        } else if (arg == "--embedding-host") {
            options.embedding_host = true;
```
Add `} else if (arg == "--no-tp-p2p") { tp_p2p_disabled = true; }` using a parser-local `bool tp_p2p_disabled = false;` declared beside `kv_capacity_explicit` / `device_explicit` (lines 119-120). Unknown `--tp-p2p`, `--tp-p2p on`, `--no-tp-p2p on` must remain rejected by the existing `unknown argument: ...` branch (line 227) — the `--no-tp-p2p` branch takes no value.

**Post-loop finalization pattern** (`apps/cli/options.cpp:235-239`):
```cpp
    product::resolve_tensor_parallel_devices(options.tp, options.devices, options.device,
                                             device_explicit);
    product::validate_vision_options(options.enable_vision, options.vision_device,
                                     options.max_vision_tokens, options.max_prompt_vision_tokens,
                                     options.devices);
```
After `resolve_tensor_parallel_devices`, add:
```cpp
    if (tp_p2p_disabled && options.tp == 2) { options.allow_peer_access = false; }
```
Leave `nullopt` at tp 1 (D-03, Pitfall 3).

**Usage text pattern** (`apps/cli/options.cpp:82`, `99`):
```cpp
           "       [--no-cuda-graph] [--no-tp-mailbox] [--embedding-host]\n"
           ...
           "--no-tp-mailbox keeps the captured --tp 2 all-reduces on cross-device copies.\n"
```
Add `[--no-tp-p2p]` to the synopsis and a sentence describing the disable + `NINFER_TP_P2P` precedence.

**Mapping pattern** (`apps/cli/main.cpp:268-276`):
```cpp
        engine_options.use_cuda_graph           = cli.use_cuda_graph;
        engine_options.tp_mailbox               = cli.tp_mailbox;
        engine_options.embedding_host           = cli.embedding_host;
        // One CLI invocation owns exactly one request, so retained cross-request context has no
        // consumer and must not reserve an extra Device StateImage or run terminal capture.
        engine_options.context_cache.enabled                = false;
```
Use the shared helper (or `engine_options.allow_peer_access = cli.allow_peer_access;`) before constructing `ninfer::Engine`.

---

### `src/serve/serve_options.h` / `.cpp` / `generation_service.cpp` (parser + mapping)

**Analog:** ServeOptions `--no-tp-mailbox` and `to_engine_options`.

**Options struct pattern** (`src/serve/serve_options.h:59-75`):
```cpp
    int device = 0;
    int tp     = 1;
    std::vector<int> devices; // One id per tensor-parallel rank; {device} at tp 1.
    ...
    bool use_cuda_graph = true;
    bool tp_mailbox     = true;
    bool embedding_host = false; // token embedding table in mapped pinned host memory
```
Add `std::optional<bool> allow_peer_access;` beside `tp_mailbox` (or with other optionals e.g. line 102 `turn_anchors`).

**Local-bool declaration pattern** (`src/serve/serve_options.cpp:737`):
```cpp
    bool device_explicit           = false;
```
Declare `bool tp_p2p_disabled = false;` in this block.

**Parse branch pattern** (`src/serve/serve_options.cpp:1251-1256`):
```cpp
        } else if (arg == "--no-cuda-graph") {
            options.use_cuda_graph = false;
        } else if (arg == "--no-tp-mailbox") {
            options.tp_mailbox = false;
        } else if (arg == "--embedding-host") {
            options.embedding_host = true;
```
Must be literally `arg == "--no-tp-p2p"` so `tests/test_serve_options.cpp` source scan (lines 59-64, 74-80) and `tools/check_docs.py:27` detect it.

**Synopsis + help pattern** (`src/serve/serve_options.cpp:211-212`, `464-474`):
```cpp
           "[--max-prompt-vision-tokens N] [--no-cuda-graph] "
           "[--no-tp-mailbox] [--embedding-host] [--host-pinned-max-gib G] [--no-prefix-reuse] "
...
           "TP and devices:\n"
           "  --device <N>\n"
           "    CUDA device to run on.\n"
           "  --tp <1|2>, --devices <A,B>\n"
           ...
           "  --no-tp-mailbox\n"
           "    Keep the captured --tp 2 all-reduces on cross-device copies.\n"
```
Add `[--no-tp-p2p]` to synopsis and a `  --no-tp-p2p` entry (two leading spaces) under `TP and devices:`. The host test requires the help line to start with `  --`.

**Post-loop finalization** (`src/serve/serve_options.cpp:1368-1372`):
```cpp
    product::resolve_tensor_parallel_devices(options.tp, options.devices, options.device,
                                             device_explicit);
    product::validate_vision_options(options.enable_vision, options.vision_device,
                                     options.max_vision_tokens, options.max_prompt_vision_tokens,
                                     options.devices);
```
Add `if (tp_p2p_disabled && options.tp == 2) { options.allow_peer_access = false; }` right after.

**Mapping pattern** (`src/serve/generation_service.cpp:448-451`):
```cpp
    out.use_cuda_graph             = options.use_cuda_graph;
    out.tp_mailbox                 = options.tp_mailbox;
    out.embedding_host             = options.embedding_host;
    out.host_pinned_max_bytes      = options.host_pinned_max_bytes;
```
Add `out.allow_peer_access = options.allow_peer_access;` (or shared helper). `to_engine_options` is declared in `src/serve/generation_service.h:180-181` and used for startup and unload/reload (`engine_input_`), so this copy is essential (Pitfall 4).

---

### `apps/perplexity/options.h` / `.cpp` / `main.cpp` (parser + mapping)

**Analog:** `apps/perplexity` `embedding_host` flag, `usage_text`, post-loop tp resolution, `run()` mapping.

**Options struct pattern** (`apps/perplexity/options.h:23-29`):
```cpp
    int device                  = 0;
    int tp                      = 1;
    std::vector<int> devices; // One id per tensor-parallel rank; {device} at tp 1.
    ninfer::KvCacheStorage kv           = ninfer::KvCacheStorage::Fp8E4M3Row256;
    bool quick                          = false;
    bool embedding_host                 = false;
```
Add `std::optional<bool> allow_peer_access;`.

**Usage text pattern** (`apps/perplexity/options.cpp:30-43`):
```cpp
std::string usage_text() {
    return "usage: ninfer-perplexity <model.ninfer> "
           "(--corpus <manifest.json> [--quick] | --text <utf8-file>)\n"
           "       [--context N] [--stride N] [--prefill-chunk N] [--device N]\n"
           "       [--tp 1|2 --devices A,B]\n"
           "       [--kv-dtype bf16|int8|fp8|nvfp4|k8v4] [--embedding-host]\n"
           ...
           "--embedding-host reads the token embedding table in place from pinned host memory.\n"
```
Add `[--no-tp-p2p]` and a help sentence (and update `docs/perplexity.md`).

**Parse branch + local bool pattern** (`apps/perplexity/options.cpp:83-84`, `54`, `103-104`):
```cpp
        } else if (option == "--embedding-host") {
            out.embedding_host = true;
...
    bool device_explicit = false;
...
    ninfer::product::resolve_tensor_parallel_devices(out.tp, out.devices, out.device,
                                                     device_explicit);
```
Add `} else if (option == "--no-tp-p2p") { tp_p2p_disabled = true; }` then after resolution:
`if (tp_p2p_disabled && out.tp == 2) { out.allow_peer_access = false; }`. Unknown options already go to `usage_error("unknown option: ...")` (line 90).

**Mapping pattern** (`apps/perplexity/main.cpp:119-130`):
```cpp
    ninfer::EngineOptions engine_options;
    engine_options.artifact_path    = options.artifact;
    engine_options.purpose          = ninfer::EnginePurpose::CausalScoring;
    engine_options.device           = options.device;
    engine_options.tp               = options.tp;
    engine_options.devices          = options.devices;
    engine_options.max_context      = options.context;
    engine_options.prefill_chunk    = options.prefill_chunk;
    engine_options.kv_cache         = options.kv;
    engine_options.embedding_host   = options.embedding_host;
    engine_options.startup_observer = startup_log.observer();
```
Use the shared helper (or `engine_options.allow_peer_access = options.allow_peer_access;`). `CausalScoring` disables context cache inside normalization, so ENV resolution at the top of `normalize_engine_options` is required for perplexity.

---

### Docs surfaces

**`docs/serving/options.md`** — analog row at line 76:
```markdown
| `--no-tp-mailbox` | keep the captured `--tp 2` all-reduces on cross-device copies; see [Two GPUs](#two-gpus) | mailbox on |
```
Add a `| `--no-tp-p2p` | ... | off |` row (backticked flag name; `tools/check_docs.py:27-32` requires it in a `|` table row).

**`docs/capy-flash/diagnostics.md`** — analog rows at lines 100-102:
```markdown
| `NINFER_TP_HOST_EXCHANGE` | auto (default), `1` | ... |
| `NINFER_TP_PEER_OVERLAP` | auto (default), `force` | ... |
```
Add an Engine-level `NINFER_TP_P2P` row (`auto`/`off`, strict, case-sensitive, unset/empty = auto, explicit option/flag wins) near the Two-GPU transport section, explicitly stating it applies to all models/entry points (does not inherit the Qwen-only `NINFER_TP_*` note at lines 60-61). Guard requires backticked `` `NINFER_TP_P2P` `` somewhere in this file or serving docs.

**`docs/perplexity.md`** — analog `## Two GPUs` section at lines 50-74; add `--no-tp-p2p` explanation (CLI-02 requirement) near the `--tp 2` paragraph.

---

### `tools/ratchets/getenv.allow`

**Analog:** sorted `<count> <path>` lines, e.g. lines 30-32:
```
6 src/ops/host_moe/host_moe_mailbox.cu
1 src/ops/host_moe/host_nvfp4.cpp
1 src/serve/serve_options.cpp
```
Insert `1 src/runtime/engine/engine_options.cpp` in sorted order (after `src/ops/...`, before `src/serve/serve_options.cpp`). Rationale: `tools/check_ratchets.py:33-37` requires every file with `getenv(` to be listed with exact count; a new occurrence not listed fails.

---

### `tests/test_engine_options.cpp` (new, host test, transform)

**Analog:** `tests/test_sampling_defaults.cpp` (pure-function host test with `check` / `throws_invalid` helpers, lines 12-42):
```cpp
namespace {

int check(bool condition, const char* message) {
    if (condition) { return 0; }
    std::cerr << message << '\n';
    return 1;
}

bool throws_invalid(const auto& operation) {
    try {
        operation();
    } catch (const std::invalid_argument&) { return true; }
    return false;
}
```

**Env isolation pattern** (analog `tests/test_serve_options.cpp:1573, 1603-1615` uses `::setenv` / `::unsetenv`; RAII pattern referenced in RESEARCH from `tests/models/qwen3_5/test_engine_qwen4_mtp.cpp:86-95`). Every matrix case must `unsetenv("NINFER_TP_P2P")` first (or restore previous value) and assert both `allow_peer_access.has_value()` and the value. Cover the full matrix in RESEARCH lines 393-411 (tp 2 enabled/disabled, `Generation`/`CausalScoring`, unset/`""`/`auto`/`off`/invalid, explicit true/false with valid+invalid env, tp 1 no-throw/no-resolution).

**Registration** (analog `tests/cmake/RuntimeTests.cmake:16-18`):
```cmake
ninfer_add_test(ninfer_sampling_defaults_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_sampling_defaults.cpp"
  LIBRARIES ninfer_engine ninfer_core)
```
Add `ninfer_engine_options_test` in `RuntimeTests.cmake`. Because `normalize_engine_options` lives in `src/runtime/engine/engine_options.cpp` (compiled into `ninfer_engine`, see `src/runtime/CMakeLists.txt:13-18`), either link `ninfer_engine` (as `test_sampling_defaults` does) or compile `engine_options.cpp` in the test `SOURCES` with `ninfer_runtime_support` (as the CLI/perplexity parser tests do). Add the test name to `NINFER_CPU_TESTS` in `tests/cmake/TestLabels.cmake:6-114` (alphabetical), since it is host-only (`cpu` label).

---

### `tests/test_cli_options.cpp` and `tests/test_perplexity_options.cpp` (parser/help)

**Analog helpers** (`tests/test_cli_options.cpp:11-29`, `tests/test_perplexity_options.cpp:11-30`):
```cpp
ninfer::cli::Options parse(std::vector<std::string> arguments) {
    std::vector<char*> argv;
    argv.reserve(arguments.size());
    for (std::string& argument : arguments) { argv.push_back(argument.data()); }
    return ninfer::cli::parse_options(static_cast<int>(argv.size()), argv.data());
}

bool rejects(const std::function<void()>& operation) {
    try {
        operation();
    } catch (const std::invalid_argument&) { return true; }
    return false;
}
```
Perplexity `parse` prepends `{"ninfer-perplexity", "model.ninfer", "--text", "a.txt"}` (line 12). Existing flag assertions e.g. CLI `--no-tp-mailbox` at `test_cli_options.cpp:137-141`. Add cells for: absent flag → `!has_value()`; `--tp 2 --devices 0,1 --no-tp-p2p` and reversed order → `false`; default/tp 1 + `--no-tp-p2p` → `!has_value()`; `--tp-p2p`/`--tp-p2p off`/`--no-tp-p2p on` rejected; usage text contains `--no-tp-p2p`.

---

### `tests/test_serve_options.cpp` (parser/help/mapping)

**Analog patterns:** source-scan help test (lines 53-81), `to_engine_options` assertion (lines 584-588), env-var test with setenv/unsetenv (lines 1562-1619):
```cpp
        const std::string branch = "arg == \"--";
        ...
        const std::string flag = "serve help has no entry for " << flag ...
```
```cpp
        failures +=
            check(to_engine_options(
                      parse({"ninfer-serve", "model.ninfer", "--mask-scripts", "cjk,arabic"}))
                          .masked_scripts == std::vector{MaskedScript::Cjk, MaskedScript::Arabic},
                  "--mask-scripts did not reach the Engine options");
```
Add serve parser cases (flag order, tp 1 no-op, rejected value forms, help entry) and `to_engine_options` cases: absent → `!has_value()`, tp 2 + `--no-tp-p2p` → `false`, tp 1 + flag → `!has_value()`. Also a help-text substring check for `--no-tp-p2p`.

## Shared Patterns

### Strict environment parsing and error style
**Source:** `src/ops/host_moe/host_nvfp4.cpp:211-231` (error naming variable + accepted values), `src/models/qwen3_5/program/planning/startup.cpp:135-145` (null/empty handling), `src/runtime/engine/engine_options.cpp:36-49` (`std::invalid_argument`).
**Apply to:** `src/runtime/engine/engine_options.cpp` only.
```cpp
throw std::runtime_error("NINFER_HOST_ISA=" + want + ": expected avx2, avx512 or auto");
```
Prefer `std::invalid_argument` per `engine_options.h:7-10`; message names `NINFER_TP_P2P` and accepted values `auto`, `off`. Exact case-sensitive matches only; reject whitespace, uppercase, `on`, `force`, numerics.

### Optional-override fields
**Source:** `include/ninfer/types.h:546,553,558`, `src/serve/serve_options.h:102,130-140`, `apps/cli/options.h:33-35`.
**Apply to:** `EngineOptions` and all three parser structs.
Use `std::optional<bool> allow_peer_access;` with no default; normalize/resolve only when `std::nullopt` (at tp 2) and never coerce at parser time unless final `tp == 2`.

### Disable-only CLI flags with post-loop tp finalization
**Source:** `apps/cli/options.cpp:180-185,235-239`; `src/serve/serve_options.cpp:1251-1256,1368-1372`; `apps/perplexity/options.cpp:83-84,103-104`; shared helper `src/product/tensor_parallel_options.h:63-77`.
**Apply to:** all three parsers.
```cpp
inline void resolve_tensor_parallel_devices(int tp, std::vector<int>& devices, int& device,
                                            bool device_explicit);
```
Record the flag only as a local bool during the parse loop; assign `allow_peer_access = false` only after final `tp` is known and `tp == 2`.

### Option → EngineOptions mapping via shared helper
**Source:** `src/product/engine_options.h:75-82` (`apply_vram_headroom` inline helper), mapping sites `apps/cli/main.cpp:253-276`, `apps/perplexity/main.cpp:119-130`, `src/serve/generation_service.cpp:402-463`.
**Apply to:** all mapping sites including `to_engine_options()`.
Preserve `std::nullopt`; one shared inline helper in `src/product/engine_options.h` keeps mapping identical and host-testable.

### Guard and doc compliance
**Source:** `tools/check_docs.py:24-40`, `tools/check_ratchets.py:33-59`, `tools/ratchets/getenv.allow`, `tests/test_serve_options.cpp:53-81`.
**Apply to:** `engine_options.cpp` (`getenv` allowlist + diagnostics doc), `serve_options.cpp` (flag table row + two-space help line), all new C++ comments (no dates/versions/measurement IDs per `comment_state`), and no new `std::cerr` in `src`/`include`/`apps` (throw instead).

### Host test helpers and environment isolation
**Source:** `tests/test_cli_options.cpp:11-29`, `tests/test_serve_options.cpp:26-46,1573-1619`, `tests/test_sampling_defaults.cpp:12-42`.
**Apply to:** all four host tests.
`parse` builds `argv` vectors in-process; `rejects`/`throws_invalid` expect `std::invalid_argument`; env tests save/unset and restore `NINFER_TP_P2P` per case and assert concrete resolved values. No GPU required; register in `NINFER_CPU_TESTS`.

## No Analog Found

None. The new file `tests/test_engine_options.cpp` has a close role-match analog (`tests/test_sampling_defaults.cpp`) for structure and helpers; its option-matrix content follows RESEARCH.md lines 391-411.

## Metadata

**Analog search scope:** `include/ninfer`, `src/runtime/engine`, `src/product`, `src/serve`, `apps/cli`, `apps/perplexity`, `tests`, `tools`, `docs`.
**Files scanned:** 25 tracked files (plus git-tracked verification of every analog path).
**Pattern extraction date:** 2026-12-25
