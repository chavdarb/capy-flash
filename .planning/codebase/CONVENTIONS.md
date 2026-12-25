---
last_mapped_commit: ea332f8443e0bf64430860b51492d29686ccd9ab
last_mapped_at: 2026-12-25
---
# Coding Conventions

**Analysis Date:** 2026-12-25

## Languages and Tooling

- **C++20 / CUDA 20** — engine (`src/`, `include/`), product apps (`apps/`), tests (`tests/`), benchmarks (`bench/`). Architecture is fixed to `CMAKE_CUDA_ARCHITECTURES=120a`, enforced in `CMakeLists.txt`.
- **Python 3.11+** — offline tools and conversion/artifact code (`tools/`), Python test suites (`tests/artifact/`, `tests/convert/`, `tests/text/`, `eval/tests/`).

Formatting and lint configuration lives in:

- `.clang-format` — C/C++/CUDA formatting (LLVM base).
- `ruff.toml` — Python format and lint.
- `_typos.toml` — spelling allow-list for kernel/test identifiers.
- `.pre-commit-config.yaml` — hooks run on changed files locally and in CI (`.github/workflows/lint.yml`): large-file check, private-key/merge/JSON/YAML checks, `ruff-check`, `ruff-format`, `clang-format`, `typos`, plus the local guards `tools/check_ratchets.py` and `tools/check_docs.py`.

Repository rules that agents must follow are in `AGENTS.md` and `CONTRIBUTING.md`; they are binding, not advisory.

## Naming Patterns

**C++/CUDA Files:**
- `snake_case` for all source and header names: `src/core/cyclic_kv_cache.cpp`, `src/core/cyclic_kv_cache.h`, `src/models/qwen3_5/execution/qwen4_experts.cpp`.
- `.cu` for translation units needing CUDA compilation; `.cuh` for device headers; `.cpp`/`.h` for host code; `.inc` for shared generated/fragment includes (e.g. `src/core/tp2/decode_graph_tp2.inc`).
- CUDA kernel implementation families group under `src/ops/<op>/...` with subdirectories such as `common/`, `q4/`, `nvfp4/`.

**C++ Types:**
- `PascalCase` types: `struct Tensor`, `class CyclicKVCache`, `enum class DType`, `enum class LinearPolicy`, `struct EngineOptions` (`src/core/tensor.h`, `src/core/cyclic_kv_cache.h`, `src/core/dtype.h`).
- Enum class values are `PascalCase`: `DType::BF16`, `QType::NVFP4`, `LogLevel::Info` (`src/core/dtype.h`, `src/product/logging/logging.h`).
- Traits/template policy structs use `PascalCase` with `k`-prefixed compile-time constants: `Schedule::kWarps`, `kArenaAlign`, `kEps` (`src/ops/linear/q4/q4_a16_gemv.cuh`, `src/core/cyclic_kv_cache.cpp`, `src/ops/norm_test_common.h`).

**C++ Functions and Variables:**
- `snake_case` for free functions, methods, locals and parameters: `dtype_size`, `parse_positive_gib`, `format_seconds`, `layer_pitch`, `active_groups` (`src/core/dtype.cpp`, `src/core/byte_size.h`, `apps/cli/main.cpp`, `src/core/cyclic_kv_cache.cpp`).
- Member variables of classes with implementation state use a trailing underscore: `logger_`, `options_`, `request_jsonl_` (`src/serve/http_server.cpp`, `src/serve/operational_log.h`).
- Fixed-width integer types (`std::int32_t`, `std::uint8_t`, `std::int64_t`, `std::size_t`) are used throughout instead of bare `int`/`unsigned` in interfaces.

**Namespaces:**
- Primary namespace is `ninfer`; subsystems nest under it: `ninfer::product`, `ninfer::ops::detail`, `ninfer::models`, `ninfer::artifact`, `ninfer::test` (`src/product/logging/logging.h`, `src/ops/linear/q4/q4_a16_gemv.cuh`, `tests/ops/op_tester.h`).
- File-local helpers live in an anonymous `namespace { ... }` and close with a `// namespace` comment (e.g. `tests/test_device.cpp`, `src/core/cyclic_kv_cache.cpp`). Namespaces close with `} // namespace ninfer` style.

**Macros:**
- `UPPER_SNAKE` with a type/function name; the only sanctioned error-check macro is `CUDA_CHECK(expr)` in `src/core/device.h:15` wrapping `ninfer::cuda_check`. CMake test lists use `NINFER_*` prefixed names (`NINFER_CPU_TESTS` in `tests/cmake/TestLabels.cmake`).

**Python:**
- Modules and packages `snake_case` (`tools/artifact/`, `tools/convert/official_recipes.py`); classes `PascalCase` (`ArmClient`, `CliTest`); functions and variables `snake_case` (`encode_direct`, `decode_nvfp4_words`, `test_mqfp4_*`).
- Private helpers prefixed `_` (`_format`, `_shape`, `_payload_length` in `tools/artifact/layouts.py`, `tools/artifact/codecs/_tensor_bytes.py`).
- Test functions are descriptive sentences: `test_direct_layout_preserves_exact_little_endian_words`, `test_an_up_to_date_artifact_gets_the_draft_shortlist` (`tests/artifact/test_codecs.py`, `tests/artifact/test_update_mtp.py`).

## Code Style

**C++/CUDA formatting (`.clang-format`):**
- 4-space indent, `ColumnLimit: 100`, `PointerAlignment: Left`, `ReferenceAlignment: Left`.
- `AllowShortIfStatementsOnASingleLine`, `AllowShortLoopsOnASingleLine`, `AllowShortBlocksOnASingleLine`, `AllowShortFunctionsOnASingleLine`, `AllowShortEnumsOnASingleLine` are all true — so `if (!cond) { return; }` and `if (x) return y;` are accepted and common (see `src/core/cyclic_kv_cache.cpp`, `tests/test_device.cpp`).
- `AlignConsecutiveAssignments: true` and `AlignConsecutiveMacros: true` — intentionally aligns `=` across consecutive assignments (visible in `src/core/cyclic_kv_cache.cpp`, `tests/test_device.cpp`).
- `IncludeBlocks: Regroup` with `SortIncludes: Never` — include order is authored deliberately; do not rely on clang-format to sort includes.
- `IndentPPDirectives: AfterHash`, `SeparateDefinitionBlocks: Always`, `MaxEmptyLinesToKeep: 3`, `AccessModifierOffset: -4`, `EmptyLineAfterAccessModifier: Never`.
- Preprocessor `#pragma once` is used in every header (`src/core/tensor.h`, `tests/ops/op_tester.h`, `tests/artifact/fixture.h`).

**Include ordering (observed and enforced by review):**
1. Own header / primary project header quoted: `#include "core/cyclic_kv_cache.h"` then other project headers `#include "core/device.h"` (example `src/core/cyclic_kv_cache.cpp`; `tests/ops/test_rmsnorm.cpp` puts project headers first).
2. Standard library headers in angle brackets, alphabetized: `<array>`, `<limits>`, `<stdexcept>`, `<string>`.
3. Third-party headers in angle brackets: `<spdlog/logger.h>`, `<nlohmann/json.hpp>`, `<cuda_runtime.h>`.

**Python formatting (`ruff.toml`):**
- `ruff format`, line length 120; lint selects `F`, `E4`, `E7`, `E9`; ignores `E731` and `E741`; `third_party` excluded.
- Every module starts with a module docstring and `from __future__ import annotations` (`tools/artifact/codecs/direct.py`, `tools/check_ratchets.py`).
- Full type annotations with PEP 604 unions and builtin generics: `int | None`, `list[...]`, `Sequence[int]`, `-> None` (`tools/artifact/file_io.py`, `tools/artifact/codecs/direct.py`).
- CLI scripts begin with `#!/usr/bin/env python3` and an `argparse`-based `main`/usage docstring (`tools/check_ratchets.py`, `tools/check_docs.py`, `tools/bench/make_bench_corpus.py`).
- `Path` is used for filesystem paths (`tools/check_docs.py`, `tests/text/test_chat_templates.py`).
- `ruff format` handles formatting only; do not add reordering assumptions.

**Spelling (`_typos.toml`):**
- `typos` checks code, comments, and docs; corpora/fixtures/i18n are excluded. Kernel/test identifiers (`rin`, `dout`, `tpos`, `thr`, `alog`, `ot`, `thi`, `thw`, etc.) are listed under `[default.extend-words]`; identifiers like `cudaMemcpy3DParms`, `countr_zero` under `extend-identifiers`.
- Multilingual prompt blocks are wrapped between `# typos: off` and `# typos: on`.

## Error Handling

**C++ strategy:** exceptions with the most specific standard exception type; no error-code returns for invalid arguments/state in `src/`.

- `std::invalid_argument` — invalid caller input, geometry, configuration, out-of-domain parameters (most common; e.g. `src/core/cyclic_kv_cache.cpp:19`, `src/core/dtype.cpp`, `src/product/logging/logging.cpp`).
- `std::logic_error` — broken internal invariants, inconsistent layout/state reached at runtime (`src/core/cyclic_kv_cache.cpp:25`, `src/core/decode_graph.cpp:109`).
- `std::out_of_range` — indexed layer/slot/range access (`src/core/cyclic_kv_cache.cpp:115`).
- `std::overflow_error` / `std::length_error` — size arithmetic overflow and length limits (`grep` shows ~149 `overflow_error` uses under `src/`).
- `std::runtime_error` — external failures (CUDA runtime, file I/O, artifact loading; e.g. `src/core/decode_graph.cpp:147`).
- `std::bad_alloc` — allocation failure paths.
- Messages are plain, specific sentences ("Cyclic KV padded capacity is out of range", "invalid DType"); they describe the violated condition, not history.

**CUDA error checks:**
- Production code uses `CUDA_CHECK(...)` from `src/core/device.h` (`ninfer::cuda_check`), throwing `std::runtime_error` with the operation and `cudaGetErrorString` detail.
- Tests use `cuda_check`, `cuda_check_last_launch`, `cuda_synchronize(stream)` from `tests/ops/op_tester.h`.

**Apps / CLI:**
- `main()` wraps execution in `try { ... } catch (const std::exception& error) { logger->error("{}", ...); return 1; }` and returns 0 on success (`apps/cli/main.cpp` tail; same shape in `apps/serve/main.cpp`, `apps/perplexity/main.cpp`).
- Exit code 77 in tests means "skipped" (see `TESTING.md`).

**Validation guards:** `[[nodiscard]]` marks query/validation results throughout `src/core/*.h` (289 occurrences in `src/core` headers alone) so ignored results are visible.

**Python strategy:** raise `ValueError` for invalid values/domain, `TypeError` for wrong dtype/type, and tests assert them with `pytest.raises(TypeError)` / `pytest.raises(ValueError)` (`tools/artifact/codecs/direct.py`, `tests/artifact/test_codecs.py`). No silent coercion of dtypes — e.g. `encode_direct` rejects implicit dtype conversion.

## Logging

- Runtime logging uses spdlog through the project-owned wrapper in `src/product/logging/logging.h` (`ninfer::product::LoggingRuntime`, `LogLevel`, `LogPresentation`) and the serving `OperationalLog` (`src/serve/operational_log.h/.cpp`). Producers receive an explicit `std::shared_ptr<spdlog::logger>` rather than mutating spdlog's global logger (`src/serve/http_server.cpp:318`).
- Log levels are structured (`logger_->info`, `logger_->warn`, `logger_->debug`, `logger_->error`) and messages use `{}` formatting (`src/serve/operational_log.cpp`).
- Direct `std::cerr`/`fprintf(stderr, ...)` in `src/`/`apps/` is being phased out and ratcheted; see `tools/check_ratchets.py` rule `stderr` and `tools/ratchets/stderr.allow`. New production code must go through the logger with a level. CLI presentation in `apps/cli/main.cpp` is an existing exception recorded in the allow list.
- Test executables print diagnostics to `std::cerr` and pass/fail summaries to `std::cout` (e.g. `tests/test_byte_size.cpp`).

## Comments

- **Comments describe the code as it is.** No dates, versions, measurement IDs, `T123` tags, or history ("this fork", "upstream", "Our file"). This is enforced by the `comment_state` ratchet rule in `tools/check_ratchets.py` and its allow list `tools/ratchets/comment_state.allow`.
- Comments explain rationale and constraints, not restatements: e.g. "BF16 RNE alone can incur almost 2^-8 relative error; the gross bound must contain that storage error as well as FP32 reduction/rsqrt error." (`tests/ops/test_rmsnorm.cpp`).
- Header comments document contract/usage when a file is a reusable test/tooling building block (e.g. the header block of `tests/ops/op_tester.h`, `tools/check_ratchets.py` module docstring).
- Dead code is removed outright; no commented-out blocks or transition branches.

## Function and Module Design

**C++:**
- Small, single-purpose helpers in anonymous namespaces; functions return early on error/invalid (`src/core/cyclic_kv_cache.cpp`, `tests/test_tensor.cpp`).
- RAII ownership types are non-copyable and non-movable where they represent unique lifetime: `LoggingRuntime` and `TerminalProgress` delete copy/move (`src/product/logging/logging.h`); `Engine`/`PreparedPrompt` are move-only and verified by `static_assert` in `tests/test_public_api.cpp`.
- Pimpl is used for heavy implementation hiding: `struct Impl; std::unique_ptr<Impl> impl_;` (`src/product/logging/logging.h`).
- Public API headers live in `include/ninfer/` and must stand alone with no internal include roots — verified by `tests/test_public_api.cpp` and its target in `tests/cmake/CoreTests.cmake` (no `src/`, CUDA, or kernel include roots).
- Ownership boundaries are explicit: Core = storage/transfers, Artifact = framing/materialization, Ops = closed math/state transitions, Models = fixed mathematics + config + binding + composition, Runtime = execution contracts/publication, Product/Serve = input + protocol. See `AGENTS.md` and `docs/maintainer/engine-architecture.md`.
- Prefer explicit implementations over generic graphs/base classes/plugin discovery/self-registration/string-driven dispatch (`AGENTS.md`). Model families are reached only through `src/models/families.cpp` (ratchet `family_include`).
- No translation unit includes another translation unit (`.cpp`/`.cu`/`.inc`): shared code goes in headers (ratchet `source_include`, allow list `tools/ratchets/source_include.allow`).
- No new `getenv` for behavior selection — behavior is chosen by documented flags; validation hooks are the exception and must be documented in `docs/capy-flash/diagnostics.md` (ratchet `getenv`, and `tools/check_docs.py`).
- "One fast path": a new kernel/route/option enters only with a measured win and replaces what it beats; no retained losing variants (`CONTRIBUTING.md`).
- Header/source split: declarations in `.h` under the matching `src/<subsystem>/`, implementations in `.cpp`/`.cu`; CMake targets per subsystem (`src/<subsystem>/CMakeLists.txt`).

**Python:**
- Modules are thin, typed, and deterministic; encoding/decoding functions perform explicit validation and raise `ValueError`/`TypeError`.
- Offline conversion/artifact logic lives in importable packages (`tools/artifact/`, `tools/convert/`), tests import them via `tools.artifact...` (e.g. `tests/artifact/test_codecs.py` imports `tools.artifact.codecs.direct`).
- Reference/tooling scripts keep `argparse` CLIs and reusable functions separate; test helpers and fixtures are separate modules (`tests/convert/glimmer_fixture.py`, `tests/convert/qwen4_exp_fixture.py`).

## Documentation Consistency

- `tools/check_docs.py` enforces: every `--flag` parsed in `src/serve/serve_options.cpp` appears in the option tables of `docs/serving.md`/`docs/serving/*.md`; every `NINFER_*` read via `getenv()` under `src/` appears in `docs/capy-flash/diagnostics.md` or the serving guide; every recipe key in `tools/convert/official_recipes.py` appears in `docs/weight-conversion.md`.
- The docs map is `docs/README.md`; architecture/op rules are in `docs/maintainer/engine-architecture.md` and `docs/maintainer/op-development.md`.

## Ratchets

`tools/check_ratchets.py` keeps per-file counts of phased-out patterns in `tools/ratchets/<rule>.allow`:
- `getenv` — behavior selected by flags, not environment.
- `source_include` — no `.cpp`/`.cu`/`.inc` includes.
- `comment_state` — comments describe current code only.
- `stderr` — messages go through the logger with a level.
- `family_include` — model families reached through `src/models/families.cpp`.

Counts may only go down; a change that removes occurrences updates the `.allow` list (or fails the `ratchets` pre-commit hook). `--update` rewrites the lists from the tree.

---

*Convention analysis: 2026-12-25*
