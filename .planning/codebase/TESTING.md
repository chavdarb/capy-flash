---
last_mapped_commit: ea332f8443e0bf64430860b51492d29686ccd9ab
last_mapped_at: 2026-12-25
---
# Testing Patterns

**Analysis Date:** 2026-12-25

## Test Framework

**C++ / CUDA:**
- CTest-driven executable test programs. There is **no third-party unit-test framework** (no GoogleTest/Catch2); each test is a plain `int main()` binary returning 0 on pass and nonzero on failure (e.g. `tests/test_byte_size.cpp`, `tests/test_tensor.cpp`, `tests/test_device.cpp`).
- Assertions are local helper functions that print to `std::cerr` and bump a `failures` counter (`fail`, `expect_invalid`, `expect_i64`, `expect_size`, `check_shape`, `check_strides` in `tests/test_tensor.cpp`; `fail`, `check_context`, `expect_throws_device` in `tests/test_device.cpp`; `check` lambda in `tests/test_byte_size.cpp`).
- Op tests use the shared harness `tests/ops/op_tester.h` (`cuda_check`, `cuda_check_last_launch`, `cuda_synchronize`, `DeviceBuffer`, `GuardedDeviceBuffer`, `make_input`, `fill_uniform`, `round_to_bf16`, `verify_exact`, `verify_pointwise`, `verify_reduction`) and comparison mechanics in `tests/ops/op_check.h` (`PointwiseCriterion`, `ReductionCriterion`, `compute_pointwise_stats`, `pointwise_passes`). Contract-level details are in `tests/README.md` and `docs/maintainer/op-development.md`.
- Some tests are compiled with `-fno-fast-math -ffp-contract=off` on GNU/Clang via `ninfer_op_oracle_options()` (`tests/cmake/NinferTests.cmake`) so the CPU/FP64 oracle evaluates without contraction or fast-math.
- C++ test source naming: `tests/test_<subject>.cpp` at the root, `tests/<area>/test_<subject>.cpp` in subdirectories (`tests/ops/test_rmsnorm.cpp`, `tests/models/qwen3_5/test_loading.cpp`, `tests/artifact/test_materialization.cpp`). Executable/CTest target name is `ninfer_<subject>_test`.

**Python:**
- **pytest** for artifact and conversion tests: `tests/artifact/` and `tests/convert/` (`python3 -m pytest tests/artifact tests/convert`). Uses `@pytest.mark.parametrize`, `pytest.raises`, `tmp_path`, and one explicit fixture (`@pytest.fixture` in `tests/convert/test_resources.py`). Test data helpers are plain modules named `*_fixture.py` (`tests/convert/glimmer_fixture.py`, `tests/convert/qwen4_exp_fixture.py`, `tests/convert/inkling2_vision_fixture.py`).
- **unittest** for agentic-measurement/long-context/chat-template/JSON-schema/regex-choice tests: `python3.11 -m unittest discover -s tests -p test_agentic_measurement.py` (and `test_long_context.py`), and `tests/text/test_*.py` with `unittest.TestCase` (`tests/test_agentic_measurement.py`, `tests/text/test_chat_templates.py`).
- **eval** has its own venv/unittest entry point: `PYTHONPATH=eval eval/.venv/bin/python -m unittest discover -s tests/../eval/tests -p 'test_*.py'` (documented as `python3 -m unittest discover -s eval/tests -p 'test_*.py'` in `tests/README.md`).

**Run Commands:**
```bash
# Configure + build + run all C++/CUDA/registered tests
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON \
  -DPython3_EXECUTABLE="$(command -v python3)"
cmake --build build -j
ctest --test-dir build --output-on-failure

# Preset route (products + tests + benchmarks)
cmake --preset dev
cmake --build build -j
ctest --preset dev

# CPU-only tests (no CUDA device)
ctest --test-dir build -L cpu

# Single target
cmake --build build --parallel --target ninfer_sampling_test
ctest --test-dir build -R ninfer_sampling_test --output-on-failure

# Python suites
python3 -m pytest tests/artifact tests/convert
python3.11 -m unittest discover -s tests -p test_agentic_measurement.py
python3.11 -m unittest discover -s tests -p test_long_context.py
```

## Test File Organization

**Location:**
- C++ tests are separate from `src/`, grouped by observable risk, not by mirroring source files (`tests/README.md`): `tests/artifact/`, `tests/convert/`, `tests/models/<family>/`, `tests/ops/`, plus root C++ tests for core/runtime/product behavior.
- Manifests are included from `tests/CMakeLists.txt`: `cmake/CoreTests.cmake`, `cmake/RuntimeTests.cmake`, `cmake/ConstraintTests.cmake`, `cmake/ProductTests.cmake`, `cmake/BenchSupportTests.cmake`, `artifact/tests.cmake`, `models/*/tests.cmake`, `ops/tests.cmake`, then `cmake/TestLabels.cmake`.
- Test support headers/fixtures live alongside the suite: `tests/ops/quantized_weight.h`, `tests/ops/op_tester.h`, `tests/ops/op_check.h`, `tests/artifact/fixture.h`, `tests/models/qwen3_5/frontend_fixture.h`, `tests/models/glimmer/expected_placement.h`, JSON fixtures under `tests/models/...` and `tests/fixtures/serve/`.
- Python test files are `tests/artifact/test_*.py`, `tests/convert/test_*.py`, `tests/text/test_*.py`, `eval/tests/test_*.py`.

**Registration:**
- Tests are declared with `ninfer_add_test(name SOURCES ... [LIBRARIES ...] [ARGS ...] [WRAP ...] [NEEDS_SOURCE_DIR])` from `tests/cmake/NinferTests.cmake`; Op tests with `ninfer_add_op_test(...)` which additionally sets `SKIP_RETURN_CODE 77` and the oracle compile flags.
- `WRAP` adds `LINKER:--wrap=<symbol>` for link-time fault injection (`tests/artifact/tests.cmake`, `tests/cmake/ProductTests.cmake`); test-local replacement functions are named `__wrap_<symbol>`. `WRAP` tests link libraries statically.
- `NEEDS_SOURCE_DIR` defines `NINFER_SOURCE_DIR` and `NINFER_PYTHON_EXECUTABLE` (from CMake `Python3_EXECUTABLE`) for C++ tests that invoke `tools/` Python scripts.
- Tests include `${PROJECT_SOURCE_DIR}/tests` plus internal includes via `ninfer_internal_includes` (`tests/cmake/NinferTests.cmake`).

**CTest labels:**
- Every test gets exactly one label: `cpu` for GPU-free tests, `gpu` for the rest. The CPU list is `NINFER_CPU_TESTS` in `tests/cmake/TestLabels.cmake`; tests not listed default to `gpu`. Any new test that needs no GPU must be added to `NINFER_CPU_TESTS` (`CONTRIBUTING.md`: "add a new test that needs no GPU to the `cpu` label list"). Verify with `CUDA_VISIBLE_DEVICES= ctest --test-dir build -L cpu`.

## Test Structure

**C++ single-test program pattern:**
```cpp
#include "core/tensor.h"
...
namespace {
int fail(const char* message) {
    std::cerr << message << '\n';
    return 1;
}
} // namespace

int main() {
    int failures = 0;
    // ...
    failures += check_shape(t, {2, 3, 4, 1}, "t");
    return failures ? 1 : 0;
}
```
(actual pattern from `tests/test_tensor.cpp` and `tests/test_device.cpp`)

**Op test pattern:**
```cpp
// Harness flow from tests/ops/op_tester.h header comment:
std::vector<float> x(n); fill_uniform(x, seed, -8.f, 8.f);
round_to_bf16(x);                    // what the kernel will read
std::vector<double> ref(n);          // double-precision oracle from x
GuardedDeviceBuffer dout(n * sizeof(std::uint16_t));
dout.fill(0xff);
// ... launch kernel on device input -> dout ...
failures += verify_pointwise("op n=...", from_device_bf16(dout, n), ref, op_criterion());
```
Concrete criteria are defined per semantic Op suite in the test file (e.g. `rmsnorm_bf16_criterion()` in `tests/ops/test_rmsnorm.cpp`) using `ReductionCriterion`/`PointwiseCriterion`; `tests/ops/op_check.h` deliberately defines **no cross-Op tolerance presets**. `GuardedDeviceBuffer` fills surrounding guard bytes with `0xff` to catch overruns. Inputs are seeded deterministically (`fill_uniform(..., seed, ...)`) and rounded to BF16 before computing the oracle so the oracle consumes exactly the represented values. Graph-replay variants re-launch inside a `DecodeGraphDefinition`/`DecodeGraphExecutable` (`tests/ops/test_rmsnorm.cpp`).

**Skip convention:**
- GPU tests return `77` when prerequisites are absent (`SKIP_RETURN_CODE 77` via `ninfer_add_op_test` or explicit `set_tests_properties(... SKIP_RETURN_CODE 77)`), after printing a `SKIP: ...` reason. Triggers: no CUDA device/driver (`cuda_unavailable()` in `tests/ops/op_tester.h`; `tests/test_device.cpp:70`), fewer than two devices for tp2 tests, missing model artifact environment variable, or board total memory below planned load (`tests/README.md`). Example: `tests/test_device.cpp` prints `SKIP: no usable CUDA device` and returns 77.
- `tests/ops/op_tester.h` centralizes `cuda_unavailable()` and `cuda_check()`; test-local `fail(...)` returns 1.

**Tests that need real artifacts / GPUs:**
- Opt-in real-model tests read explicit paths from environment/CMake variables; they skip (with a printed reason) when unset (`tests/README.md`):
  - `NINFER_TEST_ARTIFACT` (Qwen3.8-27B-generation artifacts; `ninfer_qwen3_5_prefix_real_test`, `score_real`, tp2 engine tests)
  - `NINFER_TEST_QWEN4_ARTIFACT`, `NINFER_TEST_QWEN4_VISION_ARTIFACT` (Qwen3.8-Flash-Next synthetic artifacts from `tools/capy_flash/make_test_artifact.sh`)
  - CMake cache paths `NINFER_TEST_INKLING2_SYNTH_ARTIFACT`, `NINFER_TEST_INKLING2_ARTIFACT`
- Focused test-only environment hooks (documented in `tests/README.md`): `NINFER_OP_REPORT_STATS=1` (emits `OP_ERROR_STATS` records for every comparison), `NINFER_PREFIX_REAL_SCENARIO`, `NINFER_TEST_KV_DTYPE`, `NINFER_TEST_SPECULATIVE`, `NINFER_TEST_BATCH`, `NINFER_TEST_DRAFT_TOKENS`; validation-hook variables must be listed in `docs/capy-flash/diagnostics.md` and pass `tools/check_docs.py`.
- Tests that load artifacts or can hold more than 1 GiB on a board hold the CTest `RESOURCE_LOCK ninfer_gpu_memory` so `ctest -j` serializes them (`tests/CMakeLists.txt`); `ninfer_expert_cache_determinism_test` also sets `RUN_SERIAL TRUE`.
- Serving contract/thinking-preservation checks are manual smoke tools, not CTest: `python3 -m tools.smoke.serve_contract ...` and `python3 tools/smoke/serve_thinking_preservation.py ...` (`tests/README.md`).

**Python test structure:**
- pytest tests import production modules directly (`from tools.artifact.codecs.direct import encode_direct, decode_direct`), parametrize over formats/shapes/words, assert exact bytes (`struct.pack`, `torch.equal`) or `pytest.raises` errors (`tests/artifact/test_codecs.py`).
- Converter fixtures are modules producing synthetic inputs in `tmp_path` or fixtures (`tests/convert/glimmer_fixture.py`, `tests/convert/qwen4_exp_fixture.py`).
- unittest tests use `unittest.TestCase` and `unittest.mock.patch` to isolate network/time (`tests/test_agentic_measurement.py` patches `runner.http.client.HTTPConnection` and `time.perf_counter_ns`).
- C++/Python interop: `tests/text/test_chat_templates.py` reads fixture templates and invokes the built C++ test binary `build/tests/ninfer_jinja_test` via `subprocess`, referencing `ROOT = Path(__file__).resolve().parents[2]`. C++ tests whose `NEEDS_SOURCE_DIR` is set locate Python via `NINFER_PYTHON_EXECUTABLE` and the tree via `NINFER_SOURCE_DIR`.

## Fixtures and Factories

**C++ fixtures:**
- `tests/artifact/fixture.h` — independent byte-level artifact fixture (`struct Fixture`, `require`, `rejects<Error>`, `put_word`), writes files under a temp directory; also `tests/artifact/writer_interop.py` for writer interoperability.
- `tests/models/qwen3_5/frontend_fixture.h`, `tests/models/glimmer/vision_fixture.h`, `tests/models/glimmer/expected_placement.h`, `tests/models/qwen3_5/single_device_fit.h`, `tests/models/qwen3_5/speculative_page_boundary.h` — family frontend/placement/page-boundary fixtures.
- `tests/ops/quantized_weight.h` — common packed-weight fixture for Q4/Q5/Q6/Q8, FP8, NVFP4 Op tests: deterministic payload generation, device `Weight` views, row views, and independent logical weight decoding. Each linear format exposes a `make_<fmt>_<group>_<scale>_weight(n, k, seed)` factory (`tests/ops/linear/linear_test_common.h`).
- `tests/ops/host_moe_fixture.h`, `tests/ops/direct_bf16_weight.h`, `tests/ops/split_test_support.h`, `tests/ops/metadata_timing.cuh` — MoE/distributed/metadata fixtures.
- JSON fixtures: `tests/fixtures/serve/qwen3_6_thinking_preservation.json`, `tests/models/glimmer/frontend_fixture.json`, `tests/models/inkling2/engine_greedy_fixture.json`, etc.

**Python fixtures:**
- `tests/convert/*_fixture.py` modules build synthetic checkpoints/artifacts for conversion tests; pytest `tmp_path` for file outputs (`tests/convert/test_recipe.py`).
- Small inline data tables and `pytest.param`/`pytest.mark.parametrize` cases in artifact codec tests (`tests/artifact/test_codecs.py`, `test_mxfp4_format.py`).

## Mocking

**Framework:** `unittest.mock.patch` in Python unittest suites (`tests/test_agentic_measurement.py`); no mocking framework for C++. C++ replaces behavior via:
- `--wrap=<symbol>` link-time wrappers (`WRAP` in `ninfer_add_test`), with `__wrap_<symbol>` implementations in the test source — used for CUDA allocation/sync faults and peer-mailbox faults (`tests/artifact/tests.cmake`, `tests/cmake/ProductTests.cmake`, `tests/cmake/CoreTests.cmake`).
- Deterministic synthetic inputs and explicit fake/fixture structs rather than object mocks (e.g. `tests/models/qwen3_5/test_loading.cpp` builds an in-memory artifact fixture; `tests/test_device.cpp` inspects CUDA flags directly).

**What to mock:** external I/O, CUDA failure paths, network/time in pure-Python tool tests, and artifact materialization syscalls.
**What not to mock:** numerical Ops/device kernels, artifact framing/codecs, and model frontend/config logic — those are exercised directly against independent oracles/exact expected bytes.

## Coverage

**Requirements:** No coverage tool, target, or threshold is configured (no gcov/llvm-cov targets, no coverage config in `CMakeLists.txt` or `tests/`). Verification is behavioral and evidence-based:

- Tests should protect one current risk: exact artifact bytes/geometry/binding/transform; a numerical Op contract against an independent oracle; model frontend/program frontier/prefix/MTP/multimodal behavior; commit/stop/cancel consistency; public benchmark or OpenAI/Anthropic observable behavior; a reproduced supported bug (`tests/README.md`).
- Not allowed in the permanent suite: performance-only assertions (belong in `bench/`), source scans, implementation-shape assertions, trivial getters/config checks, retired command surfaces, broad additions without concrete regression risk (`tests/README.md`).
- Numerical changes: qualify production routes directly against a naive FP32/FP64 oracle (or exact oracle for exact transforms/codecs); packed inputs are decoded independently with stored scales (`AGENTS.md`, `docs/maintainer/op-development.md`).
- Token-affecting changes additionally require a model-level quality check (`AGENTS.md`): bit-identical (proved by exact value comparison) needs no model check; same precision/different bits needs the light check (first 330 GSM8K and 252 MMLU-Pro questions, paired per question, McNemar); lower precision needs the full check (1,319 GSM8K, 1,008 MMLU-Pro) and must be opt-in/off by default with documented loss. Kernel changes also cite a parity check, microbenchmark, end-to-end run, and greedy gate (`tools/tp2/gate.sh`) where applicable (`CONTRIBUTING.md`).

**View Coverage:** Not applicable — no coverage command configured. Use focused CTest runs (`ctest -R <regex>`) and `NINFER_OP_REPORT_STATS=1 ctest -V -R ...` for per-case numerical error statistics.

## Test Types

**Unit tests:**
- Core/runtime/product C++ tests (`tests/test_*.cpp`, `tests/test_*.cu`): pure host tests for parsers, tensor views, arena, planner policy, protocols, logging, benchmark reports; GPU tests for arenas/caches/graphs.
- Model family tests (`tests/models/<family>/test_*.cpp`): config parsing, shard maps, frontend/contract, KV state, decode graph, placement, rotary/vision layout; run without a real artifact where possible (many are in `NINFER_CPU_TESTS`).
- Python unit tests (`tests/artifact`, `tests/convert`, `tests/text`, `eval/tests`): codecs, container framing, recipes, conversion methods, schemas, config/report logic.

**Op qualification tests (`tests/ops/`):**
- Semantic Op suites with independent naive CPU/FP64 or exact oracles over real shapes and route boundaries; separate Linear suites (`tests/ops/linear/`, `linear_add/`, `linear_pair/`, `linear_swiglu/`) select one centrally defined tolerance per activation compute path; common implementations compile once into a support library (`ninfer_op_oracle_options` applies to both library and executable).
- Tests call public `linear()` and do not assert private selectors/launchers/schedules/kernels (`tests/README.md`).

**Integration tests:**
- Real Engine tests loading artifacts through `NINFER_TEST_*` paths (opt-in, skip without artifacts/GPUs), tp2 two-device tests (skip with `<2` devices), DFlash2/MTP/Vision/prefix/causal-scoring suites, serving failure/recovery tests (`tests/cmake/RuntimeTests.cmake`, `tests/cmake/ProductTests.cmake`, `tests/models/qwen3_5/tests.cmake`).
- Serving contract and thinking-preservation smoke tools (`tools/smoke/serve_contract.py`, `tools/smoke/serve_thinking_preservation.py`) run manually against a live server; `tools/streaming_http` and `tools/smoke` provide client probes.

**E2E tests:** No separate E2E framework; end-to-end behavior is covered by opt-in real-Engine CTest executables and the manual serving smoke tools.

## Common Patterns

**GPU availability / skip (C++):**
```cpp
const cudaError_t err = cudaGetDeviceCount(&count);
if (cuda_unavailable(err)) {
    std::cout << "SKIP: no usable CUDA device\n";
    return 77;
}
```
(pattern from `tests/test_device.cpp` and `tests/ops/op_tester.h`)

**Exact vs numerical verdicts (Op tests):**
- Exact bytes/transforms: compare against exact expected output (`verify_exact`).
- Floating-point: `PointwiseCriterion{absolute, relative}` with `verify_pointwise` or `ReductionCriterion{relative_l2, gross_absolute, gross_relative_to_max_reference}` with `verify_reduction`; each suite owns its named criterion (`tests/ops/op_check.h`, `tests/ops/test_rmsnorm.cpp`).
- Uniform reporting: `NINFER_OP_REPORT_STATS=1` makes each comparison emit one `OP_ERROR_STATS` record (case label, actual error, limit, error/limit ratio); passing tests stay quiet otherwise (`tests/README.md`).

**Python error testing and isolation:**
```python
with pytest.raises(TypeError):
    encode_direct(tensor.float(), format_name)
```
(from `tests/artifact/test_codecs.py`)

```python
with patch.object(runner.http.client, "HTTPConnection", Connection), \
     patch.object(runner.time, "perf_counter_ns", side_effect=lambda: clock[0]):
    return client.post([], [], 128, 42)
```
(from `tests/test_agentic_measurement.py`)

**Writing new tests (where to add):**
- C++ core/runtime/product test: add `tests/test_<subject>.cpp`, register with `ninfer_add_test` in the matching `tests/cmake/*Tests.cmake`, add `SKIP_RETURN_CODE 77` if GPU-dependent, add to `NINFER_CPU_TESTS` in `tests/cmake/TestLabels.cmake` if GPU-free, add to `ninfer_gpu_memory` lock if it loads an artifact or uses >1 GiB on a board.
- Op test: add `tests/ops/test_<op>.cpp` (or under `tests/ops/linear*/`) and register in `tests/ops/tests.cmake` via `ninfer_add_op_test` (or the Linear/format list) using `tests/ops/op_tester.h` and `tests/ops/quantized_weight.h`.
- Model test: add under `tests/models/<family>/` and register in that family's `tests.cmake`; keep CPU-only cases in `NINFER_CPU_TESTS`, real-artifact Engine tests gated on `NINFER_TEST_*` vars with skip.
- Python test: add `test_<subject>.py` under `tests/artifact/`, `tests/convert/`, `tests/convert/quantization/`, or `tests/text/`; use pytest for artifact/convert, unittest otherwise; fixtures named `<name>_fixture.py`.
- Do not add a test that only mirrors implementation structure, scans source, or checks getters (`tests/README.md`); performance claims belong in `bench/` with `bench/README.md` rules.
- Update docs when behavior/contracts change; pre-commit runs `tools/check_docs.py` and `tools/check_ratchets.py`.

---

*Testing analysis: 2026-12-25*
