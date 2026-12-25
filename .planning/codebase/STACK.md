---
last_mapped_commit: ea332f8443e0bf64430860b51492d29686ccd9ab
last_mapped_at: 2026-12-25
---
# Technology Stack

**Analysis Date:** 2026-12-25

## Languages

**Primary:**
- C++20 - Inference engine, CLI, HTTP server, perplexity evaluator, tests, benchmarks (`src/`, `apps/`, `tests/`, `bench/`, `include/ninfer/`)
- CUDA C++20 (`sm_120a` only) - GPU kernels, model execution, tensor-parallel paths (`src/ops/**/*.cu`, `src/models/**/*.cu`, `src/core/**/*.cu`)

**Secondary:**
- C (C17 under MSVC) - Vendored `ggml-iq` reference/oracle (`third_party/ggml-iq/ggml-iq.c`), `utf8proc` (`third_party/utf8proc/utf8proc.c`)
- Python 3.11+ - Weight conversion (`tools/convert/`, `tools/artifact/`), validation/reference tools (`tools/ref_q4/`, `tools/ref_gl/`, `tools/ref_ink/`, `tools/ref_m5/`), evaluation coordinator (`eval/ninfer_eval/`), maintainer scripts (`tools/`)
- Python 3.9+ (standard library only) - Local desktop app (`app/capy_app/`)
- JavaScript (ES modules, no build step) - Desktop app web UI (`app/web/*.js`)
- Bash - Installer (`install.sh`), release launchers (`tools/release/serve-*.sh`, `tools/release/capy-serve-inkling2-mini.sh`), packaging (`tools/release/package.sh`), benchmark/smoke scripts
- Jinja - Chat templates embedded in artifacts and `tools/chat_templates/` (rendered by vendored `llama-jinja`)

## Runtime

**Environment:**
- Linux x86_64 (tested on Ubuntu); Windows via WSL2/Docker, community native Windows port not in releases
- NVIDIA driver R580 or newer (CUDA 13.1 driver support); release binaries need no CUDA toolkit
- NVIDIA `sm_120` GPU(s) with 16 GB (RTX 5060 Ti 16 GB / 5070 Ti / 5080 / 5090); `--tp 2` without P2P for two-GPU models
- Host CPU: AVX-512 (F/BW/VL/VNNI or BF16) or AVX2 + FMA (+ F16C) for models with CPU-computed routed experts (Flash-Next, NemoChonk Nano)
- Python 3.11 maintained for tests/tools/eval; Python 3.9+ for `app/`; CMake finds Python 3 when tests are enabled

**Package Manager:**
- C++/CUDA: no package manager; CMake discovers system CUDA, Threads, PkgConfig, FFmpeg; vendored `third_party/` headers/sources; no configure-time downloads (`cmake/Dependencies.cmake`)
- Python eval: pip with pinned `eval/requirements.txt`
- Python convert/tools: pip environment with PyTorch/NumPy and related packages; no lockfile
- Web/app: no package manager, no `package.json`, no `node_modules`
- Lockfile: none (Python eval pins exact versions in `eval/requirements.txt`)

## Frameworks

**Core:**
- CMake 3.28+ with Ninja presets (`CMakeLists.txt`, `CMakePresets.json`; presets `release`, `dev`)
- CUDA toolkit 13.1 (validated), fixed `CMAKE_CUDA_ARCHITECTURES=120a`
- `cpp-httplib` 0.54.1 (`third_party/cpp-httplib/httplib.h`) - HTTP server, SSE transport
- `nlohmann/json` 3.12.0 (`third_party/nlohmann/json.hpp`) - JSON parsing/serialization
- `spdlog` 1.17.0 (`third_party/spdlog/`) - operational logging (product support only)
- `llama-jinja` fork of llama.cpp `common/jinja` (`third_party/llama-jinja/`) - chat-template rendering
- `xgrammar` fork (`third_party/xgrammar/`) - constrained decoding / structured-output grammar engine
- `utf8proc` 2.11.3 (`third_party/utf8proc/`) - Unicode NFC/normalization (`src/text/unicode.cpp`)
- `ggml-iq` (`third_party/ggml-iq/`) - GGUF i-quant block formats reference/quantizer oracle (GSQ-RCO expert banks)
- FFmpeg (libavformat, libavcodec, libavutil, libswscale) - image/video decoding (`src/media/decode/decode.cpp`); required at configure even with apps disabled
- libcurl >= 7.85 - remote media URL acquisition (`src/product/media_acquire/acquire.cpp`); product support only

**Testing:**
- CTest - C++ test executables registered via `tests/CMakeLists.txt` and `tests/**/*.cmake`; labels `cpu`/`gpu`; custom test support (`tests/ops/op_tester.h`, `tests/ops/op_check.h`)
- Python `unittest` - `app/tests/`, `eval/tests/`, `tests/test_agentic_measurement.py`, `tests/test_long_context.py`
- `pytest` - `tests/artifact`, `tests/convert` (per `tests/README.md`)
- Python Jinja2 - chat-template reference test dependency
- CUDA runtime (`CUDA::cudart`) and NVML at run time (dlopen `libnvidia-ml.so.1`) exercised in tests

**Build/Dev:**
- `pre-commit` hooks (`.pre-commit-config.yaml`): ruff v0.14.0 (`ruff-check`, `ruff-format`, configured by `ruff.toml`), clang-format v21.1.2 (`.clang-format`), typos v1.51.1 (`_typos.toml`), local `python3 -B tools/check_ratchets.py`, local `python3 -B tools/check_docs.py .`
- `.clangd` for clangd tooling; `CMAKE_EXPORT_COMPILE_COMMANDS ON`
- GitHub Actions lint workflow (`.github/workflows/lint.yml`)

## Key Dependencies

**Critical:**
- CUDA 13.1 / `sm_120a` toolchain - only supported build target (`CMakeLists.txt` rejects other architectures)
- FFmpeg libs - required always for media decoding; runtime shared libs needed by release binaries
- libcurl >= 7.85 - media URL fetch (concrete floor for `CURLOPT_PROTOCOLS_STR`/`CURLOPT_REDIR_PROTOCOLS_STR`)
- `spdlog` - operational logging in CLI, Serve, Perplexity
- `xgrammar` + `llama-jinja` + `nlohmann/json` - serving protocol, structured output, chat template frontend

**Infrastructure:**
- `eval/requirements.txt`: `PyYAML==6.0.3`, `rich==15.0.0`, `evalscope[bfcl,ifbench,needle-haystack]==1.10.0`, `soundfile==0.14.0`; backend also expects `bfcl-eval==2025.10.27.1` (`eval/ninfer_eval/backends/evalscope.py`)
- Conversion tools (`tools/convert/`): `torch`, `numpy`; `gguf_experts` also uses `numpy` and a C compiler for `third_party/ggml-iq`
- Validation/ref tools (`tools/ref_q4/`, `tools/README.md`): `numpy`, `safetensors`, `torch`, `transformers`, `tokenizers`, `Jinja2`, `tiktoken` (individual scripts vary)
- Desktop app (`app/capy_app/`): Python standard library only; web UI ES modules in `app/web/` with no dependencies
- External CLI prerequisites used by `install.sh` / launchers / app: `curl`, `hf` (Hugging Face CLI), `sha256sum`, `tar`, `nvidia-smi`, `awk`, `ldd`, optional `opencode` CLI (`app/capy_app/opencode.py`)

## Configuration

**Environment:**
- Engine environment variables are documented in `docs/capy-flash/diagnostics.md` (production settings, performance switches, diagnostics, validation, benchmark classes); flags in `docs/cli.md` and `docs/serving/options.md`
- Launcher variables (`tools/release/*.sh`): `NINFER_HOST`, `NINFER_PORT`, `NINFER_DEVICES`, `NINFER_DEVICE`, `NINFER_MAX_CONTEXT`, `NINFER_MODEL_ID`, `NINFER_CHAT_TEMPLATE`, `NINFER_VISION`, `NINFER_DRAFTER`, `NINFER_LOOPCD`, `NINFER_LOOPCD_OMEGA`, `NINFER_MAX_CONCURRENCY`, `NINFER_PREFILL_CHUNK`
- Server auth: `NINFER_API_KEY` (fallback when `--api-key`/`--api-key-file` absent)
- Engine guards / production switches: `NINFER_RAM_GUARD`, `NINFER_HOST_TIER_RAM_GUARD`, `NINFER_HOST_ISA`, `NINFER_HOST_PINNED_MAX_GIB`, `NINFER_HOST_MOE_CPUS`, `NINFER_CUDA_SYNC`, `NINFER_KVRAM_CACHE_BLOCKS`, `NINFER_KVRAM_REGION_TOKENS`, `NINFER_QWEN4_EXCLUSIVE_LAYERS`, `NINFER_GGUF_HYBRID_COST`
- Standard CUDA: `CUDA_VISIBLE_DEVICES`
- App: `XDG_CONFIG_HOME`, `XDG_DATA_HOME`, `XDG_RUNTIME_DIR` (`app/capy_app/paths.py`), `OPENCODE_CONFIG` (set when launching OpenCode)
- Eval: target `api_key_env` names the environment variable for each target (`eval/ninfer_eval/secrets.py`); `PYTHONPATH=$PWD/eval`
- Tests read `NINFER_TEST_QWEN4_ARTIFACT`, `NINFER_TEST_ARTIFACT`, `NINFER_TEST_SCRATCH_DIR`, and CMake-supplied `NINFER_TEST_INKLING2_SYNTH_ARTIFACT` / `NINFER_TEST_INKLING2_ARTIFACT`

**Build:**
- `CMakeLists.txt` - top-level options: `NINFER_BUILD_APPS` (ON), `BUILD_TESTING` (OFF), `NINFER_BUILD_BENCHMARKS` (OFF); `NINFER_BUILD_PRODUCT_SUPPORT` derived (ON with apps or tests)
- `cmake/Dependencies.cmake`, `cmake/NinferTargets.cmake`, component `CMakeLists.txt` + `sources.cmake` manifests
- `CMakePresets.json` (`release`, `dev`) and git-ignored `CMakeUserPresets.json` for `Python3_EXECUTABLE`/compiler paths
- `tests/CMakeLists.txt`, `tests/**/tests.cmake`; `bench/CMakeLists.txt`, `bench/**/benchmarks.cmake`
- Formatting/lint: `.clang-format`, `ruff.toml`, `.clangd`, `.pre-commit-config.yaml`, `_typos.toml`, `.gitattributes`, `.gitignore`

## Platform Requirements

**Development:**
- Linux x86_64 (Ubuntu tested), CMake 3.28+, CUDA 13.1 toolkit, C++20 host compiler (GCC/Clang; MSVC flags present but Inkling 2 not built with MSVC/Windows), Ninja, `pkg-config`
- FFmpeg development packages (`libavcodec-dev`, `libavformat-dev`, `libavutil-dev`, `libswscale-dev`) and `libcurl4-openssl-dev` (for product support)
- Python 3.11+ environment for tests/tools (plus `pytest`, `Jinja2`, `numpy`, `torch`, etc. per task); pre-commit for hooks
- Hardware for real model tests/benchmarks: one or two 16 GB `sm_120` GPUs, 64-96 GB RAM for offloaded MoE models (see `Dockerfile` build packages)

**Production:**
- Linux x86_64 with NVIDIA driver R580+ (CUDA 13.1 support), no CUDA toolkit; one or two 16 GB `sm_120` GPUs
- Runtime system libs: `libavcodec`, `libavformat`, `libavutil`, `libswscale`, `libcurl4` (distribution matching release tarball, e.g. Ubuntu 26.04)
- Release tarball: `capy-flash-<version>-linux-x86_64-sm120a-<distro>.tar.gz` with `bin/ninfer-serve`, `bin/ninfer`, `bin/ninfer-perplexity`, aliases `capy-*`, `lib/libcudart.so.13`, launchers, `chat_templates/qwen3_8.jinja`, `SHA256SUMS` (`tools/release/package.sh`)
- Docker: `Dockerfile` builds from `nvidia/cuda:13.1.2-devel-ubuntu24.04` and runs on `nvidia/cuda:13.1.2-runtime-ubuntu24.04` (exposes 8080), `docker/Dockerfile.release` uses prebuilt tarball on `ubuntu:26.04`
- Supervisor: `ninfer-serve` exits with status 2 on Engine failure; systemd unit and llama-swap entry in `examples/serving/`
- Release status: project README reports **v0.20.0**; desktop app `__version__ = "0.2.0"`

---

*Stack analysis: 2026-12-25*
