---
last_mapped_commit: ea332f8443e0bf64430860b51492d29686ccd9ab
last_mapped_at: 2026-12-25
---
# External Integrations

**Analysis Date:** 2026-12-25

## APIs & External Services

**Model serving protocols (served inbound by `ninfer-serve`):**
- OpenAI Chat Completions - `POST /v1/chat/completions` (`src/serve/openai_chat*.cpp`)
- OpenAI Responses - `POST /v1/responses`, `/v1/responses/input_tokens`, `/v1/responses/compact`, `GET/DELETE /v1/responses/{id}`, `GET /v1/responses/{id}/input_items`, `POST /v1/responses/{id}/cancel` (`src/serve/openai_responses*.cpp`)
- Anthropic Messages - `POST /v1/messages`, `POST /v1/messages/count_tokens` (`src/serve/anthropic_messages*.cpp`)
- Model discovery - `GET /v1/models`, `GET /v1/models/{id}`
- Operational endpoints - `GET /health` (unauthenticated), `GET /stats`, `POST /unload`, `POST /load` (`src/serve/http_server.cpp`)
- Clients integrated: Claude Code (`ANTHROPIC_BASE_URL`), Codex CLI (Responses wire API), OpenCode and other OpenAI-compatible clients (`docs/serving/capy-flash.md`)
- SDK/Client: served with vendored `cpp-httplib` 0.54.1; Python clients in `tools/ninfer_serve/` and `tools/streaming_http/`

**Remote media acquisition (outbound from server/CLI):**
- Image/video URLs in requests (`image_url`, `video_url`, Anthropic image blocks) - fetched over HTTP(S) by libcurl (`src/product/media_acquire/acquire.cpp`)
  - SDK/Client: system `libcurl >= 7.85`; decoding via FFmpeg (`libavformat`, `libavcodec`, `libavutil`, `libswscale`) in `src/media/decode/decode.cpp`
  - Policy: `http,https` only, credential-free URLs, TLS verify on, no proxy, no auto-redirects (manual up to 3), connect timeout 5 s, total timeout 60 s, max 256 MiB, scheme/URL check via curl URL API; server default rejects private-network addresses (`allow_private_network=false`), CLI prompt input allows private network (`src/product/prompt_input/prompt_input.cpp`)
  - Auth: none sent by client; source `data:` URIs and local paths also accepted
- Structured output schemas/grammars - compiled locally with vendored `xgrammar` (`src/text/json_schema.cpp`), no external service

**Package/model distribution (outbound from installer, app, tools):**
- GitHub Releases and GitHub API - `https://api.github.com/repos/ValerioDolci/capy-flash/releases/latest` and `https://github.com/ValerioDolci/capy-flash/releases/download/<version>/...`
  - Used by `install.sh` (curl), `app/capy_app/installer.py` + `downloads.py` (stdlib `urllib`, HTTPS only, resumable Range requests, SHA-256 verified), `docker/Dockerfile.release` (curl)
- Hugging Face - model repositories under `https://huggingface.co/Feyd89/...` (catalog in `app/capy_app/catalog.py`, `install.sh` model table)
  - `install.sh` downloads with the `hf` CLI (`hf download <repo> --local-dir ...`); app installer fetches files over HTTPS from `huggingface.co` and verifies `SHA256SUMS`/published digests
  - Tools fetching HF files over HTTPS: `tools/capy_flash/update_mtp.py`, `add_vision.py`, `checkpoint_tower.py`, `tools/ref_q4/release_probe.py`
  - Auth: none configured (public repositories); `hf` CLI may use its own credentials

**Local client integrations (desktop app):**
- Any OpenAI-compatible local endpoint - startup probes `http://127.0.0.1:8080/v1` (capy-flash), `:8099/v1` (vramble), `:8000/v1` (vLLM), `:1234/v1` (LM Studio), `:11434/v1` (Ollama) (`app/capy_app/local.py`, `backends.py`)
- OpenCode - detects CLI (`opencode --version`, 1.x format), writes provider config `opencode.json` + `opencode-api-key` (0600) under app config dir, launches with `OPENCODE_CONFIG` (`app/capy_app/opencode.py`)
- Engine process - starts installed release launchers via `subprocess` with `NINFER_HOST`/`NINFER_DEVICES`/`NINFER_DEVICE` env and tuned profile flags (`app/capy_app/engine.py`)
- System probes - `nvidia-smi --query-gpu=...` / `--query-compute-apps=...`, `/proc/meminfo`, `/proc/cpuinfo`, disk usage (`app/capy_app/machine.py`)

**Capability evaluation (outbound to model endpoints):**
- EvalScope 1.10.0 backend drives OpenAI chat endpoints (`protocol: openai_chat`, `base_url`, `model`) configured in `eval/configs/*.yaml`; uses `evalscope` Python API (`TaskConfig`, `run_task`) and datasets downloaded/cached by EvalScope (`eval/ninfer_eval/backends/evalscope.py`)
- Optional online needs declared by backend requirements: `SerpAPI key` and network access for BFCL memory-vector model when using BFCL search; `ifbench` extra (`emoji`, `nltk>=3.9`, `syllapy`) (`eval/ninfer_eval/backends/evalscope.py`)

## Data Storage

**Databases:**
- None detected (no SQL/NoSQL database client or server anywhere in `src/`, `app/`, `eval/`, `tools/`)

**File Storage:**
- Local filesystem only:
  - Model artifacts: v3 `.ninfer` container files (`NINFER` entry/part magic, `src/artifact/framing.h`, `reader.cpp`); Qwen4Exp n-gram (PLE) table is memory-mapped read-only in place (`Residency::HostFile`, `src/artifact/binder.h`, `materializer.*`); optional draft shortlist `<stem>.draft_shortlist.txt` beside the artifact
  - Context cache disk tier: optional `--disk-cache-dir DIR` with `--disk-cache-gib` etc. (`src/core/disk_kv_cache.cpp`, `src/models/context/storage/disk_kv.cpp`)
  - OpenAI Responses store: process-local bounded LRU in memory (`src/serve/openai_responses_store.h`, default 1024 records / 256 MiB), not persisted
  - Request log: append-only JSONL file via `--request-log-jsonl FILE`, schema v30 (`src/serve/request_log.h/.cpp`)
  - App files: `app.json` (settings, 0600) and `tuning.json` under config dir; conversations JSON under data dir; `instance.json` under runtime dir (`app/capy_app/store.py`, `paths.py`); engine log `engine.log` under data dir
  - Installer layout: `<root>/capy-flash-vX.Y.Z/`, `<root>/current` symlink, `<root>/models/<name>/`, state/temp under `<root>/.capy-app/` (`app/capy_app/installer.py`)
  - Eval runs: YAML effective configs and result/report files under `runtime.runs_dir` (`eval/runs`)

**Caching:**
- Prefix/KV context cache in GPU VRAM and pinned host RAM, optionally disk tier (`src/runtime/engine/context_cache/`, `src/models/context/`); media payload LRU cache (`--media-cache-mib`); structured-output grammar cache (`--constraint-cache-mib`); no external cache service

## Authentication & Identity

**Auth Provider:**
- Custom/static API key for `ninfer-serve`: `--api-key KEY`, `--api-key-file FILE` (one line, trailing newline stripped), or `NINFER_API_KEY` env; constant-time comparison; accepted as `Authorization: Bearer KEY` or `x-api-key: KEY`; `/health` and `OPTIONS` stay unauthenticated (`src/serve/http_server.cpp`, `src/serve/serve_options.cpp`)
- No user accounts, OAuth, or external identity provider
- Browser guard (server): loopback `Host`/`Origin` required unless bound non-loopback or `--cors` (`host_header_is_local`, `origin_header_is_local` in `src/serve/http_server.cpp`)
- Desktop app auth: per-launch random token (`secrets.token_urlsafe(24)`) set as `HttpOnly; SameSite=Strict` cookie `capy_t`; loopback `Host` allowlist; `Origin`/`Sec-Fetch-Site` checks on state-changing POSTs; no CORS; strict CSP (`app/capy_app/security.py`, `server.py`)
- OpenCode: API key stored in 0600 file `opencode-api-key`, referenced from config as `{file:...}` (`app/capy_app/opencode.py`)
- Eval: API keys must come from environment variables named by `api_key_env`; literal `api_key`/`Authorization`/`x-api-key` config rejected and secrets redacted from logs (`eval/ninfer_eval/secrets.py`, `eval/README.md`)

## Monitoring & Observability

**Error Tracking:**
- None (no external error-tracking SDK or service)

**Logs:**
- Operational log: vendored `spdlog` stderr sink, human-readable (`docs/maintainer/logging.md`, `src/product/logging/`)
- Structured request log: append-only JSONL (`--request-log-jsonl FILE`, schema v30, events `server_start`, `request_start`, `request_rejected`, `request_done`, `request_error`, `throughput`; documented in `docs/serving/request-log.md`)
- Live statistics: `GET /stats` JSON (rates, active/finished requests, KV/prefix/speculation/expert counters, 1-hour history since sequence N) (`src/serve/live_stats.*`, `docs/serving/endpoints.md`)
- GPU telemetry: runtime `dlopen("libnvidia-ml.so.1")` for clock/power/energy/temperature/utilization/fan/throttle reasons, no build-time NVML link (`src/serve/gpu_telemetry.*`)
- Host telemetry: `/proc/stat`, `/proc/self/stat`, `/proc/meminfo`, `/sys` hwmon and cpufreq (`src/serve/host_telemetry.*`)
- Response correlation: `x-request-id` on OpenAI endpoints, `request-id` on Anthropic endpoints; optional `X-Ninfer-Client` request label logged in JSONL
- App: engine log captured to `engine.log` (`app/capy_app/engine.py`)

## CI/CD & Deployment

**Hosting:**
- Self-hosted/local inference; Docker images (`Dockerfile`, `docker/Dockerfile.release`) exposing port 8080; release tarballs published on GitHub Releases
- Supervisor integration: systemd user unit and llama-swap entry in `examples/serving/capy-flash.service`, `examples/serving/llama-swap.yaml`; `ninfer-serve` exits with status 2 on Engine failure for `Restart=on-failure`

**CI Pipeline:**
- GitHub Actions `.github/workflows/lint.yml` (`on: pull_request` and pushes to `main`): Python 3.12 + `pre-commit==4.3.0` running hooks on changed files (check-added-large-files, merge conflict, private key, YAML/JSON, ruff, clang-format, typos, `check_ratchets.py`, `check_docs.py`)
- No build/test/release workflow files in `.github/workflows/` (no GPU CI); releases packaged manually via `tools/release/package.sh` (tarball + `.sha256`)
- Docker release image built from Ubuntu 26.04 pulling verified release tarball (`docker/Dockerfile.release`)

## Environment Configuration

**Required env vars:**
- No engine variable is required in production; launchers supply flags via env overrides (`docs/capy-flash/diagnostics.md`, `tools/release/README-release.md`)
- Common launcher/runtime vars: `NINFER_HOST`, `NINFER_PORT`, `NINFER_DEVICES`, `NINFER_DEVICE`, `NINFER_MAX_CONTEXT`, `NINFER_MODEL_ID`, `NINFER_CHAT_TEMPLATE`, `NINFER_VISION`, `NINFER_DRAFTER`, `NINFER_LOOPCD`, `NINFER_LOOPCD_OMEGA`, `NINFER_MAX_CONCURRENCY`, `NINFER_PREFILL_CHUNK`
- Auth: `NINFER_API_KEY`; CUDA: `CUDA_VISIBLE_DEVICES`
- App: `XDG_CONFIG_HOME`, `XDG_DATA_HOME`, `XDG_RUNTIME_DIR`, `OPENCODE_CONFIG`
- Eval: target-specific `api_key_env` (e.g. `MODEL_API_KEY` in `eval/configs/capability-suite.yaml` comments)
- Tests: `NINFER_TEST_QWEN4_ARTIFACT`, `NINFER_TEST_ARTIFACT`, `NINFER_TEST_SCRATCH_DIR`, `NINFER_TEST_INKLING2_*_ARTIFACT` (CMake)
- Full engine/diagnostic variable catalog: `docs/capy-flash/diagnostics.md`

**Secrets location:**
- Server: `--api-key-file FILE` (single-line file) or `NINFER_API_KEY` environment variable; `--api-key` on command line is supported but discouraged (`docs/serving/authentication.md`)
- Desktop app: `app.json` in private config dir (`0600`); OpenCode key file `opencode-api-key` (`0600`); API keys never sent to the page
- Eval: environment variables only, redacted from logs/effective configs (`eval/ninfer_eval/secrets.py`)
- No `.env` files or committed credential files in the repository

## Webhooks & Callbacks

**Incoming:**
- None (no webhook endpoints)
- Control-style callbacks: `POST /v1/responses/{id}/cancel`, `POST /unload`, `POST /load` (`src/serve/http_server.cpp`)

**Outgoing:**
- None (no outbound webhooks or notification callbacks)
- Only outbound HTTP from the product is remote media URL fetch during request preparation (`src/product/media_acquire/acquire.cpp`) and installer/update downloads described above

---

*Integration audit: 2026-12-25*
