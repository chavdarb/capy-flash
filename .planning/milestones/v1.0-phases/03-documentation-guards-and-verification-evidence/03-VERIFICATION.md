---
phase: 03-documentation-guards-and-verification-evidence
verified: 2026-12-27T16:55:49Z
status: passed
score: 30/30 must-haves verified
covered_files:
  - .planning/phases/03-documentation-guards-and-verification-evidence/03-01-PLAN.md
  - .planning/phases/03-documentation-guards-and-verification-evidence/03-01-SUMMARY.md
  - .planning/phases/03-documentation-guards-and-verification-evidence/03-02-PLAN.md
  - .planning/phases/03-documentation-guards-and-verification-evidence/03-02-SUMMARY.md
  - .planning/phases/03-documentation-guards-and-verification-evidence/03-03-PLAN.md
  - .planning/phases/03-documentation-guards-and-verification-evidence/03-03-SUMMARY.md
  - .planning/phases/03-documentation-guards-and-verification-evidence/03-04-PLAN.md
  - .planning/phases/03-documentation-guards-and-verification-evidence/03-04-SUMMARY.md
  - .planning/phases/03-documentation-guards-and-verification-evidence/03-05-PLAN.md
  - .planning/phases/03-documentation-guards-and-verification-evidence/03-05-SUMMARY.md
  - .planning/phases/03-documentation-guards-and-verification-evidence/03-06-PLAN.md
  - .planning/phases/03-documentation-guards-and-verification-evidence/03-06-SUMMARY.md
  - .planning/phases/03-documentation-guards-and-verification-evidence/03-REVIEW-DISPOSITION.md
  - .planning/phases/03-documentation-guards-and-verification-evidence/03-REVIEW.md
  - .planning/phases/03-documentation-guards-and-verification-evidence/03-SECURITY.md
  - .planning/phases/03-documentation-guards-and-verification-evidence/03-UI-REVIEW.md
  - .planning/phases/03-documentation-guards-and-verification-evidence/deferred-items.md
  - README.md
  - apps/cli/options.cpp
  - apps/perplexity/options.cpp
  - docs/README.md
  - docs/capy-flash/diagnostics.md
  - docs/cli.md
  - docs/maintainer/engine-architecture.md
  - docs/maintainer/tensor-parallel.md
  - docs/perplexity.md
  - docs/reports/p2p-prefill-decode-comparison.md
  - docs/reports/p2p-toggle-regression-summary.md
  - docs/reports/qwen4-decode-investigation.md
  - docs/serving/capy-flash.md
  - docs/serving/options.md
  - src/CMakeLists.txt
  - src/serve/serve_options.cpp
  - tests/test_disk_kv_cache.cpp
  - tools/golden/README.md
  - tools/golden/tp1_golden.cpp
covered_digest: "v4:sha256:a412c85841ad0a027445cf8ee067a1989c025147bc35130d4b7787f1578e6bb0"
behavior_unverified: 0
overrides_applied: 0
re_verification:
  previous_status: gaps_found
  previous_score: 23/26
  gaps_closed:
    - "Canonical documentation states a verification-backed timing-only/token-equivalent contract (WR-01): 03-04 separated 'identical arithmetic for a fixed expert residency / intended timing-only' from the measured 2x RTX 5060 Ti evidence, recorded exact direct-P2P-on/off equivalence as unverified remaining work, and qualified offload-model equivalence on unchanged expert residency."
    - "Documentation accurately states diagnostic-switch override semantics and transport selection for tp 2 (WR-02): options.md and tensor-parallel.md now match eager_transport.h and allreduce.cu (mailbox independent; --elastic/NINFER_TP_HOST_EXCHANGE force HostExchange; PEER_OVERLAP=force attaches lanes without P2P; XIN_KERNEL gated by peer_access; cudaMemcpyAsync statement narrowed to device-to-device copies)."
    - "tools/tp2/gate.sh passes with --no-tp-p2p (VER-02): 03-05 made the tp 1 golden runner accept --no-tp-p2p as a documented no-op and fixed the disk-KV test race; build/gate/phase3-no-tp-p2p/summary.txt is RESULT PASS with all stages PASS and the prior failing summary preserved."
    - "Expert-residency freeze recipe falsely applied to NemoChonk Nano (WR-03): 03-06 limited the NINFER_QWEN4_VALIDATION=1/NINFER_QWEN4_EXPERT_FREEZE=1 recipe to Qwen3.8-Flash-Next and stated that NemoChonk Nano (Mistral 5) reads none of those variables and has no server-side freeze switch (validation-driver only), consistent with diagnostics.md:58-60 and Mistral 5 source; old joint-recipe wording absent in both options.md and tensor-parallel.md."
    - "Maintainer authorities claimed tp 2 rejected nonzero Host tiers and rank 1 has no Host copy (WR-04): 03-06 removed the stale rejection row, added omitted-tiers-default-0 / explicit-nonzero-supported wording, and described the combined two-rank Host record (rank 0's half followed by rank 1's) with each rank copying its own half on its own transfer stream in tensor-parallel.md §1/§6 and engine-architecture.md §8.1, matching serve_options.cpp:1383-1395 and options.md:372-384."
  gaps_remaining: []
  regressions: []
---

# Phase 03: Documentation, Guards, and Verification Evidence — Verification Report

**Phase Goal:** Users and maintainers can rely on documented P2P policy behavior, repository guards pass, and verification evidence records default invariance, disabled-mode host coverage, and the P2P-capable hardware gap honestly.
**Verified:** 2026-12-27T16:55:49Z
**Status:** passed
**Re-verification:** Yes — regenerated against the current tree after gap-closure plans 03-04, 03-05, and 03-06 (previous report verified 2026-12-26T21:44:36Z, status `gaps_found`, 23/26)

## Goal Achievement

### Observable Truths

| # | Truth | Status | Evidence |
|---|-------|--------|----------|
| 1 | 03-01/03-04: Canonical Two GPUs section documents the contract (flag/env/error/default/precedence/no on-force/tp 1/restart/single Engine/startup phrases/mapping-failure stderr/warning/mailbox independence/switch override semantics/scoped 5060 Ti evidence/unverified remaining work/5070 Ti scope) accurately (DOC-01, D-01, D-04) | ✓ VERIFIED | All surfaces and scoped evidence wording present, switch semantics accurate (03-04), and 03-06 limits the NINFER_QWEN4_* freeze recipe to Qwen3.8-Flash-Next while stating NemoChonk Nano reads none of those variables and has no server-side freeze switch (WR-03 closed) |
| 2 | 03-01: Three root reports moved byte-identically to docs/reports/, root copies removed, linked from docs/README.md; maintainer links | ✓ VERIFIED | sha256 match plan hashes (`b26155a7…`, `adbed328…`, `76cbfd81…`); root copies absent; docs/README.md:35-37 and options.md/tensor-parallel.md link all three |
| 3 | 03-01: docs/cli.md, docs/perplexity.md, docs/capy-flash/diagnostics.md carry concise parity notes and cross-links to options.md#two-gpus with D-01 scoped wording/evidence | ✓ VERIFIED | scoped literals present (`identical arithmetic for a fixed expert residency`, `intended to be timing-only`, `remains unverified`, `5060 Ti`, restart); cross-links present |
| 4 | 03-01: Executable help for ninfer states behavior, NINFER_TP_P2P auto/off and precedence, tp 1 no-op, fixed for Engine lifetime, timing-only; help assertions green | ✓ VERIFIED | apps/cli/options.cpp:100-104 exact phrases; `ninfer_cli_options_test` passes via CTest |
| 5 | 03-01: tools/check_docs.py and check_ratchets.py exit 0, git diff --check clean, getenv.allow unchanged, no new getenv/stderr/dated comment | ✓ VERIFIED | check_docs exit 0 (`126 flags, 69 variables, 22 recipes`); check_ratchets exit 0; git diff --check exit 0; tools/ratchets/getenv.allow:32 unchanged; phase code diff adds none |
| 6 | 03-01: No blanket P2P-capable-hardware-untested claim or exhaustive bit-identity overclaim; timing-only/token-equivalent wording and 5060 Ti evidence cited (D-01) | ✓ VERIFIED | grep finds no blanket-untested or "verified by/across all six models" claim outside frozen reports; scoped wording used |
| 7 | 03-02: docs/serving/capy-flash.md and README.md concise parity/cross-links; README Known limits pointer to prefill regression/toggle report | ✓ VERIFIED | capy-flash.md:258-261, README.md:90-93, 967; links resolve |
| 8 | 03-02: docs/maintainer/tensor-parallel.md rewritten to shipped peer-access policy (apply_peer_access/peer_access_policy.h/ExecutionContext::peer_access), three startup phrases, D-03 finding/report links; engine-architecture.md configured disable | ✓ VERIFIED | Peer-access paragraph, phrases, D-03 finding and links verified; 03-06 fixed the NemoChonk freeze recipe qualification in §11 (WR-03) and removed the false tp 2 Host-tier rejection/no-rank-1-copy claims in §1/§6, with engine-architecture.md §8.1 corrected (WR-04) |
| 9 | 03-02: Executable help for ninfer-serve and ninfer-perplexity states behavior/precedence/tp 1/restart/timing-only; help assertions green | ✓ VERIFIED | src/serve/serve_options.cpp:476-480 and apps/perplexity/options.cpp:41-45 exact phrases; `ninfer_serve_options_test`/`ninfer_perplexity_options_test` pass via CTest |
| 10 | 03-02: tools/check_docs.py and check_ratchets.py exit 0, git diff --check clean, getenv.allow unchanged, no new getenv/stderr/dated comment | ✓ VERIFIED | Same runs as #5; help diffs contain only prose |
| 11 | 03-02: No blanket P2P-capable-hardware-untested claim or exhaustive bit-identity overclaim; timing-only/token-equivalent wording and 5060 Ti evidence cited (D-01) | ✓ VERIFIED | Same as #6 |
| 12 | 03-03: src/CMakeLists.txt configures cleanly; WHOLE_ARCHIVE uses TARGET_FILE list + normal ${archives}; preserves NINFER_ARCHIVES/NINFER_DEVICE_CODE ON; no feature-override property | ✓ VERIFIED | src/CMakeLists.txt:22-37 matches (`$<TARGET_FILE:${lib}>`, `list(JOIN ...`, `${archives}`, NINFER_ARCHIVES, NINFER_DEVICE_CODE); build tree present |
| 13 | 03-03: cmake -S -B build, cmake --build, CTest succeed; eight named P2P tests pass via CTest | ✓ VERIFIED | Re-ran CTest: 9/9 passed (eight named P2P tests + ninfer_disk_kv_cache_test), 100% passed, 0 failed; `ninfer_peer_access_policy_cuda_test` ran and passed (0.43s) |
| 14 | 03-03: Synthetic golden model generated at /tmp/opencode/phase3-golden/synthetic/model.ninfer | ✓ VERIFIED | File exists (3,300,141,824 bytes) |
| 15 | 03-03/03-05: tools/tp2/gate.sh three invocations produce summary.txt each; greedy/dflash2 and artifact-forced exclusions recorded as explicit gaps, never passes; disabled invocation RESULT PASS with prior failing summary preserved | ✓ VERIFIED | build/gate/phase3-default (PASS), phase3-env-off (PASS), phase3-no-tp-p2p (PASS after 03-05; `summary.pre-fix.txt` retains the prior RESULT FAIL); greedy/dflash2 and six DFlash2 ctest exclusions recorded in evidence |
| 16 | 03-03: Hardware/context recorded (2x RTX 5060 Ti, driver 615.71.09, CUDA 13.1.115, topo -p2p r OK); mismatch investigated; tools/tp2/reference unchanged; no re-record | ✓ VERIFIED | Recorded in Appendix A; `git status --porcelain -- tools/tp2/reference` empty; summaries start `gate CHECK`, no `--record` |
| 17 | 03-03: Consolidated host/gate evidence recorded in 03-VERIFICATION.md; no new permanent verification-summary doc; P2P hardware scope follows D-01 | ✓ VERIFIED | Appendix A preserved; no new docs/ verification doc; scope recorded |
| 18 | 03-03: No new test code unless gap; no transport/kernel/arithmetic/option/default behavior change beyond minimal CMake fix; default automatic behavior unchanged | ✓ VERIFIED | Phase commits touch docs, help strings, CMake, tp 1 golden runner no-op, disk-KV test helper; no P2P behavior change; default gate PASS |
| 19 | 03-04: Canonical docs state scoped equivalence contract, 5060 Ti evidence, expert-residency qualification with NINFER_QWEN4_* recipe, unverified remaining work, 5070 Ti scope, no blanket claim (DOC-01, VER-02, D-01) | ✓ VERIFIED | Scoped wording, evidence separation, unverified remaining work, and 03-06's Flash-Next-only freeze recipe with NemoChonk Nano no-server-switch statement verified against diagnostics.md:58-60 and Mistral 5 source (WR-03 closed) |
| 20 | 03-04: options.md and tensor-parallel.md accurately state diagnostic-switch override semantics and transport selection (WR-02) | ✓ VERIFIED | text matches eager_transport.h:35-42 (elastic/host_exchange force HostExchange; PEER_OVERLAP=force attaches lanes direct=false), allreduce.cu:461 (XIN kernel gated by ec.peer_access), mailbox independent; cudaMemcpyAsync narrowed to device-to-device copies in tensor-parallel.md:50-57 |
| 21 | 03-04: No edited guide retains the unverified equivalence overclaim or subordinate-switch framing; three moved reports remain byte-identical | ✓ VERIFIED | grep for "verified on/by", "across all six models", "subordinate to" returns none in guides; sha256 of all three reports match recorded hashes |
| 22 | 03-04: tools/check_docs.py and check_ratchets.py exit 0, git diff --check clean, documented literals remain, getenv.allow unchanged, no new getenv/stderr/dated comment | ✓ VERIFIED | Same runs as #5; `--no-tp-p2p`/`NINFER_TP_P2P` literals present |
| 23 | 03-05: tools/golden/tp1_golden.cpp accepts --no-tp-p2p as documented tp 1 no-op (usage lists it, parser ignores it, no EngineOptions field set), README documents it, GOLDEN_FLAGS=--no-tp-p2p matches tools/tp2/reference/golden | ✓ VERIFIED | tp1_golden.cpp:28,61-63; tools/golden/README.md:21-23; gate golden stage log shows 3 cases and summary `golden PASS 3/3 identical (6a252462)` |
| 24 | 03-05: tests/test_disk_kv_cache.cpp directory_bytes tolerates concurrent rename/removal via std::error_code overloads, no retry/sleep/disable/weakened assertion; ninfer_disk_kv_cache_test passes stress loop | ✓ VERIFIED | tests/test_disk_kv_cache.cpp:43-61 uses error_code iterator/is_regular_file/file_size and skips vanished entries; 5/5 fresh CTest runs passed here (summary records 50/50) |
| 25 | 03-05: gate.sh with GATE_EXTRA_FLAGS=--no-tp-p2p over shards,ctest,golden,ppl produces summary.txt with gate CHECK, RESULT PASS, all stage PASS; prior failing summary preserved as summary.pre-fix.txt; reference unchanged | ✓ VERIFIED | build/gate/phase3-no-tp-p2p/summary.txt inspected (`RESULT PASS`, shards/ctest 420/420/golden 3/3/ppl-64k/ppl-4k PASS); summary.pre-fix.txt inspected (5733 bytes, RESULT FAIL); reference status empty |
| 26 | 03-05: No P2P runtime behavior/option/transport/kernel/arithmetic change beyond tp 1 golden no-op; no extra ctest exclusions beyond the six artifact-forced DFlash2 ones | ✓ VERIFIED | git log/stat for 7675d1b1, a3541696 touches only the two tools files and the test; gate command/documented exclusion list unchanged |
| 27 | 03-06: docs/serving/options.md and docs/maintainer/tensor-parallel.md limit the NINFER_QWEN4_VALIDATION=1/NINFER_QWEN4_EXPERT_FREEZE=1 recipe to Qwen3.8-Flash-Next and state that NemoChonk Nano (Mistral 5) reads none of those variables and has no server-side freeze switch (ValidationOptions::expert_freeze validation-driver only), consistent with diagnostics.md:58-60 and Mistral 5 source; token-equivalence remains conditional on unchanged expert residency for both expert-offload models (DOC-01, VER-02, WR-03) | ✓ VERIFIED | Exact-phrase greps pass in both files (`no server-side freeze switch`, `validation-driver only`, `NemoChonk Nano (Mistral 5) reads none of those variables`); old joint-recipe clauses absent; source confirms Mistral 5 has no getenv() and uses validation.expert_freeze; 03-REVIEW records WR-03 resolved |
| 28 | 03-06: docs/maintainer/tensor-parallel.md (rejection table/§6) and docs/maintainer/engine-architecture.md (§8.1) state tp 2 Host State/KV tiers default to 0 when omitted while explicit nonzero tiers are supported, and the tp 2 Host tier holds the combined two-rank record (rank 0's half followed by rank 1's) with each rank copying its own half on its own transfer stream, matching serve_options.cpp:1383-1395 and options.md:372-384 (DOC-01, WR-04) | ✓ VERIFIED | Positive greps pass in both files (`explicit nonzero Host tiers are supported`, `default to 0 at tp 2`, `rank 0's half followed by rank 1's`, `own transfer stream`, `../serving/options.md#two-gpus`); matches serve_options.cpp:1383-1395 and options.md:372-384; 03-REVIEW records WR-04 resolved |
| 29 | 03-06: No stale claims remain: tensor-parallel.md no longer lists nonzero Host State/KV tiers as rejected, rejects explicit nonzero ones, or says rank 1 has no Host copy of KV/state; engine-architecture.md no longer says the Host tier has no rank 1 copy or tp 2 requires Host State/KV capacity of 0; options.md no longer attaches the freeze recipe to NemoChonk Nano (DOC-01, WR-03, WR-04) | ✓ VERIFIED | All five stale-claim negative greps return no match; `freeze it with` old joint clause absent; `expert-offload models token-equivalence ... with the` old clause absent; `../capy-flash/diagnostics.md` link retained |
| 30 | 03-06: tools/check_docs.py and check_ratchets.py exit 0, git diff --check is clean, documented --no-tp-p2p/NINFER_TP_P2P and startup-phrase literals remain, tools/ratchets/getenv.allow is unchanged, the three moved reports remain byte-identical by sha256, and no runtime/option/transport/test/arithmetic source changed (D-10) | ✓ VERIFIED | check_docs exit 0 (`126 flags, 69 variables, 22 recipes`); check_ratchets exit 0; git diff --check clean; sha256sum -c OK for all three reports; `git diff -- tools/ratchets/getenv.allow` empty; 03-06 commits 9e80327f and 0db91576 touch only options.md, tensor-parallel.md, engine-architecture.md |

**Score:** 30/30 truths verified (0 present, behavior-unverified)

### Advisory (New Scope, Unevidenced)

None — all must-have truths are verified. Open code-review warnings/info with recorded evidence are reported under Anti-Patterns, not as unevidenced new-scope findings.

### Required Artifacts

| Artifact | Expected | Status | Details |
|----------|----------|--------|---------|
| `docs/serving/options.md` | Canonical full P2P contract + scoped equivalence + switch semantics | ✓ VERIFIED | Contract, phrases, links, scoped wording, and 03-06 Flash-Next-only freeze recipe with NemoChonk Nano no-server-switch statement present (WR-03 closed) |
| `docs/reports/p2p-prefill-decode-comparison.md` | Moved report unchanged | ✓ VERIFIED | sha256 `b26155a7…` |
| `docs/reports/p2p-toggle-regression-summary.md` | Moved report unchanged | ✓ VERIFIED | sha256 `adbed328…` |
| `docs/reports/qwen4-decode-investigation.md` | Moved report unchanged | ✓ VERIFIED | sha256 `76cbfd81…` |
| `docs/README.md` | Links to three moved reports | ✓ VERIFIED (IN-01 info) | Three rows at 35-37; Qwen4 row labels runs "A/B/B/A" and omits host-staged scope |
| `docs/cli.md` | `--no-tp-p2p` row + scoped parity note | ✓ VERIFIED | Row at 215; parity note at 314-321 |
| `docs/perplexity.md` | Scoped parity/evidence note | ✓ VERIFIED (WR-02 warning) | Note at 70-81; pre-existing KV-type sentence at 83-84 omits nvfp4 |
| `docs/capy-flash/diagnostics.md` | `NINFER_TP_P2P` row fixed-lifetime/timing-only + scoped note | ✓ VERIFIED | Row at 197; link to Two GPUs; line 58-60 itself states Mistral 5 reads none of NINFER_QWEN4_* |
| `docs/serving/capy-flash.md` | Serving-guide toggle note/cross-link | ✓ VERIFIED | Lines 258-261 |
| `README.md` | Hardware/known-limits toggle + report pointer | ✓ VERIFIED | Lines 90-93, 967 |
| `docs/maintainer/tensor-parallel.md` | Shipped policy, phrases, scope, finding, links | ✓ VERIFIED | Peer-access paragraph/links/phrases verified; WR-03 qualification in §11; §1 rejection row removed and §6 combined two-rank Host-record/explicit-tier wording added (WR-03/WR-04 closed) |
| `docs/maintainer/engine-architecture.md` | Resolved-policy sentence | ✓ VERIFIED | `configured disable` present; §8.1 now states omitted Host tiers default to 0 at tp 2, explicit nonzero tiers supported, combined two-rank Host record with per-rank transfer stream, and links Two GPUs (WR-04 closed) |
| `apps/cli/options.cpp` | ninfer help text | ✓ VERIFIED | Help string updated, parser untouched |
| `src/serve/serve_options.cpp` | serve help text | ✓ VERIFIED (WR-01 warning) | `"  --no-tp-p2p\n"` preserved; pre-existing `Same results, slower where pageable` at 462 contradicts docs |
| `apps/perplexity/options.cpp` | perplexity help text | ✓ VERIFIED | Help string updated, synopsis preserved |
| `src/CMakeLists.txt` | Minimal WHOLE_ARCHIVE fix | ✓ VERIFIED | TARGET_FILE list + `${archives}`; properties preserved |
| `tools/golden/tp1_golden.cpp` | `--no-tp-p2p` tp 1 no-op | ✓ VERIFIED | Lines 28, 61-63 |
| `tools/golden/README.md` | Documented tp 1 no-op | ✓ VERIFIED | Lines 21-23 |
| `tests/test_disk_kv_cache.cpp` | Race-safe `directory_bytes` | ✓ VERIFIED | Lines 43-61 error_code overloads |
| `.planning/.../03-VERIFICATION.md` | Consolidated host/gate evidence | ✓ PRESERVED | Appendix A retained verbatim |

### Key Link Verification

| From | To | Via | Status | Details |
|------|----|----|--------|---------|
| docs/serving/options.md | docs/reports/*.md | relative `../reports/` links | ✓ WIRED | All three links resolve from docs/serving/ |
| docs/serving/options.md | docs/capy-flash/diagnostics.md | expert-residency qualification link | ✓ WIRED | `../capy-flash/diagnostics.md` present (03-06 key link verified) |
| docs/maintainer/tensor-parallel.md | docs/serving/options.md#two-gpus | §1/§6 Host-tier description links canonical Two GPUs paragraph | ✓ WIRED | `../serving/options.md#two-gpus` present; 03-06 key link verified |
| docs/maintainer/engine-architecture.md | docs/serving/options.md#two-gpus | §8.1 Host-tier description links canonical Two GPUs paragraph | ✓ WIRED | `../serving/options.md#two-gpus` present; 03-06 key link verified |
| docs/README.md | docs/reports/*.md | Measurements table rows | ✓ WIRED | All three report links present |
| docs/cli.md | docs/serving/options.md#two-gpus | parity note cross-link | ✓ WIRED | Link present |
| docs/perplexity.md | docs/serving/options.md#two-gpus | parity note cross-link | ✓ WIRED | Link present |
| docs/maintainer/tensor-parallel.md | docs/reports/*.md | D-03 finding report links | ✓ WIRED | All three links present |
| README.md | docs/reports/p2p-toggle-regression-summary.md | Known limits pointer | ✓ WIRED | Link at line 967 |
| src/CMakeLists.txt | cmake/NinferTargets.cmake | `NINFER_ARCHIVES`/`NINFER_DEVICE_CODE` | ✓ WIRED | Properties preserved |
| tools/tp2/gate.sh | tools/golden/record.sh | GOLDEN_FLAGS forwarding | ✓ WIRED | GATE_EXTRA_FLAGS → GOLDEN_FLAGS |
| tools/golden/record.sh | tools/golden/tp1_golden.cpp | runner receives `--no-tp-p2p` | ✓ WIRED | Parser branch present; gate golden PASS |
| tests/test_disk_kv_cache.cpp | src/core/disk_kv_cache.cpp | concurrent `.tmp.` rename/remove vs free_bytes scan | ✓ WIRED | error_code-safe directory_bytes |
| tools/tp2/gate.sh | tools/tp2/reference | gate reference comparison | ✓ WIRED | Reference unchanged |

### Data-Flow Trace (Level 4)

N/A — documentation, help-text, build-configuration, test-helper, and verification-evidence phase; no rendered dynamic data sources.

### Behavioral Spot-Checks

| Behavior | Command | Result | Status |
|----------|---------|--------|--------|
| Repo docs guard | `python3 tools/check_docs.py` | `check_docs: 126 flags, 69 variables, 22 recipes documented`, exit 0 | ✓ PASS |
| Repo ratchet guard | `python3 -B tools/check_ratchets.py` | exit 0 | ✓ PASS |
| Whitespace check | `git diff --check` | exit 0, clean | ✓ PASS |
| Report byte-identity | `sha256sum` three reports | match recorded hashes | ✓ PASS |
| Eight D-08 P2P tests + disk-KV test | `ctest --test-dir build -R '^(8 named + ninfer_disk_kv_cache_test)$'` | `100% tests passed, 0 tests failed out of 9` | ✓ PASS |
| Disk-KV race stress | 5 fresh `ctest -R '^ninfer_disk_kv_cache_test$'` runs | 5/5 pass | ✓ PASS |
| Golden model present | `ls /tmp/opencode/phase3-golden/synthetic/model.ninfer` | 3,300,141,824 bytes | ✓ PASS |
| Gate summaries | `cat build/gate/phase3-*/summary.txt` | all three RESULT PASS; pre-fix FAIL preserved | ✓ PASS |
| Reference unchanged | `git status --porcelain -- tools/tp2/reference` | empty | ✓ PASS |
| Phase commits exist | `git cat-file -t` on 9 documented hashes | all ok | ✓ PASS |
| No new getenv/stderr/dated source comment | `git diff c4b36f82^..HEAD -- apps src tools tests` | no matches | ✓ PASS |
| 03-06 exact-phrase and stale-claim greps | `grep -F` required/old phrases in options.md, tensor-parallel.md, engine-architecture.md | all required literals present; all stale claims absent | ✓ PASS |
| 03-06 guards and report integrity | `check_docs.py`; `check_ratchets.py`; `git diff --check`; `sha256sum -c` | all exit 0; reports OK | ✓ PASS |
| 03-06 `getenv.allow` unchanged and docs-only diff | `git diff -- tools/ratchets/getenv.allow`; `git show --stat 9e80327f 0db91576` | empty diff; only three docs changed | ✓ PASS |
| Named P2P + disk-KV tests (re-run) | `ctest --test-dir build -R '^(ninfer_engine_options_test\|...\|ninfer_peer_access_policy_cuda_test\|ninfer_disk_kv_cache_test)$'` | `100% tests passed, 0 tests failed out of 9` | ✓ PASS |

### Probe Execution

N/A — no probe scripts declared for this phase and no `scripts/*/tests/probe-*.sh` phase probes.

### Requirements Coverage

| Requirement | Source Plan | Description | Status | Evidence |
|-------------|-------------|-------------|--------|----------|
| DOC-01 | 03-01, 03-02, 03-04, 03-06 | User guides, maintainer authorities, README, and executable help describe flag/env/default/precedence/restart/timing-only contract/hardware gap; guards pass | ✓ SATISFIED | All required surfaces, literals, cross-links, guards, and scoped hardware-gap wording present; 03-06 closed the NINFER_QWEN4_* freeze-recipe scope (WR-03) and tp 2 Host State/KV tier authority claims (WR-04), verified against diagnostics.md:58-60, Mistral 5 source, serve_options.cpp:1383-1395, and options.md:372-384 |
| VER-01 | 03-03 | Host tests cover option/env precedence matrix, invalid values, CLI/serve/perplexity mapping/help, transport decisions under disabled P2P, status/log rendering, mockable/guarded peer-access path | ✓ SATISFIED | Eight named D-08 tests pass via CTest (100%, 0 failed of 9 incl. disk-KV); `test_peer_access_policy.cpp` uses fake driver ops confirming disabled mode does not enable P2P |
| VER-02 | 03-03, 03-04, 03-05 | Default auto behavior unchanged; existing tests and gate.sh (default and --no-tp-p2p / NINFER_TP_P2P=off) pass; P2P-capable hardware equivalence documented as unverified gap | ✓ SATISFIED | Three gate summaries RESULT PASS (default, env-off, --no-tp-p2p); default auto unchanged; docs explicitly record exact direct-P2P-on/off equivalence as unverified remaining work and 2x RTX 5070 Ti lacks P2P / other boards unverified, no claim of P2P-capable equivalence |

**Coverage:** 3/3 requirements satisfied (DOC-01, VER-01, VER-02). All declared requirement IDs across plans (DOC-01 from 03-01/03-02/03-04/03-06, VER-01 from 03-03, VER-02 from 03-03/03-04/03-05/03-06) are accounted for; no orphaned requirements.

### Anti-Patterns Found

| File | Line | Pattern | Severity | Impact |
|------|------|---------|----------|--------|
| src/serve/serve_options.cpp | 462 | Stale help vs guides (WR-01, pre-existing) | ⚠️ Warning | `--host-pinned-max-gib` help says "Same results" while guides say tokens can differ on staged experts |
| docs/perplexity.md | 83-84 | Stale KV types (WR-02, pre-existing) | ⚠️ Warning | Says tp 2 Main KV is bf16/int8 only, omitting supported nvfp4 |
| docs/capy-flash/diagnostics.md | 58-60 | Overbroad `NINFER_TP_*` scope sentence (WR-05, pre-existing) | ⚠️ Warning | Says all `NINFER_TP_*` switches apply to the Qwen models; `NINFER_TP_P2P` is Engine-level for all models and `NINFER_TP_XIN_KERNEL` applies to every HostExchange family |
| docs/serving/options.md; docs/maintainer/tensor-parallel.md; docs/perplexity.md | 353; 754-763; 78-79 | Evidence-scope wording (WR-06, introduced by 03-04) | ⚠️ Warning | Says host-staged runs matched "perplexity and golden output", but the golden gate is tp 1 and ignores P2P; exact P2P-on/off equivalence is otherwise disclosed as unverified remaining work |
| src/serve/serve_options.cpp | 798-809, 1003-1012, 1063-1074, 1157-1165 | Loose float parsing / UB on infinite budgets (WR-07, pre-existing) | ⚠️ Warning | `stod`/`stof` accept trailing text; `--kv-budget-gib inf`/`1e100` can cast out-of-range double to `size_t` |
| src/serve/serve_options.cpp; docs/serving/options.md | 369; 97 | Wrong `--turn-anchors` default wording (WR-08, pre-existing) | ⚠️ Warning | States default `1` for models whose shipped default is `0` at tp 1 (Mistral 5, Muse Glimmer) |
| docs/README.md | 37 | Evidence characterization (IN-01) | ℹ️ Info | Labels controlled Qwen4 runs "A/B/B/A" and omits host-staged scope; frozen reports/canonical guides accurate |
| docs/reports/qwen4-decode-investigation.md | 38, 42 | Stale line references (IN-02) | ℹ️ Info | Frozen byte-identical per D-02; references predate help edit |
| docs/serving/options.md; docs/maintainer/tensor-parallel.md | 368-372; 56-60 | Collective "diagnostic switches" label (IN-03) | ℹ️ Info | Includes production/performance options alongside diagnostic overrides |
| apps/perplexity/options.cpp | 79-81 | Negative `--device` accepted (IN-04) | ℹ️ Info | Differs from ninfer/ninfer-serve parse-time rejection; fails later in ExecutionContext |

`03-REVIEW.md` (reviewed 2026-12-27T16:52:23Z) reports **0 critical, 6 warning, 4 info** and explicitly records **WR-03 and WR-04 resolved** by commits `9e80327f` and `0db91576`. `03-REVIEW-DISPOSITION.md` (recorded 2026-12-27T16:53:12Z) currently shows all 12 rows `open`, including the retained WR-03/WR-04 rows marked "(not in the current review)" because their IDs are no longer reported; those two findings are resolved in code/authority and re-verified here. `03-SECURITY.md` reports `threats_open: 0` (14 threats, 14 closed). The remaining open warnings/info are advisory non-blocking findings recorded in the disposition; none contradicts a Plan 03 must-have truth.

### Human Verification Required

None — all must-have truths are verified. The semantic re-review of the WR-03/WR-04 fixes that the previous report flagged for human verification was performed by `03-REVIEW.md` (WR-03/WR-04 marked resolved) and independently cross-checked against `docs/capy-flash/diagnostics.md:58-60`, Mistral 5 source (`include/ninfer/types.h:471-490`, `src/models/mistral5/program/program_impl.cpp:254`, `validation_hooks.cpp:62-63`), and `src/serve/serve_options.cpp:1383-1395`; no human-only item remains for the phase must-haves.

### Gaps Summary

No gaps remain. Plan 03-06 closed the two documentation-accuracy gaps from the previous verification:

1. **WR-03 — expert-residency freeze recipe scope.** `docs/serving/options.md:356-359` and `docs/maintainer/tensor-parallel.md:765-768` now limit `NINFER_QWEN4_VALIDATION=1`/`NINFER_QWEN4_EXPERT_FREEZE=1` to Qwen3.8-Flash-Next and state that `NemoChonk Nano (Mistral 5) reads none of those variables` and has `no server-side freeze switch` (`ValidationOptions::expert_freeze` is `validation-driver only`), matching `docs/capy-flash/diagnostics.md:58-60` and the Mistral 5 source. Token-equivalence remains conditional on unchanged expert residency for both expert-offload models; old joint-recipe wording is gone.
2. **WR-04 — tp 2 Host State/KV tier authority.** `docs/maintainer/tensor-parallel.md` §1/§6 (`71-74`, `550-556`) and `docs/maintainer/engine-architecture.md` §8.1 (`702-705`) now state that omitted `--host-state-slots`/`--host-kv-mib` default to 0 at tp 2 while explicit nonzero Host tiers are supported, and describe the combined two-rank Host record (rank 0's half followed by rank 1's) with each rank copying its own half on its own transfer stream, matching `src/serve/serve_options.cpp:1383-1395` and `docs/serving/options.md:372-384`. The stale rejection row and no-rank-1-copy/capacity-zero claims are gone.

Guards (`tools/check_docs.py`, `tools/check_ratchets.py`, `git diff --check`), report sha256 integrity, `tools/ratchets/getenv.allow` unchanged, all six PLANS' artifacts/key-links, the nine named CTest tests, and the three TP2 gate summaries remain valid; the three moved reports are byte-identical. Advisory code-review warnings/info remain open in the disposition and are listed above; none blocks DOC-01, VER-01, or VER-02. Requirements DOC-01, VER-01, and VER-02 are all satisfied.

---

## Appendix A: Consolidated Host and TP2-Gate Verification Evidence (preserved verbatim from plan 03-03)

# Phase 03: Documentation, Guards, and Verification Evidence — Verification Evidence

**Recorded:** 2026-12-26 (UTC)
**Phase goal:** Users and maintainers can rely on documented P2P policy behavior, repository guards pass, and verification evidence records default invariance, disabled-mode host coverage, and the P2P-capable hardware gap honestly.
**Scope of this artifact (D-10):** Consolidated host and TP2-gate evidence for VER-01/VER-02. No new permanent verification-summary document is added under `docs/`.

## Host Verification Evidence

### Hardware and toolchain context

- GPUs: **2x RTX 5060 Ti 16 GB** (`NVIDIA GeForce RTX 5060 Ti`, 16311 MiB each)
- Driver: `615.71.09`
- GPU P2P topology: `nvidia-smi topo -p2p r` reports `OK` in both directions (`GPU0 -> GPU1` and `GPU1 -> GPU0`)
- CUDA toolkit: `Cuda compilation tools, release 13.1, V13.1.115` (`sm_120a`)
- Host compiler: `g++ (Ubuntu 13.3.0-6ubuntu2~24.04.2) 13.3.0`
- CMake: `cmake version 3.28.3`; Ninja: `1.11.1`
- Python: `3.12.3`

### Working-tree context (threat T-03-09)

- The build, CTest, and golden generation ran on the current working tree, including the uncommitted Phase 2 review fixes present at execution start (`include/ninfer/ops/allreduce.h`, `include/ninfer/types.h`, `src/ops/common/peer_access_policy.h`, `tests/models/inkling2/inkling2_vision_driver.cpp`, `tests/ops/test_attn_input_proj_split.cpp`, `tests/ops/test_concat_rows_split.cpp`, `tests/ops/test_linear_add_split.cpp`, `tests/ops/test_peer_access_policy_cuda.cpp`, `tests/ops/test_proposal_topk_split.cpp`, `tests/ops/tests.cmake`, `tests/test_peer_access_policy.cpp`). They were neither reverted, stashed, nor excluded.
- The unrelated untracked root `a.out` was not staged, committed, reverted, or used by this plan's commands. Observation: during the first gate ctest window (about 2026-12-26T17:43Z / 19:43 local), an untracked root `opencode.json` (OpenCode agent-model config, not part of this plan) appeared and the previously present expected `?? a.out` entry was no longer in `git status`. Neither file was staged, committed, or created/deleted by this plan's own commands; the discrepancy is recorded for transparency.
- Task 1's minimal CMake fix was committed as `5cedd32f` (`fix(03-03): repair whole-archive shared-library link configuration`).

### Build configuration and full build

1. **Configure (after minimal CMake WHOLE_ARCHIVE fix in `src/CMakeLists.txt`):**

   ```text
   $ cmake -S . -B build
   -- Configuring done (0.4s)
   -- Generating done (0.3s)
   -- Build files have been written to: /data/projects/capy-flash/build
   exit 0  (no "CMake Error")
   ```

   The fix builds `whole_files` from `$<TARGET_FILE:${lib}>` entries for every archive in `archives`, joins them into `whole`, and links `"$<LINK_LIBRARY:WHOLE_ARCHIVE,${whole}>"` plus the normal `${archives}` closure. `NINFER_ARCHIVES "${archives}"` and `NINFER_DEVICE_CODE ON` are preserved; no `LINK_LIBRARY_OVERRIDE` property is used.

2. **Full build:**

   ```text
   $ cmake --build build -j
   [... 861 build steps ...]
   BUILD_EXIT=0
   ```

   Required binaries present after the build:

   - `build/tests/ninfer_qwen3_5_text_context_tp2_test`
   - `build/apps/ninfer-tp1-golden`

### Eight named P2P host/guarded tests through CTest (D-08, VER-01)

Command (verbatim):

```bash
ctest --test-dir build --output-on-failure -R '^(ninfer_engine_options_test|ninfer_cli_options_test|ninfer_perplexity_options_test|ninfer_serve_options_test|ninfer_tp2_eager_transport_test|ninfer_pretty_logging_test|ninfer_peer_access_policy_test|ninfer_peer_access_policy_cuda_test)$'
```

Result (verbatim):

```text
Internal ctest changing into directory: /data/projects/capy-flash/build
Test project /data/projects/capy-flash/build
    Start  41: ninfer_engine_options_test
1/8 Test  #41: ninfer_engine_options_test ............   Passed    0.00 sec
    Start  47: ninfer_tp2_eager_transport_test
2/8 Test  #47: ninfer_tp2_eager_transport_test .......   Passed    0.00 sec
    Start  48: ninfer_peer_access_policy_test
3/8 Test  #48: ninfer_peer_access_policy_test ........   Passed    0.00 sec
    Start  63: ninfer_pretty_logging_test
4/8 Test  #63: ninfer_pretty_logging_test ............   Passed    0.00 sec
    Start  65: ninfer_perplexity_options_test
5/8 Test  #65: ninfer_perplexity_options_test ........   Passed    0.03 sec
    Start  66: ninfer_cli_options_test
6/8 Test  #66: ninfer_cli_options_test ...............   Passed    0.03 sec
    Start  72: ninfer_serve_options_test
7/8 Test  #72: ninfer_serve_options_test .............   Passed    0.03 sec
    Start 347: ninfer_peer_access_policy_cuda_test
8/8 Test #347: ninfer_peer_access_policy_cuda_test ...   Passed    0.43 sec

100% tests passed, 0 tests failed out of 8

Label Time Summary:
cpu    =   0.09 sec*proc (7 tests)
gpu    =   0.43 sec*proc (1 test)

Total Test time (real) =   0.53 sec
```

The guarded CUDA policy test (`ninfer_peer_access_policy_cuda_test`) ran and passed (not skipped) because the 2x RTX 5060 Ti pair reports driver P2P `OK` in both directions.

### Synthetic golden model

Command (verbatim):

```bash
mkdir -p /tmp/opencode/phase3-golden/synthetic && ./build/tests/ninfer_qwen3_5_text_context_tp2_test write /tmp/opencode/phase3-golden/synthetic
```

Result: exit 0, written to `/tmp/opencode/phase3-golden/synthetic/model.ninfer` (3,300,141,824 bytes).

### Host-test gaps / failures

- No D-08 test failed and no new test code was added (D-08).
- No concrete host-test coverage gap was exposed by this run.

### Repository guards

- `python3 tools/check_docs.py` -> `check_docs: 126 flags, 69 variables, 22 recipes documented`
- `python3 -B tools/check_ratchets.py` -> exit 0
- `git diff --check` -> clean

## TP2 Gate Evidence

### Hardware and context

- GPUs: **2x RTX 5060 Ti 16 GB** (`NVIDIA GeForce RTX 5060 Ti`, 16311 MiB each)
- Driver: `615.71.09`; CUDA toolkit: `Cuda compilation tools, release 13.1, V13.1.115` (`sm_120a`)
- GPU P2P topology: `nvidia-smi topo -p2p r` reports `OK` in both directions (`GPU0 -> GPU1`, `GPU1 -> GPU0`)
- Clocks reported by the gate at each run: `2647 MHz 2647 MHz`
- Toolchain: `g++ 13.3.0`, `cmake 3.28.3`, `ninja 1.11.1`, `python 3.12.3`
- Artifacts used (explicit paths): `GATE_ARTIFACT=/data/work/capy-swap/models/27b/qwen3_8_27b_quasar_nvfp4.ninfer`, `GATE_CORPUS=eval/corpora/perplexity-1m/manifest.json`, `GATE_GOLDEN_MODEL=/tmp/opencode/phase3-golden/synthetic/model.ninfer`, `GATE_TEST_ARTIFACT=/data/work/capy-swap/models/27b/qwen3_8_27b_quasar_nvfp4.ninfer`
- Gate source tree at each run: build HEAD `5cedd32f`, `dirty=20` (includes the preserved uncommitted Phase 2 review fixes); invocations were run sequentially with idle GPUs.
- All three invocations used `--stages shards,ctest,golden,ppl` and never passed `--record`.
- The `ctest` stage used `GATE_CTEST_EXCLUDE` to exclude exactly the six tests that fail solely because the available QUASAR artifact lacks the DFlash2 (`_df2nv`) component (see Artifact-missing gaps below).

Shared exclusion regex used for the three invocations:

```bash
GATE_CTEST_EXCLUDE='^(ninfer_qwen3_5_dflash2_real_test|ninfer_qwen3_5_dflash_prefill_real_test|ninfer_qwen3_5_engine_tp2_real_test|ninfer_qwen3_5_engine_dflash2_tp2_real_test|ninfer_qwen3_5_engine_dflash2_tp2_eager_real_test|ninfer_qwen3_5_engine_vision_tp2_dflash2_real_test)$'
```

### Invocation 1 — default (`build/gate/phase3-default`)

Command (verbatim):

```bash
GATE_ARTIFACT=/data/work/capy-swap/models/27b/qwen3_8_27b_quasar_nvfp4.ninfer \
GATE_CORPUS=eval/corpora/perplexity-1m/manifest.json \
GATE_GOLDEN_MODEL=/tmp/opencode/phase3-golden/synthetic/model.ninfer \
GATE_TEST_ARTIFACT=/data/work/capy-swap/models/27b/qwen3_8_27b_quasar_nvfp4.ninfer \
GATE_CTEST_EXCLUDE='^(ninfer_qwen3_5_dflash2_real_test|ninfer_qwen3_5_dflash_prefill_real_test|ninfer_qwen3_5_engine_tp2_real_test|ninfer_qwen3_5_engine_dflash2_tp2_real_test|ninfer_qwen3_5_engine_dflash2_tp2_eager_real_test|ninfer_qwen3_5_engine_vision_tp2_dflash2_real_test)$' \
tools/tp2/gate.sh --stages shards,ctest,golden,ppl --out build/gate/phase3-default build tools/tp2/reference
```

Verbatim `build/gate/phase3-default/summary.txt`:

```text
[2026-12-26 19:49:26] gate CHECK | build /data/projects/capy-flash/build | ref /data/projects/capy-flash/tools/tp2/reference | out /data/projects/capy-flash/build/gate/phase3-default | src 5cedd32f dirty=20 | stages shards,ctest,golden,ppl
[2026-12-26 19:49:26] clocks 2647 MHz 2647 MHz 
[2026-12-26 19:49:26] shards   PASS  shard sources: OK (4 translation units)
[2026-12-26 20:27:54] ctest    PASS  100% tests passed, 0 tests failed out of 420; tp2 tests passed: 12; 2308 s
[2026-12-26 20:28:27] golden   PASS  3/3 identical (6a252462)
[2026-12-26 20:30:16] ppl-64k  PASS  4.133481, 5 lines identical (109 s)
[2026-12-26 20:32:08] ppl-4k   PASS  4.385905, 5 lines identical (112 s)
[2026-12-26 20:32:08] RESULT PASS
```

First default attempt (before the artifact-forced exclusion) ran the same stages without `GATE_CTEST_EXCLUDE` and reported `99% tests passed, 6 tests failed out of 426`; all six failures printed `Qwen3.5 config: missing component dflash2` (`ninfer_qwen3_5_dflash2_real_test`, `ninfer_qwen3_5_dflash_prefill_real_test`, `ninfer_qwen3_5_engine_tp2_real_test`, `ninfer_qwen3_5_engine_dflash2_tp2_real_test`, `ninfer_qwen3_5_engine_dflash2_tp2_eager_real_test`, `ninfer_qwen3_5_engine_vision_tp2_dflash2_real_test`). That attempt's shards/golden/ppl stages passed; the run was then repeated with the exact exclusion above.

### Invocation 2 — `GATE_EXTRA_FLAGS="--no-tp-p2p"` (`build/gate/phase3-no-tp-p2p`)

Command (verbatim):

```bash
GATE_ARTIFACT=/data/work/capy-swap/models/27b/qwen3_8_27b_quasar_nvfp4.ninfer \
GATE_CORPUS=eval/corpora/perplexity-1m/manifest.json \
GATE_GOLDEN_MODEL=/tmp/opencode/phase3-golden/synthetic/model.ninfer \
GATE_TEST_ARTIFACT=/data/work/capy-swap/models/27b/qwen3_8_27b_quasar_nvfp4.ninfer \
GATE_CTEST_EXCLUDE='^(ninfer_qwen3_5_dflash2_real_test|ninfer_qwen3_5_dflash_prefill_real_test|ninfer_qwen3_5_engine_tp2_real_test|ninfer_qwen3_5_engine_dflash2_tp2_real_test|ninfer_qwen3_5_engine_dflash2_tp2_eager_real_test|ninfer_qwen3_5_engine_vision_tp2_dflash2_real_test)$' \
GATE_EXTRA_FLAGS="--no-tp-p2p" \
tools/tp2/gate.sh --stages shards,ctest,golden,ppl --out build/gate/phase3-no-tp-p2p build tools/tp2/reference
```

Verbatim `build/gate/phase3-no-tp-p2p/summary.txt` (the long ctest failure-name tail on the `ctest` line is trimmed here for readability; the full line is in the file):

```text
[2026-12-26 20:32:29] gate CHECK | build /data/projects/capy-flash/build | ref /data/projects/capy-flash/tools/tp2/reference | out /data/projects/capy-flash/build/gate/phase3-no-tp-p2p | src 5cedd32f dirty=20 | stages shards,ctest,golden,ppl
[2026-12-26 20:32:29] clocks 2647 MHz 2647 MHz 
[2026-12-26 20:32:29] extra flags: --no-tp-p2p
[2026-12-26 20:32:30] shards   PASS  shard sources: OK (4 translation units)
[2026-12-26 21:11:20] ctest    FAIL  99% tests passed, 1 tests failed out of 420; [failure-name list elided; actual failing test: ninfer_disk_kv_cache_test]
[2026-12-26 21:11:20] golden   FAIL  runner failed, see /data/projects/capy-flash/build/gate/phase3-no-tp-p2p/golden.log
[2026-12-26 21:13:10] ppl-64k  PASS  4.133481, 5 lines identical (110 s)
[2026-12-26 21:15:07] ppl-4k   PASS  4.385905, 5 lines identical (117 s)
[2026-12-26 21:15:07] RESULT FAIL
```

Failure analysis (no pass fabricated):

- **ctest (`ninfer_disk_kv_cache_test` only):** `Subprocess aborted` with an uncaught `std::filesystem::filesystem_error` from `directory_bytes()` calling `file_size()` on a `.nkvb.tmp.<pid>` file during `test_free` (the test's `free_bytes` callback iterates the directory concurrently with the cache worker's temp-file rename/remove). This is a pre-existing test race unrelated to P2P/artifact/CMake. Isolated re-run `ctest --test-dir build --output-on-failure -R '^ninfer_disk_kv_cache_test$'` reported `1/1 Passed` (0.56 s). Recorded as a flaky host-test gap; it did not fail in Invocation 1 or Invocation 3 (both 420/420 passed).
- **golden:** failed because the synthetic `build/apps/ninfer-tp1-golden` runner does not accept `--no-tp-p2p` (`golden.log`: `usage: .../ninfer-tp1-golden ARTIFACT --prompt-tokens N ... [--embedding-host]`); `GATE_EXTRA_FLAGS` is appended to the golden runner command by `gate.sh`, and the runner exits with usage. The tp 1 product path ignores P2P configuration anyway; this is a gate/tool limitation, not a product behavior failure. The default and `NINFER_TP_P2P=off` invocations produced identical golden ids (`6a252462`) matching the reference.
- **ppl:** both `ppl-64k` and `ppl-4k` PASS identically to the reference and to the other invocations, showing the `--no-tp-p2p` flag reaches `ninfer-perplexity` and changes no printed digit.

### Invocation 3 — `NINFER_TP_P2P=off` (`build/gate/phase3-env-off`)

Command (verbatim):

```bash
NINFER_TP_P2P=off \
GATE_ARTIFACT=/data/work/capy-swap/models/27b/qwen3_8_27b_quasar_nvfp4.ninfer \
GATE_CORPUS=eval/corpora/perplexity-1m/manifest.json \
GATE_GOLDEN_MODEL=/tmp/opencode/phase3-golden/synthetic/model.ninfer \
GATE_TEST_ARTIFACT=/data/work/capy-swap/models/27b/qwen3_8_27b_quasar_nvfp4.ninfer \
GATE_CTEST_EXCLUDE='^(ninfer_qwen3_5_dflash2_real_test|ninfer_qwen3_5_dflash_prefill_real_test|ninfer_qwen3_5_engine_tp2_real_test|ninfer_qwen3_5_engine_dflash2_tp2_real_test|ninfer_qwen3_5_engine_dflash2_tp2_eager_real_test|ninfer_qwen3_5_engine_vision_tp2_dflash2_real_test)$' \
tools/tp2/gate.sh --stages shards,ctest,golden,ppl --out build/gate/phase3-env-off build tools/tp2/reference
```

Verbatim `build/gate/phase3-env-off/summary.txt`:

```text
[2026-12-26 21:15:33] gate CHECK | build /data/projects/capy-flash/build | ref /data/projects/capy-flash/tools/tp2/reference | out /data/projects/capy-flash/build/gate/phase3-env-off | src 5cedd32f dirty=20 | stages shards,ctest,golden,ppl
[2026-12-26 21:15:33] clocks 2647 MHz 2647 MHz 
[2026-12-26 21:15:33] shards   PASS  shard sources: OK (4 translation units)
[2026-12-26 21:54:05] ctest    PASS  100% tests passed, 0 tests failed out of 420; tp2 tests passed: 12; 2312 s
[2026-12-26 21:54:39] golden   PASS  3/3 identical (6a252462)
[2026-12-26 21:56:29] ppl-64k  PASS  4.133481, 5 lines identical (110 s)
[2026-12-26 21:58:26] ppl-4k   PASS  4.385905, 5 lines identical (117 s)
[2026-12-26 21:58:26] RESULT PASS
```

### Artifact-missing and stage gaps

- **Artifact-missing — `greedy` stage:** not run; requires the `_mtpnv` artifact (`$HOME/ninfer-artifacts/qwen3_8_27b_quasar_nvfp4_mtpnv.ninfer`), which is absent on this machine. Never reported as a pass.
- **Artifact-missing — `dflash2` stage:** not run; requires the `_df2nv` artifact (`$HOME/ninfer-artifacts/qwen3_8_27b_quasar_nvfp4_df2nv.ninfer`), which is absent on this machine. Never reported as a pass.
- **Artifact-missing — ctest exclusions:** the six tests listed in `GATE_CTEST_EXCLUDE` fail with `Qwen3.5 config: missing component dflash2` under the available base QUASAR artifact; they are excluded and remain an artifact-missing gap (never reported as passes). The `ninfer_qwen3_5_engine_tp2_real_test` exclusion also removes its non-DFlash2 sub-checks from gate coverage; those sub-checks passed in the full non-excluded first attempt before its DFlash2 sub-check failed.
- **Gate/tool gap — `--no-tp-p2p` golden invocation:** resolved in 03-05 (tp 1 golden runner accepts `--no-tp-p2p` as a no-op; `build/gate/phase3-no-tp-p2p/summary.txt` now `RESULT PASS`, prior failing summary preserved as `summary.pre-fix.txt`).
- **Flaky host test — `ninfer_disk_kv_cache_test`:** resolved in 03-05 (race-safe `directory_bytes` using `std::error_code` overloads; 50/50 stress runs and the `--no-tp-p2p` gate ctest stage 420/420 passed).

### 2x RTX 5070 Ti reference comparison (D-09)

- The tracked reference `tools/tp2/reference` was recorded on two RTX 5070 Ti without P2P (`tools/tp2/reference/summary.txt`).
- No board/reference mismatch was observed in the measured stages: `golden` produced `3/3 identical (6a252462)` in the default and `NINFER_TP_P2P=off` invocations, and both `ppl-64k` (`4.133481`) and `ppl-4k` (`4.385905`) tables were byte-identical to the reference in all three invocations (5 lines identical each). The `--no-tp-p2p` invocation's ppl tables were also identical to the reference, confirming timing-only/token-equivalent behavior for the measured perplexity workload.
- Because golden/ppl matched the 5070 Ti reference on the 5060 Ti board, no board-specific text/value mismatch investigation was necessary. No `--record` was used, and `git status --porcelain -- tools/tp2/reference` was empty (tracked reference unchanged).

### Hardware scope conclusion (D-01)

- The P2P disable toggle is timing-only with token-equivalent outputs, verified by the 2x RTX 5060 Ti driver-level runs in the moved reports (`docs/reports/p2p-prefill-decode-comparison.md`, `docs/reports/p2p-toggle-regression-summary.md`, `docs/reports/qwen4-decode-investigation.md`) and by the default-present `ppl`/`golden` gate evidence above.
- Hardware scope: the maintainer **2x RTX 5070 Ti** pair lacks P2P, and other boards remain unverified. No exhaustive bit-identity claim is made.
- No new permanent verification-summary document was added under `docs/` (D-10); this GSD phase artifact holds the consolidated evidence.

---

_Verified: 2026-12-27T16:55:49Z_
_Verifier: the agent (gsd-verifier)_
