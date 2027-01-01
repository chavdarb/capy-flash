// Real artifacts on two devices: a captured tensor-parallel exchange that times out while serving
// fails only the request it ran for, and the server keeps serving on the stepped-down transport
// with the same tokens. When the step-down itself fails, the Engine fails and the request is not
// told that the server keeps serving. Runs on NINFER_TEST_ARTIFACT (Qwen3.8-27B) and on
// NINFER_TEST_QWEN4_ARTIFACT (synthetic Flash-Next), each when set. The smaller Flash-Next fixture
// also checks host probe rejection, handled P2P diagnostics, and a failed synchronization during
// replacement setup directly through Engine startup.
//
// NINFER_TEST_QWEN4_35B_ARTIFACT checks the device-specific cases: ordinary and MTP serving
// recovery through host storage to copies, and device startup probe rejection with P2P still on.
//
// Under WSL2 the pinned-host mailbox occasionally hangs mid-service: the waiting rank gives up
// after a bounded spin and sets the mailbox's sticky hang word, and the check after the step
// throws. The hang is injected the same way, by a link-time wrapper around
// PeerMailbox::hang_reported() that sets the real hang word once when armed: once during a
// streamed answer's decode, once at the first check of a later request. Each is armed
// only after the previous step-down finished (a completed request), since an injection during the
// capture itself is not a hang an exchange can produce. A second server injects one hang and makes
// the step-down fail, through a link-time wrapper around Program::recover_peer_transport(). The
// wrappers affect only this test executable; the production path has no fault hooks.
#include "ninfer/engine.h"
#include "ninfer/ops/peer_mailbox.h"
#include "product/logging/logging.h"
#include "serve/generation_service.h"
#include "serve/http_server.h"
#include "serve/serve_options.h"

#include <cuda_runtime.h>
#include <httplib.h>
#include <nlohmann/json.hpp>

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

std::atomic<bool> g_armed{false};
std::atomic<int> g_injected{0};
std::atomic<bool> g_fail_step_down{false};
std::atomic<int> g_step_downs_failed{0};
std::atomic<bool> g_fail_p2p_attribute{false};
std::atomic<int> g_p2p_attributes_failed{0};
std::atomic<int> g_host_mailboxes_until_failure{0};
std::atomic<bool> g_fail_sync_armed{false};
std::atomic<int> g_sync_failures_injected{0};

} // namespace

extern "C" {
bool __real__ZNK6ninfer3ops11PeerMailbox13hang_reportedEv(const ninfer::ops::PeerMailbox* self);
// std::string ninfer::models::context::Program::recover_peer_transport() (Itanium ABI: the
// returned string's address, then `this`, as for a free function of `this`).
std::string __real__ZN6ninfer6models7context7Program22recover_peer_transportB5cxx11Ev(void* self);
void __real__ZN6ninfer3ops11PeerMailboxC1ERKNS_16ExecutionContextEmimNS0_14MailboxStorageE(
    ninfer::ops::PeerMailbox* self, const ninfer::ExecutionContext& execution,
    std::size_t slot_bytes, int slots, std::size_t wide_slot_bytes,
    ninfer::ops::MailboxStorage storage);
cudaError_t CUDARTAPI __real_cudaDeviceGetP2PAttribute(int* value, cudaDeviceP2PAttr attr,
                                                       int src_device, int dst_device);
cudaError_t CUDARTAPI __real_cudaDeviceSynchronize(void);

std::string __wrap__ZN6ninfer6models7context7Program22recover_peer_transportB5cxx11Ev(void* self) {
    if (g_fail_step_down.exchange(false)) {
        g_step_downs_failed.fetch_add(1);
        throw std::runtime_error("injected: the transport could not step down");
    }
    return __real__ZN6ninfer6models7context7Program22recover_peer_transportB5cxx11Ev(self);
}

// ninfer::ops::PeerMailbox::hang_reported() const
bool __wrap__ZNK6ninfer3ops11PeerMailbox13hang_reportedEv(const ninfer::ops::PeerMailbox* self) {
    if (g_armed.exchange(false)) {
        // What a poller that gave up does: the sticky word, seen by every later check.
        const_cast<ninfer::ops::PeerMailbox*>(self)->report_hang();
        g_injected.fetch_add(1);
    }
    return __real__ZNK6ninfer3ops11PeerMailbox13hang_reportedEv(self);
}

// A fabricated diagnostic P2P-attribute failure: latch a non-fatal runtime error without doing an
// illegal GPU operation, then report a handled status. Without clearing it, a later unrelated
// CUDA_CHECK(cudaGetLastError()) would abort.
cudaError_t CUDARTAPI __wrap_cudaDeviceGetP2PAttribute(int* value, cudaDeviceP2PAttr attr,
                                                       int src_device, int dst_device) {
    if (g_fail_p2p_attribute.exchange(false)) {
        (void)cudaSetDevice(-1);
        g_p2p_attributes_failed.fetch_add(1);
        return cudaErrorInvalidValue;
    }
    return __real_cudaDeviceGetP2PAttribute(value, attr, src_device, dst_device);
}

// The setup synchronization check must inspect both ranks. Only device 1 fails here, so a check
// that samples rank 0 alone (or ignores the status) would continue on the fallback chain.
cudaError_t CUDARTAPI __wrap_cudaDeviceSynchronize(void) {
    if (g_fail_sync_armed.load()) {
        int device = -1;
        if (cudaGetDevice(&device) == cudaSuccess && device == 1) {
            g_fail_sync_armed.store(false);
            g_sync_failures_injected.fetch_add(1);
            return cudaErrorInvalidValue;
        }
    }
    return __real_cudaDeviceSynchronize();
}

void __wrap__ZN6ninfer3ops11PeerMailboxC1ERKNS_16ExecutionContextEmimNS0_14MailboxStorageE(
    ninfer::ops::PeerMailbox* self, const ninfer::ExecutionContext& execution,
    std::size_t slot_bytes, int slots, std::size_t wide_slot_bytes,
    ninfer::ops::MailboxStorage storage) {
    // Let Flash-Next build the initial host mailbox. Fail the replacement that it tries to
    // construct after the injected hang in the first MTP graph launch.
    if (storage == ninfer::ops::MailboxStorage::Host && g_host_mailboxes_until_failure.load() > 0 &&
        g_host_mailboxes_until_failure.fetch_sub(1) == 1) {
        g_fail_sync_armed.store(true);
        throw std::runtime_error("injected: host mailbox replacement setup failure");
    }
    __real__ZN6ninfer3ops11PeerMailboxC1ERKNS_16ExecutionContextEmimNS0_14MailboxStorageE(
        self, execution, slot_bytes, slots, wide_slot_bytes, storage);
}
}

namespace {

using Json = nlohmann::json;

int check(bool condition, const std::string& message) {
    if (condition) { return 0; }
    std::cerr << "FAIL: " << message << '\n';
    return 1;
}

Json chat_body(const std::string& model, bool stream) {
    return {{"model", model},
            {"messages", Json::array({{{"role", "user"},
                                       {"content", "Write a short poem about the sea, then explain "
                                                   "its imagery in a few sentences."}}})},
            {"max_tokens", 96},
            {"stream", stream}};
}

// Stops the server, then joins its accept loop and the watchdog, however the case ends.
class ServerThreads {
public:
    ServerThreads(ninfer::serve::HttpServer& server, std::atomic<bool>& done)
        : server_(server), done_(done) {}

    ServerThreads(const ServerThreads&)            = delete;
    ServerThreads& operator=(const ServerThreads&) = delete;

    ~ServerThreads() { join(); }

    // Waits until the accept loop ends by itself (an Engine failure stops it; the watchdog stops
    // the server after 300 s).
    void await_listener() {
        if (listener.joinable()) { listener.join(); }
    }

    void join() noexcept {
        done_.store(true);
        try {
            server_.stop();
        } catch (...) {}
        if (listener.joinable()) { listener.join(); }
        if (watchdog.joinable()) { watchdog.join(); }
    }

    std::thread listener;
    std::thread watchdog;

private:
    ninfer::serve::HttpServer& server_;
    std::atomic<bool>& done_;
};

enum class StartupCase { RejectDevice, RejectHost, AttributeError, FailedSetupSync };

int run_startup_case(const char* label, const char* artifact, StartupCase scenario) {
    std::cout << "== " << label << ": " << artifact << '\n';
    const bool device      = scenario == StartupCase::RejectDevice;
    const bool failed_sync = scenario == StartupCase::FailedSetupSync;
    g_fail_p2p_attribute.store(scenario == StartupCase::AttributeError);
    g_p2p_attributes_failed.store(0);
    g_host_mailboxes_until_failure.store(failed_sync ? 2 : 0);
    g_fail_sync_armed.store(false);
    g_sync_failures_injected.store(0);
    ::unsetenv("NINFER_TP_MAILBOX_PROBE");
    ::unsetenv("NINFER_TP_MAILBOX_FAULT");
    if (device) {
        ::setenv("NINFER_TP_MAILBOX_PROBE", "fail-device", 1);
    } else if (scenario == StartupCase::RejectHost) {
        ::setenv("NINFER_TP_MAILBOX_PROBE", "fail", 1);
    } else if (failed_sync) {
        // This case exercises setup during the first graph launch, independent of probe timing.
        ::setenv("NINFER_TP_MAILBOX_PROBE", "off", 1);
        ::setenv("NINFER_TP_MAILBOX_FAULT", "draft", 1);
    }

    ninfer::EngineOptions options;
    options.artifact_path = artifact;
    options.tp            = 2;
    options.devices       = {0, 1};
    options.max_context   = 512;
    options.kv_capacity   = ninfer::KvCapacityPolicy::explicit_capacity(512);
    if (device) { options.routed_experts.backend = ninfer::RoutedExpertBackend::Resident; }
    if (failed_sync) {
        options.speculative.backend      = ninfer::SpeculativeBackend::Mtp;
        options.speculative.draft_tokens = 3;
    }

    int failures = 0;
    try {
        ninfer::Engine engine(options);
        const auto load = engine.load_summary();
        if (device && !load.peer_access) {
            std::cout << "skip: direct peer access is not enabled for the device mailbox\n";
            return 77;
        }
        std::cout << "startup transport: " << load.tp_transport
                  << " | mailbox storage: " << load.tp_mailbox_storage
                  << " | native atomics: " << load.tp_native_atomic_supported
                  << " | fallback: " << load.tp_mailbox_fallback << '\n';
        switch (scenario) {
        case StartupCase::RejectDevice:
            failures += check(
                load.tp_transport == "mailbox" && load.tp_mailbox_storage == "host" &&
                    load.tp_mailbox_fallback.starts_with("the device mailbox startup probe") &&
                    load.tp_mailbox_fallback.find("; then ") == std::string::npos,
                "device probe rejection did not keep the host mailbox");
            break;
        case StartupCase::RejectHost:
            failures +=
                check(load.tp_transport == "copies" && load.tp_mailbox_storage.empty() &&
                          load.tp_mailbox_fallback.starts_with("the host mailbox startup probe"),
                      "host probe rejection did not select copies");
            break;
        case StartupCase::AttributeError:
            failures +=
                check(g_p2p_attributes_failed.load() == 1, "attribute fault was not injected");
            failures +=
                check(load.tp_transport == "mailbox" && load.tp_mailbox_storage == "host" &&
                          load.tp_native_atomic_supported == -1 && load.tp_mailbox_fallback.empty(),
                      "a handled attribute error disturbed the host mailbox");
            break;
        case StartupCase::FailedSetupSync:
            failures +=
                check(false, "startup continued after a failed mailbox setup synchronization");
            break;
        }
    } catch (const std::exception& error) {
        if (!failed_sync) {
            std::cerr << "FAIL: startup: " << error.what() << '\n';
            return 1;
        }
        const std::string message = error.what();
        failures += check(g_sync_failures_injected.load() == 1,
                          "replacement setup did not reach the injected rank-1 synchronization");
        failures += check(
            message.find("injected: host mailbox replacement setup failure") != std::string::npos &&
                message.find("cudaDeviceSynchronize failed on device 1: cudaErrorInvalidValue") !=
                    std::string::npos,
            "setup synchronization failure lost its context: " + message);
    }
    std::cout << (failures == 0 ? "PASS " : "FAIL ") << label << '\n';
    return failures == 0 ? 0 : 1;
}

enum class Scenario { Recovery, FailedStepDown };

// One server on `artifact`: 0 PASS, 1 FAIL, 77 when the expected mailbox is unavailable.
int run_case(const std::string& label, const std::string& artifact, int port_offset, bool qwen4,
             bool device_mailbox, bool speculative, Scenario scenario) {
    std::cout << "== " << label << ": " << artifact << '\n';
    g_armed.store(false);
    g_injected.store(0);
    g_fail_step_down.store(false);
    g_step_downs_failed.store(0);
    ::unsetenv("NINFER_TP_MAILBOX_PROBE");
    ::unsetenv("NINFER_TP_MAILBOX_FAULT");
    int port_number = 18091;
    if (const char* env = std::getenv("NINFER_TEST_PORT"); env != nullptr && *env != '\0') {
        port_number = std::atoi(env);
    }
    std::string port = std::to_string(port_number + port_offset);
    // MTP, so the transport has two steps below the mailbox: the draft phase on the copies,
    // then the copies everywhere. The Engine starts on the mailbox where the startup probe
    // passes (native Linux); elsewhere the test has nothing to check.
    std::vector<std::string> args = {"ninfer-serve",
                                     artifact,
                                     "--host",
                                     "127.0.0.1",
                                     "--port",
                                     port,
                                     "--tp",
                                     "2",
                                     "--devices",
                                     "0,1",
                                     "--max-context",
                                     "4096",
                                     "--kv-capacity",
                                     "4096",
                                     "--max-concurrency",
                                     "1",
                                     "--log-stats-interval-ms",
                                     "0",
                                     "--greedy"};
    if (speculative) { args.insert(args.end(), {"--spec", "mtp", "--draft-tokens", "3"}); }
    if (device_mailbox) {
        // The qualified Qwen4-35B-A3B shape with every routed expert resident in VRAM (the
        // 35b-a3b profile's placement), so the small context needs no offload cache.
        args.insert(args.end(), {"--experts", "resident"});
    }
    std::vector<char*> argv;
    for (std::string& arg : args) { argv.push_back(arg.data()); }
    ninfer::serve::ServeOptions options =
        ninfer::serve::parse_serve_options(static_cast<int>(argv.size()), argv.data());

    ninfer::product::LoggingRuntime logging(
        {.logger_name  = std::string("ninfer-serve-test-") + label,
         .level        = options.log_level,
         .presentation = ninfer::product::LogPresentation::Service});

    int failures = 0;
    try {
        ninfer::serve::HttpServer server(options, logging.logger());
        if (!server.bind()) {
            std::cerr << "FAIL: could not bind 127.0.0.1:" << options.port << '\n';
            return 1;
        }
        // Qwen4Exp: which routed experts are resident on the GPUs depends on copy timing, and a
        // resident and a missing expert are computed on different devices; the documented
        // validation switch freezes the residency so that answers compare exactly.
        if (qwen4) {
            ::setenv("NINFER_QWEN4_VALIDATION", "1", 1);
            ::setenv("NINFER_QWEN4_EXPERT_FREEZE", "all", 1);
        }
        ninfer::serve::GenerationService service(options);
        service.warmup();
        server.attach(service);
        const ninfer::LoadSummary load = service.load_summary();
        const char* expected_storage   = device_mailbox ? "device" : "host";
        if (load.tp_transport != "mailbox" || load.tp_mailbox_storage != expected_storage) {
            std::cout << "skip: expected " << expected_storage << " mailbox, got '"
                      << load.tp_transport << "' / '" << load.tp_mailbox_storage << "'\n";
            return 77;
        }
        std::cout << "startup transport: " << load.tp_transport
                  << " | mailbox storage: " << load.tp_mailbox_storage << '\n';

        std::atomic<bool> listened{false};
        std::atomic<bool> timed_out{false};
        std::atomic<bool> done{false};
        ServerThreads threads(server, done);
        threads.listener = std::thread([&] { listened.store(server.listen()); });
        threads.watchdog = std::thread([&] {
            for (int i = 0; i < 3000 && !done.load(); ++i) {
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
            }
            if (!done.load()) {
                timed_out.store(true);
                server.stop();
            }
        });

        httplib::Client client("127.0.0.1", options.port);
        client.set_connection_timeout(5, 0);
        client.set_read_timeout(180, 0);
        bool healthy = false;
        for (int i = 0; i < 100 && !healthy; ++i) {
            if (auto res = client.Get("/health"); res && res->status == 200) {
                healthy = Json::parse(res->body).value("status", "") == "ok";
            } else {
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
            }
        }
        failures += check(healthy, "/health did not report ok before the hangs");
        const std::string model = server.public_model_id();

        const auto complete = [&](const char* stage) -> std::string {
            auto res = client.Post("/v1/chat/completions", chat_body(model, false).dump(),
                                   "application/json");
            if (!res || res->status != 200) {
                failures +=
                    check(false, std::string(stage) + ": request did not complete (" +
                                     (res ? std::to_string(res->status) : "no response") + ")");
                return {};
            }
            const Json reply    = Json::parse(res->body);
            const Json& message = reply.at("choices").at(0).at("message");
            return message.value("reasoning_content", "") + "\n--\n" + message.value("content", "");
        };

        if (scenario == Scenario::FailedStepDown) {
            // One hang during a streamed answer's decode, and its step-down fails: the Engine
            // fails, and the stream ends with that failure, not with the promise of a server that
            // keeps serving.
            std::string streamed;
            int chunks = 0;
            (void)client.Post("/v1/chat/completions", {}, chat_body(model, true).dump(),
                              "application/json", [&](const char* data, std::size_t length) {
                                  streamed.append(data, length);
                                  if (++chunks == 4) {
                                      g_fail_step_down.store(true);
                                      g_armed.store(true);
                                  }
                                  return true;
                              });
            const std::string tail =
                streamed.substr(streamed.size() > 400 ? streamed.size() - 400 : 0);
            failures += check(g_injected.load() == 1, "the hang was never injected");
            failures += check(g_step_downs_failed.load() == 1, "the step-down was never attempted");
            failures +=
                check(streamed.find("\"error\"") != std::string::npos,
                      "the stream whose step-down failed did not end with an error: " + tail);
            failures += check(streamed.find("keeps serving") == std::string::npos,
                              "the stream whose step-down failed was told that the server keeps "
                              "serving: " +
                                  tail);
            threads.await_listener();
            failures += check(server.engine_failed(), "the Engine did not fail");
        } else {
            // The answer on the mailbox.
            const std::string reference = complete("reference on the mailbox");
            failures += check(reference.size() > 4, "the reference answer is empty");

            // 1. Decode: the hang word is set after the streamed answer's first tokens arrived.
            std::string streamed;
            int chunks = 0;
            auto stream =
                client.Post("/v1/chat/completions", {}, chat_body(model, true).dump(),
                            "application/json", [&](const char* data, std::size_t length) {
                                streamed.append(data, length);
                                if (++chunks == 4) { g_armed.store(true); }
                                return true;
                            });
            failures += check(g_injected.load() == 1, "the decode hang was never injected");
            failures +=
                check(static_cast<bool>(stream), "the streamed request lost its connection");
            failures +=
                check(streamed.find("service_unavailable") != std::string::npos,
                      "the hung stream did not end with a service_unavailable error: " +
                          streamed.substr(streamed.size() > 400 ? streamed.size() - 400 : 0));
            failures += check(streamed.find("\"finish_reason\":\"length\"") == std::string::npos &&
                                  streamed.find("\"finish_reason\":\"stop\"") == std::string::npos,
                              "the hung stream finished as a normal answer");
            failures += check(service.is_available() && !server.engine_failed(),
                              "the Engine failed after the decode hang");
            // The failed request completes before the graphs are captured again. The next one
            // runs on the replacement host mailbox, with draft on copies if speculative.
            failures +=
                check(complete("answer after the first step-down") == reference,
                      "the answer after the first step-down differs from the mailbox answer");
            if (device_mailbox) {
                // The device mailbox steps down to the host mailbox first, not to the copies.
                const ninfer::LoadSummary stepped = service.load_summary();
                const std::string expected_transport =
                    speculative ? "mailbox, MTP draft on copies" : "mailbox";
                failures += check(stepped.tp_mailbox_storage == "host",
                                  "the device mailbox did not step down to host storage: '" +
                                      stepped.tp_mailbox_storage + "'");
                failures +=
                    check(stepped.tp_transport == expected_transport,
                          "the first step-down left the transport '" + stepped.tp_transport +
                              "', expected '" + expected_transport + "'");
                failures += check(stepped.tp_mailbox_fallback.find(
                                      "device mailbox exchange timed out") != std::string::npos,
                                  "the first step-down reason does not name the device mailbox: '" +
                                      stepped.tp_mailbox_fallback + "'");
            }

            // 2. The next request: the hang word is set at its first synchronization. Its prompt
            // runs eager on the staged copies, which never use the mailbox, so a real hang can
            // surface there only from earlier captured work; the first check of its own comes in
            // its first decode round.
            g_armed.store(true);
            auto hung = client.Post("/v1/chat/completions", chat_body(model, false).dump(),
                                    "application/json");
            failures += check(g_injected.load() == 2, "the second hang was never injected");
            failures +=
                check(hung && hung->status == 503,
                      "the request that hung did not fail with 503 (" +
                          (hung ? std::to_string(hung->status) : std::string("no response")) + ")");
            failures += check(service.is_available() && !server.engine_failed(),
                              "the Engine failed after the second hang");

            // 3. Served again, now on the copies everywhere (no mailbox is left to hang), with the
            // tokens of the mailbox: the transports combine with the same arithmetic.
            g_armed.store(true);
            const std::string after = complete("answer after the two step-downs");
            failures +=
                check(g_injected.load() == 2, "a mailbox was still attached after two hangs");
            g_armed.store(false);
            failures += check(after == reference,
                              "the answer after the step-downs differs from the mailbox answer");
            if (device_mailbox) {
                // The host mailbox hung too: no mailbox storage is left, only the copies.
                const ninfer::LoadSummary copies = service.load_summary();
                failures += check(copies.tp_mailbox_storage.empty(),
                                  "a mailbox storage survived two hangs: '" +
                                      copies.tp_mailbox_storage + "'");
                failures +=
                    check(copies.tp_transport == "copies",
                          "the second step-down left the transport '" + copies.tp_transport + "'");
                failures +=
                    check(copies.tp_mailbox_fallback.find("device mailbox exchange timed out") !=
                                  std::string::npos &&
                              copies.tp_mailbox_fallback.find("host mailbox exchange timed out") !=
                                  std::string::npos,
                          "the step-down reasons do not name both storages: '" +
                              copies.tp_mailbox_fallback + "'");
            }
            failures += check(complete("second answer after the step-downs") == reference,
                              "a second answer after the step-downs differs");
        }
        threads.join();
        failures += check(!timed_out.load(), "the test did not finish within 300 s");
        failures += check(listened.load(), "listen() reported an accept-loop failure");
    } catch (const std::exception& exception) {
        std::cerr << "FAIL: exception: " << exception.what() << '\n';
        ++failures;
    }
    std::cout << (failures == 0 ? "PASS " : "FAIL ") << label << '\n';
    return failures == 0 ? 0 : 1;
}

} // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices < 2) {
        std::cout << "skip: tensor parallelism needs two CUDA devices\n";
        return 77;
    }
    // Qwen3.8-27B (NINFER_TEST_ARTIFACT), the Qwen4Exp (Flash-Next) family
    // (NINFER_TEST_QWEN4_ARTIFACT, the synthetic artifact in CTest) and the real Qwen4-35B-A3B
    // (NINFER_TEST_QWEN4_35B_ARTIFACT, the qualified device-mailbox shape): each runs when set.
    int ran = 0, failed = 0;
    const auto record = [&](int result) {
        if (result == 77) { return false; }
        ++ran;
        failed += result != 0 ? 1 : 0;
        return true;
    };
    const auto run_artifact = [&](const char* label, const char* variable, int offset, bool qwen4,
                                  bool device) {
        const char* artifact = std::getenv(variable);
        if (artifact == nullptr || *artifact == '\0') {
            std::cout << "skip " << label << ": " << variable << " is not set\n";
            return;
        }
        const auto run = [&](const std::string& case_label, int case_offset, bool speculative,
                             Scenario scenario) {
            return record(
                run_case(case_label, artifact, case_offset, qwen4, device, speculative, scenario));
        };
        if (!device) {
            if (!run(label, offset, true, Scenario::Recovery)) { return; }
            (void)run(std::string(label) + " failed step-down", offset + 2, true,
                      Scenario::FailedStepDown);
            return;
        }
        // The qualified-shape case checks the storage step-downs; a failed step-down is
        // storage-agnostic and the other artifacts cover it.
        if (!run(label, offset, true, Scenario::Recovery)) { return; }
        (void)run(std::string(label) + " ordinary", offset + 6, false, Scenario::Recovery);
    };
    run_artifact("qwen3.8-27b", "NINFER_TEST_ARTIFACT", 0, false, false);
    run_artifact("qwen4exp", "NINFER_TEST_QWEN4_ARTIFACT", 1, true, false);
    run_artifact("qwen4-35b-a3b", "NINFER_TEST_QWEN4_35B_ARTIFACT", 4, true, true);
    if (const char* artifact = std::getenv("NINFER_TEST_QWEN4_35B_ARTIFACT");
        artifact && *artifact) {
        record(run_startup_case("qwen4-35b-a3b device probe rejected", artifact,
                                StartupCase::RejectDevice));
    }
    if (const char* artifact = std::getenv("NINFER_TEST_QWEN4_ARTIFACT"); artifact && *artifact) {
        record(run_startup_case("qwen4exp host probe rejected", artifact, StartupCase::RejectHost));
        record(run_startup_case("qwen4exp P2P attribute error", artifact,
                                StartupCase::AttributeError));
        record(run_startup_case("qwen4exp failed replacement sync", artifact,
                                StartupCase::FailedSetupSync));
    }
    if (ran == 0) { return 77; }
    std::cout << (failed == 0 ? "PASS" : "FAIL") << " tensor-parallel transport recovery\n";
    return failed == 0 ? 0 : 1;
}
