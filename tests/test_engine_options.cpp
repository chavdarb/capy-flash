#include "runtime/engine/engine_options.h"

#include <cstdlib>
#include <functional>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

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

bool throws_invalid_naming(const auto& operation) {
    try {
        operation();
    } catch (const std::invalid_argument& error) {
        const std::string_view message = error.what();
        return message.find("NINFER_TP_P2P") != std::string_view::npos &&
               message.find("auto") != std::string_view::npos &&
               message.find("off") != std::string_view::npos;
    }
    return false;
}

class ScopedTpP2pEnv {
public:
    ScopedTpP2pEnv() {
        const char* current = std::getenv("NINFER_TP_P2P");
        if (current != nullptr) { previous_ = current; }
        unset();
    }

    ~ScopedTpP2pEnv() {
        if (previous_) {
            ::setenv("NINFER_TP_P2P", previous_->c_str(), 1);
        } else {
            ::unsetenv("NINFER_TP_P2P");
        }
    }

    ScopedTpP2pEnv(const ScopedTpP2pEnv&)            = delete;
    ScopedTpP2pEnv& operator=(const ScopedTpP2pEnv&) = delete;

    static void unset() { ::unsetenv("NINFER_TP_P2P"); }

    static void set(std::string_view value) {
        const std::string owned(value);
        ::setenv("NINFER_TP_P2P", owned.c_str(), 1);
    }

private:
    std::optional<std::string> previous_;
};

ninfer::EngineOptions tp2_generation() {
    ninfer::EngineOptions options;
    options.purpose = ninfer::EnginePurpose::Generation;
    options.tp      = 2;
    options.device  = 0;
    options.devices = {0, 1};
    return options;
}

ninfer::EngineOptions tp2_generation_cache_disabled() {
    ninfer::EngineOptions options = tp2_generation();
    options.context_cache.enabled = false;
    return options;
}

ninfer::EngineOptions tp2_causal_scoring() {
    ninfer::EngineOptions options = tp2_generation();
    options.purpose               = ninfer::EnginePurpose::CausalScoring;
    return options;
}

ninfer::EngineOptions tp1_generation() {
    ninfer::EngineOptions options;
    options.purpose = ninfer::EnginePurpose::Generation;
    options.tp      = 1;
    return options;
}

} // namespace

int main() {
    using ninfer::runtime::normalize_engine_options;
    ScopedTpP2pEnv env;
    int failures = 0;

    const auto expect_resolved = [&](ninfer::EngineOptions options, bool expected,
                                     const char* message) {
        try {
            options = normalize_engine_options(options);
            failures += check(options.allow_peer_access.has_value() &&
                                  *options.allow_peer_access == expected,
                              message);
        } catch (const std::exception&) { failures += check(false, message); }
    };

    const auto expect_invalid_env = [&](ninfer::EngineOptions options, const char* message) {
        failures += check(throws_invalid_naming([&] { (void)normalize_engine_options(options); }),
                          message);
    };

    const auto expect_tp1_preserved = [&](ninfer::EngineOptions options,
                                          std::optional<bool> expected, const char* message) {
        try {
            options = normalize_engine_options(options);
            failures += check(options.allow_peer_access == expected, message);
        } catch (const std::exception&) { failures += check(false, message); }
    };

    // tp 2 Generation, context cache enabled, unset option: environment decides.
    env.unset();
    expect_resolved(tp2_generation(), true,
                    "tp 2 Generation with NINFER_TP_P2P unset did not resolve to true");

    for (const std::string_view value : {"", "auto"}) {
        env.unset();
        env.set(value);
        expect_resolved(tp2_generation(), true,
                        "tp 2 Generation with empty or auto NINFER_TP_P2P did not resolve to "
                        "true");
    }

    env.unset();
    env.set("off");
    expect_resolved(tp2_generation(), false,
                    "tp 2 Generation with NINFER_TP_P2P=off did not resolve to false");

    for (const std::string_view value :
         {"on", "force", "ON", "OFF", " off", "off ", "0", "1", "yes", "true"}) {
        env.unset();
        env.set(value);
        expect_invalid_env(tp2_generation(),
                           "unsupported NINFER_TP_P2P value was not rejected naming the variable "
                           "and accepted values");
    }

    // Explicit option at tp 2 skips the environment entirely, including malformed values.
    env.unset();
    env.set("off");
    {
        ninfer::EngineOptions explicit_true = tp2_generation();
        explicit_true.allow_peer_access     = true;
        expect_resolved(std::move(explicit_true), true,
                        "NINFER_TP_P2P=off overrode explicit true at tp 2");
    }
    env.unset();
    env.set("force");
    {
        ninfer::EngineOptions explicit_true = tp2_generation();
        explicit_true.allow_peer_access     = true;
        expect_resolved(std::move(explicit_true), true,
                        "explicit true at tp 2 did not skip validating a malformed environment");
    }
    env.unset();
    env.set("auto");
    {
        ninfer::EngineOptions explicit_false = tp2_generation();
        explicit_false.allow_peer_access     = false;
        expect_resolved(std::move(explicit_false), false,
                        "NINFER_TP_P2P=auto overrode explicit false at tp 2");
    }
    env.unset();
    env.set("force");
    {
        ninfer::EngineOptions explicit_false = tp2_generation();
        explicit_false.allow_peer_access     = false;
        expect_resolved(std::move(explicit_false), false,
                        "explicit false at tp 2 did not skip validating a malformed environment");
    }

    // tp 2 Generation with the context cache disabled (the ninfer CLI path): resolution must
    // happen before the disabled-cache early return.
    env.unset();
    expect_resolved(tp2_generation_cache_disabled(), true,
                    "tp 2 disabled-cache Generation with NINFER_TP_P2P unset did not resolve to "
                    "true");

    for (const std::string_view value : {"", "auto"}) {
        env.unset();
        env.set(value);
        expect_resolved(
            tp2_generation_cache_disabled(), true,
            "tp 2 disabled-cache Generation with empty or auto NINFER_TP_P2P did not resolve to "
            "true");
    }

    env.unset();
    env.set("off");
    expect_resolved(tp2_generation_cache_disabled(), false,
                    "tp 2 disabled-cache Generation with NINFER_TP_P2P=off did not resolve to "
                    "false");

    env.unset();
    env.set("force");
    expect_invalid_env(tp2_generation_cache_disabled(),
                       "tp 2 disabled-cache Generation accepted a malformed NINFER_TP_P2P before "
                       "its early return");

    // tp 2 CausalScoring (cache auto-disabled): same resolution before the early return.
    env.unset();
    env.set("off");
    expect_resolved(tp2_causal_scoring(), false,
                    "tp 2 CausalScoring did not resolve NINFER_TP_P2P before its cache early "
                    "return");

    env.unset();
    env.set("force");
    expect_invalid_env(tp2_causal_scoring(),
                       "tp 2 CausalScoring accepted a malformed NINFER_TP_P2P before its cache "
                       "early return");

    env.unset();
    env.set("off");
    {
        ninfer::EngineOptions explicit_true = tp2_causal_scoring();
        explicit_true.allow_peer_access     = true;
        expect_resolved(std::move(explicit_true), true,
                        "NINFER_TP_P2P=off overrode explicit true for tp 2 CausalScoring");
    }

    // tp 1 never reads or validates NINFER_TP_P2P and leaves the supplied field untouched.
    env.unset();
    env.set("force");
    expect_tp1_preserved(
        tp1_generation(), std::nullopt,
        "tp 1 never reads NINFER_TP_P2P: unset option was modified or validated");

    for (const bool explicit_value : {false, true}) {
        env.unset();
        env.set("force");
        ninfer::EngineOptions tp1_explicit = tp1_generation();
        tp1_explicit.allow_peer_access     = explicit_value;
        expect_tp1_preserved(
            std::move(tp1_explicit), explicit_value,
            "tp 1 never reads NINFER_TP_P2P: an explicit allow_peer_access was not preserved");
    }

    // The RAII guard starts each case from a known state and restores the ambient value.
    {
        env.unset();
        ScopedTpP2pEnv::set("off");
        const std::optional<std::string> saved_ambient = []() -> std::optional<std::string> {
            const char* current = std::getenv("NINFER_TP_P2P");
            if (current == nullptr) { return std::nullopt; }
            return std::string(current);
        }();
        {
            ScopedTpP2pEnv scoped;
            failures += check(std::getenv("NINFER_TP_P2P") == nullptr,
                              "environment guard did not clear NINFER_TP_P2P inside its scope");
            ScopedTpP2pEnv::set("force");
            expect_invalid_env(tp2_generation(),
                               "tp 2 inside a scoped environment guard accepted a malformed "
                               "NINFER_TP_P2P");
        }
        const char* restored = std::getenv("NINFER_TP_P2P");
        failures += check(saved_ambient.has_value() && restored != nullptr &&
                              *saved_ambient == restored,
                          "environment guard did not restore the previous NINFER_TP_P2P value");
        env.unset();
    }

    if (failures == 0) { std::cout << "ok\n"; }
    return failures == 0 ? 0 : 1;
}
