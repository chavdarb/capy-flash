#include "runtime/engine/engine_options.h"

#include <cstdlib>
#include <functional>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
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
    options.purpose  = ninfer::EnginePurpose::Generation;
    options.tp       = 2;
    options.device   = 0;
    options.devices  = {0, 1};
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

    env.unset();
    ninfer::EngineOptions options = normalize_engine_options(tp2_generation());
    failures += check(options.allow_peer_access.has_value() && *options.allow_peer_access,
                      "tp 2 with NINFER_TP_P2P unset did not resolve peer access to true");

    env.set("off");
    options = normalize_engine_options(tp2_generation());
    failures += check(options.allow_peer_access.has_value() && !*options.allow_peer_access,
                      "tp 2 with NINFER_TP_P2P=off did not resolve peer access to false");

    env.set("force");
    failures +=
        check(throws_invalid_naming([&] { (void)normalize_engine_options(tp2_generation()); }),
              "tp 2 with NINFER_TP_P2P=force was not rejected naming the variable and values");

    env.set("on");
    failures += check(throws_invalid([&] { (void)normalize_engine_options(tp2_generation()); }),
                      "tp 2 with NINFER_TP_P2P=on was accepted");

    env.set("off");
    options = normalize_engine_options(tp2_causal_scoring());
    failures += check(options.allow_peer_access.has_value() && !*options.allow_peer_access,
                      "tp 2 CausalScoring did not resolve NINFER_TP_P2P before its cache early return");

    for (const std::string_view value : {"", "auto"}) {
        env.set(value);
        options = normalize_engine_options(tp2_generation());
        failures += check(options.allow_peer_access.has_value() && *options.allow_peer_access,
                          "tp 2 empty or auto NINFER_TP_P2P did not resolve peer access to true");
    }

    for (const std::string_view value :
         {"on", "force", "AUTO", "OFF", " auto", "auto ", " on", "off ", "0", "1", "yes"}) {
        env.set(value);
        failures +=
            check(throws_invalid_naming([&] { (void)normalize_engine_options(tp2_generation()); }),
                  "unsupported NINFER_TP_P2P value was not rejected naming the variable and values");
    }

    ninfer::EngineOptions explicit_true = tp2_generation();
    explicit_true.allow_peer_access     = true;
    env.set("force");
    options = normalize_engine_options(explicit_true);
    failures += check(options.allow_peer_access.has_value() && *options.allow_peer_access,
                      "explicit true at tp 2 did not skip validating a malformed environment");
    env.set("off");
    options = normalize_engine_options(explicit_true);
    failures += check(options.allow_peer_access.has_value() && *options.allow_peer_access,
                      "NINFER_TP_P2P=off overrode explicit true at tp 2");

    ninfer::EngineOptions explicit_false = tp2_generation();
    explicit_false.allow_peer_access     = false;
    env.set("force");
    options = normalize_engine_options(explicit_false);
    failures += check(options.allow_peer_access.has_value() && !*options.allow_peer_access,
                      "explicit false at tp 2 did not skip validating a malformed environment");
    env.set("auto");
    options = normalize_engine_options(explicit_false);
    failures += check(options.allow_peer_access.has_value() && !*options.allow_peer_access,
                      "NINFER_TP_P2P=auto overrode explicit false at tp 2");

    env.set("force");
    options = normalize_engine_options(tp1_generation());
    failures += check(!options.allow_peer_access.has_value(),
                      "tp 1 unset option was modified or validated against NINFER_TP_P2P");

    ninfer::EngineOptions tp1_explicit = tp1_generation();
    tp1_explicit.allow_peer_access     = false;
    options                            = normalize_engine_options(tp1_explicit);
    failures += check(options.allow_peer_access.has_value() && !*options.allow_peer_access,
                      "tp 1 explicit allow_peer_access was not preserved untouched");
    tp1_explicit.allow_peer_access = true;
    options                        = normalize_engine_options(tp1_explicit);
    failures += check(options.allow_peer_access.has_value() && *options.allow_peer_access,
                      "tp 1 explicit allow_peer_access=true was not preserved untouched");

    if (failures == 0) { std::cout << "ok\n"; }
    return failures == 0 ? 0 : 1;
}
