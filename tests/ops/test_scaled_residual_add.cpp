// Qualification for ops::scaled_residual_add (include/ninfer/ops/scaled_residual_add.h): the
// LayerScale residual update with the pinned double-rounded chain
//
//   x <- bf16_rne( f32(x) + f32( bf16_rne( f32(gamma) * f32(update) ) ) )
//
// The contract states the two rounding seams as observable semantics, so the result is bit-defined
// and the verdict is an exact BF16-bit comparison (op-development.md 6.1/6.3: exact transforms use
// an independent exact oracle and compare every observable bit; there is no tolerance). The oracle
// below is an independent evaluation of that chain: each public BF16 input is promoted to double
// exactly, every documented FP32/BF16 step takes exactly one nearest-even rounding, and the chain
// is never rounded a third time. It reproduces no kernel staging, vector packing, index walk, or
// launch geometry.
//
// GPU execution is a separate maintenance window: these cases encode the final contract, so they
// are expected to run red while the Op routes are incomplete. They compile and link now.

#include "ops/op_tester.h"

#include "ninfer/ops/scaled_residual_add.h"

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

// Counts how often the pinned double-rounded chain differs from a fused single-round chain over
// the whole suite. A fused kernel (FP32 x + gamma*update, one round) is a different function, so a
// fixture that never separates the two would make the exact verdict vacuous.
std::size_t fused_separation_count = 0;

// One nearest-even BF16 rounding of an FP32 value (op_tester.h's f32_to_bf16 is that conversion).
std::uint16_t bf16_round(float value) { return f32_to_bf16(value); }

// One element of the pinned chain, evaluated in FP64 with the two documented seams explicit.
std::uint16_t chain_element(std::uint16_t gamma, std::uint16_t x, std::uint16_t update) {
    // f32(gamma) * f32(update) is exact in double (eight significand bits each), so its single
    // BF16 round is the first seam.
    const double exact_product  = double(bf16_to_f32(gamma)) * double(bf16_to_f32(update));
    const std::uint16_t product = bf16_round(static_cast<float>(exact_product));
    // f32(x) + f32(product): both operands are BF16 values, so the exact sum is a multiple of the
    // smaller operand's unit in the last place and never needs more than the FP32 significand plus
    // one carry bit before the second round. Double holds it exactly, so this is the FP32 sum
    // without a third rounding anywhere.
    const double exact_sum = double(bf16_to_f32(x)) + double(bf16_to_f32(product));
    return bf16_round(static_cast<float>(exact_sum));
}

// The rejected fused chain, used only to show that the fixtures reach the seams.
std::uint16_t fused_chain_element(std::uint16_t gamma, std::uint16_t x, std::uint16_t update) {
    const double fused =
        double(bf16_to_f32(x)) + double(bf16_to_f32(gamma)) * double(bf16_to_f32(update));
    return bf16_round(static_cast<float>(fused));
}

// Deterministic boundary patterns. Every value is an ordinary finite BF16 number (no subnormals,
// no infinities), and the tables are chosen so the (gamma, update, x) combinations reach:
//   * the product seam as an exact round-to-nearest-even tie
//     (gamma = 3/2 with update = 1 + 2^-7 gives 1.10000001b: one dropped bit, nothing after it);
//   * the sum seam as an exact tie (a grid-point x plus a product that is an odd multiple of 2^-8,
//     e.g. x = 1 + k*2^-7 with gamma = 2^-8 and update = 1);
//   * a binade crossing on a tie (x = 2 - 2^-7 plus product 2^-8 is exactly halfway to 2.0);
//   * deep cancellation across a binade (x = 1 plus product -(1 - 2^-7));
//   * non-terminating products (gamma = 1/3), the gamma = 1 unit scale, and the gamma = 0 drop.
std::uint16_t pattern_gamma(std::size_t row, std::size_t token) {
    switch ((row * 3 + token * 5 + 2) % 8) {
    case 0u:
        return bf16_round(1.0f); // identity scale
    case 1u:
        return bf16_round(0.0f); // drop the update
    case 2u:
        return bf16_round(-1.0f); // exact negation
    case 3u:
        return bf16_round(3.0f); // two significand bits: real product rounding
    case 4u:
        return bf16_round(0.5f); // exact power of two
    case 5u:
        return bf16_round(1.5f); // tie-prone product with 1 + 2^-7
    case 6u:
        return bf16_round(-0.25f); // sign and exponent change
    default:
        return bf16_round(2.0f / 512.0f); // odd multiple of 2^-8: sum ties
    }
}

std::uint16_t pattern_update(std::size_t row, std::size_t token) {
    switch ((row * 5 + token * 3 + 4) % 9) {
    case 0u:
        return bf16_round(1.0f); // product identity, sum tie partner
    case 1u:
        return bf16_round(0.0f); // zero update
    case 2u:
        return bf16_round(1.0f + 1.0f / 128.0f); // product tie with gamma = 3/2
    case 3u:
        return bf16_round(-(1.0f - 1.0f / 128.0f)); // cancellation across the binade
    case 4u:
        return bf16_round(2.0f - 1.0f / 128.0f); // crossing partner
    case 5u:
        return bf16_round(1.0f / 256.0f); // odd 2^-8: tie and deep cancellation
    case 6u:
        return bf16_round(-(1.0f / 256.0f));
    case 7u:
        return bf16_round(7.0f); // three significand bits
    default:
        return bf16_round(0.5f);
    }
}

std::uint16_t pattern_x(std::size_t row, std::size_t token) {
    switch ((row * 7 + token * 11 + 3) % 8) {
    case 0u:
        return bf16_round(1.0f);
    case 1u:
        return bf16_round(0.0f);
    case 2u:
        return bf16_round(1.0f + 1.0f / 128.0f); // grid point: sum tie base
    case 3u:
        return bf16_round(-(1.0f + 1.0f / 128.0f));
    case 4u:
        return bf16_round(2.0f - 1.0f / 128.0f); // tie exactly below the binade edge
    case 5u:
        return bf16_round(-(2.0f - 1.0f / 128.0f));
    case 6u:
        return bf16_round(1.0f / 256.0f); // tiny operand, large update
    default:
        return bf16_round(1.0f / 3.0f); // grid point with odd significand
    }
}

struct Fixtures {
    std::vector<std::uint16_t> gamma;
    std::vector<std::uint16_t> x;
    std::vector<std::uint16_t> update;
    std::vector<std::uint16_t> expected;
};

// x and update are [D,T] with element (d,t) at linear index t*D + d; gamma is [D] and broadcasts
// over the columns of x. randomize replaces the boundary patterns with seeded honest BF16 noise and
// keeps gamma's deterministic walk, so a case covers both structured seams and unstructured values.
Fixtures make_fixtures(std::int32_t d_extent, std::int32_t tokens, std::uint32_t seed,
                       bool randomize) {
    Fixtures fixtures;
    const std::size_t elements = static_cast<std::size_t>(d_extent) * tokens;
    fixtures.gamma.resize(static_cast<std::size_t>(d_extent));
    fixtures.x.resize(elements);
    fixtures.update.resize(elements);
    fixtures.expected.resize(elements);

    std::vector<float> noise_x, noise_update, noise_gamma;
    if (randomize) {
        noise_x.resize(elements);
        noise_update.resize(elements);
        noise_gamma.resize(static_cast<std::size_t>(d_extent));
        fill_uniform(noise_x, seed, -8.0f, 8.0f);
        fill_uniform(noise_update, seed + 1u, -8.0f, 8.0f);
        fill_uniform(noise_gamma, seed + 2u, -2.0f, 2.0f);
    }

    for (std::size_t row = 0; row < fixtures.gamma.size(); ++row) {
        fixtures.gamma[row] = randomize ? bf16_round(noise_gamma[row]) : pattern_gamma(row, 0u);
    }
    for (std::int32_t token = 0; token < tokens; ++token) {
        for (std::int32_t row = 0; row < d_extent; ++row) {
            const std::size_t element = static_cast<std::size_t>(token) * d_extent + row;
            const std::uint16_t gamma = fixtures.gamma[row];
            const std::uint16_t update =
                randomize ? bf16_round(noise_update[element]) : pattern_update(row, token);
            const std::uint16_t x =
                randomize ? bf16_round(noise_x[element]) : pattern_x(row, token);
            fixtures.update[element]     = update;
            fixtures.x[element]          = x;
            const std::uint16_t expected = chain_element(gamma, x, update);
            fixtures.expected[element]   = expected;
            if (fused_chain_element(gamma, x, update) != expected) ++fused_separation_count;
        }
    }
    return fixtures;
}

int run_shape(const char* label, std::int32_t d_extent, std::int32_t tokens, std::uint32_t seed,
              bool randomize) {
    const Fixtures fixtures      = make_fixtures(d_extent, tokens, seed, randomize);
    const std::string case_label = std::string(label) + (randomize ? " random" : "");

    GuardedDeviceBuffer device_gamma(fixtures.gamma.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_x(fixtures.x.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_update(fixtures.update.size() * sizeof(std::uint16_t));
    device_gamma.copy_from_host(fixtures.gamma.data(), device_gamma.bytes());
    device_x.copy_from_host(fixtures.x.data(), device_x.bytes());
    device_update.copy_from_host(fixtures.update.data(), device_update.bytes());

    Tensor gamma(device_gamma.data(), DType::BF16, {d_extent});
    Tensor x(device_x.data(), DType::BF16, {d_extent, tokens});
    Tensor update(device_update.data(), DType::BF16, {d_extent, tokens});
    ops::scaled_residual_add(gamma, x, update, nullptr);
    cuda_synchronize();

    int failures = verify_exact((case_label + " value").c_str(),
                                from_device<std::uint16_t>(device_x.data(), fixtures.x.size()),
                                fixtures.expected);
    failures += verify_exact((case_label + " gamma unchanged").c_str(),
                             from_device<std::uint16_t>(device_gamma.data(), fixtures.gamma.size()),
                             fixtures.gamma);
    failures += verify_exact(
        (case_label + " update unchanged").c_str(),
        from_device<std::uint16_t>(device_update.data(), fixtures.update.size()), fixtures.update);
    failures += device_gamma.verify_guards(case_label + " gamma guards");
    failures += device_x.verify_guards(case_label + " x guards");
    failures += device_update.verify_guards(case_label + " update guards");
    return failures;
}

// The chain's identity is gamma = 0: it drops the update bit-exactly, whatever the update values
// are. gamma = 1 keeps a unit scale (the product seam is the identity on BF16) but still performs
// the sum, so its expectation is the chain itself, not x.
int run_identity_and_drop() {
    constexpr std::int32_t kD      = 256;
    constexpr std::int32_t kTokens = 3;
    int failures                   = 0;
    for (const auto scale : {std::pair<const char*, float>{"identity", 1.0f}, {"drop", 0.0f}}) {
        std::vector<std::uint16_t> gamma(static_cast<std::size_t>(kD), bf16_round(scale.second));
        std::vector<std::uint16_t> x(static_cast<std::size_t>(kD) * kTokens);
        std::vector<std::uint16_t> update(x.size());
        for (std::size_t element = 0; element < x.size(); ++element) {
            const std::size_t row   = element % kD;
            const std::size_t token = element / kD;
            x[element]              = pattern_x(row, token);
            update[element]         = pattern_update(row, token);
        }
        // gamma = 0 preserves x bit-exactly; gamma = 1 takes the full chain (550 of the 768
        // pattern elements legitimately differ from x).
        std::vector<std::uint16_t> expected = x;
        if (scale.second != 0.0F) {
            const std::uint16_t scale_bits = bf16_round(scale.second);
            for (std::size_t element = 0; element < expected.size(); ++element) {
                expected[element] = chain_element(scale_bits, x[element], update[element]);
            }
        }
        GuardedDeviceBuffer device_gamma(gamma.size() * sizeof(std::uint16_t));
        GuardedDeviceBuffer device_x(x.size() * sizeof(std::uint16_t));
        GuardedDeviceBuffer device_update(update.size() * sizeof(std::uint16_t));
        device_gamma.copy_from_host(gamma.data(), device_gamma.bytes());
        device_x.copy_from_host(x.data(), device_x.bytes());
        device_update.copy_from_host(update.data(), device_update.bytes());

        Tensor gamma_tensor(device_gamma.data(), DType::BF16, {kD});
        Tensor x_tensor(device_x.data(), DType::BF16, {kD, kTokens});
        Tensor update_tensor(device_update.data(), DType::BF16, {kD, kTokens});
        ops::scaled_residual_add(gamma_tensor, x_tensor, update_tensor, nullptr);
        cuda_synchronize();

        const std::string label = std::string("scaled_residual_add gamma=") + scale.first;
        failures += verify_exact((label + " matches the expected result").c_str(),
                                 from_device<std::uint16_t>(device_x.data(), x.size()), expected);
        failures +=
            verify_exact((label + " preserves update").c_str(),
                         from_device<std::uint16_t>(device_update.data(), update.size()), update);
        failures += device_x.verify_guards(label + " x guards");
        failures += device_update.verify_guards(label + " update guards");
    }
    return failures;
}

// A zero-extent call is a legal no-op: it must neither throw nor write anything.
int run_empty_is_noop() {
    std::vector<std::uint16_t> gamma(4, bf16_round(1.5f));
    std::vector<std::uint16_t> update(12, bf16_round(0.5f));
    std::vector<std::uint16_t> x(12, bf16_round(-3.25f));

    GuardedDeviceBuffer device_gamma(gamma.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_x(x.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_update(update.size() * sizeof(std::uint16_t));
    device_gamma.copy_from_host(gamma.data(), device_gamma.bytes());
    device_x.copy_from_host(x.data(), device_x.bytes());
    device_update.copy_from_host(update.data(), device_update.bytes());

    int failures = 0;
    try {
        // Tensor's constructor refuses a zero extent, so the empty views are widened after
        // construction (the Op validates ne itself and returns before any launch).
        Tensor gamma_full(device_gamma.data(), DType::BF16, {4});
        Tensor x_empty(device_x.data(), DType::BF16, {4, 1});
        Tensor update_empty(device_update.data(), DType::BF16, {4, 1});
        x_empty.ne[1]      = 0;
        update_empty.ne[1] = 0;
        ops::scaled_residual_add(gamma_full, x_empty, update_empty, nullptr);
        Tensor gamma_zero(device_gamma.data(), DType::BF16, {1});
        Tensor x_zero_d(device_x.data(), DType::BF16, {1, 3});
        Tensor update_zero_d(device_update.data(), DType::BF16, {1, 3});
        gamma_zero.ne[0]    = 0;
        x_zero_d.ne[0]      = 0;
        update_zero_d.ne[0] = 0;
        ops::scaled_residual_add(gamma_zero, x_zero_d, update_zero_d, nullptr);
    } catch (const std::exception& error) {
        std::cerr << "scaled_residual_add rejected a zero-extent call: " << error.what() << '\n';
        ++failures;
    }
    cuda_synchronize();
    failures += verify_exact("scaled_residual_add zero extent leaves x",
                             from_device<std::uint16_t>(device_x.data(), x.size()), x);
    failures += verify_exact("scaled_residual_add zero extent leaves gamma",
                             from_device<std::uint16_t>(device_gamma.data(), gamma.size()), gamma);
    failures +=
        verify_exact("scaled_residual_add zero extent leaves update",
                     from_device<std::uint16_t>(device_update.data(), update.size()), update);
    failures += device_gamma.verify_guards("scaled_residual_add zero extent gamma guards");
    failures += device_x.verify_guards("scaled_residual_add zero extent x guards");
    failures += device_update.verify_guards("scaled_residual_add zero extent update guards");
    return failures;
}

// Wrapper-domain rejections are host logic and hold independently of any kernel route.
int run_rejections() {
    DeviceBuffer storage(4096);
    auto* const bytes = static_cast<std::uint8_t*>(storage.p);
    int failures      = 0;
    auto expect       = [&](const char* what, auto&& call) {
        try {
            call();
        } catch (const std::invalid_argument&) { return; }
        std::cerr << "scaled_residual_add accepted " << what << '\n';
        ++failures;
    };

    const Tensor gamma_bf16(storage.p, DType::BF16, {16});
    Tensor x_bf16(bytes + 256, DType::BF16, {16, 4});
    const Tensor update_bf16(bytes + 512, DType::BF16, {16, 4});

    expect("FP32 gamma", [&] {
        ops::scaled_residual_add(Tensor(storage.p, DType::FP32, {16}), x_bf16, update_bf16,
                                 nullptr);
    });
    expect("FP32 x", [&] {
        Tensor x_f32(bytes + 256, DType::FP32, {16, 4});
        ops::scaled_residual_add(gamma_bf16, x_f32, update_bf16, nullptr);
    });
    expect("F16 update", [&] {
        ops::scaled_residual_add(gamma_bf16, x_bf16, Tensor(bytes + 512, DType::FP16, {16, 4}),
                                 nullptr);
    });
    expect("x above rank [D,T]", [&] {
        Tensor x_rank(bytes + 256, DType::BF16, {16, 4, 2});
        const Tensor update_rank(bytes + 512, DType::BF16, {16, 4, 2});
        ops::scaled_residual_add(gamma_bf16, x_rank, update_rank, nullptr);
    });
    expect("gamma above rank [D]", [&] {
        const Tensor gamma_rank(storage.p, DType::BF16, {16, 2});
        ops::scaled_residual_add(gamma_rank, x_bf16, update_bf16, nullptr);
    });
    expect("update/x shape mismatch", [&] {
        const Tensor update_short(bytes + 512, DType::BF16, {16, 3});
        ops::scaled_residual_add(gamma_bf16, x_bf16, update_short, nullptr);
    });
    expect("gamma length different from the D of x", [&] {
        const Tensor gamma_short(storage.p, DType::BF16, {8});
        ops::scaled_residual_add(gamma_short, x_bf16, update_bf16, nullptr);
    });
    expect("non-contiguous x", [&] {
        Tensor strided(bytes + 256, DType::BF16, {16, 4});
        strided.nb[1] = 16 * static_cast<std::int64_t>(sizeof(std::uint16_t)) + 8;
        ops::scaled_residual_add(gamma_bf16, strided, update_bf16, nullptr);
    });
    expect("non-contiguous gamma", [&] {
        Tensor strided(storage.p, DType::BF16, {16});
        strided.nb[0] = 4;
        ops::scaled_residual_add(strided, x_bf16, update_bf16, nullptr);
    });
    expect("null x data", [&] {
        Tensor x_null(nullptr, DType::BF16, {16, 4});
        ops::scaled_residual_add(gamma_bf16, x_null, update_bf16, nullptr);
    });
    expect("update overlapping x", [&] {
        Tensor update_overlap(static_cast<std::uint8_t*>(x_bf16.data) + 2, DType::BF16, {16, 4});
        ops::scaled_residual_add(gamma_bf16, x_bf16, update_overlap, nullptr);
    });
    expect("gamma overlapping x", [&] {
        ops::scaled_residual_add(Tensor(x_bf16.data, DType::BF16, {16}), x_bf16, update_bf16,
                                 nullptr);
    });
    return failures;
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }

    int failures = 0;
    try {
        failures += run_rejections();
        failures += run_empty_is_noop();
        failures += run_identity_and_drop();

        // Smallest extents and the unaligned-ish small D of the contract's unbounded domain.
        failures += run_shape("scaled_residual_add [1,1]", 1, 1, 11u, false);
        failures += run_shape("scaled_residual_add [1,64]", 1, 64, 12u, false);
        failures += run_shape("scaled_residual_add [3,1]", 3, 1, 13u, false);
        failures += run_shape("scaled_residual_add [3,7]", 3, 7, 14u, false);
        failures += run_shape("scaled_residual_add [3,33]", 3, 33, 15u, false);
        failures += run_shape("scaled_residual_add [17,5]", 17, 5, 16u, false);
        failures += run_shape("scaled_residual_add [64,17]", 64, 17, 17u, false);
        failures += run_shape("scaled_residual_add [256,8]", 256, 8, 18u, false);
        failures += run_shape("scaled_residual_add [256,8]", 256, 8, 19u, true);

        // Inkling 2 vision LayerScale geometry D=1024, including the extents around one full
        // grid-stride wave of the scalar route and the production-sized column counts.
        failures += run_shape("scaled_residual_add [1024,1]", 1024, 1, 20u, false);
        failures += run_shape("scaled_residual_add [1024,1]", 1024, 1, 21u, true);
        failures += run_shape("scaled_residual_add [1024,1024]", 1024, 1024, 22u, false);
        failures += run_shape("scaled_residual_add [1024,1025]", 1024, 1025, 23u, true);
        failures += run_shape("scaled_residual_add [1024,2048]", 1024, 2048, 24u, false);
        failures += run_shape("scaled_residual_add [1024,3072]", 1024, 3072, 25u, true);
    } catch (const std::exception& error) {
        std::cerr << "scaled_residual_add test exception: " << error.what() << '\n';
        return 1;
    }

    // Without fixtures that separate the two chains the exact verdict would prove nothing about the
    // pinned double rounding.
    if (fused_separation_count == 0) {
        std::cerr << "scaled_residual_add fixtures never separate the double-rounded chain from a "
                     "fused single-round chain\n";
        ++failures;
    }

    std::cout << (failures == 0 ? "OK" : "FAIL") << " scaled_residual_add correctness\n";
    return failures == 0 ? 0 : 1;
}
