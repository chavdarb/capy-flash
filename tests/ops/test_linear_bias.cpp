// ops::linear's fused-bias form: out = BF16(FP32 accumulator + bias).
//
// Independent oracle: the persistent weight's logical FP32 dequantized matrix (a direct BF16
// parent) times the FP32 values the BF16 activation represents, accumulated naively in FP64, plus
// the FP64 bias. The BF16 output is promoted and compared with that result under the same
// reduction profile the direct-BF16 no-bias suite uses (one BF16 output round plus an FP32
// reduction whose order the kernel owns).
//
// The cancellation fixture is the semantic gate. For output row r it makes the exact FP32
// accumulator -(b_r - delta_r) with delta_r = b_r * 2^-12 (a 1/32-ulp perturbation of the BF16 grid
// around -b_r) and bias b_r, so:
//   * one round  = BF16(FP32(acc + b))   = delta_r  (exact),
//   * two rounds = BF16(BF16(acc) + b)   = 0        (acc rounds to -b_r first),
// a 100% relative error against the FP64 reference. The two-round chain is not emulated: it is the
// shipped composition ops::linear (no bias) followed by ops::add_bias, run here on the same
// operands, and it must fail the criterion the fused form passes. That is the mutation control.
//
// Real projection shapes: the seven Inkling 2 tower problems (execution/vision_parameters.h):
// [1024,1200] patchify, [1024,1024] and [3072,1024] and [4096,1024] attention, [1024,4096] and
// [4096,4096] MLP, [2304,4096] merger fc2. T = 4/5 (the GEMV route, T <= 16) and T = 17 (the tiled
// WMMA route) cover both shapes of the generic BF16 kernel.

#include "core/weight.h"
#include "ninfer/ops/add_bias.h"
#include "ninfer/ops/linear.h"

#include "ops/direct_bf16_weight.h"
#include "ops/op_tester.h"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::test;
using namespace ninfer::test::direct_bf16_weight;

constexpr ReductionCriterion kBiasCriterion{1.0 / 256.0, 1.0 / 256.0, 2.0 / 256.0};

struct Shape {
    std::int32_t n, k;
};

// The seven tower projections.
constexpr Shape kTowerShapes[] = {{1024, 1200}, {1024, 1024}, {3072, 1024}, {4096, 1024},
                                  {1024, 4096}, {4096, 4096}, {2304, 4096}};

// The four shapes the cancellation fixture must separate one round from two at (plan Phase A):
// [1024,1024], 1200->1024, 4096->4096 and 4096x4096->2304.
constexpr Shape kCancellationShapes[] = {{1024, 1024}, {1024, 1200}, {4096, 4096}, {2304, 4096}};

std::string shape_label(const Shape& shape, std::int32_t tokens, const char* form) {
    return "linear-bias [" + std::to_string(shape.n) + "," + std::to_string(shape.k) +
           "] T=" + std::to_string(tokens) + " " + form;
}

// BF16 activations in [-1, 1], one column per token, [k, tokens] column-major (the Op's layout).
std::vector<std::uint16_t> make_activation(std::int32_t k, std::int32_t tokens,
                                           std::uint32_t seed) {
    std::vector<std::uint16_t> bits(static_cast<std::size_t>(k) * tokens);
    for (std::int32_t token = 0; token < tokens; ++token) {
        for (std::int32_t column = 0; column < k; ++column) {
            std::uint32_t hash = static_cast<std::uint32_t>(column) * 0x9e3779b9U ^
                                 static_cast<std::uint32_t>(token) * 0x85ebca6bU ^
                                 seed * 0xc2b2ae35U;
            hash ^= hash >> 16;
            hash *= 0x7feb352dU;
            hash ^= hash >> 15;
            const int centered = static_cast<int>((hash >> 9) & 0x7ffU) - 1024;
            const float value  = static_cast<float>(centered) * (1.0F / 1024.0F);
            bits[static_cast<std::size_t>(column) + static_cast<std::size_t>(token) * k] =
                f32_to_bf16(value);
        }
    }
    return bits;
}

std::vector<std::uint16_t> make_bias_bits(std::int32_t n, std::uint32_t seed) {
    std::vector<std::uint16_t> bits(static_cast<std::size_t>(n));
    for (std::int32_t row = 0; row < n; ++row) {
        std::uint32_t hash = static_cast<std::uint32_t>(row) * 0x27d4eb2dU ^ seed * 0x165667b1U;
        hash ^= hash >> 15;
        hash *= 0x2c1b3c6dU;
        hash ^= hash >> 12;
        const int centered = static_cast<int>((hash >> 8) & 0xffU) - 128;
        bits[static_cast<std::size_t>(row)] =
            f32_to_bf16(static_cast<float>(centered) * (1.0F / 512.0F));
    }
    return bits;
}

std::vector<float> promote(const std::vector<std::uint16_t>& bits) {
    std::vector<float> values(bits.size());
    for (std::size_t i = 0; i < bits.size(); ++i) values[i] = bf16_to_f32(bits[i]);
    return values;
}

// FP64 oracle: out[n,t] = sum_k w[n,k]*x[k,t] + bias[n], out in [N,T] column-major.
std::vector<double> reference(const HostWeight& weight, const std::vector<float>& activation,
                              const std::vector<float>& bias, std::int32_t tokens) {
    std::vector<double> result(static_cast<std::size_t>(weight.n) * tokens, 0.0);
    for (std::int32_t token = 0; token < tokens; ++token) {
        const float* column = activation.data() + static_cast<std::size_t>(token) * weight.k;
        for (std::int32_t row = 0; row < weight.n; ++row) {
            double value = 0.0;
            const std::uint16_t* weight_row =
                weight.bits.data() + static_cast<std::size_t>(row) * weight.k;
            for (std::int32_t element = 0; element < weight.k; ++element) {
                value += static_cast<double>(bf16_to_f32(weight_row[element])) *
                         static_cast<double>(column[element]);
            }
            result[static_cast<std::size_t>(token) * weight.n + row] = value + double(bias[row]);
        }
    }
    return result;
}

int verify_operands_preserved(const DeviceWeight& weight, const DeviceBuffer& activation,
                              const std::vector<std::uint16_t>& activation_bits,
                              const GuardedDeviceBuffer& bias,
                              const std::vector<std::uint16_t>& bias_bits,
                              const std::string& label) {
    int failures                = weight.verify_preserved(label + " weight");
    const auto activation_after = from_device<std::uint16_t>(activation, activation_bits.size());
    const auto bias_after       = from_device<std::uint16_t>(bias.data(), bias_bits.size());
    if (activation_after != activation_bits) {
        std::cerr << label << ": activation changed\n";
        ++failures;
    }
    if (bias_after != bias_bits) {
        std::cerr << label << ": bias changed\n";
        ++failures;
    }
    return failures;
}

// The fused route against the FP64 oracle, plus the zero-bias equivalence with the bias-free form.
int run_accuracy_case(const Shape& shape, std::int32_t tokens, std::uint32_t seed) {
    const std::string label = shape_label(shape, tokens, "fused");
    DeviceWeight weight(make_patterned(shape.n, shape.k, seed));
    const auto activation_bits = make_activation(shape.k, tokens, seed + 1);
    const auto bias_bits       = make_bias_bits(shape.n, seed + 2);
    const auto activation      = promote(activation_bits);
    const auto bias            = promote(bias_bits);
    DeviceBuffer device_x      = to_device(activation_bits);
    GuardedDeviceBuffer device_bias(static_cast<std::size_t>(shape.n) * sizeof(std::uint16_t));
    device_bias.copy_from_host(bias_bits.data(), device_bias.bytes());

    const std::vector<double> expected = reference(weight.host, activation, bias, tokens);
    Tensor x(device_x.p, DType::BF16, {shape.k, tokens});
    Tensor bias_tensor(device_bias.data(), DType::BF16, {shape.n, 1});
    const std::size_t out_bytes =
        static_cast<std::size_t>(shape.n) * tokens * sizeof(std::uint16_t);
    GuardedDeviceBuffer device_out(out_bytes);
    device_out.fill(0xff);
    Tensor out(device_out.data(), DType::BF16, {shape.n, tokens});

    ops::linear(x, weight.view(), bias_tensor, out, nullptr);
    cuda_synchronize();

    int failures = 0;
    failures += verify_reduction(label, from_device_bf16(device_out.data(), shape.n * tokens),
                                 expected, kBiasCriterion);
    failures += device_out.verify_guards(label + " output guards");
    failures += device_bias.verify_guards(label + " bias guards");
    failures +=
        verify_operands_preserved(weight, device_x, activation_bits, device_bias, bias_bits, label);

    // A BF16 +0 bias must reproduce the known bias-free route bit for bit: the fused path adds the
    // bias to the same FP32 accumulator and rounds once, so it must not perturb anything else.
    std::vector<std::uint16_t> zero_bias(static_cast<std::size_t>(shape.n), f32_to_bf16(0.0F));
    GuardedDeviceBuffer zero_bias_device(zero_bias.size() * sizeof(std::uint16_t));
    zero_bias_device.copy_from_host(zero_bias.data(), zero_bias_device.bytes());
    GuardedDeviceBuffer plain_out(out_bytes);
    plain_out.fill(0xff);
    Tensor plain(plain_out.data(), DType::BF16, {shape.n, tokens});
    Tensor zero_bias_tensor(zero_bias_device.data(), DType::BF16, {shape.n, 1});
    ops::linear(x, weight.view(), plain, nullptr);
    ops::linear(x, weight.view(), zero_bias_tensor, out, nullptr);
    cuda_synchronize();
    failures += verify_exact((label + " zero-bias bits").c_str(),
                             from_device<std::uint16_t>(device_out.data(), shape.n * tokens),
                             from_device<std::uint16_t>(plain_out.data(), shape.n * tokens));
    return failures;
}

// One cancellation row: x column 0 is 1, column 1 is 2^-12; the row's weights are -b and b*2^12*eps
// with bias b, so the exact FP32 accumulator is -(b - b*eps).
struct CancellationRow {
    float bias;
    float second_weight; // w[row,1]*2^-12 == bias * eps
};

constexpr float kCancellationEps[] = {1.0F / 4096.0F, 1.0F / 2048.0F, 1.0F / 1024.0F};

CancellationRow cancellation_row(std::int32_t row) {
    // Powers of two keep every operand on the BF16 grid; the sign and magnitude vary by row.
    static constexpr float kMagnitudes[] = {1.0F, 0.5F, 2.0F, 0.25F, 4.0F, 1.5F, 0.75F};
    float bias                           = kMagnitudes[static_cast<std::size_t>(row) % 7];
    if ((row / 7) % 2 == 1) { bias = -bias; }
    const float eps = kCancellationEps[static_cast<std::size_t>(row) % 3];
    // w[row,1] * 2^-12 = bias*eps  =>  w[row,1] = bias*eps*4096
    return {bias, bias * eps * 4096.0F};
}

double bf16_round(double value) {
    return static_cast<double>(bf16_to_f32(f32_to_bf16(static_cast<float>(value))));
}

int run_cancellation_case(const Shape& shape, std::int32_t tokens, std::uint32_t seed) {
    const std::string label = shape_label(shape, tokens, "cancellation");
    HostWeight weight;
    weight.n = shape.n;
    weight.k = shape.k;
    weight.bits.assign(static_cast<std::size_t>(shape.n) * shape.k, f32_to_bf16(0.0F));
    std::vector<std::uint16_t> bias_bits(static_cast<std::size_t>(shape.n));
    std::vector<double> exact(static_cast<std::size_t>(shape.n), 0.0);
    for (std::int32_t row = 0; row < shape.n; ++row) {
        const CancellationRow fixture            = cancellation_row(row);
        const std::size_t base                   = static_cast<std::size_t>(row) * shape.k;
        weight.bits[base]                        = f32_to_bf16(-fixture.bias);
        weight.bits[base + 1]                    = f32_to_bf16(fixture.second_weight);
        bias_bits[static_cast<std::size_t>(row)] = f32_to_bf16(fixture.bias);
        exact[static_cast<std::size_t>(row)] =
            double(bf16_to_f32(weight.bits[base])) * 1.0 +
            double(bf16_to_f32(weight.bits[base + 1])) * (1.0 / 4096.0) + double(fixture.bias);
    }
    // The fixture property, on the host: one round keeps almost the whole tiny result, two rounds
    // cancel it to zero. Both are computed in FP64 from the exact accumulator.
    int failures = 0;
    for (std::int32_t row = 0; row < shape.n; ++row) {
        const double bias        = double(bf16_to_f32(bias_bits[static_cast<std::size_t>(row)]));
        const double accumulator = exact[static_cast<std::size_t>(row)] - bias;
        const double one_round   = bf16_round(accumulator + bias);
        const double two_round   = bf16_round(bf16_round(accumulator) + bias);
        const double reference   = exact[static_cast<std::size_t>(row)];
        if (one_round != reference) {
            std::cerr << label << ": fixture is not exact for row " << row << '\n';
            ++failures;
            break;
        }
        if (std::abs(two_round - reference) < 0.5 * std::abs(reference)) {
            std::cerr << label << ": fixture does not separate one round from two at row " << row
                      << " reference=" << reference << " two_round=" << two_round << '\n';
            ++failures;
            break;
        }
    }

    // Activation: column 0 is 1, column 1 is 2^-12 (both exact BF16), the rest zero.
    std::vector<std::uint16_t> activation_bits(static_cast<std::size_t>(shape.k) * tokens,
                                               f32_to_bf16(0.0F));
    for (std::int32_t token = 0; token < tokens; ++token) {
        activation_bits[static_cast<std::size_t>(token) * shape.k] = f32_to_bf16(1.0F);
        activation_bits[static_cast<std::size_t>(token) * shape.k + 1] =
            f32_to_bf16(1.0F / 4096.0F);
    }
    const auto activation = promote(activation_bits);
    const auto bias       = promote(bias_bits);

    // The FP64 reference of the whole call: every token column is the same tiny result.
    std::vector<double> expected(static_cast<std::size_t>(shape.n) * tokens);
    for (std::int32_t token = 0; token < tokens; ++token) {
        for (std::int32_t row = 0; row < shape.n; ++row) {
            expected[static_cast<std::size_t>(token) * shape.n + row] = exact[row];
        }
    }
    const std::vector<double> oracle = reference(weight, activation, bias, tokens);
    for (std::size_t i = 0; i < oracle.size(); ++i) {
        if (oracle[i] != expected[i]) {
            std::cerr << label << ": fixture oracle disagrees with the exact accumulator\n";
            ++failures;
            break;
        }
    }

    DeviceWeight device_weight(weight);
    DeviceBuffer device_x = to_device(activation_bits);
    GuardedDeviceBuffer device_bias(static_cast<std::size_t>(shape.n) * sizeof(std::uint16_t));
    device_bias.copy_from_host(bias_bits.data(), device_bias.bytes());
    const std::size_t out_bytes =
        static_cast<std::size_t>(shape.n) * tokens * sizeof(std::uint16_t);
    GuardedDeviceBuffer device_out(out_bytes);
    device_out.fill(0xff);
    Tensor x(device_x.p, DType::BF16, {shape.k, tokens});
    Tensor bias_tensor(device_bias.data(), DType::BF16, {shape.n, 1});
    Tensor out(device_out.data(), DType::BF16, {shape.n, tokens});

    ops::linear(x, device_weight.view(), bias_tensor, out, nullptr);
    cuda_synchronize();
    const auto fused = from_device_bf16(device_out.data(), shape.n * tokens);
    failures += verify_reduction(label, fused, expected, kBiasCriterion);
    failures += device_out.verify_guards(label + " output guards");
    failures += verify_operands_preserved(device_weight, device_x, activation_bits, device_bias,
                                          bias_bits, label);

    // Mutation control: the shipped linear-then-add_bias chain on the same operands. It must fail
    // the criterion the fused form passes; if it ever passes, the fixture stopped discriminating.
    GuardedDeviceBuffer chain_out(out_bytes);
    chain_out.fill(0xff);
    Tensor chain(chain_out.data(), DType::BF16, {shape.n, tokens});
    ops::linear(x, device_weight.view(), chain, nullptr);
    ops::add_bias(bias_tensor, chain, nullptr);
    cuda_synchronize();
    const auto chained = from_device_bf16(chain_out.data(), shape.n * tokens);
    const ReductionStats chain_stats =
        compute_reduction_stats(chained.data(), expected.data(), shape.n * tokens);
    const double fused_stats_rel =
        compute_reduction_stats(fused.data(), expected.data(), shape.n * tokens).relative_l2;
    std::printf("%s: fused rel_l2 %.3e, linear->add_bias rel_l2 %.3e (limit %.3e)\n", label.c_str(),
                fused_stats_rel, chain_stats.relative_l2, kBiasCriterion.relative_l2);
    if (reduction_passes(chain_stats, shape.n * tokens, kBiasCriterion)) {
        std::cerr << label
                  << ": linear-then-add_bias passed; the fixture no longer separates the "
                     "two rounding chains\n";
        ++failures;
    }
    return failures;
}

int run_rejections() {
    int failures              = 0;
    const std::int32_t tokens = 4;
    constexpr Shape kRegistered{256, 5120}; // a tuned BF16 route: no fused-bias form
    DeviceWeight weight(make_patterned(kRegistered.n, kRegistered.k, 7u));
    const auto activation_bits = make_activation(kRegistered.k, tokens, 8u);
    DeviceBuffer device_x      = to_device(activation_bits);
    Tensor x(device_x.p, DType::BF16, {kRegistered.k, tokens});
    DeviceBuffer device_out(static_cast<std::size_t>(kRegistered.n) * tokens *
                            sizeof(std::uint16_t));
    Tensor out(device_out.p, DType::BF16, {kRegistered.n, tokens});
    std::vector<std::uint16_t> bias_bits(static_cast<std::size_t>(kRegistered.n),
                                         f32_to_bf16(1.0F));
    DeviceBuffer device_bias = to_device(bias_bits);
    Tensor bias(device_bias.p, DType::BF16, {kRegistered.n, 1});

    auto expect_rejected = [&](const char* what, auto&& call) {
        try {
            call();
        } catch (const std::invalid_argument& error) {
            const std::string message(error.what());
            if (message.find("pending") != std::string::npos) {
                std::cerr << "linear bias case rejected only as pending: " << what << '\n';
                ++failures;
            }
            std::printf("linear-bias rejection: %s -> %s\n", what, error.what());
            return;
        }
        std::cerr << "linear bias accepted " << what << '\n';
        ++failures;
    };

    expect_rejected("a registered BF16 [256,5120] route",
                    [&] { ops::linear(x, weight.view(), bias, out, nullptr); });
    expect_rejected("a bias of the wrong length", [&] {
        Tensor short_bias(device_bias.p, DType::BF16, {kRegistered.n - 1, 1});
        ops::linear(x, weight.view(), short_bias, out, nullptr);
    });
    expect_rejected("a FP32 bias", [&] {
        DeviceBuffer f32_bias(static_cast<std::size_t>(kRegistered.n) * sizeof(float));
        Tensor wrong(f32_bias.p, DType::FP32, {kRegistered.n, 1});
        ops::linear(x, weight.view(), wrong, out, nullptr);
    });
    expect_rejected("a bias with a non-unit second extent", [&] {
        Tensor wide(device_bias.p, DType::BF16, {kRegistered.n / 2, 2});
        ops::linear(x, weight.view(), wide, out, nullptr);
    });
    // A quantized weight keeps the bias-free route only.
    return failures;
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    int failures = 0;
    failures += run_rejections();
    for (const Shape& shape : kTowerShapes) {
        failures += run_accuracy_case(shape, 4, 11u);
        failures += run_accuracy_case(shape, 17, 12u);
    }
    for (const Shape& shape : kCancellationShapes) {
        failures += run_cancellation_case(shape, 5, 21u);
        failures += run_cancellation_case(shape, 17, 22u);
    }
    if (failures != 0) {
        std::cerr << "linear bias failures=" << failures << '\n';
        return 1;
    }
    std::cout << "linear bias: PASS\n";
    return 0;
}
