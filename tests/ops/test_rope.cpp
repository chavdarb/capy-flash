#include "core/device.h"
#include "ninfer/ops/rope.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

constexpr float kTextTheta   = 1.0e7F;
constexpr float kVisionTheta = 10'000.0F;

// Either member of a rotated pair can approach zero through cancellation. The scale-invariant
// RoPE BF16 profile therefore bounds each output by the FP64 norm of its public input pair rather
// than by the cancelled output value.
constexpr double kRopePointwisePairRtol = 6.9e-3;

struct Geometry {
    const char* label;
    int head_dim;
    int rotary_dim;
    int axes;
    int tokens;
    float theta;
    // Vision axial 2-D (Inkling 2 Mini) rotates adjacent pairs (2j, 2j+1) instead of the split-half
    // pair (i, i + rotary_dim/2) used by every other mode. The oracle pairing and the pair whose
    // norm bounds the criterion both follow this flag; the tolerance itself is one shared profile.
    bool adjacent_pairs = false;
};

// The Inkling 2 Mini Vision tower geometry: head_dim = rotary_dim = 64, all 64 dimensions rotate.
constexpr Geometry vision_axial_geometry(const char* label, int tokens) {
    return {label, 64, 64, 2, tokens, kVisionTheta, true};
}

std::size_t dense_elements(int head_dim, int heads, int tokens) {
    return static_cast<std::size_t>(head_dim) * static_cast<std::size_t>(heads) *
           static_cast<std::size_t>(tokens);
}

std::size_t dense_index(int head_dim, int heads, int token, int head, int dim) {
    return (static_cast<std::size_t>(token) * static_cast<std::size_t>(heads) +
            static_cast<std::size_t>(head)) *
               static_cast<std::size_t>(head_dim) +
           static_cast<std::size_t>(dim);
}

std::vector<float> make_bf16_input(std::size_t elements, std::uint32_t seed) {
    std::vector<float> input(elements);
    std::mt19937 generator(seed);
    std::uniform_real_distribution<float> distribution(-4.0F, 4.0F);
    for (float& value : input) { value = bf16_to_f32(f32_to_bf16(distribution(generator))); }
    return input;
}

std::vector<std::uint16_t> to_bf16_bits(const std::vector<float>& values) {
    std::vector<std::uint16_t> bits(values.size());
    std::transform(values.begin(), values.end(), bits.begin(),
                   [](float value) { return f32_to_bf16(value); });
    return bits;
}

std::vector<int> make_positions(int axes, int tokens, int first_position) {
    std::vector<int> positions(static_cast<std::size_t>(axes) * tokens);
    for (int axis = 0; axis < axes; ++axis) {
        for (int token = 0; token < tokens; ++token) {
            const int step = 2 * axis + 1;
            positions[static_cast<std::size_t>(axis) * tokens + token] =
                first_position + 97 * axis + step * token;
        }
    }
    return positions;
}

// This is the sole RoPE oracle. It consumes the exact logical BF16 values represented by the
// public input and evaluates the documented rotation naively in FP64. It does not reproduce output
// storage rounding, production staging, coefficient tables, range reduction, kernel split, or
// reduction order.
std::vector<double> rope_oracle(const std::vector<float>& input, const std::vector<int>& positions,
                                const Geometry& geometry, int heads) {
    std::vector<double> output(input.begin(), input.end());
    if (geometry.adjacent_pairs) {
        // Vision axial 2-D (rope.h): pairs (2j, 2j+1) over the whole head, the first rotary_dim/4
        // frequencies driven by the width coordinate (positions column 1) and the second
        // rotary_dim/4 by the height coordinate (positions column 0), each block restarting at
        // theta^0 with local exponent -2*(j%(rotary_dim/4))/(rotary_dim/2).
        //
        // The contract computes phi as an FP32 product of the oracle's BF16-rounded inverse
        // frequency and the position, with FP32 sin/cos, and gives each rotated value exactly one
        // BF16 round; this oracle keeps the phase and the trigonometry in FP64, and both
        // differences are inside the shared profile. With these fixtures the coordinates are at
        // most 32, so an FP32 phase differs from the FP64 one by at most 32*2^-24 rad, and one BF16
        // output round is at most 2^-9 of a rotated value that never exceeds the norm of its input
        // pair. Both are far below kRopePointwisePairRtol, which is why the interleaved pairing
        // needs no second criterion. The frequency is rounded to BF16 because the golden's rope
        // buffer takes that rounding at the BF16 model load (rope.h; the rounded table reproduces
        // the committed cos/sin to 6e-8, the exact FP32 table is up to 1.3e-3 away).
        const int pairs = geometry.rotary_dim / 2;
        const int block = geometry.rotary_dim / 4;
        for (int token = 0; token < geometry.tokens; ++token) {
            for (int head = 0; head < heads; ++head) {
                for (int pair = 0; pair < pairs; ++pair) {
                    const int axis = pair < block ? 1 : 0;
                    const double exponent =
                        -2.0 * static_cast<double>(pair % block) / static_cast<double>(pairs);
                    const double frequency =
                        static_cast<double>(bf16_to_f32(f32_to_bf16(static_cast<float>(
                            std::pow(static_cast<double>(geometry.theta), exponent)))));
                    const double phase =
                        static_cast<double>(
                            positions[static_cast<std::size_t>(axis) * geometry.tokens + token]) *
                        frequency;
                    const double cosine = std::cos(phase);
                    const double sine   = std::sin(phase);
                    const std::size_t lo =
                        dense_index(geometry.head_dim, heads, token, head, 2 * pair);
                    const std::size_t hi =
                        dense_index(geometry.head_dim, heads, token, head, 2 * pair + 1);
                    const double first  = static_cast<double>(input[lo]);
                    const double second = static_cast<double>(input[hi]);
                    output[lo]          = first * cosine - second * sine;
                    output[hi]          = second * cosine + first * sine;
                }
            }
        }
        return output;
    }
    const int half = geometry.rotary_dim / 2;
    for (int token = 0; token < geometry.tokens; ++token) {
        for (int head = 0; head < heads; ++head) {
            for (int pair = 0; pair < half; ++pair) {
                int axis        = 0;
                double exponent = 0.0;
                if (geometry.axes == 2) {
                    axis     = pair / 18;
                    exponent = -2.0 * static_cast<double>(pair % 18) / 36.0;
                } else {
                    axis     = geometry.axes == 3 ? pair % 3 : 0;
                    exponent = -2.0 * static_cast<double>(pair) / geometry.rotary_dim;
                }
                const double frequency = std::pow(static_cast<double>(geometry.theta), exponent);
                const double phase =
                    static_cast<double>(
                        positions[static_cast<std::size_t>(axis) * geometry.tokens + token]) *
                    frequency;
                const double cosine  = std::cos(phase);
                const double sine    = std::sin(phase);
                const std::size_t lo = dense_index(geometry.head_dim, heads, token, head, pair);
                const std::size_t hi =
                    dense_index(geometry.head_dim, heads, token, head, pair + half);
                const double first  = static_cast<double>(input[lo]);
                const double second = static_cast<double>(input[hi]);
                output[lo]          = first * cosine - second * sine;
                output[hi]          = second * cosine + first * sine;
            }
        }
    }
    return output;
}

std::vector<std::uint16_t> make_strided_storage(const std::vector<std::uint16_t>& dense,
                                                int dense_token_elements, int token_stride,
                                                int tokens, std::uint16_t padding) {
    std::vector<std::uint16_t> storage(static_cast<std::size_t>(token_stride) * tokens, padding);
    for (int token = 0; token < tokens; ++token) {
        std::copy_n(dense.data() + static_cast<std::size_t>(token) * dense_token_elements,
                    dense_token_elements,
                    storage.data() + static_cast<std::size_t>(token) * token_stride);
    }
    return storage;
}

std::vector<double> gather_dense(const std::vector<std::uint16_t>& storage,
                                 int dense_token_elements, int token_stride, int tokens) {
    std::vector<double> dense(static_cast<std::size_t>(dense_token_elements) * tokens);
    for (int token = 0; token < tokens; ++token) {
        for (int element = 0; element < dense_token_elements; ++element) {
            dense[static_cast<std::size_t>(token) * dense_token_elements + element] =
                static_cast<double>(
                    bf16_to_f32(storage[static_cast<std::size_t>(token) * token_stride + element]));
        }
    }
    return dense;
}

int verify_rope_profile(const std::string& label, const std::vector<double>& got,
                        const std::vector<double>& expected, const std::vector<float>& input,
                        const Geometry& geometry, int heads) {
    if (got.size() != expected.size() || got.size() != input.size()) {
        std::cerr << label << ": profile input size mismatch\n";
        return 1;
    }

    double case_max_abs            = 0.0;
    double case_required_pair_rtol = 0.0;
    int violations                 = 0;
    const int half                 = geometry.rotary_dim / 2;
    for (int token = 0; token < geometry.tokens; ++token) {
        for (int head = 0; head < heads; ++head) {
            for (int dim = 0; dim < geometry.rotary_dim; ++dim) {
                const int pair =
                    geometry.adjacent_pairs ? dim / 2 : (dim < half ? dim : dim - half);
                const std::size_t index = dense_index(geometry.head_dim, heads, token, head, dim);
                // Split-half modes bound each value by its partner pair (pair, pair + half); the
                // interleaved axial mode rotates the adjacent pair (2j, 2j + 1), so the norm bound
                // follows that pairing.
                const std::size_t lo = dense_index(geometry.head_dim, heads, token, head,
                                                   geometry.adjacent_pairs ? 2 * pair : pair);
                const std::size_t hi =
                    dense_index(geometry.head_dim, heads, token, head,
                                geometry.adjacent_pairs ? 2 * pair + 1 : pair + half);
                if (!std::isfinite(got[index]) || !std::isfinite(expected[index])) {
                    std::cerr << label << ": non-finite output at index=" << index << '\n';
                    return 1;
                }
                const double abs_error = std::abs(got[index] - expected[index]);
                const double pair_norm =
                    std::hypot(static_cast<double>(input[lo]), static_cast<double>(input[hi]));
                const double required_pair_rtol =
                    pair_norm == 0.0
                        ? (abs_error == 0.0 ? 0.0 : std::numeric_limits<double>::infinity())
                        : abs_error / pair_norm;
                if (required_pair_rtol > case_required_pair_rtol) {
                    case_required_pair_rtol = required_pair_rtol;
                }
                case_max_abs = std::max(case_max_abs, abs_error);
                if (abs_error > kRopePointwisePairRtol * pair_norm) {
                    ++violations;
                    if (violations == 1) {
                        std::cerr << label << ": pointwise BF16 profile mismatch at index=" << index
                                  << " abs_error=" << abs_error << " pair_norm=" << pair_norm
                                  << '\n';
                    }
                }
            }
        }
    }

    report_scaled_pointwise_stats(
        label, static_cast<std::int64_t>(geometry.tokens) * heads * geometry.rotary_dim,
        case_max_abs, case_required_pair_rtol, kRopePointwisePairRtol);
    if (violations != 0) {
        std::cerr << label << ": " << violations << " values exceed the unified RoPE profile\n";
        return 1;
    }
    return 0;
}

int verify_passthrough(const std::string& label, const std::vector<std::uint16_t>& got_storage,
                       const std::vector<std::uint16_t>& before_dense, int head_dim, int heads,
                       int tokens, int rotary_dim, int token_stride) {
    for (int token = 0; token < tokens; ++token) {
        for (int head = 0; head < heads; ++head) {
            for (int dim = rotary_dim; dim < head_dim; ++dim) {
                const std::size_t dense  = dense_index(head_dim, heads, token, head, dim);
                const std::size_t stored = static_cast<std::size_t>(token) * token_stride +
                                           static_cast<std::size_t>(head) * head_dim + dim;
                if (got_storage[stored] != before_dense[dense]) {
                    std::cerr << label << ": non-rotary dimension changed at token=" << token
                              << " head=" << head << " dim=" << dim << '\n';
                    return 1;
                }
            }
        }
    }
    return 0;
}

int verify_padding(const std::string& label, const std::vector<std::uint16_t>& storage,
                   int dense_token_elements, int token_stride, int tokens, std::uint16_t padding) {
    for (int token = 0; token < tokens; ++token) {
        for (int element = dense_token_elements; element < token_stride; ++element) {
            if (storage[static_cast<std::size_t>(token) * token_stride + element] != padding) {
                std::cerr << label << ": token padding changed at token=" << token
                          << " element=" << element << '\n';
                return 1;
            }
        }
    }
    return 0;
}

int run_pair_case(const Geometry& geometry, int q_heads, int k_heads, int first_position,
                  int q_padding = 0, int k_padding = 0, int lane_width = 0, bool graph = false) {
    constexpr std::uint16_t kPadding = 0x3f81U;
    const int q_dense_per_token      = geometry.head_dim * q_heads;
    const int k_dense_per_token      = geometry.head_dim * k_heads;
    const int q_stride               = q_dense_per_token + q_padding;
    const int k_stride               = k_dense_per_token + k_padding;

    const auto q =
        make_bf16_input(dense_elements(geometry.head_dim, q_heads, geometry.tokens), 0x1001U);
    const auto k =
        make_bf16_input(dense_elements(geometry.head_dim, k_heads, geometry.tokens), 0x2001U);
    const auto q_before = to_bf16_bits(q);
    const auto k_before = to_bf16_bits(k);
    const auto q_storage =
        make_strided_storage(q_before, q_dense_per_token, q_stride, geometry.tokens, kPadding);
    const auto k_storage =
        make_strided_storage(k_before, k_dense_per_token, k_stride, geometry.tokens, kPadding);
    auto positions = make_positions(geometry.axes, geometry.tokens, first_position);
    if (lane_width != 0) {
        for (int axis = 0; axis < geometry.axes; ++axis)
            for (int t = 0; t < geometry.tokens; ++t)
                positions[axis * geometry.tokens + t] = first_position + 1009 * (t / lane_width) +
                                                        97 * axis +
                                                        (2 * axis + 1) * (t % lane_width);
    }
    const auto q_expected = rope_oracle(q, positions, geometry, q_heads);
    const auto k_expected = rope_oracle(k, positions, geometry, k_heads);

    GuardedDeviceBuffer q_device(q_storage.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer k_device(k_storage.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer position_device(positions.size() * sizeof(int));
    q_device.copy_from_host(q_storage.data(), q_device.bytes());
    k_device.copy_from_host(k_storage.data(), k_device.bytes());
    position_device.copy_from_host(positions.data(), position_device.bytes());

    Tensor position_tensor(position_device.data(), DType::I32, {geometry.tokens, geometry.axes});
    Tensor q_tensor(q_device.data(), DType::BF16, {geometry.head_dim, q_heads, geometry.tokens});
    Tensor k_tensor(k_device.data(), DType::BF16, {geometry.head_dim, k_heads, geometry.tokens});
    q_tensor.nb[2] = static_cast<std::int64_t>(q_stride) * sizeof(std::uint16_t);
    k_tensor.nb[2] = static_cast<std::int64_t>(k_stride) * sizeof(std::uint16_t);

    ops::rope(position_tensor, geometry.rotary_dim, geometry.theta, q_tensor, k_tensor, nullptr);
    cuda_synchronize();

    if (graph) {
        cudaStream_t stream;
        cudaGraph_t captured;
        cudaGraphExec_t executable;
        CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        ops::rope(position_tensor, geometry.rotary_dim, geometry.theta, q_tensor, k_tensor, stream);
        CUDA_CHECK(cudaStreamEndCapture(stream, &captured));
        CUDA_CHECK(cudaGraphInstantiate(&executable, captured, nullptr, nullptr, 0));
        for (int replay = 0; replay < 2; ++replay) {
            CUDA_CHECK(cudaMemcpyAsync(q_device.data(), q_storage.data(), q_device.bytes(),
                                       cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(k_device.data(), k_storage.data(), k_device.bytes(),
                                       cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaGraphLaunch(executable, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
        }
        CUDA_CHECK(cudaGraphExecDestroy(executable));
        CUDA_CHECK(cudaGraphDestroy(captured));
        CUDA_CHECK(cudaStreamDestroy(stream));
    }

    const auto q_got        = from_device<std::uint16_t>(q_device.data(), q_storage.size());
    const auto k_got        = from_device<std::uint16_t>(k_device.data(), k_storage.size());
    const std::string label = geometry.label;
    int failures            = 0;
    failures += verify_rope_profile(
        label + " q", gather_dense(q_got, q_dense_per_token, q_stride, geometry.tokens), q_expected,
        q, geometry, q_heads);
    failures += verify_rope_profile(
        label + " k", gather_dense(k_got, k_dense_per_token, k_stride, geometry.tokens), k_expected,
        k, geometry, k_heads);
    failures += verify_passthrough(label + " q", q_got, q_before, geometry.head_dim, q_heads,
                                   geometry.tokens, geometry.rotary_dim, q_stride);
    failures += verify_passthrough(label + " k", k_got, k_before, geometry.head_dim, k_heads,
                                   geometry.tokens, geometry.rotary_dim, k_stride);
    failures +=
        verify_padding(label + " q", q_got, q_dense_per_token, q_stride, geometry.tokens, kPadding);
    failures +=
        verify_padding(label + " k", k_got, k_dense_per_token, k_stride, geometry.tokens, kPadding);
    failures += verify_exact((label + " positions").c_str(),
                             from_device<int>(position_device.data(), positions.size()), positions);
    failures += q_device.verify_guards((label + " q guards").c_str());
    failures += k_device.verify_guards((label + " k guards").c_str());
    failures += position_device.verify_guards((label + " position guards").c_str());
    return failures;
}

int run_single_case(const Geometry& geometry, int heads, int first_position, int padding = 0) {
    constexpr std::uint16_t kPadding = 0x3f81U;
    const int dense_per_token        = geometry.head_dim * heads;
    const int token_stride           = dense_per_token + padding;
    const auto input =
        make_bf16_input(dense_elements(geometry.head_dim, heads, geometry.tokens), 0x3001U);
    const auto before = to_bf16_bits(input);
    const auto storage =
        make_strided_storage(before, dense_per_token, token_stride, geometry.tokens, kPadding);
    const auto positions = make_positions(geometry.axes, geometry.tokens, first_position);
    const auto expected  = rope_oracle(input, positions, geometry, heads);

    GuardedDeviceBuffer device(storage.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer position_device(positions.size() * sizeof(int));
    device.copy_from_host(storage.data(), device.bytes());
    position_device.copy_from_host(positions.data(), position_device.bytes());

    Tensor position_tensor(position_device.data(), DType::I32, {geometry.tokens, geometry.axes});
    Tensor tensor(device.data(), DType::BF16, {geometry.head_dim, heads, geometry.tokens});
    tensor.nb[2] = static_cast<std::int64_t>(token_stride) * sizeof(std::uint16_t);
    ops::rope(position_tensor, geometry.rotary_dim, geometry.theta, tensor, nullptr);
    cuda_synchronize();

    const auto got          = from_device<std::uint16_t>(device.data(), storage.size());
    const std::string label = std::string(geometry.label) + " single";
    int failures            = 0;
    failures += verify_rope_profile(
        label, gather_dense(got, dense_per_token, token_stride, geometry.tokens), expected, input,
        geometry, heads);
    failures += verify_passthrough(label, got, before, geometry.head_dim, heads, geometry.tokens,
                                   geometry.rotary_dim, token_stride);
    failures +=
        verify_padding(label, got, dense_per_token, token_stride, geometry.tokens, kPadding);
    failures += verify_exact((label + " positions").c_str(),
                             from_device<int>(position_device.data(), positions.size()), positions);
    failures += device.verify_guards((label + " guards").c_str());
    failures += position_device.verify_guards((label + " position guards").c_str());
    return failures;
}

int run_vision_packed_case() {
    constexpr int kHeadDim = 72;
    constexpr int kHeads   = 16;
    constexpr int kTokens  = 11;
    constexpr int kPlane   = kHeadDim * kHeads;
    constexpr int kStride  = 3 * kPlane;
    constexpr Geometry geometry{"vision packed qkv", kHeadDim, kHeadDim, 2, kTokens, kVisionTheta};

    const auto q      = make_bf16_input(dense_elements(kHeadDim, kHeads, kTokens), 0x4001U);
    const auto k      = make_bf16_input(dense_elements(kHeadDim, kHeads, kTokens), 0x4002U);
    const auto v      = make_bf16_input(dense_elements(kHeadDim, kHeads, kTokens), 0x4003U);
    const auto q_bits = to_bf16_bits(q);
    const auto k_bits = to_bf16_bits(k);
    const auto v_bits = to_bf16_bits(v);
    std::vector<std::uint16_t> packed(static_cast<std::size_t>(kStride) * kTokens);
    for (int token = 0; token < kTokens; ++token) {
        const std::size_t dense_base  = static_cast<std::size_t>(token) * kPlane;
        const std::size_t packed_base = static_cast<std::size_t>(token) * kStride;
        std::copy_n(q_bits.data() + dense_base, kPlane, packed.data() + packed_base);
        std::copy_n(k_bits.data() + dense_base, kPlane, packed.data() + packed_base + kPlane);
        std::copy_n(v_bits.data() + dense_base, kPlane, packed.data() + packed_base + 2 * kPlane);
    }
    std::vector<int> positions(2 * kTokens);
    for (int token = 0; token < kTokens; ++token) {
        positions[token]           = token / 4;
        positions[kTokens + token] = token % 4;
    }
    const auto q_expected = rope_oracle(q, positions, geometry, kHeads);
    const auto k_expected = rope_oracle(k, positions, geometry, kHeads);

    GuardedDeviceBuffer packed_device(packed.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer position_device(positions.size() * sizeof(int));
    packed_device.copy_from_host(packed.data(), packed_device.bytes());
    position_device.copy_from_host(positions.data(), position_device.bytes());

    auto* packed_data = static_cast<std::uint16_t*>(packed_device.data());
    Tensor position_tensor(position_device.data(), DType::I32, {kTokens, 2});
    Tensor q_tensor(packed_data, DType::BF16, {kHeadDim, kHeads, kTokens});
    Tensor k_tensor(packed_data + kPlane, DType::BF16, {kHeadDim, kHeads, kTokens});
    q_tensor.nb[2] = static_cast<std::int64_t>(kStride) * sizeof(std::uint16_t);
    k_tensor.nb[2] = static_cast<std::int64_t>(kStride) * sizeof(std::uint16_t);
    ops::rope(position_tensor, kHeadDim, kVisionTheta, q_tensor, k_tensor, nullptr);
    cuda_synchronize();

    const auto got = from_device<std::uint16_t>(packed_device.data(), packed.size());
    std::vector<std::uint16_t> q_storage(static_cast<std::size_t>(kStride) * kTokens);
    std::vector<std::uint16_t> k_storage(static_cast<std::size_t>(kStride) * kTokens);
    for (int token = 0; token < kTokens; ++token) {
        const std::size_t packed_base = static_cast<std::size_t>(token) * kStride;
        std::copy_n(got.data() + packed_base, kPlane, q_storage.data() + packed_base);
        std::copy_n(got.data() + packed_base + kPlane, kPlane, k_storage.data() + packed_base);
    }

    int failures = 0;
    failures +=
        verify_rope_profile("vision packed q", gather_dense(q_storage, kPlane, kStride, kTokens),
                            q_expected, q, geometry, kHeads);
    failures +=
        verify_rope_profile("vision packed k", gather_dense(k_storage, kPlane, kStride, kTokens),
                            k_expected, k, geometry, kHeads);
    for (int token = 0; token < kTokens; ++token) {
        const std::size_t dense_base  = static_cast<std::size_t>(token) * kPlane;
        const std::size_t packed_base = static_cast<std::size_t>(token) * kStride;
        if (!std::equal(v_bits.begin() + static_cast<std::ptrdiff_t>(dense_base),
                        v_bits.begin() + static_cast<std::ptrdiff_t>(dense_base + kPlane),
                        got.begin() + static_cast<std::ptrdiff_t>(packed_base + 2 * kPlane))) {
            std::cerr << "vision packed qkv: V plane changed at token=" << token << '\n';
            ++failures;
            break;
        }
    }
    failures += verify_exact("vision packed positions",
                             from_device<int>(position_device.data(), positions.size()), positions);
    failures += packed_device.verify_guards("vision packed qkv guards");
    failures += position_device.verify_guards("vision packed position guards");
    return failures;
}

// --- Vision axial 2-D (Inkling 2 Mini, head_dim = rotary_dim = 64) ----------------------------
//
// The committed route for this mode is the dedicated axial kernel (src/ops/kernel/rope.cuh): one
// CTA per token, lane = adjacent pair, one warp per head. A throw is reported as a failure rather
// than a skip, and every grid fixture also runs the split-half mutation control below.

// (row, column) rows in the [T,2] layout of the Op: axis-major, axis 0 = height, axis 1 = width.
// Row 0 is the CLS position (0,0); the rows*columns sub-patches follow in spatial-merge-block order
// (block_row, block_col, inner_row, inner_col) with 1-based coordinates, the table the golden
// records as rope_positions_full (tools/inkling2_vision/golden.py geometry()). rows and columns
// are the patch-grid sides (even, spatial_merge_size = 2), so tokens = 1 + rows*columns. A
// non-square grid keeps the two coordinates distinguishable: a swapped width/height frequency
// block cannot pass.
std::vector<int> make_vision_axial_positions(int rows, int columns) {
    constexpr int kMerge = 2;
    const int tokens     = 1 + rows * columns;
    std::vector<int> positions(static_cast<std::size_t>(2) * tokens, 0);
    int token = 1;
    for (int block_row = 0; block_row < rows / kMerge; ++block_row) {
        for (int block_col = 0; block_col < columns / kMerge; ++block_col) {
            for (int inner_row = 0; inner_row < kMerge; ++inner_row) {
                for (int inner_col = 0; inner_col < kMerge; ++inner_col, ++token) {
                    const std::size_t height = static_cast<std::size_t>(token);
                    const std::size_t width  = static_cast<std::size_t>(tokens) + token;
                    positions[height]        = block_row * kMerge + inner_row + 1;
                    positions[width]         = block_col * kMerge + inner_col + 1;
                }
            }
        }
    }
    return positions;
}

// Axial inputs without a negative zero: the (0,0) row is checked bit-exactly, and the sign of a
// zero produced by x*cos - y*sin is private arithmetic, not part of the contract.
std::vector<std::uint16_t> make_axial_input_bits(std::size_t elements, std::uint32_t seed) {
    auto bits = to_bf16_bits(make_bf16_input(elements, seed));
    for (std::uint16_t& bit : bits) {
        if (bit == 0x8000U) bit = 0x0000U;
    }
    return bits;
}

std::vector<float> promote_bf16_bits(const std::vector<std::uint16_t>& bits) {
    std::vector<float> values(bits.size());
    for (std::size_t i = 0; i < bits.size(); ++i) values[i] = bf16_to_f32(bits[i]);
    return values;
}

// Same gather as gather_dense, but keeping the raw BF16 bits for an exact comparison.
std::vector<std::uint16_t> gather_bits(const std::vector<std::uint16_t>& storage,
                                       int dense_token_elements, int token_stride, int tokens) {
    std::vector<std::uint16_t> dense(static_cast<std::size_t>(dense_token_elements) * tokens);
    for (int token = 0; token < tokens; ++token) {
        std::copy_n(storage.data() + static_cast<std::size_t>(token) * token_stride,
                    dense_token_elements,
                    dense.data() + static_cast<std::size_t>(token) * dense_token_elements);
    }
    return dense;
}

template <typename Call>
int expect_rotated(const std::string& label, Call&& call) {
    try {
        call();
    } catch (const std::exception& error) {
        std::cerr << label
                  << ": registered axial profile threw instead of rotating: " << error.what()
                  << '\n';
        return 1;
    }
    return 0;
}

// Every angle of a (0,0) row is zero, so rope.h promises those rows as a bit-exact identity handled
// by the positions table. This is the one place in the RoPE suite with an exact-bit expectation.
int verify_zero_position_identity(const std::string& label,
                                  const std::vector<std::uint16_t>& storage,
                                  const std::vector<std::uint16_t>& before, int head_dim, int heads,
                                  int tokens, int token_stride, const std::vector<int>& positions) {
    std::size_t checked = 0;
    for (int token = 0; token < tokens; ++token) {
        if (positions[static_cast<std::size_t>(token)] != 0 ||
            positions[static_cast<std::size_t>(tokens) + token] != 0) {
            continue;
        }
        for (int head = 0; head < heads; ++head) {
            for (int dim = 0; dim < head_dim; ++dim) {
                const std::size_t stored = static_cast<std::size_t>(token) * token_stride +
                                           static_cast<std::size_t>(head) * head_dim + dim;
                if (storage[stored] != before[dense_index(head_dim, heads, token, head, dim)]) {
                    std::cerr << label << ": zero-position row changed at token=" << token
                              << " head=" << head << " dim=" << dim << '\n';
                    return 1;
                }
                ++checked;
            }
        }
    }
    if (checked == 0) {
        std::cerr << label << ": fixture contains no (0,0) position row\n";
        return 1;
    }
    return 0;
}

// Mutation control. The split-half axial rotation (the same frequency table, pairing (i, i+32)
// instead of the adjacent (2j, 2j+1)) is what the generic split-half kernel would have applied to
// this geometry. It must violate the shared RoPE profile on the same fixture; otherwise these
// cases could not tell the interleaved pairing from the split-half one.
std::vector<double> split_half_axial(const std::vector<float>& input,
                                     const std::vector<int>& positions, const Geometry& geometry,
                                     int heads) {
    std::vector<double> output(input.begin(), input.end());
    const int half  = geometry.rotary_dim / 2;
    const int block = geometry.rotary_dim / 4;
    for (int token = 0; token < geometry.tokens; ++token) {
        for (int head = 0; head < heads; ++head) {
            for (int pair = 0; pair < half; ++pair) {
                const int axis = pair < block ? 1 : 0;
                const double frequency =
                    std::pow(static_cast<double>(geometry.theta),
                             -2.0 * static_cast<double>(pair % block) / static_cast<double>(half));
                const double phase =
                    static_cast<double>(
                        positions[static_cast<std::size_t>(axis) * geometry.tokens + token]) *
                    frequency;
                const double cosine  = std::cos(phase);
                const double sine    = std::sin(phase);
                const std::size_t lo = dense_index(geometry.head_dim, heads, token, head, pair);
                const std::size_t hi =
                    dense_index(geometry.head_dim, heads, token, head, pair + half);
                const double first  = static_cast<double>(input[lo]);
                const double second = static_cast<double>(input[hi]);
                output[lo]          = first * cosine - second * sine;
                output[hi]          = second * cosine + first * sine;
            }
        }
    }
    return output;
}

int run_vision_axial_pair_case(const Geometry& geometry, int q_heads, int k_heads,
                               const std::vector<int>& positions, int q_padding = 0,
                               int k_padding = 0) {
    constexpr std::uint16_t kPadding = 0x3f81U;
    const int tokens                 = geometry.tokens;
    if (static_cast<int>(positions.size()) != 2 * tokens) {
        std::cerr << geometry.label << ": position table size mismatch\n";
        return 1;
    }
    const int q_dense_per_token = geometry.head_dim * q_heads;
    const int k_dense_per_token = geometry.head_dim * k_heads;
    const int q_stride          = q_dense_per_token + q_padding;
    const int k_stride          = k_dense_per_token + k_padding;

    const auto q_bits =
        make_axial_input_bits(dense_elements(geometry.head_dim, q_heads, tokens), 0x5001U);
    const auto k_bits =
        make_axial_input_bits(dense_elements(geometry.head_dim, k_heads, tokens), 0x5002U);
    const auto q = promote_bf16_bits(q_bits);
    const auto k = promote_bf16_bits(k_bits);
    const auto q_storage =
        make_strided_storage(q_bits, q_dense_per_token, q_stride, tokens, kPadding);
    const auto k_storage =
        make_strided_storage(k_bits, k_dense_per_token, k_stride, tokens, kPadding);
    const auto q_expected = rope_oracle(q, positions, geometry, q_heads);
    const auto k_expected = rope_oracle(k, positions, geometry, k_heads);

    GuardedDeviceBuffer q_device(q_storage.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer k_device(k_storage.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer position_device(positions.size() * sizeof(int));
    q_device.copy_from_host(q_storage.data(), q_device.bytes());
    k_device.copy_from_host(k_storage.data(), k_device.bytes());
    position_device.copy_from_host(positions.data(), position_device.bytes());

    Tensor position_tensor(position_device.data(), DType::I32, {tokens, 2});
    Tensor q_tensor(q_device.data(), DType::BF16, {geometry.head_dim, q_heads, tokens});
    Tensor k_tensor(k_device.data(), DType::BF16, {geometry.head_dim, k_heads, tokens});
    q_tensor.nb[2] = static_cast<std::int64_t>(q_stride) * sizeof(std::uint16_t);
    k_tensor.nb[2] = static_cast<std::int64_t>(k_stride) * sizeof(std::uint16_t);

    const std::string label = geometry.label;
    int failures            = expect_rotated(label, [&] {
        ops::rope(position_tensor, geometry.rotary_dim, geometry.theta, q_tensor, k_tensor,
                             nullptr);
        cuda_synchronize();
    });
    if (failures != 0) return failures;

    const auto q_got = from_device<std::uint16_t>(q_device.data(), q_storage.size());
    const auto k_got = from_device<std::uint16_t>(k_device.data(), k_storage.size());
    failures +=
        verify_rope_profile(label + " q", gather_dense(q_got, q_dense_per_token, q_stride, tokens),
                            q_expected, q, geometry, q_heads);
    failures +=
        verify_rope_profile(label + " k", gather_dense(k_got, k_dense_per_token, k_stride, tokens),
                            k_expected, k, geometry, k_heads);
    // rotary_dim covers the whole head here, so there is no unrotated tail; the padding and the
    // (0,0) row are the untouched regions this mode promises.
    failures += verify_padding(label + " q", q_got, q_dense_per_token, q_stride, tokens, kPadding);
    failures += verify_padding(label + " k", k_got, k_dense_per_token, k_stride, tokens, kPadding);
    failures += verify_zero_position_identity(label + " q", q_got, q_bits, geometry.head_dim,
                                              q_heads, tokens, q_stride, positions);
    failures += verify_zero_position_identity(label + " k", k_got, k_bits, geometry.head_dim,
                                              k_heads, tokens, k_stride, positions);
    // A fixture whose every position is (0,0) makes both pairings the identity, so it cannot
    // discriminate; the mutation control runs on the fixtures that carry a real grid.
    const bool any_position =
        std::any_of(positions.begin(), positions.end(), [](int value) { return value != 0; });
    if (any_position) {
        const int rejected = verify_rope_profile(label + " split-half mutation",
                                                 split_half_axial(q, positions, geometry, q_heads),
                                                 q_expected, q, geometry, q_heads);
        if (rejected == 0) {
            std::cerr << label
                      << ": split-half pairing passed the profile; the fixture does not "
                         "separate it from the interleaved pairing\n";
            ++failures;
        }
    }
    failures += verify_exact((label + " positions").c_str(),
                             from_device<int>(position_device.data(), positions.size()), positions);
    failures += q_device.verify_guards(label + " q guards");
    failures += k_device.verify_guards(label + " k guards");
    failures += position_device.verify_guards(label + " position guards");
    return failures;
}

int run_vision_axial_single_case(const Geometry& geometry, int heads,
                                 const std::vector<int>& positions, int padding = 0) {
    constexpr std::uint16_t kPadding = 0x3f81U;
    const int tokens                 = geometry.tokens;
    const int dense_per_token        = geometry.head_dim * heads;
    const int token_stride           = dense_per_token + padding;
    const auto bits =
        make_axial_input_bits(dense_elements(geometry.head_dim, heads, tokens), 0x5003U);
    const auto input = promote_bf16_bits(bits);
    const auto storage =
        make_strided_storage(bits, dense_per_token, token_stride, tokens, kPadding);
    const auto expected = rope_oracle(input, positions, geometry, heads);

    GuardedDeviceBuffer device(storage.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer position_device(positions.size() * sizeof(int));
    device.copy_from_host(storage.data(), device.bytes());
    position_device.copy_from_host(positions.data(), position_device.bytes());

    Tensor position_tensor(position_device.data(), DType::I32, {tokens, 2});
    Tensor tensor(device.data(), DType::BF16, {geometry.head_dim, heads, tokens});
    tensor.nb[2] = static_cast<std::int64_t>(token_stride) * sizeof(std::uint16_t);

    const std::string label = std::string(geometry.label) + " single";
    int failures            = expect_rotated(label, [&] {
        ops::rope(position_tensor, geometry.rotary_dim, geometry.theta, tensor, nullptr);
        cuda_synchronize();
    });
    if (failures != 0) return failures;

    const auto got = from_device<std::uint16_t>(device.data(), storage.size());
    failures += verify_rope_profile(label, gather_dense(got, dense_per_token, token_stride, tokens),
                                    expected, input, geometry, heads);
    failures += verify_padding(label, got, dense_per_token, token_stride, tokens, kPadding);
    failures += verify_zero_position_identity(label, got, bits, geometry.head_dim, heads, tokens,
                                              token_stride, positions);
    failures += verify_exact((label + " positions").c_str(),
                             from_device<int>(position_device.data(), positions.size()), positions);
    failures += device.verify_guards(label + " guards");
    failures += position_device.verify_guards(label + " position guards");
    return failures;
}

// The production Inkling 2 qkv layout: one Linear writes three head planes per token, and rope
// rotates the q and k views through the padded token stride. V must stay bit-exact.
int run_vision_axial_packed_case(int rows, int columns) {
    constexpr int kHeadDim = 64;
    constexpr int kHeads   = 16;
    constexpr int kPlane   = kHeadDim * kHeads;
    const int tokens       = 1 + rows * columns;
    const int kStride      = 3 * kPlane;
    const Geometry geometry{
        "vision axial packed qkv", kHeadDim, kHeadDim, 2, tokens, kVisionTheta, true};

    const auto q_bits    = make_axial_input_bits(dense_elements(kHeadDim, kHeads, tokens), 0x5004U);
    const auto k_bits    = make_axial_input_bits(dense_elements(kHeadDim, kHeads, tokens), 0x5005U);
    const auto v_bits    = make_axial_input_bits(dense_elements(kHeadDim, kHeads, tokens), 0x5006U);
    const auto q         = promote_bf16_bits(q_bits);
    const auto k         = promote_bf16_bits(k_bits);
    const auto positions = make_vision_axial_positions(rows, columns);
    const auto q_expected = rope_oracle(q, positions, geometry, kHeads);
    const auto k_expected = rope_oracle(k, positions, geometry, kHeads);

    std::vector<std::uint16_t> packed(static_cast<std::size_t>(kStride) * tokens);
    for (int token = 0; token < tokens; ++token) {
        const std::size_t dense_base  = static_cast<std::size_t>(token) * kPlane;
        const std::size_t packed_base = static_cast<std::size_t>(token) * kStride;
        std::copy_n(q_bits.data() + dense_base, kPlane, packed.data() + packed_base);
        std::copy_n(k_bits.data() + dense_base, kPlane, packed.data() + packed_base + kPlane);
        std::copy_n(v_bits.data() + dense_base, kPlane, packed.data() + packed_base + 2 * kPlane);
    }

    GuardedDeviceBuffer packed_device(packed.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer position_device(positions.size() * sizeof(int));
    packed_device.copy_from_host(packed.data(), packed_device.bytes());
    position_device.copy_from_host(positions.data(), position_device.bytes());

    auto* packed_data = static_cast<std::uint16_t*>(packed_device.data());
    Tensor position_tensor(position_device.data(), DType::I32, {tokens, 2});
    Tensor q_tensor(packed_data, DType::BF16, {kHeadDim, kHeads, tokens});
    Tensor k_tensor(packed_data + kPlane, DType::BF16, {kHeadDim, kHeads, tokens});
    q_tensor.nb[2] = static_cast<std::int64_t>(kStride) * sizeof(std::uint16_t);
    k_tensor.nb[2] = static_cast<std::int64_t>(kStride) * sizeof(std::uint16_t);

    int failures = expect_rotated(geometry.label, [&] {
        ops::rope(position_tensor, kHeadDim, kVisionTheta, q_tensor, k_tensor, nullptr);
        cuda_synchronize();
    });
    if (failures != 0) return failures;

    const auto got = from_device<std::uint16_t>(packed_device.data(), packed.size());
    std::vector<std::uint16_t> q_storage(static_cast<std::size_t>(kStride) * tokens);
    std::vector<std::uint16_t> k_storage(static_cast<std::size_t>(kStride) * tokens);
    std::vector<std::uint16_t> v_storage(static_cast<std::size_t>(kStride) * tokens);
    for (int token = 0; token < tokens; ++token) {
        const std::size_t packed_base = static_cast<std::size_t>(token) * kStride;
        std::copy_n(got.data() + packed_base, kPlane, q_storage.data() + packed_base);
        std::copy_n(got.data() + packed_base + kPlane, kPlane, k_storage.data() + packed_base);
        std::copy_n(got.data() + packed_base + 2 * kPlane, kPlane, v_storage.data() + packed_base);
    }

    failures += verify_rope_profile("vision axial packed q",
                                    gather_dense(q_storage, kPlane, kStride, tokens), q_expected, q,
                                    geometry, kHeads);
    failures += verify_rope_profile("vision axial packed k",
                                    gather_dense(k_storage, kPlane, kStride, tokens), k_expected, k,
                                    geometry, kHeads);
    failures += verify_zero_position_identity("vision axial packed q", q_storage, q_bits, kHeadDim,
                                              kHeads, tokens, kStride, positions);
    failures += verify_exact("vision axial packed v",
                             gather_bits(v_storage, kPlane, kStride, tokens), v_bits);
    failures += verify_exact("vision axial packed positions",
                             from_device<int>(position_device.data(), positions.size()), positions);
    failures += packed_device.verify_guards("vision axial packed qkv guards");
    failures += position_device.verify_guards("vision axial packed position guards");
    return failures;
}

// Domain rejections of the axial mode. These are host-side wrapper checks: they hold with or
// without any device dispatch (the wrapper validates them from metadata).
int run_vision_axial_rejections() {
    constexpr int kTokens = 5;
    DeviceBuffer positions(2 * kTokens * sizeof(int));
    // Sized for the widest rejection shape (head_dim 80); the wrapper rejects from metadata before
    // any device access, but the views should stay inside a real allocation.
    DeviceBuffer tensor(80 * 16 * kTokens * sizeof(std::uint16_t));

    int failures = 0;
    auto expect  = [&](const char* what, auto&& call) {
        try {
            call();
        } catch (const std::invalid_argument& error) {
            // A metadata-only rejection; a case that is really inside the registered domain must
            // not pass as a domain rejection.
            if (std::string(error.what()).find("kernel") != std::string::npos) {
                std::cerr << "rope case rejected by a dispatch check rather than its metadata: "
                          << what << '\n';
                ++failures;
            }
            return;
        }
        std::cerr << "rope accepted " << what << '\n';
        ++failures;
    };

    const Tensor positions_2d(positions.p, DType::I32, {kTokens, 2});
    const Tensor positions_1d(positions.p, DType::I32, {kTokens, 1});
    const Tensor positions_3d(positions.p, DType::I32, {kTokens, 3});
    const Tensor positions_bad_rank(positions.p, DType::I32, {kTokens, 2, 2});
    Tensor q64(tensor.p, DType::BF16, {64, 16, kTokens});
    Tensor q72(tensor.p, DType::BF16, {72, 16, kTokens});
    Tensor q80(tensor.p, DType::BF16, {80, 16, kTokens});

    // A 2-D table only registers the D72 Vision and the D64 axial modes.
    expect("2-D positions with head_dim 64 and rotary_dim 32", [&] {
        Tensor k64(tensor.p, DType::BF16, {64, 16, kTokens});
        ops::rope(positions_2d, 32, kVisionTheta, q64, k64, nullptr);
    });
    expect("2-D positions with head_dim 64 and rotary_dim 72", [&] {
        Tensor k64(tensor.p, DType::BF16, {64, 16, kTokens});
        ops::rope(positions_2d, 72, kVisionTheta, q64, k64, nullptr);
    });
    expect("2-D positions with head_dim 72 and rotary_dim 64", [&] {
        Tensor k64(tensor.p, DType::BF16, {64, 16, kTokens});
        ops::rope(positions_2d, 64, kVisionTheta, q72, k64, nullptr);
    });
    expect("2-D positions with head_dim 80", [&] {
        Tensor k80(tensor.p, DType::BF16, {80, 16, kTokens});
        ops::rope(positions_2d, 80, kVisionTheta, q80, k80, nullptr);
    });
    // The axial pairing is a 2-D mode: a one- or three-axis table with D64 is not it.
    expect("1-D positions with head_dim 64", [&] {
        Tensor k64(tensor.p, DType::BF16, {64, 16, kTokens});
        ops::rope(positions_1d, 64, kVisionTheta, q64, k64, nullptr);
    });
    expect("3-D MRoPE positions with head_dim 64", [&] {
        Tensor k64(tensor.p, DType::BF16, {64, 16, kTokens});
        ops::rope(positions_3d, 64, kVisionTheta, q64, k64, nullptr);
    });
    expect("a four-axis position table", [&] {
        Tensor k64(tensor.p, DType::BF16, {64, 16, kTokens});
        ops::rope(positions_bad_rank, 64, kVisionTheta, q64, k64, nullptr);
    });
    expect("positions whose token count disagrees with q", [&] {
        const Tensor short_positions(positions.p, DType::I32, {kTokens - 1, 2});
        Tensor k64(tensor.p, DType::BF16, {64, 16, kTokens});
        ops::rope(short_positions, 64, kVisionTheta, q64, k64, nullptr);
    });
    expect("a non-I32 position table", [&] {
        const Tensor f32_positions(positions.p, DType::FP32, {kTokens, 2});
        Tensor k64(tensor.p, DType::BF16, {64, 16, kTokens});
        ops::rope(f32_positions, 64, kVisionTheta, q64, k64, nullptr);
    });
    expect("an odd rotary_dim", [&] {
        Tensor k64(tensor.p, DType::BF16, {64, 16, kTokens});
        ops::rope(positions_2d, 63, kVisionTheta, q64, k64, nullptr);
    });
    expect("a non-positive theta", [&] {
        Tensor k64(tensor.p, DType::BF16, {64, 16, kTokens});
        ops::rope(positions_2d, 64, 0.0F, q64, k64, nullptr);
    });
    expect("a zero head count", [&] {
        Tensor q_zero(tensor.p, DType::BF16, {64, 0, kTokens});
        Tensor k_zero(tensor.p, DType::BF16, {64, 0, kTokens});
        ops::rope(positions_2d, 64, kVisionTheta, q_zero, k_zero, nullptr);
    });
    expect("k with a token count that disagrees with q", [&] {
        Tensor k_short(tensor.p, DType::BF16, {64, 16, kTokens - 1});
        ops::rope(positions_2d, 64, kVisionTheta, q64, k_short, nullptr);
    });
    expect("a non-contiguous position table", [&] {
        Tensor padded_positions(positions.p, DType::I32, {kTokens, 2});
        padded_positions.nb[1] = static_cast<std::int64_t>(kTokens + 1) * sizeof(int);
        Tensor k64(tensor.p, DType::BF16, {64, 16, kTokens});
        ops::rope(padded_positions, 64, kVisionTheta, q64, k64, nullptr);
    });
    expect("a null position table", [&] {
        const Tensor null_positions(nullptr, DType::I32, {kTokens, 2});
        Tensor k64(tensor.p, DType::BF16, {64, 16, kTokens});
        ops::rope(null_positions, 64, kVisionTheta, q64, k64, nullptr);
    });
    // The single-tensor form shares the same mode table.
    expect("the single form with 1-D positions and head_dim 64",
           [&] { ops::rope(positions_1d, 64, kVisionTheta, q64, nullptr); });
    expect("the single form with head_dim 64 and rotary_dim 32",
           [&] { ops::rope(positions_2d, 32, kVisionTheta, q64, nullptr); });

    // A zero-extent call is a no-op before the dispatch point, so it must not throw. Tensor's
    // constructor refuses a zero extent, so the empty views are widened after construction.
    try {
        Tensor empty_positions(positions.p, DType::I32, {1, 2});
        Tensor q_empty(tensor.p, DType::BF16, {64, 16, 1});
        Tensor k_empty(tensor.p, DType::BF16, {64, 16, 1});
        empty_positions.ne[0] = 0;
        q_empty.ne[2]         = 0;
        k_empty.ne[2]         = 0;
        ops::rope(empty_positions, 64, kVisionTheta, q_empty, k_empty, nullptr);
        ops::rope(empty_positions, 64, kVisionTheta, q_empty, nullptr);
    } catch (const std::exception& error) {
        std::cerr << "rope rejected a zero-extent axial call: " << error.what() << '\n';
        ++failures;
    }
    return failures;
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }

    int failures = 0;

    // Text pair form: both registered checkpoint geometries, decode/prefill, and 1-D/MRoPE.
    for (int axes : {1, 3}) {
        for (int width : {2, 7, 16}) {
            for (int batch : {1, 8}) {
                failures += run_pair_case(
                    {"27b dflash2 lanes", 256, 64, axes, width * batch, kTextTheta}, 24, 4, 131072,
                    batch == 8 ? 16 : 0, batch == 8 ? 8 : 0, width, width == 16 && batch == 8);
            }
        }
    }
    failures += run_pair_case({"27b text decode", 256, 64, 1, 1, kTextTheta}, 24, 4, 31);
    failures += run_pair_case({"27b text mrope prefill", 256, 64, 3, 128, kTextTheta}, 24, 4, 4096);
    failures += run_pair_case({"head 256 text native-context tail", 256, 64, 1, 7, kTextTheta}, 16,
                              2, 262'137);
    failures +=
        run_pair_case({"head 256 text mrope", 256, 64, 3, 7, kTextTheta}, 16, 2, 2048, 16, 8);

    // MTP bulk K append uses the single-tensor form; proposal tail uses the pair form above.
    failures += run_single_case({"27b mtp k mrope", 256, 64, 3, 128, kTextTheta}, 4, 8192);
    failures += run_single_case({"head 256 k text", 256, 64, 1, 5, kTextTheta}, 2, 16384, 8);

    failures += run_vision_packed_case();

    // Head dim 128 with full rotation: the pair form at 16 tokens and the single-K form at 128.
    failures += run_pair_case({"head 128 pair", 128, 128, 1, 16, kTextTheta}, 32, 8, 262'128);
    failures +=
        run_single_case({"head 128 single k", 128, 128, 1, 128, kTextTheta}, 8, 131'072, 16);

    // Inkling 2 Mini Vision axial 2-D: D = rotary_dim = 64, adjacent interleaved pairs, the width
    // coordinate driving the first 16 frequencies and the height coordinate the second 16. The
    // geometry table below includes the golden's 12x12 fixture (145 rows) and a 32x32 patch grid;
    // the domain rejections and the zero-extent no-op are host-side wrapper logic.
    failures += run_vision_axial_rejections();
    failures += run_vision_axial_pair_case(vision_axial_geometry("vision axial cls", 1), 16, 16,
                                           make_vision_axial_positions(0, 0));
    failures += run_vision_axial_pair_case(vision_axial_geometry("vision axial one tile", 5), 16,
                                           16, make_vision_axial_positions(2, 2));
    failures +=
        run_vision_axial_pair_case(vision_axial_geometry("vision axial non-square grid", 33), 16,
                                   16, make_vision_axial_positions(4, 8), 16, 8);
    failures += run_vision_axial_pair_case(vision_axial_geometry("vision axial padded strides", 17),
                                           16, 16, make_vision_axial_positions(4, 4), 16, 8);
    failures +=
        run_vision_axial_pair_case(vision_axial_geometry("vision axial val6x6 fixture", 145), 16,
                                   16, make_vision_axial_positions(12, 12));
    failures += run_vision_axial_pair_case(vision_axial_geometry("vision axial large grid", 1025),
                                           16, 16, make_vision_axial_positions(32, 32));
    failures += run_vision_axial_single_case(vision_axial_geometry("vision axial mlp-side k", 17),
                                             16, make_vision_axial_positions(4, 4), 8);
    failures += run_vision_axial_single_case(vision_axial_geometry("vision axial cls single", 1),
                                             16, make_vision_axial_positions(0, 0));
    failures += run_vision_axial_packed_case(2, 2);
    failures += run_vision_axial_packed_case(6, 6);

    std::cout << (failures == 0 ? "OK" : "FAIL") << " rope correctness\n";
    return failures == 0 ? 0 : 1;
}
