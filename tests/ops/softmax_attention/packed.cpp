#include "ninfer/ops/softmax_attention.h"

#include "ops/op_tester.h"
#include "ops/softmax_attention/oracle.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

constexpr int kHeads = 16;

// The two registered profiles of packed_softmax_attention (softmax_attention.h). The FP64 oracle
// uses the exact mathematical scale (head_dim^-0.5), matching the Inkling 2 golden's
// head_dim ** -0.5 and Qwen3.5's 1/sqrt(72); the public scale is the FP32 value the Op validates.
struct Profile {
    const char* label;
    int head_dim;
    float scale;
    double oracle_scale;
};

constexpr Profile kQwenVisionProfile{"d72", 72, 0.11785113019775792073F, 1.0 / std::sqrt(72.0)};
constexpr Profile kInklingVisionProfile{"d64", 64, 0.125F, 0.125};

// Suite criterion for a BF16 output against the FP64 dense reference. Both registered routes are
// dense non-causal block-diagonal attention with BF16 inputs/outputs and FP32 score, Softmax and
// P*V accumulation, so they share one arithmetic profile (op-development.md 6.3): the only error
// the suite has to absorb is the single BF16 output round plus FP32 reduction-order differences.
//
// The Inkling 2 target is SDPA semantics exactly as recorded in tools/inkling2_vision/README.md
// answer (g): BF16 q/k/v, FP32 score accumulation, FP32 Softmax, and an FP32-accumulated P*V with
// probabilities that are never rounded to BF16. That is the committed contract
// (softmax_attention.h). This budget is NOT what enforces it: at the attention-output level a
// BF16-probability (eager) variant sits at rel_l2 ~1.6-1.7e-3, inside this 2.5e-3 budget, because
// the single BF16 output round dominates. The eager-vs-SDPA separation (rel_l2 7.8e-3 on val6x6)
// is measured at the MERGED-OUTPUT level and is discriminated by the M6 stage goldens, where the
// deviation reaches 76% of that gate's budget. The suite comment here records the arithmetic
// profile the criterion encodes, not a claim that it rejects BF16 probabilities.
constexpr ReductionCriterion kPackedAttentionBf16Criterion{
    .relative_l2                     = 2.5e-3,
    .gross_absolute                  = 1e-3,
    .gross_relative_to_max_reference = 2.8e-3,
};

std::size_t index_of(int head_dim, int token, int head, int d) {
    return (static_cast<std::size_t>(token) * kHeads + static_cast<std::size_t>(head)) *
               static_cast<std::size_t>(head_dim) +
           static_cast<std::size_t>(d);
}

std::vector<std::uint16_t> bf16_bits(const std::vector<float>& values) {
    std::vector<std::uint16_t> bits(values.size());
    for (std::size_t i = 0; i < values.size(); ++i) bits[i] = f32_to_bf16(values[i]);
    return bits;
}

// Independent FP64 dense reference: one naive softmax attention per packed segment, so no score
// crosses a segment boundary. No production tiling, cache addressing, or reduction tree.
void packed_attention_oracle(const std::vector<float>& q, const std::vector<float>& k,
                             const std::vector<float>& v, const std::vector<int>& cu_seqlens,
                             const Profile& profile, std::vector<double>& out) {
    const ops::AttentionHeadGeometry geometry{profile.head_dim, kHeads, kHeads};
    out.assign(q.size(), 0.0);

    for (std::size_t segment = 0; segment + 1 < cu_seqlens.size(); ++segment) {
        const int begin = cu_seqlens[segment];
        const int end   = cu_seqlens[segment + 1];
        naive_dense_softmax_attention(
            geometry, end - begin, end - begin, profile.oracle_scale,
            [&](int d, int head, int token) {
                return static_cast<double>(q[index_of(profile.head_dim, begin + token, head, d)]);
            },
            [&](int d, int head, int token) {
                return static_cast<double>(k[index_of(profile.head_dim, begin + token, head, d)]);
            },
            [&](int d, int head, int token) {
                return static_cast<double>(v[index_of(profile.head_dim, begin + token, head, d)]);
            },
            [](int, int) { return true; },
            [&](int d, int head, int token, double value) {
                out[index_of(profile.head_dim, begin + token, head, d)] = value;
            });
    }
}

enum class StorageProfile {
    Contiguous,
    InterleavedQkv,
};

enum class InputProfile {
    Random,
    SegmentIsolation,
};

const char* storage_name(StorageProfile profile) {
    return profile == StorageProfile::Contiguous ? "contiguous" : "interleaved-qkv";
}

int run_case(const std::vector<int>& cu_seqlens, std::uint32_t seed, StorageProfile storage_profile,
             const Profile& profile, InputProfile input_profile = InputProfile::Random) {
    const int tokens              = cu_seqlens.back();
    const int head_dim            = profile.head_dim;
    const std::size_t token_plane = static_cast<std::size_t>(kHeads) * head_dim;
    const std::size_t value_count = static_cast<std::size_t>(tokens) * token_plane;
    std::vector<float> q(value_count);
    std::vector<float> k(value_count);
    std::vector<float> v(value_count);
    fill_uniform(q, seed, -1.0f, 1.0f);
    fill_uniform(k, seed + 1, -1.0f, 1.0f);
    fill_uniform(v, seed + 2, -2.0f, 2.0f);
    if (input_profile == InputProfile::SegmentIsolation) {
        std::fill(q.begin(), q.end(), 0.0f);
        std::fill(k.begin(), k.end(), 0.0f);
        for (std::size_t segment = 0; segment + 1 < cu_seqlens.size(); ++segment) {
            const float segment_value = (segment & 1u) == 0 ? 4.0f : -3.0f;
            for (int token = cu_seqlens[segment]; token < cu_seqlens[segment + 1]; ++token) {
                std::fill_n(v.data() + static_cast<std::size_t>(token) * token_plane, token_plane,
                            segment_value);
            }
        }
    }
    round_to_bf16(q);
    round_to_bf16(k);
    round_to_bf16(v);

    std::vector<double> reference;
    packed_attention_oracle(q, k, v, cu_seqlens, profile, reference);

    const auto q_expected = bf16_bits(q);
    const auto k_expected = bf16_bits(k);
    const auto v_expected = bf16_bits(v);

    DeviceBuffer q_storage;
    DeviceBuffer k_storage;
    DeviceBuffer v_storage;
    DeviceBuffer interleaved_storage;
    Tensor q_tensor;
    Tensor k_tensor;
    Tensor v_tensor;
    std::vector<std::uint16_t> interleaved_expected;

    if (storage_profile == StorageProfile::Contiguous) {
        q_storage = to_device(q_expected);
        k_storage = to_device(k_expected);
        v_storage = to_device(v_expected);
        q_tensor  = Tensor(q_storage.p, DType::BF16, {head_dim, kHeads, tokens});
        k_tensor  = Tensor(k_storage.p, DType::BF16, {head_dim, kHeads, tokens});
        v_tensor  = Tensor(v_storage.p, DType::BF16, {head_dim, kHeads, tokens});
    } else {
        interleaved_expected.resize(value_count * 3);
        for (int token = 0; token < tokens; ++token) {
            const std::size_t source = static_cast<std::size_t>(token) * token_plane;
            const std::size_t target = static_cast<std::size_t>(token) * token_plane * 3;
            std::copy_n(q_expected.data() + source, token_plane,
                        interleaved_expected.data() + target);
            std::copy_n(k_expected.data() + source, token_plane,
                        interleaved_expected.data() + target + token_plane);
            std::copy_n(v_expected.data() + source, token_plane,
                        interleaved_expected.data() + target + token_plane * 2);
        }
        interleaved_storage = to_device(interleaved_expected);
        q_tensor       = Tensor(interleaved_storage.p, DType::BF16, {head_dim, kHeads, tokens});
        q_tensor.nb[2] = static_cast<std::int64_t>(token_plane * 3 * sizeof(std::uint16_t));
        k_tensor       = q_tensor;
        v_tensor       = q_tensor;
        k_tensor.data =
            static_cast<std::uint8_t*>(interleaved_storage.p) + token_plane * sizeof(std::uint16_t);
        v_tensor.data = static_cast<std::uint8_t*>(interleaved_storage.p) +
                        token_plane * 2 * sizeof(std::uint16_t);
    }

    GuardedDeviceBuffer d_out(value_count * sizeof(std::uint16_t));
    d_out.fill(0x7f);
    Tensor out_tensor(d_out.data(), DType::BF16, {head_dim, kHeads, tokens});

    const int segment_length = cu_seqlens[1] - cu_seqlens[0];
    for (std::size_t segment = 1; segment + 1 < cu_seqlens.size(); ++segment) {
        if (cu_seqlens[segment + 1] - cu_seqlens[segment] != segment_length) {
            throw std::logic_error("case requires equal segments");
        }
    }

    const std::string label =
        "packed_softmax_attention " + std::string(profile.label) + " T=" + std::to_string(tokens) +
        " S=" + std::to_string(cu_seqlens.size() - 1) + " L=" + std::to_string(segment_length) +
        " " + storage_name(storage_profile);
    const std::string qualified_label =
        input_profile == InputProfile::SegmentIsolation ? label + " segment-isolation" : label;

    // Every case below is inside the registered domain, so a throw is a failure, not a skip. The
    // D=64 route is a committed known-pending item (softmax_attention.h): its cases are expected to
    // stay red until the GPU-window kernel lands, and they report here rather than aborting the
    // rest of the suite.
    int failures = 0;
    try {
        ops::packed_softmax_attention(q_tensor, k_tensor, v_tensor,
                                      ops::AttentionHeadGeometry{head_dim, kHeads, kHeads},
                                      profile.scale, segment_length, out_tensor, nullptr);
        cuda_synchronize();
    } catch (const std::exception& error) {
        std::cerr << qualified_label
                  << ": registered profile threw instead of computing: " << error.what() << '\n';
        return 1;
    }

    failures +=
        verify_reduction(qualified_label.c_str(), from_device_bf16(d_out.data(), value_count),
                         reference, kPackedAttentionBf16Criterion);
    failures += d_out.verify_guards((qualified_label + " output guards").c_str());
    if (storage_profile == StorageProfile::Contiguous) {
        failures += verify_exact((qualified_label + " q unchanged").c_str(),
                                 from_device<std::uint16_t>(q_storage, value_count), q_expected);
        failures += verify_exact((qualified_label + " k unchanged").c_str(),
                                 from_device<std::uint16_t>(k_storage, value_count), k_expected);
        failures += verify_exact((qualified_label + " v unchanged").c_str(),
                                 from_device<std::uint16_t>(v_storage, value_count), v_expected);
    } else {
        failures += verify_exact(
            (qualified_label + " qkv storage unchanged").c_str(),
            from_device<std::uint16_t>(interleaved_storage, interleaved_expected.size()),
            interleaved_expected);
    }
    return failures;
}

// Domain rejections of the two registered profiles. A case that reaches the pending-kernel dispatch
// is not a validation rejection: the guard below turns that into a visible failure so an
// accidentally valid case cannot pass as "rejected".
int run_rejections() {
    constexpr int kTokens        = 8;
    constexpr std::int64_t elem  = 2;
    const std::size_t qwen_plane = static_cast<std::size_t>(kHeads) * 72;
    const std::size_t ink_plane  = static_cast<std::size_t>(kHeads) * 64;
    // Three full head planes of the wider profile: q, k and v each occupy one of them.
    DeviceBuffer large(3 * std::max(qwen_plane, ink_plane) * kTokens * sizeof(std::uint16_t));

    int failures         = 0;
    auto expect_rejected = [&](const char* what, auto&& call) {
        try {
            call();
        } catch (const std::invalid_argument& error) {
            const std::string message(error.what());
            if (message.find("pending") != std::string::npos) {
                std::cerr << "packed_softmax_attention case accepted as a rejection only because "
                             "the kernel is pending: "
                          << what << '\n';
                ++failures;
            }
            return;
        }
        std::cerr << "packed_softmax_attention accepted " << what << '\n';
        ++failures;
    };

    auto* const ink_base = static_cast<std::uint8_t*>(large.p);
    const Tensor q_ink(large.p, DType::BF16, {64, kHeads, kTokens});
    const Tensor k_ink(ink_base + ink_plane * kTokens * elem, DType::BF16, {64, kHeads, kTokens});
    const Tensor v_ink(ink_base + 2 * ink_plane * kTokens * elem, DType::BF16,
                       {64, kHeads, kTokens});
    const Tensor q_qwen(large.p, DType::BF16, {72, kHeads, kTokens});

    expect_rejected("the D=64 profile at the D=72 scale", [&] {
        Tensor out(large.p, DType::BF16, {64, kHeads, kTokens});
        ops::packed_softmax_attention(q_ink, k_ink, v_ink, {64, kHeads, kHeads},
                                      0.11785113019775792073F, kTokens, out, nullptr);
    });
    expect_rejected("the D=72 profile at the D=64 scale", [&] {
        Tensor out(large.p, DType::BF16, {72, kHeads, kTokens});
        ops::packed_softmax_attention(q_qwen, q_qwen, q_qwen, {72, kHeads, kHeads}, 0.125F, kTokens,
                                      out, nullptr);
    });
    expect_rejected("a non-finite D=64 scale", [&] {
        Tensor out(large.p, DType::BF16, {64, kHeads, kTokens});
        ops::packed_softmax_attention(q_ink, k_ink, v_ink, {64, kHeads, kHeads},
                                      std::numeric_limits<float>::infinity(), kTokens, out,
                                      nullptr);
    });
    for (const std::int32_t head_dim : {48, 80, 96, 128}) {
        expect_rejected("an unregistered head dimension", [&] {
            Tensor q_dim(large.p, DType::BF16, {head_dim, kHeads, kTokens});
            Tensor out(large.p, DType::BF16, {head_dim, kHeads, kTokens});
            ops::packed_softmax_attention(q_dim, q_dim, q_dim, {head_dim, kHeads, kHeads}, 0.125F,
                                          kTokens, out, nullptr);
        });
    }
    for (const ops::AttentionHeadGeometry geometry :
         {ops::AttentionHeadGeometry{64, 8, 8}, ops::AttentionHeadGeometry{64, 32, 16},
          ops::AttentionHeadGeometry{64, 16, 8}, ops::AttentionHeadGeometry{64, 16, 0}}) {
        expect_rejected("an unregistered head count or GQA split", [&] {
            Tensor out(large.p, DType::BF16, {64, kHeads, kTokens});
            ops::packed_softmax_attention(q_ink, k_ink, v_ink, geometry, 0.125F, kTokens, out,
                                          nullptr);
        });
    }
    expect_rejected("a q head dimension that contradicts the geometry", [&] {
        Tensor out(large.p, DType::BF16, {64, kHeads, kTokens});
        ops::packed_softmax_attention(q_qwen, k_ink, v_ink, {64, kHeads, kHeads}, 0.125F, kTokens,
                                      out, nullptr);
    });
    expect_rejected("an out head dimension that contradicts the geometry", [&] {
        Tensor out(large.p, DType::BF16, {72, kHeads, kTokens});
        ops::packed_softmax_attention(q_ink, k_ink, v_ink, {64, kHeads, kHeads}, 0.125F, kTokens,
                                      out, nullptr);
    });
    expect_rejected("a non-contiguous out", [&] {
        Tensor out(large.p, DType::BF16, {64, kHeads, kTokens});
        out.nb[2] = static_cast<std::int64_t>(ink_plane + 4) * elem;
        ops::packed_softmax_attention(q_ink, k_ink, v_ink, {64, kHeads, kHeads}, 0.125F, kTokens,
                                      out, nullptr);
    });
    expect_rejected("a token stride smaller than one head plane", [&] {
        Tensor q_tight(large.p, DType::BF16, {64, kHeads, kTokens});
        q_tight.nb[2] = static_cast<std::int64_t>(ink_plane - 2) * elem;
        Tensor out(large.p, DType::BF16, {64, kHeads, kTokens});
        ops::packed_softmax_attention(q_tight, k_ink, v_ink, {64, kHeads, kHeads}, 0.125F, kTokens,
                                      out, nullptr);
    });
    expect_rejected("a non-BF16 v", [&] {
        Tensor v_f32(large.p, DType::FP32, {64, kHeads, kTokens});
        Tensor out(large.p, DType::BF16, {64, kHeads, kTokens});
        ops::packed_softmax_attention(q_ink, k_ink, v_f32, {64, kHeads, kHeads}, 0.125F, kTokens,
                                      out, nullptr);
    });
    expect_rejected("zero tokens", [&] {
        Tensor q_zero(large.p, DType::BF16, {64, kHeads, 0});
        Tensor k_zero(large.p, DType::BF16, {64, kHeads, 0});
        Tensor v_zero(large.p, DType::BF16, {64, kHeads, 0});
        Tensor out_zero(large.p, DType::BF16, {64, kHeads, 0});
        ops::packed_softmax_attention(q_zero, k_zero, v_zero, {64, kHeads, kHeads}, 0.125F, 0,
                                      out_zero, nullptr);
    });
    for (const std::int32_t segment_length : {0, -1, 3, 5, 7, 9, kTokens + 1}) {
        expect_rejected("a segment length that does not tile T", [&] {
            Tensor out(large.p, DType::BF16, {64, kHeads, kTokens});
            ops::packed_softmax_attention(q_ink, k_ink, v_ink, {64, kHeads, kHeads}, 0.125F,
                                          segment_length, out, nullptr);
        });
    }
    expect_rejected("a null output pointer", [&] {
        Tensor null_out(nullptr, DType::BF16, {64, kHeads, kTokens});
        ops::packed_softmax_attention(q_ink, k_ink, v_ink, {64, kHeads, kHeads}, 0.125F, kTokens,
                                      null_out, nullptr);
    });
    return failures;
}

} // namespace

int run_softmax_attention_packed_tests() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: CUDA device unavailable\n";
        return 77;
    }

    int failures = 0;
    failures += run_rejections();

    // D=72 (Qwen3.5 vision).
    failures += run_case({0, 4}, 11u, StorageProfile::Contiguous, kQwenVisionProfile);
    failures += run_case({0, 5, 10}, 7u, StorageProfile::InterleavedQkv, kQwenVisionProfile,
                         InputProfile::SegmentIsolation);
    failures +=
        run_case({0, 65, 130, 195}, 31u, StorageProfile::InterleavedQkv, kQwenVisionProfile);
    failures += run_case({0, 68, 136}, 101u, StorageProfile::InterleavedQkv, kQwenVisionProfile);
    failures += run_case({0, 256}, 2026u, StorageProfile::InterleavedQkv, kQwenVisionProfile);

    // D=64 (Inkling 2 Mini vision). The caller launches one image per call, so each launch carries
    // equal segments; the lengths below are the production forms segment_length = 1 + P_sub for the
    // committed fixtures (5 = 1 + 4 sub-patches of one 40 px tile, 17 = 1 + 16, 257 = 1 + 256) plus
    // a large power-of-two extent. Odd lengths and the multi-segment launches pin the uniform
    // segment walk and the block-diagonal boundary, including the padded qkv plane stride.
    failures += run_case({0, 5}, 201u, StorageProfile::Contiguous, kInklingVisionProfile);
    failures += run_case({0, 5, 10, 15}, 202u, StorageProfile::InterleavedQkv,
                         kInklingVisionProfile, InputProfile::SegmentIsolation);
    failures += run_case({0, 17}, 203u, StorageProfile::InterleavedQkv, kInklingVisionProfile);
    failures += run_case({0, 17, 34}, 204u, StorageProfile::Contiguous, kInklingVisionProfile);
    failures += run_case({0, 257, 514}, 205u, StorageProfile::Contiguous, kInklingVisionProfile);
    failures += run_case({0, 1024}, 206u, StorageProfile::Contiguous, kInklingVisionProfile);

    if (failures != 0) {
        std::cerr << "packed_softmax_attention failures=" << failures << '\n';
        return 1;
    }
    std::cout << "packed_softmax_attention: PASS\n";
    return 0;
}
