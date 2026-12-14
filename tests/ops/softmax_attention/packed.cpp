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
#include <utility>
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

// D=72 suite criterion for a BF16 output against the FP64 dense reference: dense non-causal
// block-diagonal attention with BF16 inputs/outputs, FP32 scores, an FP32 Softmax denominator and
// an FP32-accumulated P*V (op-development.md 6.3). What the D=72 criterion absorbs is the single
// BF16 output round plus FP32 reduction-order differences; its budget is 2.5e-3 rel L2. D=64
// rounds the unnormalized exponentials as well and has its own budget below.
//
// The pinned Inkling 2 target is the golden's SDPA form (tools/inkling2_vision/README.md answer
// (g), softmax_attention.h): the CPU flash backend rounds the **unnormalized exponentials** to
// BF16 before the P*V multiply and keeps the denominator and the accumulation in FP32. FP32
// probabilities and the eager BF16-normalized-probability form are different functions. At the
// attention-output level all three sit within this accuracy budget (the single BF16 output round
// dominates: a BF16-probability variant measures rel L2 ~1.6-1.7e-3 against the dense reference),
// so this criterion alone cannot decide the form. The form is gated instead by the three-way
// fixture below, which compares the kernel's distance to each of the three FP64 host models of the
// candidate semantics and requires the BF16-unnormalized-exponential form to be the one it
// realizes; the mutation control feeds each wrong form to the same check and requires rejection.
constexpr ReductionCriterion kPackedAttentionBf16Criterion{
    .relative_l2                     = 2.5e-3,
    .gross_absolute                  = 1e-3,
    .gross_relative_to_max_reference = 2.8e-3,
};

// D=64 accuracy budget. The pinned form rounds two boundaries the D=72 profile's budget does not
// price: the unnormalized exponentials and the output. Each contributes up to 2^-9 relative, so
//   * gross_relative_to_max_reference = 2^-9 is the output round of the largest element,
//   * gross_absolute = 2^-9 * max|v| = 4.0e-3 for this fixture's v in [-2,2] is the coherent
//     worst case of the exponent round (|sum p_j v_j| <= max|v|),
//   * relative_l2 = 4.0e-3 leaves margin over the measured distance of the pinned form itself to
//     the FP64 dense reference: 2.02e-3 at L=5, 2.21e-3 at L=16, 2.32e-3 at 145, 2.36e-3 at 257,
//     2.49e-3 at 16,385 (reported by the three-way case), plus the kernel's block-scaled exponent
//     realization at long segments (~2.4e-3, also reported there).
// This is an accuracy bound of the suite, not a semantics gate: the three candidate forms all sit
// inside it, and the form is gated by the single-block three-way fixture below and by the
// real-tower mutation recorded in test_inkling2_vision_encoder.
constexpr ReductionCriterion kPackedAttentionD64Criterion{
    .relative_l2                     = 4.0e-3,
    .gross_absolute                  = 4.0e-3,
    .gross_relative_to_max_reference = 2.0e-3,
};

// The golden's val6x6 attention shape (36 merged tiles -> 144 sub-patches + CLS) and the model's
// accepted maximum (4096 merged tiles -> 16,384 sub-patches + CLS, a 2560x2560 image). Both are
// required cases of the D=64 suite.
constexpr int kD64GoldenSegment  = 145;
constexpr int kD64MaximumSegment = 16385;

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

// One BF16 rounding of an FP64 value, back as the represented FP64 value.
double bf16_round(double value) {
    return static_cast<double>(bf16_to_f32(f32_to_bf16(static_cast<float>(value))));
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

// The three competing semantic forms of one packed attention call, evaluated in FP64 from the
// represented BF16 inputs with the BF16 boundary each form pins. `tokens` selects the query rows
// (empty means every row), so the 16,385-row case does not need a full dense pass.
enum class AttentionForm {
    Fp32Probabilities,
    Bf16NormalizedProbabilities,
    Bf16UnnormalizedExponents,
};

const char* form_name(AttentionForm form) {
    switch (form) {
    case AttentionForm::Fp32Probabilities:
        return "fp32-probabilities";
    case AttentionForm::Bf16NormalizedProbabilities:
        return "bf16-normalized-probabilities";
    case AttentionForm::Bf16UnnormalizedExponents:
        return "bf16-unnormalized-exponents";
    }
    return "?";
}

void attention_form_rows(const std::vector<float>& q, const std::vector<float>& k,
                         const std::vector<float>& v, const std::vector<int>& cu_seqlens,
                         const std::vector<int>& tokens, const Profile& profile, AttentionForm form,
                         std::vector<double>& out, bool round_output = true) {
    const int head_dim = profile.head_dim;
    out.assign(q.size(), 0.0);
    std::vector<int> rows = tokens;
    if (rows.empty()) {
        for (std::size_t segment = 0; segment + 1 < cu_seqlens.size(); ++segment) {
            for (int token = cu_seqlens[segment]; token < cu_seqlens[segment + 1]; ++token) {
                rows.push_back(token);
            }
        }
    }
    std::vector<double> score;
    for (const int token : rows) {
        std::size_t segment = 0;
        while (segment + 1 < cu_seqlens.size() && token >= cu_seqlens[segment + 1]) { ++segment; }
        const int begin = cu_seqlens[segment];
        const int end   = cu_seqlens[segment + 1];
        score.assign(static_cast<std::size_t>(end - begin), 0.0);
        for (int head = 0; head < kHeads; ++head) {
            double maximum = -std::numeric_limits<double>::infinity();
            for (int key = begin; key < end; ++key) {
                double dot = 0.0;
                for (int d = 0; d < head_dim; ++d) {
                    dot += static_cast<double>(q[index_of(head_dim, token, head, d)]) *
                           static_cast<double>(k[index_of(head_dim, key, head, d)]);
                }
                score[static_cast<std::size_t>(key - begin)] = profile.oracle_scale * dot;
                maximum = std::max(maximum, score[static_cast<std::size_t>(key - begin)]);
            }
            double denominator = 0.0;
            for (int key = begin; key < end; ++key) {
                const double value =
                    std::exp(score[static_cast<std::size_t>(key - begin)] - maximum);
                score[static_cast<std::size_t>(key - begin)] = value;
                denominator += value;
            }
            std::vector<double> weight(static_cast<std::size_t>(end - begin));
            for (int key = begin; key < end; ++key) {
                const double value = score[static_cast<std::size_t>(key - begin)];
                switch (form) {
                case AttentionForm::Fp32Probabilities:
                    weight[static_cast<std::size_t>(key - begin)] = value / denominator;
                    break;
                case AttentionForm::Bf16NormalizedProbabilities:
                    weight[static_cast<std::size_t>(key - begin)] = bf16_round(value / denominator);
                    break;
                case AttentionForm::Bf16UnnormalizedExponents:
                    // BF16 exponents before the P*V multiply, FP32 denominator: the P*V sum below
                    // is divided by the unrounded FP64 sum, which is the FP32 running-sum value up
                    // to the reduction order the kernel owns.
                    weight[static_cast<std::size_t>(key - begin)] = bf16_round(value);
                    break;
                }
            }
            const double inverse =
                form == AttentionForm::Bf16UnnormalizedExponents ? 1.0 / denominator : 1.0;
            for (int d = 0; d < head_dim; ++d) {
                double accumulator = 0.0;
                for (int key = begin; key < end; ++key) {
                    accumulator += weight[static_cast<std::size_t>(key - begin)] *
                                   static_cast<double>(v[index_of(head_dim, key, head, d)]);
                }
                const double value                      = accumulator * inverse;
                out[index_of(head_dim, token, head, d)] = round_output ? bf16_round(value) : value;
            }
        }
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

// The elements of the sampled query rows, in a deterministic order, so a case can compare a subset
// of the output against the oracle (the 16,385-row case: a full FP64 dense pass over 16,385 query
// rows x 16 heads x 64 dims would dominate the suite).
std::vector<std::size_t> sampled_indices(int head_dim, const std::vector<int>& tokens) {
    std::vector<std::size_t> indices;
    for (const int token : tokens) {
        for (int head = 0; head < kHeads; ++head) {
            for (int d = 0; d < head_dim; ++d) {
                indices.push_back(index_of(head_dim, token, head, d));
            }
        }
    }
    return indices;
}

std::vector<double> gather(const std::vector<double>& values,
                           const std::vector<std::size_t>& indices) {
    std::vector<double> result;
    result.reserve(indices.size());
    for (const std::size_t index : indices) result.push_back(values[index]);
    return result;
}

int check_semantics(const std::string& label, const std::vector<double>& got,
                    const std::vector<std::size_t>& indices, const std::vector<double>& reference,
                    const std::vector<double>& target_form, const std::vector<double>& fp32_form,
                    const std::vector<double>& normalized_form, bool verify_accuracy,
                    bool require_ordering,
                    const ReductionCriterion& criterion = kPackedAttentionBf16Criterion) {
    int failures = 0;
    if (verify_accuracy) {
        failures += verify_reduction(label + " vs FP64 dense", gather(got, indices),
                                     gather(reference, indices), criterion);
    }
    const auto distance = [&](const std::vector<double>& other) {
        const auto a     = gather(got, indices);
        const auto b     = gather(other, indices);
        double numerator = 0.0, denominator = 0.0;
        for (std::size_t i = 0; i < a.size(); ++i) {
            const double delta = a[i] - b[i];
            numerator += delta * delta;
            denominator += b[i] * b[i];
        }
        return denominator == 0.0 ? (numerator == 0.0 ? 0.0 : 1.0)
                                  : std::sqrt(numerator) / std::sqrt(denominator);
    };
    const double to_target     = distance(target_form);
    const double to_fp32       = distance(fp32_form);
    const double to_normalized = distance(normalized_form);
    const char* verdict        = to_target < 0.5 * to_fp32 && to_target < 0.5 * to_normalized
                                     ? "target"
                                     : (to_fp32 <= to_target && to_fp32 < to_normalized
                                            ? "fp32-probabilities"
                                            : (to_normalized <= to_target ? "bf16-normalized" : "target"));
    std::printf("%s: rel L2 to target %.3e, to FP32 probabilities %.3e, to BF16 normalized "
                "probabilities %.3e (closest: %s)\n",
                label.c_str(), to_target, to_fp32, to_normalized, verdict);
    if (require_ordering && !(to_target < to_fp32 && to_target < to_normalized)) {
        std::cerr << label << ": output is not closest to the BF16-unnormalized-exponential form\n";
        ++failures;
    }
    return failures;
}

int run_case(const std::vector<int>& cu_seqlens, std::uint32_t seed, StorageProfile storage_profile,
             const Profile& profile, InputProfile input_profile = InputProfile::Random,
             const std::vector<int>& sampled_tokens = {},
             const ReductionCriterion& criterion    = kPackedAttentionBf16Criterion) {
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
    if (sampled_tokens.empty()) {
        packed_attention_oracle(q, k, v, cu_seqlens, profile, reference);
    } else {
        // Same FP64 dense mathematics on the compared rows only; anchored to
        // packed_attention_oracle by run_three_way_case's full-row cross-check.
        attention_form_rows(q, k, v, cu_seqlens, sampled_tokens, profile,
                            AttentionForm::Fp32Probabilities, reference);
    }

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

    // Every case below is inside the registered domain, so a throw is a failure, not a skip.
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

    const auto got = from_device_bf16(d_out.data(), value_count);
    int failures   = 0;
    if (sampled_tokens.empty()) {
        failures += verify_reduction(qualified_label, got, reference, criterion);
    } else {
        const auto indices = sampled_indices(head_dim, sampled_tokens);
        failures += verify_reduction(qualified_label + " (sampled rows)", gather(got, indices),
                                     gather(reference, indices), criterion);
    }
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

// The three-way D=64 fixture. One call, one segment; the three FP64 host models of the candidate
// semantics are compared against the kernel output. The FP64 dense reference is the independent
// accuracy criterion; the distance ordering is what pins the form. `sampled_tokens` empty means
// every query row. Each wrong form is then fed to the same check as a mutation control: the check
// must reject it, which is the evidence that the fixture (and not only the merged accuracy bound)
// decides the semantics.
int run_three_way_case(int segment_length, const std::vector<int>& sampled_tokens,
                       std::uint32_t seed, const ReductionCriterion& criterion,
                       bool require_ordering) {
    const std::vector<int> cu_seqlens{0, segment_length};
    const int tokens              = segment_length;
    const int head_dim            = kInklingVisionProfile.head_dim;
    const std::size_t token_plane = static_cast<std::size_t>(kHeads) * head_dim;
    const std::size_t value_count = static_cast<std::size_t>(tokens) * token_plane;
    std::vector<float> q(value_count), k(value_count), v(value_count);
    fill_uniform(q, seed, -1.0f, 1.0f);
    fill_uniform(k, seed + 1, -1.0f, 1.0f);
    fill_uniform(v, seed + 2, -2.0f, 2.0f);
    round_to_bf16(q);
    round_to_bf16(k);
    round_to_bf16(v);

    const std::string label = "packed_attention d64 three-way L=" + std::to_string(segment_length);
    const auto rows         = sampled_tokens;
    std::vector<int> every_row;
    if (rows.empty()) {
        for (int token = 0; token < tokens; ++token) every_row.push_back(token);
    }
    const auto indices = sampled_indices(head_dim, rows.empty() ? every_row : rows);

    std::vector<double> fp32_form, normalized_form, target_form;
    attention_form_rows(q, k, v, cu_seqlens, rows, kInklingVisionProfile,
                        AttentionForm::Fp32Probabilities, fp32_form);
    attention_form_rows(q, k, v, cu_seqlens, rows, kInklingVisionProfile,
                        AttentionForm::Bf16NormalizedProbabilities, normalized_form);
    attention_form_rows(q, k, v, cu_seqlens, rows, kInklingVisionProfile,
                        AttentionForm::Bf16UnnormalizedExponents, target_form);

    // The FP32-probability form is the dense mathematics the criterion uses; on a full-row case it
    // is cross-checked against the established test-support oracle, so the three-way machinery is
    // anchored to the same FP64 reference.
    std::vector<double> dense = fp32_form;
    if (rows.empty()) {
        packed_attention_oracle(q, k, v, cu_seqlens, kInklingVisionProfile, dense);
        std::vector<double> exact_fp32;
        attention_form_rows(q, k, v, cu_seqlens, rows, kInklingVisionProfile,
                            AttentionForm::Fp32Probabilities, exact_fp32, false);
        const auto a     = gather(dense, indices);
        const auto b     = gather(exact_fp32, indices);
        double numerator = 0.0, denominator = 0.0;
        for (std::size_t i = 0; i < a.size(); ++i) {
            const double delta = a[i] - b[i];
            numerator += delta * delta;
            denominator += b[i] * b[i];
        }
        const double distance = std::sqrt(numerator) / std::sqrt(denominator);
        std::printf("%s: FP32-probability form vs the dense oracle rel L2 %.3e\n", label.c_str(),
                    distance);
        if (!(distance <= 1.0e-9)) {
            std::cerr << label << ": the two FP64 references disagree\n";
            return 1;
        }
    }

    DeviceBuffer q_storage = to_device(bf16_bits(q));
    DeviceBuffer k_storage = to_device(bf16_bits(k));
    DeviceBuffer v_storage = to_device(bf16_bits(v));
    Tensor q_tensor(q_storage.p, DType::BF16, {head_dim, kHeads, tokens});
    Tensor k_tensor(k_storage.p, DType::BF16, {head_dim, kHeads, tokens});
    Tensor v_tensor(v_storage.p, DType::BF16, {head_dim, kHeads, tokens});
    GuardedDeviceBuffer d_out(value_count * sizeof(std::uint16_t));
    d_out.fill(0x7f);
    Tensor out_tensor(d_out.data(), DType::BF16, {head_dim, kHeads, tokens});

    try {
        ops::packed_softmax_attention(
            q_tensor, k_tensor, v_tensor, ops::AttentionHeadGeometry{head_dim, kHeads, kHeads},
            kInklingVisionProfile.scale, segment_length, out_tensor, nullptr);
        cuda_synchronize();
    } catch (const std::exception& error) {
        std::cerr << label << ": registered profile threw instead of computing: " << error.what()
                  << '\n';
        return 1;
    }
    const auto got = from_device_bf16(d_out.data(), value_count);

    // The three forms' own accuracy against the dense reference, so the report shows where the
    // accuracy criterion sits relative to the semantic separation.
    for (const auto& form :
         {std::make_pair(form_name(AttentionForm::Fp32Probabilities), &fp32_form),
          std::make_pair(form_name(AttentionForm::Bf16NormalizedProbabilities), &normalized_form),
          std::make_pair(form_name(AttentionForm::Bf16UnnormalizedExponents), &target_form)}) {
        const auto a     = gather(*form.second, indices);
        const auto b     = gather(dense, indices);
        double numerator = 0.0, denominator = 0.0;
        for (std::size_t i = 0; i < a.size(); ++i) {
            const double delta = a[i] - b[i];
            numerator += delta * delta;
            denominator += b[i] * b[i];
        }
        std::printf("%s: form %-32s rel L2 to dense %.3e\n", label.c_str(), form.first,
                    std::sqrt(numerator) / std::sqrt(denominator));
    }

    int failures = 0;
    failures += d_out.verify_guards((label + " output guards").c_str());
    failures += check_semantics(label + " kernel", got, indices, dense, target_form, fp32_form,
                                normalized_form, true, require_ordering, criterion);
    // Mutation controls: a kernel that produced either wrong form must be rejected here.
    for (const auto& mutation : {std::make_pair("fp32-probabilities-mutation", &fp32_form),
                                 std::make_pair("bf16-normalized-mutation", &normalized_form)}) {
        const int rejected =
            check_semantics(label + " mutation " + mutation.first, *mutation.second, indices, dense,
                            target_form, fp32_form, normalized_form, false, true, criterion);
        std::printf("%s: mutation %s %s\n", label.c_str(), mutation.first,
                    rejected == 0 ? "was accepted (fixture does not discriminate)"
                                  : "rejected as required");
        if (rejected == 0) { ++failures; }
    }
    return failures;
}

// Domain rejections of the two registered profiles.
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
            if (message.find("unregistered head dimension") != std::string::npos) {
                std::cerr << "packed_softmax_attention case reached the launcher (its metadata "
                             "checks should reject it first): "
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

    // D=72 (Qwen3.5 vision): unchanged.
    failures += run_case({0, 4}, 11u, StorageProfile::Contiguous, kQwenVisionProfile);
    failures += run_case({0, 5, 10}, 7u, StorageProfile::InterleavedQkv, kQwenVisionProfile,
                         InputProfile::SegmentIsolation);
    failures +=
        run_case({0, 65, 130, 195}, 31u, StorageProfile::InterleavedQkv, kQwenVisionProfile);
    failures += run_case({0, 68, 136}, 101u, StorageProfile::InterleavedQkv, kQwenVisionProfile);
    failures += run_case({0, 256}, 2026u, StorageProfile::InterleavedQkv, kQwenVisionProfile);

    // D=64 (Inkling 2 Mini vision). The caller launches one image per call, so each launch carries
    // equal segments; the lengths below are the production forms segment_length = 1 + P_sub for the
    // committed fixtures (5 = 1 + 4 sub-patches of one 40 px tile, 17 = 1 + 16, 257 = 1 + 256), the
    // golden's 145 (val6x6) and the accepted maximum 16,385 (2560x2560, 4096 merged tiles). Odd
    // lengths and the multi-segment launches pin the uniform segment walk and the block-diagonal
    // boundary, including the padded qkv plane stride.
    failures += run_case({0, 5}, 201u, StorageProfile::Contiguous, kInklingVisionProfile,
                         InputProfile::Random, {}, kPackedAttentionD64Criterion);
    failures +=
        run_case({0, 5, 10, 15}, 202u, StorageProfile::InterleavedQkv, kInklingVisionProfile,
                 InputProfile::SegmentIsolation, {}, kPackedAttentionD64Criterion);
    failures += run_case({0, 17}, 203u, StorageProfile::InterleavedQkv, kInklingVisionProfile,
                         InputProfile::Random, {}, kPackedAttentionD64Criterion);
    failures += run_case({0, 17, 34}, 204u, StorageProfile::Contiguous, kInklingVisionProfile,
                         InputProfile::Random, {}, kPackedAttentionD64Criterion);
    failures += run_case({0, 257, 514}, 205u, StorageProfile::Contiguous, kInklingVisionProfile,
                         InputProfile::Random, {}, kPackedAttentionD64Criterion);
    failures += run_case({0, 1024}, 206u, StorageProfile::Contiguous, kInklingVisionProfile,
                         InputProfile::Random, {}, kPackedAttentionD64Criterion);
    failures +=
        run_case({0, kD64GoldenSegment}, 207u, StorageProfile::Contiguous, kInklingVisionProfile,
                 InputProfile::Random, {}, kPackedAttentionD64Criterion);

    // The accepted maximum: 16,385 rows. The full FP64 dense pass over every query row would
    // dominate the suite, so the oracle compares a spread of rows that covers the tile edges
    // (16/32/64-row tiles) and the segment ends; the kernel still runs the whole segment.
    {
        std::vector<int> rows{0,
                              1,
                              2,
                              15,
                              16,
                              17,
                              31,
                              32,
                              63,
                              64,
                              65,
                              127,
                              128,
                              255,
                              256,
                              4095,
                              4096,
                              8191,
                              8192,
                              16382 - 25,
                              kD64MaximumSegment - 3,
                              kD64MaximumSegment - 2,
                              kD64MaximumSegment - 1};
        std::sort(rows.begin(), rows.end());
        rows.erase(std::unique(rows.begin(), rows.end()), rows.end());
        failures += run_case({0, kD64MaximumSegment}, 208u, StorageProfile::Contiguous,
                             kInklingVisionProfile, InputProfile::Random, rows,
                             kPackedAttentionD64Criterion);
    }

    // The three-way semantic fixture. The sharp discrimination runs where the launch has a single
    // key block (segment <= 16: one 16-row tile), because there the kernel's running maximum is
    // the segment maximum and the pinned form is a function of the inputs alone. Longer segments
    // round the unnormalized exponentials at each key block's running maximum, a legitimate
    // realization of the same rounding boundary whose bits differ from the single-maximum model by
    // ~2.4e-3 (the measured kernel-to-target distance at 16,385 rows), so there the case reports
    // three model distances and gates accuracy; the form itself is gated by the single-block cases
    // and by the real-tower mutation of the encoder test.
    failures += run_three_way_case(5, {}, 301u, kPackedAttentionD64Criterion, true);
    failures += run_three_way_case(16, {}, 302u, kPackedAttentionD64Criterion, true);
    failures +=
        run_three_way_case(kD64GoldenSegment, {}, 303u, kPackedAttentionD64Criterion, false);
    failures += run_three_way_case(257, {}, 304u, kPackedAttentionD64Criterion, false);
    {
        std::vector<int> rows{0, 7, 63, 64, 255, 1024, 4096, 8192, kD64MaximumSegment - 1};
        failures +=
            run_three_way_case(kD64MaximumSegment, rows, 305u, kPackedAttentionD64Criterion, false);
    }

    if (failures != 0) {
        std::cerr << "packed_softmax_attention failures=" << failures << '\n';
        return 1;
    }
    std::cout << "packed_softmax_attention: PASS\n";
    return 0;
}
