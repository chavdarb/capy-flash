#include "ninfer/ops/vision_pos_embed.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

// The criterion is one pointwise budget: the output's own BF16 rounding (half an ulp, <= 2^-8 of
// the result) plus a 1e-5 absolute floor. Interpolated cases add one BF16 ulp of the position
// because the reference's pre-cast sum is an FP32 accumulation while the oracle evaluates it in
// FP64 (see verify_interpolated); the cancellation cases use the strict budget alone because there
// the pre-cast sum is exact. Measured worst ratios against the budget: 0.986 on the interpolated
// cases, and the cancellation cases are exact (the fused single-round form is rejected at 3.9e-3
// absolute against the 1e-5 floor). Every output element is checked; there is no tail or normwise
// escape path.
constexpr PointwiseCriterion kVisionPositionEmbeddingTolerance{
    /*absolute=*/1.0e-5,
    /*relative=*/3.95e-3,
};

std::vector<std::uint16_t> as_bf16_bits(const std::vector<float>& values) {
    std::vector<std::uint16_t> bits(values.size());
    for (std::size_t i = 0; i < values.size(); ++i) { bits[i] = f32_to_bf16(values[i]); }
    return bits;
}

// The reference's position vector is an FP32 accumulation (the contract's pre-cast precision),
// while the oracle evaluates it in FP64. Where the exact sum lies within an FP32 rounding step of a
// BF16 midpoint, the cast may legitimately land on either neighbour, so an interpolated case allows
// one BF16 ulp of the position (2^(ilogb(pos) - 7)) on top of the output's own BF16 rounding (at
// most 2^-8 of the result, the criterion's relative term). The cancellation case below is checked
// with the strict pointwise criterion instead: there every product and partial sum is exactly
// representable in FP32, so the cast is unambiguous and the fused single-round form must fail.
int verify_interpolated(const std::string& label, const std::vector<double>& got,
                        const std::vector<double>& reference, const std::vector<double>& positions,
                        const PointwiseCriterion& criterion) {
    double maximum_absolute_error = 0.0;
    double maximum_ratio          = 0.0;
    std::int64_t violations       = 0;
    for (std::size_t index = 0; index < got.size(); ++index) {
        const double position = positions[index];
        const double ulp      = position == 0.0 ? 0.0 : std::ldexp(1.0, std::ilogb(position) - 7);
        const double allowed =
            criterion.absolute + criterion.relative * std::abs(reference[index]) + ulp;
        const double error     = std::abs(got[index] - reference[index]);
        maximum_absolute_error = std::max(maximum_absolute_error, error);
        if (allowed == 0.0) {
            maximum_ratio = error == 0.0 ? maximum_ratio : std::numeric_limits<double>::infinity();
        } else {
            maximum_ratio = std::max(maximum_ratio, error / allowed);
        }
        if (error > allowed) {
            if (violations == 0) {
                std::cerr << label << ": first violation at " << index << " actual=" << got[index]
                          << " reference=" << reference[index] << " allowed=" << allowed << '\n';
            }
            ++violations;
        }
    }
    std::cout << label << ": " << got.size() << " elements, max_abs " << maximum_absolute_error
              << ", max ratio " << maximum_ratio << (violations ? " FAIL" : " ok") << '\n';
    return violations ? 1 : 0;
}

int run_case(std::int32_t patches, std::uint32_t seed) {
    constexpr std::int32_t kDimensions = 1152;
    constexpr std::int32_t kTableRows  = 2304;

    std::vector<float> table_values(static_cast<std::size_t>(kDimensions) * kTableRows);
    std::vector<float> x_values(static_cast<std::size_t>(kDimensions) * patches);
    std::vector<float> weights(static_cast<std::size_t>(4) * patches);
    std::vector<std::int32_t> indices(static_cast<std::size_t>(4) * patches);
    fill_uniform(table_values, seed, -2.0f, 2.0f);
    fill_uniform(x_values, seed + 1u, -8.0f, 8.0f);
    fill_uniform(weights, seed + 2u, 0.05f, 1.0f);
    round_to_bf16(table_values);
    round_to_bf16(x_values);

    for (std::int32_t patch = 0; patch < patches; ++patch) {
        double sum = 0.0;
        for (std::int32_t corner = 0; corner < 4; ++corner) {
            const std::size_t control = static_cast<std::size_t>(patch) * 4 + corner;
            indices[control] =
                static_cast<std::int32_t>((patch * 37 + corner * 101 + 11) % kTableRows);
            sum += static_cast<double>(weights[control]);
        }
        for (std::int32_t corner = 0; corner < 4; ++corner) {
            const std::size_t control = static_cast<std::size_t>(patch) * 4 + corner;
            weights[control] = static_cast<float>(static_cast<double>(weights[control]) / sum);
        }
    }

    std::vector<double> reference(x_values.size());
    std::vector<double> positions(x_values.size());
    for (std::int32_t patch = 0; patch < patches; ++patch) {
        for (std::int32_t dimension = 0; dimension < kDimensions; ++dimension) {
            double position = 0.0;
            for (std::int32_t corner = 0; corner < 4; ++corner) {
                const std::size_t control = static_cast<std::size_t>(patch) * 4 + corner;
                position +=
                    static_cast<double>(
                        table_values[static_cast<std::size_t>(indices[control]) * kDimensions +
                                     dimension]) *
                    static_cast<double>(weights[control]);
            }
            const std::size_t output = static_cast<std::size_t>(patch) * kDimensions + dimension;
            positions[output]        = position;
            // The reference rounds the interpolated vector to BF16 before the residual add.
            const double position_bf16 =
                double(bf16_to_f32(f32_to_bf16(static_cast<float>(position))));
            reference[output] = static_cast<double>(x_values[output]) + position_bf16;
        }
    }

    const auto table_bits = as_bf16_bits(table_values);
    const auto x_bits     = as_bf16_bits(x_values);
    GuardedDeviceBuffer device_table(table_bits.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_indices(indices.size() * sizeof(std::int32_t));
    GuardedDeviceBuffer device_weights(weights.size() * sizeof(float));
    GuardedDeviceBuffer device_x(x_bits.size() * sizeof(std::uint16_t));
    device_table.copy_from_host(table_bits.data(), table_bits.size() * sizeof(std::uint16_t));
    device_indices.copy_from_host(indices.data(), indices.size() * sizeof(std::int32_t));
    device_weights.copy_from_host(weights.data(), weights.size() * sizeof(float));
    device_x.copy_from_host(x_bits.data(), x_bits.size() * sizeof(std::uint16_t));

    Tensor table_tensor(device_table.data(), DType::BF16, {kDimensions, kTableRows});
    Tensor indices_tensor(device_indices.data(), DType::I32, {4, patches});
    Tensor weights_tensor(device_weights.data(), DType::FP32, {4, patches});
    Tensor x_tensor(device_x.data(), DType::BF16, {kDimensions, patches});
    ops::vision_pos_embed_add(table_tensor, indices_tensor, weights_tensor, x_tensor, nullptr);
    cuda_synchronize();

    const std::string label = "vision_pos_embed D=1152 R=2304 P=" + std::to_string(patches);
    int failures = verify_interpolated(label, from_device_bf16(device_x.data(), x_bits.size()),
                                       reference, positions, kVisionPositionEmbeddingTolerance);
    failures += verify_exact((label + " preserves table").c_str(),
                             from_device<std::uint16_t>(device_table.data(), table_bits.size()),
                             table_bits);
    failures +=
        verify_exact((label + " preserves indices").c_str(),
                     from_device<std::int32_t>(device_indices.data(), indices.size()), indices);
    failures += verify_exact((label + " preserves weights").c_str(),
                             from_device<float>(device_weights.data(), weights.size()), weights);
    failures += device_table.verify_guards((label + " table").c_str());
    failures += device_indices.verify_guards((label + " indices").c_str());
    failures += device_weights.verify_guards((label + " weights").c_str());
    failures += device_x.verify_guards((label + " x").c_str());
    return failures;
}

// The Inkling 2 Mini vision tower reads a 32x32 position table at D=1024. Its four taps come from
// bilinear interpolation of the patch grid onto the table grid
// (`get_vision_interpolation_indices_and_weights`, mode bilinear, align_corners=False): a patch
// coordinate maps to (i + 0.5) * side / size - 0.5 clamped to [0, side - 1], the neighbours are
// floor and floor + 1 (clamped), and the four corner weights are the products of the two linear
// weights, so the taps of every patch form a partition of unity. Real images give fractional taps;
// a patch grid of exactly 32 per side gives integer coordinates and single-tap rows, and a grid
// larger than 32 clamps on the bottom and right edge. This is the D=1024 / R=1024 regression guard
// the planned vectorized D=1024 route must keep bit-parity with (the same named criterion as the
// D=1152 cases above, because the arithmetic profile is the same).
int run_bilinear_case(std::int32_t grid_rows, std::int32_t grid_columns, std::uint32_t seed) {
    constexpr std::int32_t kDimensions = 1024;
    constexpr std::int32_t kGridSide   = 32;
    constexpr std::int32_t kTableRows  = kGridSide * kGridSide;
    const std::int32_t patches         = grid_rows * grid_columns;

    std::vector<float> table_values(static_cast<std::size_t>(kDimensions) * kTableRows);
    std::vector<float> x_values(static_cast<std::size_t>(kDimensions) * patches);
    fill_uniform(table_values, seed, -2.0f, 2.0f);
    fill_uniform(x_values, seed + 1u, -8.0f, 8.0f);
    round_to_bf16(table_values);
    round_to_bf16(x_values);

    // Interpolated table coordinates and upper-tap weights along one axis.
    auto axis = [&](std::int32_t size, std::vector<std::int32_t>& lower,
                    std::vector<float>& weight) {
        lower.resize(static_cast<std::size_t>(size));
        weight.resize(static_cast<std::size_t>(size));
        for (std::int32_t index = 0; index < size; ++index) {
            double coordinate = (static_cast<double>(index) + 0.5) *
                                    static_cast<double>(kGridSide) / static_cast<double>(size) -
                                0.5;
            coordinate = std::clamp(coordinate, 0.0, static_cast<double>(kGridSide - 1));
            const auto floor_index = static_cast<std::int32_t>(std::floor(coordinate));
            lower[static_cast<std::size_t>(index)] = floor_index;
            weight[static_cast<std::size_t>(index)] =
                static_cast<float>(coordinate - static_cast<double>(floor_index));
        }
    };
    std::vector<std::int32_t> row_lower;
    std::vector<float> row_weight;
    std::vector<std::int32_t> column_lower;
    std::vector<float> column_weight;
    axis(grid_rows, row_lower, row_weight);
    axis(grid_columns, column_lower, column_weight);

    std::vector<std::int32_t> indices(static_cast<std::size_t>(4) * patches);
    std::vector<float> weights(static_cast<std::size_t>(4) * patches);
    for (std::int32_t row = 0; row < grid_rows; ++row) {
        for (std::int32_t column = 0; column < grid_columns; ++column) {
            const std::int32_t r0  = row_lower[static_cast<std::size_t>(row)];
            const std::int32_t r1  = std::min(r0 + 1, kGridSide - 1);
            const std::int32_t c0  = column_lower[static_cast<std::size_t>(column)];
            const std::int32_t c1  = std::min(c0 + 1, kGridSide - 1);
            const float wr         = row_weight[static_cast<std::size_t>(row)];
            const float wc         = column_weight[static_cast<std::size_t>(column)];
            const std::size_t base = static_cast<std::size_t>(row * grid_columns + column) * 4;
            indices[base + 0]      = r0 * kGridSide + c0;
            indices[base + 1]      = r0 * kGridSide + c1;
            indices[base + 2]      = r1 * kGridSide + c0;
            indices[base + 3]      = r1 * kGridSide + c1;
            weights[base + 0]      = (1.0F - wr) * (1.0F - wc);
            weights[base + 1]      = (1.0F - wr) * wc;
            weights[base + 2]      = wr * (1.0F - wc);
            weights[base + 3]      = wr * wc;
        }
    }

    // Fixture realism guard: the four taps form a partition of unity and stay inside the table.
    for (std::int32_t patch = 0; patch < patches; ++patch) {
        const std::size_t base = static_cast<std::size_t>(patch) * 4;
        double sum             = 0.0;
        for (std::int32_t corner = 0; corner < 4; ++corner) {
            sum += static_cast<double>(weights[base + corner]);
            if (indices[base + corner] < 0 || indices[base + corner] >= kTableRows) {
                std::cerr << "vision_pos_embed bilinear tap leaves the table at patch=" << patch
                          << " corner=" << corner << '\n';
                return 1;
            }
        }
        if (std::abs(sum - 1.0) > 8.0 * std::numeric_limits<float>::epsilon()) {
            std::cerr << "vision_pos_embed bilinear weights do not partition unity at patch="
                      << patch << " sum=" << sum << '\n';
            return 1;
        }
    }

    std::vector<double> reference(x_values.size());
    std::vector<double> positions(x_values.size());
    for (std::int32_t patch = 0; patch < patches; ++patch) {
        for (std::int32_t dimension = 0; dimension < kDimensions; ++dimension) {
            double position = 0.0;
            for (std::int32_t corner = 0; corner < 4; ++corner) {
                const std::size_t control = static_cast<std::size_t>(patch) * 4 + corner;
                position +=
                    static_cast<double>(
                        table_values[static_cast<std::size_t>(indices[control]) * kDimensions +
                                     dimension]) *
                    static_cast<double>(weights[control]);
            }
            const std::size_t output = static_cast<std::size_t>(patch) * kDimensions + dimension;
            positions[output]        = position;
            // The reference rounds the interpolated vector to BF16 before the residual add.
            const double position_bf16 =
                double(bf16_to_f32(f32_to_bf16(static_cast<float>(position))));
            reference[output] = static_cast<double>(x_values[output]) + position_bf16;
        }
    }

    const auto table_bits = as_bf16_bits(table_values);
    const auto x_bits     = as_bf16_bits(x_values);
    GuardedDeviceBuffer device_table(table_bits.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_indices(indices.size() * sizeof(std::int32_t));
    GuardedDeviceBuffer device_weights(weights.size() * sizeof(float));
    GuardedDeviceBuffer device_x(x_bits.size() * sizeof(std::uint16_t));
    device_table.copy_from_host(table_bits.data(), table_bits.size() * sizeof(std::uint16_t));
    device_indices.copy_from_host(indices.data(), indices.size() * sizeof(std::int32_t));
    device_weights.copy_from_host(weights.data(), weights.size() * sizeof(float));
    device_x.copy_from_host(x_bits.data(), x_bits.size() * sizeof(std::uint16_t));

    Tensor table_tensor(device_table.data(), DType::BF16, {kDimensions, kTableRows});
    Tensor indices_tensor(device_indices.data(), DType::I32, {4, patches});
    Tensor weights_tensor(device_weights.data(), DType::FP32, {4, patches});
    Tensor x_tensor(device_x.data(), DType::BF16, {kDimensions, patches});
    ops::vision_pos_embed_add(table_tensor, indices_tensor, weights_tensor, x_tensor, nullptr);
    cuda_synchronize();

    const std::string label = "vision_pos_embed D=1024 R=1024 grid=" + std::to_string(grid_rows) +
                              "x" + std::to_string(grid_columns);
    int failures = verify_interpolated(label, from_device_bf16(device_x.data(), x_bits.size()),
                                       reference, positions, kVisionPositionEmbeddingTolerance);
    failures += verify_exact((label + " preserves table").c_str(),
                             from_device<std::uint16_t>(device_table.data(), table_bits.size()),
                             table_bits);
    failures +=
        verify_exact((label + " preserves indices").c_str(),
                     from_device<std::int32_t>(device_indices.data(), indices.size()), indices);
    failures += verify_exact((label + " preserves weights").c_str(),
                             from_device<float>(device_weights.data(), weights.size()), weights);
    failures += device_table.verify_guards((label + " table").c_str());
    failures += device_indices.verify_guards((label + " indices").c_str());
    failures += device_weights.verify_guards((label + " weights").c_str());
    failures += device_x.verify_guards((label + " x").c_str());
    return failures;
}

// A cancellation fixture that separates the reference's two rounding boundaries from the fused
// single-round form. Random inputs cannot: the difference is inside the output's own BF16 rounding.
// Here two table rows hold 1.0 and the next BF16 value above it (1 + 2^-7), every element's four
// taps are those two rows at weight 0.5 (so its position is exactly 1 + 2^-8, the midpoint between
// two BF16 values, which the reference rounds to 1.0 by ties-to-even), and x = -1 makes the
// reference sum exactly zero. The fused form returns x + position in FP32, i.e. 2^-9, which the
// same criterion rejects.
int run_cancellation_case(std::int32_t dimensions, std::int32_t patches, const char* route) {
    constexpr std::int32_t kTableRows = 4;
    constexpr float kOne              = 1.0F;
    constexpr float kNext             = 1.0F + 0.0078125F; // the next BF16 value above 1.0

    std::vector<float> table_values(static_cast<std::size_t>(dimensions) * kTableRows, 0.0F);
    for (std::int32_t dimension = 0; dimension < dimensions; ++dimension) {
        table_values[static_cast<std::size_t>(dimension)] = kOne; // [D,R] is inner-major
        table_values[static_cast<std::size_t>(dimensions) + static_cast<std::size_t>(dimension)] =
            kNext;
    }
    std::vector<std::int32_t> indices(static_cast<std::size_t>(4) * patches);
    std::vector<float> weights(static_cast<std::size_t>(4) * patches, 0.0F);
    for (std::int32_t patch = 0; patch < patches; ++patch) {
        const std::size_t base = static_cast<std::size_t>(patch) * 4;
        indices[base + 0]      = 0;
        indices[base + 1]      = 1;
        indices[base + 2]      = 0;
        indices[base + 3]      = 1;
        weights[base + 0]      = 0.5F;
        weights[base + 1]      = 0.5F;
    }
    std::vector<float> x_values(static_cast<std::size_t>(dimensions) * patches, -1.0F);
    round_to_bf16(table_values);
    round_to_bf16(x_values);

    const auto table_bits = as_bf16_bits(table_values);
    const auto x_bits     = as_bf16_bits(x_values);
    GuardedDeviceBuffer device_table(table_bits.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_indices(indices.size() * sizeof(std::int32_t));
    GuardedDeviceBuffer device_weights(weights.size() * sizeof(float));
    GuardedDeviceBuffer device_x(x_bits.size() * sizeof(std::uint16_t));
    device_table.copy_from_host(table_bits.data(), table_bits.size() * sizeof(std::uint16_t));
    device_indices.copy_from_host(indices.data(), indices.size() * sizeof(std::int32_t));
    device_weights.copy_from_host(weights.data(), weights.size() * sizeof(float));
    device_x.copy_from_host(x_bits.data(), x_bits.size() * sizeof(std::uint16_t));

    Tensor table_tensor(device_table.data(), DType::BF16, {dimensions, kTableRows});
    Tensor indices_tensor(device_indices.data(), DType::I32, {4, patches});
    Tensor weights_tensor(device_weights.data(), DType::FP32, {4, patches});
    Tensor x_tensor(device_x.data(), DType::BF16, {dimensions, patches});
    ops::vision_pos_embed_add(table_tensor, indices_tensor, weights_tensor, x_tensor, nullptr);
    cuda_synchronize();

    const std::string label = std::string("vision_pos_embed cancellation ") + route;
    const std::vector<double> reference(x_values.size(), 0.0);
    int failures = verify_pointwise(label.c_str(), from_device_bf16(device_x.data(), x_bits.size()),
                                    reference, kVisionPositionEmbeddingTolerance);
    failures += device_x.verify_guards((label + " x").c_str());

    // Mutation control: the fused form x + position (no BF16 cast of the position) must fail the
    // same criterion on these operands.
    const double fused_value = -1.0 + (double(kOne) + double(kNext)) / 2.0;
    const std::vector<double> fused(reference.size(), fused_value);
    const PointwiseStats stats = compute_pointwise_stats(fused.data(), reference.data(),
                                                         static_cast<std::int64_t>(fused.size()),
                                                         kVisionPositionEmbeddingTolerance);
    if (pointwise_passes(stats, static_cast<std::int64_t>(fused.size()))) {
        std::cerr << label << ": the fused single-round mutation passed the criterion\n";
        ++failures;
    } else {
        std::cout << label << ": fused single-round mutation rejected as required (max_abs "
                  << stats.maximum_absolute_error << ")\n";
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
    failures += run_case(17, 1u);
    failures += run_case(1024, 11u);

    // Inkling 2 Mini vision position embedding: a 32x32 table (R=1024) at D=1024 with the real
    // bilinear taps. One patch grid is smaller than the table (fractional taps), one matches it
    // exactly (every coordinate is an integer, so only the (0,0)-weight tap is active), and one is
    // larger (coordinates clamp on the bottom and right edge, and the clamped duplicate tap is
    // exercised). 12x16 is the committed 320x240 golden fixture, 64x64 the production-scale grid.
    failures += run_bilinear_case(2, 2, 21u);
    failures += run_bilinear_case(12, 16, 22u);
    failures += run_bilinear_case(32, 32, 23u);
    failures += run_bilinear_case(64, 64, 24u);

    // The two rounding boundaries (position to BF16, then the residual add) on the Inkling
    // production route and on both optimized D=1152 routes; the mutation control rejects the fused
    // single-round form.
    failures += run_cancellation_case(1024, 4, "D=1024 scalar");
    failures += run_cancellation_case(1152, 2, "D=1152 warp");
    failures += run_cancellation_case(1152, 1024, "D=1152 CTA");

    std::cout << (failures ? "FAIL" : "OK") << " vision_pos_embed\n";
    return failures ? 1 : 0;
}
