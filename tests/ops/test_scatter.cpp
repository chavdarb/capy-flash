#include "ninfer/ops/scatter.h"
#include "ninfer/ops/speculative_round.h"
#include "core/device.h"
#include "core/decode_graph.h"
#include <algorithm>
#include "ops/op_tester.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

std::vector<std::uint16_t> bit_pattern(std::size_t count, std::uint32_t seed) {
    std::vector<std::uint16_t> values(count);
    std::uint32_t state = seed;
    for (std::size_t i = 0; i < count; ++i) {
        state     = state * 1664525u + 1013904223u;
        values[i] = static_cast<std::uint16_t>((state >> 16) ^ static_cast<std::uint32_t>(i));
    }
    return values;
}

int scatter_case(std::int32_t rows, const std::vector<std::int32_t>& indices,
                 std::int32_t destination_columns, std::int32_t source_columns = -1,
                 std::int32_t source_row_offset = 0) {
    const std::int32_t copied_columns = static_cast<std::int32_t>(indices.size());
    if (source_columns < 0) { source_columns = copied_columns; }
    const auto source = bit_pattern(static_cast<std::size_t>(rows) * source_columns, 0x1324'68acu);
    const auto destination =
        bit_pattern(static_cast<std::size_t>(rows) * destination_columns, 0x9876'4321u);
    // The independent oracle: a plain host loop over the selected source columns.
    const auto expected_for = [&](std::int32_t offset) {
        auto out = destination;
        for (std::int32_t column = 0; column < copied_columns; ++column) {
            const std::int32_t destination_column = indices[static_cast<std::size_t>(column)];
            for (std::int32_t row = 0; row < rows; ++row) {
                out[static_cast<std::size_t>(destination_column) * rows + row] =
                    source[static_cast<std::size_t>(offset + column) * rows + row];
            }
        }
        return out;
    };
    const auto expected = expected_for(source_row_offset);

    GuardedDeviceBuffer device_source(source.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_indices(indices.size() * sizeof(std::int32_t));
    GuardedDeviceBuffer device_destination(destination.size() * sizeof(std::uint16_t));
    device_source.copy_from_host(source.data(), source.size() * sizeof(std::uint16_t));
    device_indices.copy_from_host(indices.data(), indices.size() * sizeof(std::int32_t));
    device_destination.copy_from_host(destination.data(),
                                      destination.size() * sizeof(std::uint16_t));

    Tensor source_tensor(device_source.data(), DType::BF16, {rows, source_columns});
    Tensor indices_tensor(device_indices.data(), DType::I32, {copied_columns});
    Tensor destination_tensor(device_destination.data(), DType::BF16, {rows, destination_columns});
    ops::scatter(source_tensor, indices_tensor, destination_tensor, nullptr, source_row_offset);
    cuda_synchronize();

    const std::string label = "scatter D=" + std::to_string(rows) +
                              " V=" + std::to_string(copied_columns) +
                              " offset=" + std::to_string(source_row_offset);
    const auto actual = from_device<std::uint16_t>(device_destination.data(), destination.size());
    int failures      = 0;
    failures += verify_exact(label.c_str(), actual, expected);
    // Mutation control: an implementation that ignored the offset (or copied from the head of
    // the source) would produce the offset-0 result, which must differ here - and the oracle
    // itself must separate the two, or the case would not discriminate the offset at all.
    if (source_row_offset != 0) {
        const auto offset_zero = expected_for(0);
        if (std::memcmp(expected.data(), offset_zero.data(),
                        expected.size() * sizeof(std::uint16_t)) == 0) {
            std::cout << "FAIL: " << label << " oracle does not discriminate offset 0\n";
            ++failures;
        }
        if (std::memcmp(actual.data(), offset_zero.data(), actual.size() * sizeof(std::uint16_t)) ==
            0) {
            std::cout << "FAIL: " << label << " produced the offset-0 result\n";
            ++failures;
        }
    }
    failures +=
        verify_exact((label + " preserves source").c_str(),
                     from_device<std::uint16_t>(device_source.data(), source.size()), source);
    failures +=
        verify_exact((label + " preserves indices").c_str(),
                     from_device<std::int32_t>(device_indices.data(), indices.size()), indices);
    failures += device_source.verify_guards((label + " source").c_str());
    failures += device_indices.verify_guards((label + " indices").c_str());
    failures += device_destination.verify_guards((label + " destination").c_str());
    return failures;
}

int scatter_offset_refusals(std::int32_t rows) {
    const std::vector<std::int32_t> indices{1, 0};
    const auto source      = bit_pattern(static_cast<std::size_t>(rows) * 3, 0x2468'ace1u);
    const auto destination = bit_pattern(static_cast<std::size_t>(rows) * 4, 0x1357'9bdfu);
    GuardedDeviceBuffer device_source(source.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_indices(indices.size() * sizeof(std::int32_t));
    GuardedDeviceBuffer device_destination(destination.size() * sizeof(std::uint16_t));
    device_source.copy_from_host(source.data(), source.size() * sizeof(std::uint16_t));
    device_indices.copy_from_host(indices.data(), indices.size() * sizeof(std::int32_t));
    device_destination.copy_from_host(destination.data(),
                                      destination.size() * sizeof(std::uint16_t));
    Tensor source_tensor(device_source.data(), DType::BF16, {rows, 3});
    Tensor indices_tensor(device_indices.data(), DType::I32, {2});
    Tensor destination_tensor(device_destination.data(), DType::BF16, {rows, 4});
    const auto refuses = [&](std::int32_t offset, const char* what) {
        try {
            ops::scatter(source_tensor, indices_tensor, destination_tensor, nullptr, offset);
        } catch (const std::invalid_argument&) { return 0; }
        std::cout << "FAIL: " << what << '\n';
        return 1;
    };
    int failures = refuses(2, "scatter accepted offset + V past the source columns");
    failures += refuses(-1, "scatter accepted a negative source row offset");
    failures += device_source.verify_guards("scatter refusal source");
    failures += device_indices.verify_guards("scatter refusal indices");
    failures += device_destination.verify_guards("scatter refusal destination");
    return failures;
}

int continuation_case(int width, int batch) {
    constexpr int rows = 5120, slots = 11;
    const auto hidden  = bit_pattern(static_cast<std::size_t>(rows) * width * batch, 1709U + width);
    const auto initial = bit_pattern(static_cast<std::size_t>(rows) * slots, 1721U + batch);
    std::vector<std::int32_t> lanes{10, 2, 8, 0, 6, 4, 9, 1};
    lanes.resize(batch);
    std::vector<std::int32_t> selectors(batch);
    GuardedDeviceBuffer d_hidden(hidden.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer d_destination(initial.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer d_selected(static_cast<std::size_t>(rows) * batch * sizeof(std::uint16_t));
    DeviceBuffer d_lanes = to_device(lanes), d_selectors = to_device(selectors);
    d_hidden.copy_from_host(hidden.data(), d_hidden.bytes());
    Tensor h(d_hidden.data(), DType::BF16, {rows, width, batch});
    Tensor selected(d_selected.data(), DType::BF16, {rows, batch});
    Tensor dst(d_destination.data(), DType::BF16, {rows, slots});
    Tensor indices(d_lanes.p, DType::I32, {batch}), sel(d_selectors.p, DType::I32, {batch});
    DeviceContext context;
    cuda_synchronize();
    const auto launch = [&] {
        ops::speculative_select_accepted_hidden(h, sel, selected, context.stream);
        ops::scatter(selected, indices, dst, context.stream);
    };
    DecodeGraphDefinition definition;
    DecodeGraphExecutable graph;
    if (width == 16 && batch == 8) {
        definition.capture(context.stream, launch);
        graph.instantiate(definition);
    }
    int failures = 0;
    for (int phase = 0; phase < width; ++phase) {
        auto expected = initial;
        for (int b = 0; b < batch; ++b) {
            selectors[b] = (phase + 3 * b) % width;
            std::copy_n(hidden.begin() + static_cast<std::size_t>(b * width + selectors[b]) * rows,
                        rows, expected.begin() + static_cast<std::size_t>(lanes[b]) * rows);
        }
        CUDA_CHECK(cudaMemcpyAsync(d_selectors.p, selectors.data(), d_selectors.bytes,
                                   cudaMemcpyHostToDevice, context.stream));
        CUDA_CHECK(cudaMemcpyAsync(d_destination.data(), initial.data(), d_destination.bytes(),
                                   cudaMemcpyHostToDevice, context.stream));
        if (graph.ready())
            graph.launch(context.stream);
        else
            launch();
        context.synchronize();
        failures += verify_exact("continuation slots",
                                 from_device<std::uint16_t>(d_destination.data(), expected.size()),
                                 expected);
    }
    failures += verify_exact("continuation input unchanged",
                             from_device<std::uint16_t>(d_hidden.data(), hidden.size()), hidden);
    failures += verify_exact("continuation lanes unchanged",
                             from_device<std::int32_t>(d_lanes, batch), lanes);
    failures += d_hidden.verify_guards("continuation input");
    failures += d_selected.verify_guards("continuation selected");
    failures += d_destination.verify_guards("continuation destination");
    return failures;
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }

    int failures = 0;
    for (int width : {2, 7, 16})
        for (int batch : {1, 8}) failures += continuation_case(width, batch);
    failures += continuation_case(5, 3);
    failures += scatter_case(5120, {4, 0, 7, 2}, 9);
    failures += scatter_case(2048, {5, 1, 3}, 7);
    // A source row offset: a wider handoff, of which one run of rows is copied.
    failures += scatter_case(5120, {4, 0, 7, 2}, 9, 11, 3);
    failures += scatter_case(2048, {5, 1, 3}, 7, 9, 6);
    failures += scatter_case(5120, {4, 0, 7, 2}, 9, 11, 0);
    // The last legal offset (offset + V == source columns).
    failures += scatter_case(1024, {2, 0}, 5, 4, 2);
    failures += scatter_offset_refusals(1024);
    std::cout << (failures ? "FAIL" : "OK") << " scatter\n";
    return failures ? 1 : 0;
}
