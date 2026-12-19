/*******************************************************************************
* Copyright 2021 Intel Corporation
*
* Licensed under the Apache License, Version 2.0 (the "License");
* you may not use this file except in compliance with the License.
* You may obtain a copy of the License at
*
*     http://www.apache.org/licenses/LICENSE-2.0
*
* Unless required by applicable law or agreed to in writing, software
* distributed under the License is distributed on an "AS IS" BASIS,
* WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
* See the License for the specific language governing permissions and
* limitations under the License.
*******************************************************************************/

#include "oneapi/dal/test/engine/common.hpp"
#include "oneapi/dal/backend/interop/table_conversion.hpp"
#include "oneapi/dal/table/detail/csr_utils.hpp"

using namespace oneapi::dal;

TEST("Homogen adapter is used") {
    const float data[] = { 1.f, 2.f, 3.f, 4.f, 5.f, 6.f };

    const auto t = homogen_table::wrap(data, 3, 2, data_layout::row_major);
    auto dt = backend::interop::convert_to_daal_table<float>(t);

    REQUIRE(dynamic_cast<backend::interop::host_homogen_table_adapter<float>*>(dt.get()) !=
            nullptr);
}

TEST("SOA adapter is used") {
    const float data[] = { 1.f, 2.f, 3.f, 4.f, 5.f, 6.f };

    const auto t = homogen_table::wrap(data, 3, 2, data_layout::column_major);
    auto dt = backend::interop::convert_to_daal_table<float>(t);

    REQUIRE(dynamic_cast<backend::interop::host_soa_table_adapter*>(dt.get()) != nullptr);
}

TEST("CSR adapter is used, one-based indexing") {
    const float data[] = { 1.0f, 2.0f, 3.0f, 4.0f, 1.0f, 11.0f, 8.0f };
    const std::int64_t column_indices[] = { 1, 2, 4, 3, 2, 4, 2 };
    const std::int64_t row_offsets[] = { 1, 4, 5, 7, 8 };

    constexpr std::int64_t row_count{ 4 };
    constexpr std::int64_t column_count{ 4 };

    csr_table t = csr_table::wrap(data, column_indices, row_offsets, row_count, column_count);

    auto dt = backend::interop::convert_to_daal_table<float>(t);

    REQUIRE(dynamic_cast<backend::interop::host_csr_table_adapter<float>*>(dt.get()) != nullptr);
}

TEST("CSR adapter is used, zero-based indexing") {
    const float data[] = { 1.0f, 2.0f, 3.0f, 4.0f, 1.0f, 11.0f, 8.0f };
    const std::int64_t column_indices[] = { 0, 1, 3, 2, 1, 3, 1 };
    const std::int64_t row_offsets[] = { 0, 3, 4, 6, 7 };

    constexpr std::int64_t row_count{ 4 };
    constexpr std::int64_t column_count{ 4 };

    csr_table t = csr_table::wrap(data,
                                  column_indices,
                                  row_offsets,
                                  row_count,
                                  column_count,
                                  sparse_indexing::zero_based);

    auto dt = backend::interop::convert_to_daal_table<float>(t);

    REQUIRE(dynamic_cast<backend::interop::host_csr_table_adapter<float>*>(dt.get()) != nullptr);
}

TEST("DAAL adapters clip blocks to the remaining rows", "[interop-bounds]") {
    namespace dm = daal::data_management;
    namespace interop = backend::interop;

    constexpr std::int64_t row_count = 2;
    constexpr std::int64_t column_count = 2;
    const float rows[]{ 1.f, 2.f, 5.f, 6.f };
    const float columns[]{ 1.f, 5.f, 2.f, 6.f };
    const table row_major = homogen_table::wrap(rows, row_count, column_count);
    const table column_major =
        homogen_table::wrap(columns, row_count, column_count, data_layout::column_major);

    // Keep a third backing row so the test checks the logical table boundary.
    const float values[]{ 1.f, 5.f, 9.f };
    const std::int64_t indices[]{ 1, 1, 1 };
    const std::int64_t offsets[]{ 1, 2, 3, 4 };
    const auto csr = csr_table::wrap(values, indices, offsets, row_count, column_count);
    const table* sources[]{ &row_major, &column_major, &csr };
    const float dense_csr[]{ 1.f, 0.f, 5.f, 0.f };
    struct request {
        std::size_t start;
        std::size_t count;
        std::size_t expected;
    };
    const request requests[]{ { 0, 1, 1 },
                              { 1, 2, 1 },
                              { 1, 0, 0 },
                              { row_count, 1, 0 },
                              { 3, 1, 0 } };

    for (const table* source : sources) {
        const auto legacy = interop::convert_to_daal_table<float>(*source);
        dm::BlockDescriptor<float> block;
        const auto* expected = source == &csr ? dense_csr : rows;
        for (const auto [start, count, size] : requests) {
            CAPTURE(start, count);
            REQUIRE(legacy->getBlockOfRows(start, count, dm::readOnly, block));
            REQUIRE(block.getNumberOfColumns() == column_count);
            REQUIRE(block.getNumberOfRows() == size);
            for (std::size_t i = 0; i < size * column_count; ++i) {
                CHECK(block.getBlockPtr()[i] == expected[start * column_count + i]);
            }
            REQUIRE(legacy->releaseBlockOfRows(block));

            REQUIRE(legacy->getBlockOfColumnValues(0, start, count, dm::readOnly, block));
            REQUIRE(block.getNumberOfColumns() == 1);
            REQUIRE(block.getNumberOfRows() == size);
            for (std::size_t i = 0; i < size; ++i) {
                CHECK(block.getBlockPtr()[i] == expected[(start + i) * column_count]);
            }
            REQUIRE(legacy->releaseBlockOfColumnValues(block));
        }
    }

    const auto legacy_csr = interop::convert_to_daal_table<float>(csr);
    dm::CSRBlockDescriptor<float> block;
    for (const auto [start, count, size] : requests) {
        CAPTURE(start, count);
        REQUIRE(legacy_csr->getSparseBlock(start, count, dm::readOnly, block));
        REQUIRE(block.getNumberOfRows() == size);
        REQUIRE(block.getDataSize() == size);
        for (std::size_t i = 0; i < size; ++i) {
            CHECK(block.getBlockValuesPtr()[i] == values[start + i]);
            CHECK(block.getBlockColumnIndicesPtr()[i] == 1);
            CHECK(block.getBlockRowIndicesPtr()[i] == i + 1);
        }
        REQUIRE(legacy_csr->releaseSparseBlock(block));
    }
}

namespace {

namespace dm = daal::data_management;
namespace interop = backend::interop;
using daal::services::Status;

class counted_csr_table : public dm::CSRNumericTable {
public:
    counted_csr_table(float* values, std::size_t* indices, std::size_t* offsets)
            : dm::CSRNumericTable(values, indices, offsets, 2, 2) {}

    Status getSparseBlock(std::size_t row,
                          std::size_t count,
                          dm::ReadWriteMode mode,
                          dm::CSRBlockDescriptor<float>& block) override {
        ++acquisitions;
        if (reject_reads) {
            return daal::services::ErrorMethodNotImplemented;
        }
        return dm::CSRNumericTable::getSparseBlock(row, count, mode, block);
    }

    Status releaseSparseBlock(dm::CSRBlockDescriptor<float>& block) override {
        ++releases;
        return dm::CSRNumericTable::releaseSparseBlock(block);
    }

    bool reject_reads = false;
    int acquisitions = 0;
    int releases = 0;
};

class rejecting_dense_table : public dm::HomogenNumericTable<float> {
public:
    explicit rejecting_dense_table(float* values) : dm::HomogenNumericTable<float>(values, 2, 1) {}

    Status getBlockOfRows(std::size_t row,
                          std::size_t count,
                          dm::ReadWriteMode mode,
                          dm::BlockDescriptor<float>& block) override {
        // Simulate an error reported after descriptor preparation.
        const auto status = dm::HomogenNumericTable<float>::getBlockOfRows(row, count, mode, block);
        return status ? Status{ daal::services::ErrorMethodNotImplemented } : status;
    }

    Status releaseBlockOfRows(dm::BlockDescriptor<float>& block) override {
        ++releases;
        return dm::HomogenNumericTable<float>::releaseBlockOfRows(block);
    }

    int releases = 0;
};

} // namespace

TEST("DAAL CSR blocks are returned once after the final array is dropped", "[interop-lifetime]") {
    float values[]{ 3.f, 7.f };
    std::size_t indices[]{ 1, 2 };
    std::size_t offsets[]{ 1, 2, 3 };
    for (const int last : { 0, 1, 2 }) {
        CAPTURE(last);
        auto* legacy = new counted_csr_table{ values, indices, offsets };
        const dm::NumericTablePtr owner{ legacy };
        auto [data, columns, rows] = [&] {
            const auto csr = static_cast<csr_table>(interop::convert_from_daal_table<float>(owner));
            return std::make_tuple(detail::get_original_data(csr),
                                   detail::get_original_column_indices(csr),
                                   detail::get_original_row_offsets(csr));
        }();
        CHECK(legacy->acquisitions == 1);
        CHECK(legacy->releases == 0);

        if (last != 0) {
            data = {};
        }
        if (last != 1) {
            columns = {};
        }
        if (last != 2) {
            rows = {};
        }
        CHECK(legacy->releases == 0);
        data = {};
        columns = {};
        rows = {};
        CHECK(legacy->releases == 1);
    }
}

TEST("Reverse conversion propagates a failed DAAL block read", "[interop-lifetime]") {
    float values[]{ 3.f, 7.f };
    std::size_t indices[]{ 1, 2 };
    std::size_t offsets[]{ 1, 2, 3 };

    SECTION("Dense") {
        auto* legacy = new rejecting_dense_table{ values };
        const dm::NumericTablePtr owner{ legacy };
        CHECK_THROWS_AS(interop::convert_from_daal_table<float>(owner), unimplemented);
        CHECK(legacy->releases == 0);
    }
    SECTION("CSR") {
        auto* legacy = new counted_csr_table{ values, indices, offsets };
        const dm::NumericTablePtr owner{ legacy };
        legacy->reject_reads = true;
        CHECK_THROWS_AS(interop::convert_from_daal_table<float>(owner), unimplemented);
        CHECK(legacy->acquisitions == 1);
        CHECK(legacy->releases == 0);
    }
}
