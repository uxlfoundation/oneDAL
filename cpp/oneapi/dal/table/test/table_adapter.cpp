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
    constexpr std::size_t last_row = row_count - 1;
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

    for (const table* source : sources) {
        const auto legacy = interop::convert_to_daal_table<float>(*source);
        dm::BlockDescriptor<float> block;

        REQUIRE(legacy->getBlockOfRows(last_row, row_count, dm::readOnly, block));
        REQUIRE(block.getNumberOfRows() == 1);
        CHECK(block.getBlockPtr()[0] == 5.f);
        REQUIRE(legacy->releaseBlockOfRows(block));

        REQUIRE(legacy->getBlockOfColumnValues(0, last_row, row_count, dm::readOnly, block));
        REQUIRE(block.getNumberOfRows() == 1);
        CHECK(block.getBlockPtr()[0] == 5.f);
        REQUIRE(legacy->releaseBlockOfColumnValues(block));
    }

    const auto legacy_csr = interop::convert_to_daal_table<float>(csr);
    dm::CSRBlockDescriptor<float> block;
    REQUIRE(legacy_csr->getSparseBlock(last_row, row_count, dm::readOnly, block));
    REQUIRE(block.getNumberOfRows() == 1);
    REQUIRE(block.getDataSize() == 1);
    CHECK(block.getBlockValuesPtr()[0] == 5.f);
    REQUIRE(legacy_csr->releaseSparseBlock(block));
}
