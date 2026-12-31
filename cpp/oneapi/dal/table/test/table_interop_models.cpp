/*******************************************************************************
* Copyright contributors to the oneDAL project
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

#include <algorithm>
#include <array>
#include <cstdint>
#include <type_traits>
#include <utility>
#include <vector>

#include "oneapi/dal/backend/interop/common.hpp"
#include "oneapi/dal/backend/interop/table_conversion.hpp"
#include "oneapi/dal/table/csr_accessor.hpp"
#include "oneapi/dal/test/engine/common.hpp"
#include "oneapi/dal/detail/archives.hpp"

namespace oneapi::dal::test {
namespace {

namespace dm = daal::data_management;
namespace interop = dal::backend::interop;

template <typename T>
void check_dense(const table& input,
                 std::int64_t rows,
                 std::int64_t columns,
                 const std::vector<T>& expected) {
    REQUIRE(input.get_row_count() == rows);
    REQUIRE(input.get_column_count() == columns);
    const auto flat = row_accessor<const T>{ input }.pull();
    REQUIRE(flat.get_count() == rows * columns);
    for (std::int64_t i = 0; i < flat.get_count(); ++i) {
        CAPTURE(i);
        REQUIRE(flat[i] == expected[i]);
    }
}

template <typename T>
void check_dense_conversions() {
    for (std::int64_t rows = 1; rows <= 5; ++rows) {
        for (std::int64_t columns = 1; columns <= 4; ++columns) {
            CAPTURE(rows, columns);
            std::vector<T> row_major(rows * columns);
            std::vector<T> column_major(rows * columns);
            for (std::int64_t row = 0; row < rows; ++row) {
                for (std::int64_t col = 0; col < columns; ++col) {
                    const auto value = static_cast<T>(row * 13 - col * 3);
                    row_major[row * columns + col] = value;
                    column_major[col * rows + row] = value;
                }
            }
            for (const bool force_copy : { false, true }) {
                const auto row_table = homogen_table::wrap(row_major.data(), rows, columns);
                const auto col_table = homogen_table::wrap(column_major.data(),
                                                           rows,
                                                           columns,
                                                           data_layout::column_major);
                for (const table* input : { &row_table, &col_table }) {
                    auto legacy = interop::convert_to_daal_table<T>(*input, force_copy);
                    REQUIRE(legacy.get() != nullptr);
                    REQUIRE(legacy->getNumberOfRows() == static_cast<std::size_t>(rows));
                    REQUIRE(legacy->getNumberOfColumns() == static_cast<std::size_t>(columns));
                    dm::BlockDescriptor<T> block;
                    for (std::int64_t row = 0; row < rows; ++row) {
                        REQUIRE(legacy->getBlockOfRows(row, 1, dm::readOnly, block));
                        REQUIRE(block.getNumberOfRows() == 1);
                        for (std::int64_t col = 0; col < columns; ++col) {
                            REQUIRE(block.getBlockPtr()[col] == row_major[row * columns + col]);
                        }
                        REQUIRE(legacy->releaseBlockOfRows(block));
                    }
                    auto restored = interop::convert_from_daal_table<T>(legacy);
                    legacy.reset();
                    check_dense(restored, rows, columns, row_major);
                }
            }
        }
    }
}

template <typename Source, typename Target>
void check_dense_storage() {
    constexpr std::int64_t rows = 2;
    constexpr std::int64_t columns = 3;
    constexpr std::int64_t count = rows * columns;
    const std::array<Source, count> row_major{ Source{ 19 }, Source{ -7 }, Source{ 0 },
                                               Source{ 2 },  Source{ 33 }, Source{ -4 } };
    const std::vector<Target> expected(row_major.begin(), row_major.end());
    const auto source_type = dm::features::internal::getIndexNumType<Source>();
    const auto target_type = dm::features::internal::getIndexNumType<Target>();

    for (const auto layout : { data_layout::row_major, data_layout::column_major }) {
        for (const bool force_copy : { false, true }) {
            const bool copy_expected = force_copy || std::is_same_v<Source, std::int64_t>;
            CAPTURE(source_type, target_type, layout, force_copy, copy_expected);
            int original_frees = 0;
            dm::NumericTablePtr legacy;
            {
                const array<Source> owned{ new Source[count], count, [&](Source* data) {
                                              delete[] data;
                                              ++original_frees;
                                          } };
                auto* data = owned.get_mutable_data();
                for (std::int64_t row = 0; row < rows; ++row) {
                    for (std::int64_t col = 0; col < columns; ++col) {
                        const auto index = layout == data_layout::row_major ? row * columns + col
                                                                            : col * rows + row;
                        data[index] = row_major[row * columns + col];
                    }
                }

                const auto source = homogen_table::wrap(owned, rows, columns, layout);
                legacy = interop::convert_to_daal_table<Target>(source, force_copy);
                REQUIRE(legacy.get() != nullptr);
                const auto daal_layout = !copy_expected && layout == data_layout::column_major
                                             ? dm::NumericTableIface::soa
                                             : dm::NumericTableIface::aos;
                REQUIRE(legacy->getDataLayout() == daal_layout);
                const auto dictionary = legacy->getDictionarySharedPtr();
                REQUIRE(dictionary.get() != nullptr);
                const auto dtype = copy_expected ? target_type : source_type;
                for (std::int64_t col = 0; col < columns; ++col) {
                    REQUIRE((*dictionary)[col].getIndexType() == dtype);
                }

                if (copy_expected) {
                    const auto* copy = dynamic_cast<dm::HomogenNumericTable<Target>*>(legacy.get());
                    REQUIRE(copy != nullptr);
                    REQUIRE(static_cast<const void*>(copy->getArray()) != data);
                }
                else if (layout == data_layout::row_major) {
                    const auto* alias =
                        dynamic_cast<interop::host_homogen_table_adapter<Source>*>(legacy.get());
                    REQUIRE(alias != nullptr);
                    REQUIRE(alias->getArray() == data);
                }
                else {
                    auto* alias = dynamic_cast<interop::host_soa_table_adapter*>(legacy.get());
                    REQUIRE(alias != nullptr);
                    for (std::int64_t col = 0; col < columns; ++col) {
                        REQUIRE(alias->getArray(col) == data + col * rows);
                    }
                }
            }

            REQUIRE(original_frees == (copy_expected ? 1 : 0));
            check_dense(interop::convert_from_daal_table<Target>(legacy), rows, columns, expected);
            legacy.reset();
            REQUIRE(original_frees == 1);
        }
    }
}

template <typename Integer>
void check_dense_integer_rounding() {
    constexpr std::int64_t rows = 2;
    constexpr std::int64_t columns = 5;
    constexpr Integer boundary = 1 << 24;
    const std::array<Integer, rows * columns> row_major{ boundary - 1, -boundary + 1, boundary,
                                                         -boundary,    boundary + 1,  -boundary - 1,
                                                         boundary + 2, -boundary - 2, boundary + 3,
                                                         -boundary - 3 };
    const std::vector<float> rounded{ 16777215.f, -16777215.f, 16777216.f, -16777216.f,
                                      16777216.f, -16777216.f, 16777218.f, -16777218.f,
                                      16777220.f, -16777220.f };
    const std::vector<double> exact(row_major.begin(), row_major.end());
    const std::vector<double> rounded_as_double(rounded.begin(), rounded.end());

    std::array<Integer, rows * columns> column_major{};
    for (std::int64_t i = 0; i < rows * columns; ++i) {
        column_major[(i % columns) * rows + i / columns] = row_major[i];
    }

    for (const auto layout : { data_layout::row_major, data_layout::column_major }) {
        const auto& values = layout == data_layout::row_major ? row_major : column_major;
        const auto input = homogen_table::wrap(values.data(), rows, columns, layout);
        for (const bool force_copy : { false, true }) {
            CAPTURE(sizeof(Integer), layout, force_copy);
            const auto legacy = interop::convert_to_daal_table<float>(input, force_copy);
            REQUIRE(legacy.get() != nullptr);
            check_dense(interop::convert_from_daal_table<float>(legacy), rows, columns, rounded);

            for (std::int64_t col = 0; col < columns; ++col) {
                CAPTURE(col);
                dm::BlockDescriptor<float> block;
                REQUIRE(legacy->getBlockOfColumnValues(col, 0, rows, dm::readOnly, block));
                REQUIRE(block.getNumberOfRows() == rows);
                for (std::int64_t row = 0; row < rows; ++row) {
                    CAPTURE(row);
                    REQUIRE(block.getBlockPtr()[row] == rounded[row * columns + col]);
                }
                REQUIRE(legacy->releaseBlockOfColumnValues(block));
            }

            const bool has_integer_storage = !force_copy && std::is_same_v<Integer, std::int32_t>;
            check_dense(interop::convert_from_daal_table<double>(legacy),
                        rows,
                        columns,
                        has_integer_storage ? exact : rounded_as_double);
        }
    }
}

struct sparse_fixture {
    static constexpr std::int64_t rows = 4;
    static constexpr std::int64_t columns = 5;
    const std::array<float, 5> values{ 3.f, -4.f, 2.f, 9.f, 6.f };
    const std::array<std::int64_t, 5> zero_columns{ 0, 4, 2, 0, 3 };
    const std::array<std::int64_t, 5> zero_offsets{ 0, 2, 2, 3, 5 };

    csr_table make(sparse_indexing indexing) const {
        const auto base = indexing == sparse_indexing::one_based ? 1 : 0;
        auto owned_values = array<float>::empty(values.size());
        std::copy(values.begin(), values.end(), owned_values.get_mutable_data());
        auto indices = array<std::int64_t>::empty(values.size());
        auto offsets = array<std::int64_t>::empty(rows + 1);
        for (std::int64_t i = 0; i < indices.get_count(); ++i) {
            indices.get_mutable_data()[i] = zero_columns[i] + base;
        }
        for (std::int64_t i = 0; i <= rows; ++i) {
            offsets.get_mutable_data()[i] = zero_offsets[i] + base;
        }
        return csr_table{ owned_values, indices, offsets, columns, indexing };
    }
};

void check_sparse(const table& source, const sparse_fixture& expected, sparse_indexing indexing) {
    REQUIRE(source.get_row_count() == sparse_fixture::rows);
    REQUIRE(source.get_column_count() == sparse_fixture::columns);
    REQUIRE(source.get_kind() == csr_table::kind());
    const auto [values, columns, offsets] =
        csr_accessor<const float>{ csr_table{ source } }.pull({ 0, -1 }, indexing);
    const auto base = indexing == sparse_indexing::one_based ? 1 : 0;
    REQUIRE(values.get_count() == static_cast<std::int64_t>(expected.values.size()));
    REQUIRE(columns.get_count() == values.get_count());
    REQUIRE(offsets.get_count() == sparse_fixture::rows + 1);
    for (std::int64_t i = 0; i < values.get_count(); ++i) {
        REQUIRE(values[i] == expected.values[i]);
        REQUIRE(columns[i] == expected.zero_columns[i] + base);
    }
    for (std::int64_t i = 0; i < offsets.get_count(); ++i) {
        REQUIRE(offsets[i] == expected.zero_offsets[i] + base);
    }
}

template <typename Table>
Table recover(const Table& original) {
    detail::binary_output_archive output;
    detail::serialize(original, output);
    REQUIRE(output.is_valid());
    detail::binary_input_archive input{ output.to_array() };
    Table recovered;
    detail::deserialize(recovered, input);
    REQUIRE(input.is_valid());
    return recovered;
}

template <typename Float, daal::internal::CpuType Cpu>
struct probe_kernel {
    auto compute(Float&& value) const {
        return std::pair{ Cpu, value };
    }
};

} // namespace

TEST("Table interop agrees with a reference matrix for both dense layouts", "[interop-model]") {
    check_dense_conversions<float>();
    check_dense_conversions<double>();
}

TEST("Dense bridge commutes with transposing a nonsquare matrix", "[interop-model]") {
    constexpr std::int64_t rows = 3;
    constexpr std::int64_t columns = 4;
    const float data[]{ 1.f, 6.f, 2.f, 0.f, -4.f, 7.f, 3.f, 1.f, 5.f, 9.f, -1.f, 3.f };
    const auto source = homogen_table::wrap(data, rows, columns);
    const auto transpose_view = homogen_table::wrap(data, columns, rows, data_layout::column_major);

    for (const bool force_copy : { false, true }) {
        const auto bridge = interop::convert_to_daal_table<float>(source, force_copy);
        const auto transpose_bridge =
            interop::convert_to_daal_table<float>(transpose_view, force_copy);
        const auto original =
            row_accessor<const float>{ interop::convert_from_daal_table<float>(bridge) }.pull();
        const auto transposed =
            row_accessor<const float>{ interop::convert_from_daal_table<float>(transpose_bridge) }
                .pull();
        for (std::int64_t row = 0; row < rows; ++row) {
            for (std::int64_t col = 0; col < columns; ++col) {
                REQUIRE(original[row * columns + col] == transposed[col * rows + row]);
            }
        }
    }
}

TEST("CSR index rebasing preserves all values and empty rows", "[interop-model]") {
    const sparse_fixture fixture;
    for (const auto indexing : { sparse_indexing::zero_based, sparse_indexing::one_based }) {
        for (const bool force_copy : { false, true }) {
            auto legacy = interop::convert_to_daal_table<float>(fixture.make(indexing), force_copy);
            REQUIRE(legacy.get() != nullptr);
            REQUIRE(legacy->getCSRIndexing() == dm::CSRNumericTable::oneBased);
            REQUIRE(legacy->getDataSize() == fixture.values.size());
            auto restored = interop::convert_from_daal_table<float>(legacy);
            legacy.reset();
            check_sparse(restored, fixture, indexing);
        }
    }
}

TEST("Dense bridge preserves alias types and owns copies independently", "[interop-model]") {
    check_dense_storage<float, float>();
    check_dense_storage<float, double>();
    check_dense_storage<double, float>();
    check_dense_storage<std::int32_t, float>();
    check_dense_storage<std::int64_t, float>();
}

TEST("Dense integer reads round to the nearest float at the precision boundary",
     "[interop-model]") {
    check_dense_integer_rounding<std::int32_t>();
    check_dense_integer_rounding<std::int64_t>();
}

#ifdef ONEDAL_DATA_PARALLEL
TEST("The DAAL bridge copies queue-backed dense tables after their input event",
     "[interop-model][device]") {
    DECLARE_TEST_POLICY(policy);
    auto& queue = policy.get_queue();
    const auto alloc = GENERATE(sycl::usm::alloc::device, sycl::usm::alloc::shared);
    const auto layout = GENERATE(data_layout::row_major, data_layout::column_major);
    const float rows[]{ 1.f, 2.f, 3.f, 4.f, 5.f, 6.f };
    const float columns[]{ 1.f, 3.f, 5.f, 2.f, 4.f, 6.f };
    const auto* values = layout == data_layout::row_major ? rows : columns;
    dm::NumericTablePtr legacy;
    {
        auto data = array<float>::empty(queue, 6, alloc);
        const auto ready = queue.memcpy(data.get_mutable_data(), values, sizeof(rows));
        const auto source = homogen_table::wrap(queue, data.get_data(), 3, 2, { ready }, layout);
        legacy = interop::convert_to_daal_table<float>(source);
        const auto* copy = dynamic_cast<dm::HomogenNumericTable<float>*>(legacy.get());
        REQUIRE(copy != nullptr);
        REQUIRE(copy->getArray() != data.get_data());
    }

    auto restored = interop::convert_from_daal_table<float>(legacy);
    legacy.reset();
    check_dense(restored, 3, 2, std::vector<float>{ 1, 2, 3, 4, 5, 6 });
}

TEST("The DAAL bridge copies queue-backed CSR tables after all input events",
     "[interop-model][device]") {
    DECLARE_TEST_POLICY(policy);
    auto& queue = policy.get_queue();
    const auto alloc = GENERATE(sycl::usm::alloc::device, sycl::usm::alloc::shared);
    const sparse_fixture fixture;
    dm::CSRNumericTablePtr legacy;
    {
        auto data = array<float>::empty(queue, fixture.values.size(), alloc);
        auto indices = array<std::int64_t>::empty(queue, fixture.zero_columns.size(), alloc);
        auto offsets = array<std::int64_t>::empty(queue, fixture.zero_offsets.size(), alloc);
        const auto values_ready =
            queue.memcpy(data.get_mutable_data(), fixture.values.data(), sizeof(fixture.values));
        const auto indices_ready = queue.memcpy(indices.get_mutable_data(),
                                                fixture.zero_columns.data(),
                                                sizeof(fixture.zero_columns));
        const auto offsets_ready = queue.memcpy(offsets.get_mutable_data(),
                                                fixture.zero_offsets.data(),
                                                sizeof(fixture.zero_offsets));
        const auto source = csr_table::wrap(queue,
                                            data.get_data(),
                                            indices.get_data(),
                                            offsets.get_data(),
                                            fixture.rows,
                                            fixture.columns,
                                            sparse_indexing::zero_based,
                                            { values_ready, indices_ready, offsets_ready });
        legacy = interop::convert_to_daal_table<float>(source);
        REQUIRE(dynamic_cast<interop::host_csr_table_adapter<float>*>(legacy.get()) == nullptr);
    }

    auto restored = interop::convert_from_daal_table<float>(legacy);
    legacy.reset();
    check_sparse(restored, fixture, sparse_indexing::zero_based);
}
#endif

TEST("OneAPI archive round trips preserve inputs to the DAAL bridge", "[interop-model]") {
    const std::vector<float> expected{ 1, 2, 3, 4, 5, 6 };
    const float columns[]{ 1, 4, 2, 5, 3, 6 };
    const auto dense = homogen_table::wrap(columns, 2, 3, data_layout::column_major);
    const auto recovered_dense = recover(dense);
    const auto dense_legacy = interop::convert_to_daal_table<float>(recovered_dense);
    check_dense(interop::convert_from_daal_table<float>(dense_legacy), 2, 3, expected);

    const sparse_fixture fixture;
    const auto sparse = fixture.make(sparse_indexing::zero_based);
    const auto recovered_sparse = recover(sparse);
    const auto sparse_legacy = interop::convert_to_daal_table<float>(recovered_sparse);
    check_sparse(interop::convert_from_daal_table<float>(sparse_legacy),
                 fixture,
                 sparse_indexing::zero_based);
}

TEST("A rejected CSR write preserves state and permits a read retry", "[interop-model]") {
    const sparse_fixture fixture;
    for (const auto indexing : { sparse_indexing::zero_based, sparse_indexing::one_based }) {
        const auto source = fixture.make(indexing);
        auto legacy = interop::convert_to_daal_table<float>(source);
        dm::CSRBlockDescriptor<float> block;
        const auto rejected = legacy->getSparseBlock(0, sparse_fixture::rows, dm::readWrite, block);
        REQUIRE_FALSE(rejected.ok());
        REQUIRE_THROWS_AS(interop::status_to_exception(rejected), dal::unimplemented);
        REQUIRE(legacy->getSparseBlock(0, sparse_fixture::rows, dm::readOnly, block));
        REQUIRE(block.getBlockValuesPtr()[0] == fixture.values[0]);
        REQUIRE(block.getBlockRowIndicesPtr()[2] == 3);
        REQUIRE(legacy->releaseSparseBlock(block));
        check_sparse(source, fixture, indexing);
        check_sparse(interop::convert_from_daal_table<float>(legacy), fixture, indexing);
    }
}

TEST("The DAAL invocation uses the selected ISA and forwards the argument", "[interop-model]") {
    using namespace dal::backend;
#if defined(TARGET_X86_64)
    static_assert(interop::to_daal_cpu_type<cpu_dispatch_sse2>::value == daal::internal::sse2);
    static_assert(interop::to_daal_cpu_type<cpu_dispatch_avx2>::value == daal::internal::avx2);
    static_assert(interop::to_daal_cpu_type<cpu_dispatch_avx512>::value == daal::internal::avx512);
#elif defined(TARGET_ARM)
    static_assert(interop::to_daal_cpu_type<cpu_dispatch_sve>::value == daal::internal::sve);
#elif defined(TARGET_RISCV64)
    static_assert(interop::to_daal_cpu_type<cpu_dispatch_rv64>::value == daal::internal::rv64);
#endif

    const context_cpu context{ detail::host_policy::get_default() };
    const auto expected = dispatch_by_cpu(context, [](auto cpu) {
        return interop::to_daal_cpu_type<decltype(cpu)>::value;
    });
    const auto [actual, argument] = interop::call_daal_kernel<float, probe_kernel>(context, 4.f);
    REQUIRE(actual == expected);
    REQUIRE(argument == 4.f);
}

} // namespace oneapi::dal::test
