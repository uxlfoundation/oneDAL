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
#include <cmath>
#include <random>
#include <vector>

#include <daal/include/algorithms/covariance/covariance_batch.h>
#include <daal/include/algorithms/covariance/covariance_distributed.h>
#include <daal/include/algorithms/covariance/covariance_online.h>

#include "oneapi/dal/algo/covariance/compute.hpp"
#include "oneapi/dal/backend/interop/table_conversion.hpp"
#include "oneapi/dal/table/homogen.hpp"
#include "oneapi/dal/table/row_accessor.hpp"
#include "oneapi/dal/test/engine/common.hpp"
#include "oneapi/dal/test/engine/tables.hpp"

namespace oneapi::dal::covariance::test {

namespace te = dal::test::engine;
namespace daal_cov = daal::algorithms::covariance;
namespace daal_dm = daal::data_management;

constexpr std::int64_t row_count = 300;
constexpr std::int64_t column_count = 7;

/// Column 0 is dense and far from zero, column 3 is empty and every eleventh row is empty.
template <typename Float>
std::vector<Float> make_dense() {
    std::mt19937 rng(7);
    std::uniform_real_distribution<double> uniform(-1.0, 1.0);
    std::vector<Float> dense(row_count * column_count, Float(0));
    for (std::int64_t i = 0; i < row_count; ++i) {
        if (i % 11 == 0) {
            continue;
        }
        dense[i * column_count] = Float(1e3 + uniform(rng));
        for (std::int64_t j = 1; j < column_count; ++j) {
            const double x = uniform(rng);
            if (j != 3 && std::abs(x) < 0.3) {
                dense[i * column_count + j] = Float(x * 10);
            }
        }
    }
    return dense;
}

/// A one-based DAAL CSR table holding the non-zeros of rows `[first, last)` of `dense`.
template <typename Float>
daal_dm::CSRNumericTablePtr to_daal_csr(const std::vector<Float>& dense,
                                        std::int64_t first,
                                        std::int64_t last) {
    const auto csr = te::dense_to_sparse_csr(dense.data() + first * column_count,
                                             last - first,
                                             column_count,
                                             sparse_indexing::one_based);
    return backend::interop::copy_to_daal_csr_table<Float>(csr);
}

template <typename Float>
std::vector<Float> pull(const daal_dm::NumericTablePtr& table) {
    daal_dm::BlockDescriptor<Float> block;
    table->getBlockOfRows(0, table->getNumberOfRows(), daal_dm::readOnly, block);
    const std::size_t count = table->getNumberOfRows() * table->getNumberOfColumns();
    std::vector<Float> out(block.getBlockPtr(), block.getBlockPtr() + count);
    table->releaseBlockOfRows(block);
    return out;
}

template <typename Float>
std::vector<Float> pull(const table& t) {
    const auto rows = row_accessor<const Float>(t).pull();
    return std::vector<Float>(rows.get_data(), rows.get_data() + rows.get_count());
}

template <typename Float>
void require_close(const std::vector<Float>& result, const std::vector<Float>& reference) {
    const double tol = std::is_same_v<Float, float> ? 1e-4 : 1e-10;
    REQUIRE(result.size() == reference.size());
    for (std::size_t i = 0; i < result.size(); ++i) {
        CAPTURE(i, result[i], reference[i]);
        REQUIRE(std::abs(double(result[i]) - double(reference[i])) <=
                tol * std::max(1.0, std::abs(double(reference[i]))));
    }
}

/// Compares a DAAL CSR covariance result with the oneDAL dense covariance of the same data.
template <typename Float>
void check_against_dense(const std::vector<Float>& dense, const daal_cov::ResultPtr& result) {
    const auto desc =
        descriptor<Float>{}.set_result_options(result_options::cov_matrix | result_options::means);
    const auto reference =
        dal::compute(desc, homogen_table::wrap(dense.data(), row_count, column_count));
    require_close(pull<Float>(result->get(daal_cov::covariance)),
                  pull<Float>(reference.get_cov_matrix()));
    require_close(pull<Float>(result->get(daal_cov::mean)), pull<Float>(reference.get_means()));
}

TEMPLATE_TEST("DAAL fastCSR and singlePassCSR batch covariance match the dense result",
              "[covariance][csr][internal]",
              float,
              double) {
    const auto dense = make_dense<TestType>();
    const auto check = [&](auto algorithm) {
        algorithm.input.set(daal_cov::data, to_daal_csr(dense, 0, row_count));
        REQUIRE(algorithm.compute().ok());
        check_against_dense(dense, algorithm.getResult());
    };
    check(daal_cov::Batch<TestType, daal_cov::fastCSR>{});
    check(daal_cov::Batch<TestType, daal_cov::singlePassCSR>{});
}

TEMPLATE_TEST("DAAL sumCSR batch covariance with precomputed sums matches the dense result",
              "[covariance][csr][internal]",
              float,
              double) {
    const auto dense = make_dense<TestType>();
    std::vector<TestType> sums(column_count, TestType(0));
    for (std::int64_t i = 0; i < row_count; ++i) {
        for (std::int64_t j = 0; j < column_count; ++j) {
            sums[j] += dense[i * column_count + j];
        }
    }
    const auto data = to_daal_csr(dense, 0, row_count);
    data->basicStatistics.set(
        daal_dm::NumericTable::sum,
        daal_dm::HomogenNumericTable<TestType>::create(sums.data(), column_count, 1));

    daal_cov::Batch<TestType, daal_cov::sumCSR> algorithm;
    algorithm.input.set(daal_cov::data, data);
    REQUIRE(algorithm.compute().ok());
    check_against_dense(dense, algorithm.getResult());
}

TEMPLATE_TEST("DAAL fastCSR online covariance over three blocks matches the dense result",
              "[covariance][csr][internal]",
              float,
              double) {
    const auto dense = make_dense<TestType>();
    daal_cov::Online<TestType, daal_cov::fastCSR> algorithm;
    for (std::int64_t b = 0; b < 3; ++b) {
        algorithm.input.set(daal_cov::data,
                            to_daal_csr(dense, b * row_count / 3, (b + 1) * row_count / 3));
        REQUIRE(algorithm.compute().ok());
    }
    REQUIRE(algorithm.finalizeCompute().ok());
    check_against_dense(dense, algorithm.getResult());
}

TEMPLATE_TEST("DAAL fastCSR distributed covariance over two ranks matches the dense result",
              "[covariance][csr][internal]",
              float,
              double) {
    const auto dense = make_dense<TestType>();
    daal_cov::Distributed<daal::step2Master, TestType, daal_cov::fastCSR> master;
    for (std::int64_t b = 0; b < 2; ++b) {
        daal_cov::Distributed<daal::step1Local, TestType, daal_cov::fastCSR> local;
        local.input.set(daal_cov::data,
                        to_daal_csr(dense, b * row_count / 2, (b + 1) * row_count / 2));
        REQUIRE(local.compute().ok());
        master.input.add(daal_cov::partialResults, local.getPartialResult());
    }
    REQUIRE(master.compute().ok());
    REQUIRE(master.finalizeCompute().ok());
    check_against_dense(dense, master.getResult());
}

// Large enough for MKL to run the cross-product in parallel if it were allowed to.
TEST("DAAL fastCSR batch covariance is the same from run to run", "[covariance][csr][internal]") {
    constexpr std::int64_t n = 20000, p = 200, values_per_row = 10;
    std::mt19937 rng(3);
    std::uniform_int_distribution<std::int64_t> column(0, p - 1);
    std::uniform_real_distribution<double> uniform(-1.0, 1.0);
    std::vector<double> dense(n * p, 0.0);
    for (std::int64_t i = 0; i < n; ++i) {
        for (std::int64_t k = 0; k < values_per_row; ++k) {
            dense[i * p + column(rng)] = uniform(rng);
        }
    }
    const auto csr = te::dense_to_sparse_csr(dense.data(), n, p, sparse_indexing::one_based);
    const auto data = backend::interop::copy_to_daal_csr_table<double>(csr);

    const auto run = [&]() {
        daal_cov::Batch<double, daal_cov::fastCSR> algorithm;
        algorithm.input.set(daal_cov::data, data);
        REQUIRE(algorithm.compute().ok());
        return pull<double>(algorithm.getResult()->get(daal_cov::covariance));
    };
    const auto first = run();
    for (int r = 0; r < 5; ++r) {
        CAPTURE(r);
        REQUIRE(run() == first);
    }
}

} // namespace oneapi::dal::covariance::test
