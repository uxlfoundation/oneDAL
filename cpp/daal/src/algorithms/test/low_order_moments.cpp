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

#include "oneapi/dal/test/engine/common.hpp"
#include "algorithms/moments/low_order_moments_batch.h"
#include "algorithms/moments/low_order_moments_online.h"
#include "data_management/data/homogen_numeric_table.h"
#include "services/env_detect.h"

#include <cmath>
#include <type_traits>
#include <vector>

namespace daal::algorithms::low_order_moments
{
using namespace daal::data_management;

/// Sets the number of threads for the scope and restores the previous one.
struct ScopedThreads
{
    explicit ScopedThreads(size_t n) : previous(services::Environment::getInstance()->getNumberOfThreads())
    {
        services::Environment::getInstance()->setNumberOfThreads(n);
    }
    ~ScopedThreads() { services::Environment::getInstance()->setNumberOfThreads(previous); }
    const size_t previous;
};

/// Checks the results of a column of one value whose square overflows: the centered moments
/// are 0 and the raw sum of squares is inf, not NaN.
template <typename FPType>
static void checkHugeConstantColumn(const ResultPtr & result, FPType x, size_t nRows)
{
    auto at = [&](ResultId id) {
        BlockDescriptor<FPType> block;
        result->get(id)->getBlockOfRows(0, 1, readOnly, block);
        const FPType value = block.getBlockPtr()[0];
        result->get(id)->releaseBlockOfRows(block);
        return value;
    };
    REQUIRE(at(minimum) == x);
    REQUIRE(at(maximum) == x);
    const double tol = std::is_same_v<FPType, float> ? 1e-4 : 1e-12;
    REQUIRE(std::abs(double(at(mean)) - double(x)) <= tol * double(x));
    REQUIRE(std::abs(double(at(sum)) - double(x) * double(nRows)) <= tol * double(x) * double(nRows));
    REQUIRE(at(sumSquaresCentered) == FPType(0));
    REQUIRE(at(variance) == FPType(0));
    REQUIRE(at(standardDeviation) == FPType(0));
    REQUIRE(std::isinf(at(sumSquares)));
    REQUIRE(std::isinf(at(secondOrderRawMoment)));
}

TEMPLATE_TEST("low order moments of a constant column whose square overflows", "[unit][low_order_moments]", float, double)
{
    // One thread merges one partial result, so the centered moments stay exactly 0.
    const ScopedThreads threads(1);
    const TestType x   = std::is_same_v<TestType, float> ? TestType(1e30) : TestType(1e200);
    const size_t nRows = 1000;
    std::vector<TestType> values(nRows, x);
    services::Status status;
    auto table = HomogenNumericTable<TestType>::create(values.data(), 1, nRows, &status);
    REQUIRE(status.ok());

    SECTION("batch")
    {
        Batch<TestType, defaultDense> algorithm;
        algorithm.input.set(data, table);
        REQUIRE(algorithm.compute().ok());
        checkHugeConstantColumn(algorithm.getResult(), x, nRows);
    }
    SECTION("online")
    {
        Online<TestType, defaultDense> algorithm;
        algorithm.input.set(data, table);
        REQUIRE(algorithm.compute().ok());
        REQUIRE(algorithm.finalizeCompute().ok());
        checkHugeConstantColumn(algorithm.getResult(), x, nRows);
    }
}
} // namespace daal::algorithms::low_order_moments
