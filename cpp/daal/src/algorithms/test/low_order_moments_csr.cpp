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
#include "data_management/data/csr_numeric_table.h"
#include "data_management/data/homogen_numeric_table.h"
#include "services/env_detect.h"
#include "src/algorithms/low_order_moments/low_order_moments_csr_impl.i"

#include <algorithm>
#include <cmath>
#include <random>
#include <vector>

namespace daal::algorithms::low_order_moments
{
using namespace daal::data_management;

template <typename FPType, Method method>
static void checkCsrMoments()
{
    // Columns far from zero, where a variance taken from the raw sum of squares cancels, and
    // enough rows for several chunks; about a third of the entries are implicit zeros.
    const size_t nRows     = 6000;
    const size_t nFeatures = 7;
    std::mt19937 gen(777);
    std::uniform_real_distribution<double> noise(-1.0, 1.0);
    std::uniform_real_distribution<double> keep(0.0, 1.0);

    std::vector<FPType> values;
    std::vector<size_t> colIndices;
    std::vector<size_t> rowOffsets(nRows + 1);
    std::vector<double> dense(nRows * nFeatures, 0.0);
    for (size_t i = 0; i < nRows; ++i)
    {
        rowOffsets[i] = values.size() + 1;
        for (size_t j = 0; j < nFeatures; ++j)
        {
            if (j > 0 && keep(gen) < 0.35) continue;
            const FPType x = FPType(100.0 * double(j) + noise(gen));
            if (x == FPType(0)) continue;
            values.push_back(x);
            colIndices.push_back(j + 1);
            dense[i * nFeatures + j] = double(x);
        }
    }
    rowOffsets[nRows] = values.size() + 1;

    services::Status status;
    auto table =
        CSRNumericTable::create(values.data(), colIndices.data(), rowOffsets.data(), nFeatures, nRows, CSRNumericTableIface::oneBased, &status);
    REQUIRE(status.ok());

    const double n = double(nRows);
    std::vector<double> refSum(nFeatures, 0.0), refSum2(nFeatures, 0.0), refSum2c(nFeatures, 0.0), refMin(nFeatures), refMax(nFeatures);
    for (size_t j = 0; j < nFeatures; ++j)
    {
        long double s = 0, s2 = 0;
        refMin[j] = refMax[j] = dense[j];
        for (size_t i = 0; i < nRows; ++i)
        {
            const double x = dense[i * nFeatures + j];
            s += x;
            s2 += (long double)x * x;
            refMin[j] = x < refMin[j] ? x : refMin[j];
            refMax[j] = x > refMax[j] ? x : refMax[j];
        }
        long double s2c = 0;
        for (size_t i = 0; i < nRows; ++i)
        {
            const long double d = dense[i * nFeatures + j] - s / n;
            s2c += d * d;
        }
        refSum[j]   = double(s);
        refSum2[j]  = double(s2);
        refSum2c[j] = double(s2c);
    }

    if (method == sumCSR)
    {
        std::vector<FPType> sums(refSum.begin(), refSum.end());
        auto sumsTable = HomogenNumericTable<FPType>::create(nFeatures, 1, NumericTable::doAllocate, &status);
        REQUIRE(status.ok());
        for (size_t j = 0; j < nFeatures; ++j) sumsTable->getArray()[j] = sums[j];
        table->basicStatistics.set(NumericTable::sum, sumsTable);
    }

    Batch<FPType, method> algorithm;
    algorithm.input.set(data, table);
    REQUIRE(algorithm.compute().ok());
    const auto result = algorithm.getResult();

    // The kernels accumulate in double; what is left is the rounding of the values and results to FPType.
    const double tol = (sizeof(FPType) == 4) ? 2e-5 : 1e-10;
    const auto check = [&](ResultId id, const std::vector<double> & expected) {
        BlockDescriptor<double> block;
        result->get(id)->getBlockOfRows(0, 1, readOnly, block);
        for (size_t j = 0; j < nFeatures; ++j)
        {
            INFO("result " << int(id) << ", column " << j << ": " << block.getBlockPtr()[j] << " vs " << expected[j]);
            REQUIRE(std::abs(block.getBlockPtr()[j] - expected[j]) <= tol * std::max(1.0, std::abs(expected[j])));
        }
        result->get(id)->releaseBlockOfRows(block);
    };

    std::vector<double> refMean(nFeatures), refSorm(nFeatures), refVar(nFeatures), refStd(nFeatures), refVart(nFeatures);
    for (size_t j = 0; j < nFeatures; ++j)
    {
        refMean[j] = refSum[j] / n;
        refSorm[j] = refSum2[j] / n;
        refVar[j]  = refSum2c[j] / (n - 1.0);
        refStd[j]  = std::sqrt(refVar[j]);
        refVart[j] = refStd[j] / refMean[j];
    }
    check(minimum, refMin);
    check(maximum, refMax);
    check(sum, refSum);
    check(sumSquares, refSum2);
    check(sumSquaresCentered, refSum2c);
    check(mean, refMean);
    check(secondOrderRawMoment, refSorm);
    check(variance, refVar);
    check(standardDeviation, refStd);
    // Column 0 is a full column of noise around zero: its mean is near zero and its variation is not meaningful.
    refVart.erase(refVart.begin());
    BlockDescriptor<double> block;
    result->get(variation)->getBlockOfRows(0, 1, readOnly, block);
    for (size_t j = 1; j < nFeatures; ++j)
    {
        REQUIRE(std::abs(block.getBlockPtr()[j] - refVart[j - 1]) <= tol * std::max(1.0, std::abs(refVart[j - 1])));
    }
    result->get(variation)->releaseBlockOfRows(block);
}

/// The results that `estimates` computes; the others are left unwritten.
static std::vector<ResultId> computedIds(EstimatesToCompute estimates)
{
    if (estimates == estimatesMinMax) return { minimum, maximum };
    if (estimates == estimatesMeanVariance) return { mean, variance };
    std::vector<ResultId> ids;
    for (size_t id = 0; id <= lastResultId; ++id) ids.push_back(ResultId(id));
    return ids;
}

/// Runs `method` on `table` and returns its results, one vector per ResultId; the vectors of
/// the results `estimates` does not compute are empty.
template <typename FPType, Method method>
static std::vector<std::vector<double> > computeAll(const NumericTablePtr & table, EstimatesToCompute estimates)
{
    Batch<FPType, method> algorithm;
    algorithm.input.set(data, table);
    algorithm.parameter.estimatesToCompute = estimates;
    REQUIRE(algorithm.compute().ok());
    const auto result = algorithm.getResult();
    std::vector<std::vector<double> > all(lastResultId + 1);
    for (ResultId id : computedIds(estimates))
    {
        BlockDescriptor<double> block;
        result->get(id)->getBlockOfRows(0, 1, readOnly, block);
        all[id].assign(block.getBlockPtr(), block.getBlockPtr() + table->getNumberOfColumns());
        result->get(id)->releaseBlockOfRows(block);
    }
    return all;
}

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

/// Runs `method` online over `table` given twice and returns all its results, one vector per ResultId.
template <typename FPType, Method method>
static std::vector<std::vector<double> > computeAllOnline(const NumericTablePtr & table)
{
    Online<FPType, method> algorithm;
    algorithm.input.set(data, table);
    REQUIRE(algorithm.compute().ok());
    REQUIRE(algorithm.compute().ok());
    REQUIRE(algorithm.finalizeCompute().ok());
    const auto result = algorithm.getResult();
    std::vector<std::vector<double> > all;
    for (size_t id = 0; id <= lastResultId; ++id)
    {
        BlockDescriptor<double> block;
        result->get(ResultId(id))->getBlockOfRows(0, 1, readOnly, block);
        all.emplace_back(block.getBlockPtr(), block.getBlockPtr() + table->getNumberOfColumns());
        result->get(ResultId(id))->releaseBlockOfRows(block);
    }
    return all;
}

/// A CSR table with `perRow` random columns in each row, strictly sorted. The first `repeatRows`
/// rows repeat their first column, and row `unsortedRow`, if there is one, is out of order.
template <typename FPType>
static NumericTablePtr makeWideTable(size_t nRows, size_t nFeatures, size_t perRow, size_t repeatRows, size_t unsortedRow,
                                     std::vector<FPType> & values, std::vector<size_t> & colIndices, std::vector<size_t> & rowOffsets)
{
    std::mt19937 gen(4070);
    std::uniform_real_distribution<double> noise(-1.0, 1.0);
    std::uniform_int_distribution<size_t> column(0, nFeatures - 1);
    rowOffsets.assign(nRows + 1, 0);
    std::vector<size_t> js;
    for (size_t i = 0; i < nRows; ++i)
    {
        rowOffsets[i] = values.size() + 1;
        js.resize(perRow);
        for (auto & j : js) j = column(gen);
        std::sort(js.begin(), js.end());
        js.erase(std::unique(js.begin(), js.end()), js.end());
        if (i < repeatRows) js.insert(js.begin(), js[0]);
        if (i == unsortedRow) std::swap(js.front(), js.back());
        for (size_t j : js)
        {
            values.push_back(FPType(1000.0 + double(j % 17) + noise(gen)));
            colIndices.push_back(j + 1);
        }
    }
    rowOffsets[nRows] = values.size() + 1;
    services::Status status;
    auto table =
        CSRNumericTable::create(values.data(), colIndices.data(), rowOffsets.data(), nFeatures, nRows, CSRNumericTableIface::oneBased, &status);
    REQUIRE(status.ok());
    return table;
}

/// True when fastCSR splits the chunks of such a table into tiles with `nThreads` threads.
static bool splitsIntoTiles(size_t nRows, size_t nFeatures, size_t nnz, size_t nThreads)
{
    const size_t chunkRows = internal::csr::rowsPerChunk<DAAL_BASE_CPU>(nRows, nFeatures, nnz);
    const size_t nChunks   = (nRows + chunkRows - 1) / chunkRows;
    return internal::csr::tileCount<DAAL_BASE_CPU>(nFeatures, nnz, nChunks, nThreads) > 1;
}

// fastCSR splits a wide table into tiles of columns; each column sees the same updates in the
// same order as in singlePassCSR, so the results agree bit for bit.
TEMPLATE_TEST("fastCSR tiles give the results of singlePassCSR", "[unit][low_order_moments]", float, double)
{
    // Two row chunks: one thread keeps them whole, 16 split them into tiles whatever the core count.
    // The first chunk has rows that repeat a column and goes by rows; so does the chunk of an unsorted row.
    const ScopedThreads threads(GENERATE(size_t(1), size_t(16)));
    constexpr size_t nRows             = 30000;
    constexpr size_t nFeatures         = 9000;
    const size_t unsortedRow           = GENERATE(size_t(30000), size_t(29999), size_t(12345));
    const EstimatesToCompute estimates = GENERATE(estimatesAll, estimatesMinMax, estimatesMeanVariance);
    std::vector<TestType> values;
    std::vector<size_t> colIndices, rowOffsets;
    const auto table = makeWideTable<TestType>(nRows, nFeatures, 48, 100, unsortedRow, values, colIndices, rowOffsets);

    // 16 threads must split the chunks, or both methods go by rows and the comparison shows nothing.
    REQUIRE(splitsIntoTiles(nRows, nFeatures, values.size(), 16));

    const auto fast   = computeAll<TestType, fastCSR>(table, estimates);
    const auto single = computeAll<TestType, singlePassCSR>(table, estimates);
    if (estimates == estimatesAll)
    {
        const auto fastOnline   = computeAllOnline<TestType, fastCSR>(table);
        const auto singleOnline = computeAllOnline<TestType, singlePassCSR>(table);
        for (size_t id = 0; id <= lastResultId; ++id)
        {
            for (size_t j = 0; j < nFeatures; ++j)
            {
                INFO("online result " << id << ", column " << j);
                REQUIRE(fastOnline[id][j] == singleOnline[id][j]);
            }
        }
    }

    for (ResultId id : computedIds(estimates))
    {
        for (size_t j = 0; j < nFeatures; ++j)
        {
            INFO("result " << int(id) << ", column " << j);
            REQUIRE(fast[id][j] == single[id][j]);
        }
    }
}

// A chunk with more values than a pass of the tiles copies is taken in several passes.
TEMPLATE_TEST("fastCSR tiles take a large chunk in several passes", "[unit][low_order_moments]", float, double)
{
    constexpr size_t nThreads = 16;
    const ScopedThreads threads(nThreads);
    constexpr size_t nRows     = 72000;
    constexpr size_t nFeatures = 72000;
    std::vector<TestType> values;
    std::vector<size_t> colIndices, rowOffsets;
    const auto table = makeWideTable<TestType>(nRows, nFeatures, 64, 0, nRows, values, colIndices, rowOffsets);
    REQUIRE(splitsIntoTiles(nRows, nFeatures, values.size(), nThreads));
    REQUIRE(internal::csr::rowsPerChunk<DAAL_BASE_CPU>(nRows, nFeatures, values.size()) == nRows);
    REQUIRE(values.size() > internal::csr::tilePassValues<DAAL_BASE_CPU>(1));

    const auto fast   = computeAll<TestType, fastCSR>(table, estimatesAll);
    const auto single = computeAll<TestType, singlePassCSR>(table, estimatesAll);
    for (size_t id = 0; id <= lastResultId; ++id)
    {
        // One comparison per result keeps the assertion count small on this many columns.
        INFO("result " << id);
        REQUIRE(fast[id] == single[id]);
    }
}

// oneAPI basic statistics reaches fastCSR only, so the other CSR kernels are run from here.
TEMPLATE_TEST("low order moments of a CSR table by each CSR method", "[unit][low_order_moments]", float, double)
{
    SECTION("fastCSR")
    {
        checkCsrMoments<TestType, fastCSR>();
    }
    SECTION("singlePassCSR")
    {
        checkCsrMoments<TestType, singlePassCSR>();
    }
    SECTION("sumCSR")
    {
        checkCsrMoments<TestType, sumCSR>();
    }
}
} // namespace daal::algorithms::low_order_moments
