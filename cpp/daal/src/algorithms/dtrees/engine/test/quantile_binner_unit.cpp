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
#include <cstdint>
#include <limits>
#include <random>
#include <vector>

#include "oneapi/dal/test/engine/common.hpp"
#include "data_management/data/csr_numeric_table.h"
#include "data_management/data/homogen_numeric_table.h"
#include "services/env_detect.h"
#include "services/internal/daal_kernel_defines.h"
#include "src/algorithms/dtrees/engine/quantile_binner.h"
#include "src/externals/service_rng.h"

namespace daal::algorithms::dtrees::engine::internal::test
{
using namespace daal::data_management;
using daal::internal::CpuType;

constexpr auto baseCpu = DAAL_BASE_CPU;
const double nan       = std::numeric_limits<double>::quiet_NaN();
const double inf       = std::numeric_limits<double>::infinity();

// CpuTypes both built into the library (DAAL_KERNEL_<ISA>) and supported by this CPU.
template <typename F>
void forEachCpu(const F & f)
{
    f(std::integral_constant<CpuType, DAAL_BASE_CPU>());
#if defined(TARGET_X86_64)
    const int detected = services::Environment::getInstance()->getCpuId();
    #if defined(DAAL_KERNEL_AVX2)
    if (detected >= int(daal::internal::avx2)) f(std::integral_constant<CpuType, daal::internal::avx2>());
    #endif
    #if defined(DAAL_KERNEL_AVX512)
    if (detected >= int(daal::internal::avx512)) f(std::integral_constant<CpuType, daal::internal::avx512>());
    #endif
    (void)detected;
#endif
}

/// Row-major table over data, which must outlive it.
NumericTablePtr makeTable(std::vector<double> & data, size_t nCols, const std::vector<size_t> & categorical = {})
{
    NumericTablePtr t = HomogenNumericTable<double>::create(data.data(), nCols, data.size() / nCols);
    for (size_t f : categorical) (*t->getDictionarySharedPtr())[f].featureType = features::DAAL_CATEGORICAL;
    return t;
}

size_t countBelow(const double * sorted, size_t n, double x)
{
    return size_t(std::lower_bound(sorted, sorted + n, x) - sorted);
}

template <CpuType cpu>
struct Built
{
    BinMatrix<cpu> bins;
    bool binned = false;
    services::Status status;
};

// Engines a fit can use; the sample takes its draws from a stream of the user's engine.
const int engines[] = { __DAAL_BRNG_PHILOX4X32X10, __DAAL_BRNG_MT2203, __DAAL_BRNG_MT19937, __DAAL_BRNG_MCG59 };

template <CpuType cpu>
void build(const NumericTable & x, const BinningParams & params, uint64_t seed, Built<cpu> & out, int brng = __DAAL_BRNG_PHILOX4X32X10)
{
    daal::internal::BaseRNGsInst<cpu> engine(unsigned(seed), brng);
    out.status = QuantileBinner<double, cpu>::build(x, params, engine.getState(), out.bins, out.binned);
}

/// The first n uniform draws of a fresh stream of brng.
std::vector<double> streamDraws(uint64_t seed, size_t n, int brng = __DAAL_BRNG_PHILOX4X32X10)
{
    daal::internal::BaseRNGsInst<baseCpu> engine(unsigned(seed), brng);
    daal::internal::RNGsInst<double, baseCpu> rng;
    std::vector<double> draws(n);
    REQUIRE(rng.uniform(n, draws.data(), engine.getState(), 0.0, 1.0) == 0);
    return draws;
}

template <CpuType cpu>
size_t binOf(const BinMatrix<cpu> & m, size_t row, size_t f)
{
    return m.binBytes() == 1 ? m.template row<uint8_t>(row)[f] : m.template row<uint16_t>(row)[f];
}

/// Every row's bin is the count of the feature's inner borders below its value; NaN is in the missing bin.
template <CpuType cpu>
void requireConsistent(const BinMatrix<cpu> & m, const std::vector<double> & data)
{
    const size_t p = m.nFeatures();
    for (size_t f = 0; f < p; ++f)
    {
        const double * b = m.borders(f);
        for (size_t j = 1; j < m.nBins(f); ++j) REQUIRE(b[j - 1] < b[j]);
        bool sawNaN = false;
        for (size_t r = 0; r < m.nRows(); ++r)
        {
            const double v = data[r * p + f];
            if (std::isnan(v))
            {
                sawNaN = true;
                REQUIRE(binOf(m, r, f) == m.missingBin(f));
                continue;
            }
            REQUIRE(binOf(m, r, f) == countBelow(b, m.nBins(f) - 1, v));
            if (m.exactBins(f)) REQUIRE(b[binOf(m, r, f)] == v);
        }
        REQUIRE(m.hasMissing(f) == sawNaN);
        if (m.nBins(f)) REQUIRE(b[m.nBins(f) - 1] == m.max(f));
    }
}

template <CpuType a, CpuType b>
void requireEqual(const BinMatrix<a> & x, const BinMatrix<b> & y)
{
    REQUIRE(x.nFeatures() == y.nFeatures());
    REQUIRE(x.binBytes() == y.binBytes());
    for (size_t f = 0; f < x.nFeatures(); ++f)
    {
        REQUIRE(x.nBins(f) == y.nBins(f));
        REQUIRE(x.hasMissing(f) == y.hasMissing(f));
        REQUIRE(x.exactBins(f) == y.exactBins(f));
        for (size_t j = 0; j < x.nBins(f); ++j) REQUIRE(x.borders(f)[j] == y.borders(f)[j]);
        for (size_t r = 0; r < x.nRows(); ++r) REQUIRE(binOf(x, r, f) == binOf(y, r, f));
    }
}

/// Rows the binner leaves out of its sample, by the sampler's own rule: row r's draw is the stream's r-th.
std::vector<size_t> rowsOutsideSample(uint64_t seed, size_t nRows, size_t sampleRows)
{
    const double rate               = double(sampleRows) / double(nRows);
    const std::vector<double> draws = streamDraws(seed, nRows);
    std::vector<size_t> out;
    for (size_t r = 0; r < nRows; ++r)
        if (!(draws[r] < rate)) out.push_back(r);
    return out;
}

/// Whether this RNG backend can draw uniform doubles from the engine, which sampled binning needs.
bool canSample(int brng = __DAAL_BRNG_PHILOX4X32X10)
{
    daal::internal::BaseRNGsInst<baseCpu> engine(1, brng);
    daal::internal::RNGsInst<double, baseCpu> rng;
    double v = 0;
    return engine.getState() && rng.uniform(1, &v, engine.getState(), 0.0, 1.0) == 0;
}

TEST("binRowStride keeps rows inside cache lines", "[unit]")
{
    REQUIRE(binRowStride<baseCpu>(1, 1) == 1);
    REQUIRE(binRowStride<baseCpu>(3, 1) == 4);
    REQUIRE(binRowStride<baseCpu>(28, 1) == 32);
    REQUIRE(binRowStride<baseCpu>(28, 2) == 64);
    REQUIRE(binRowStride<baseCpu>(33, 1) == 64);
    REQUIRE(binRowStride<baseCpu>(64, 1) == 64);
    REQUIRE(binRowStride<baseCpu>(65, 1) == 128);
    REQUIRE(binRowStride<baseCpu>(784, 1) == 832);
}

TEST("searchBins on every CpuType counts the borders below x", "[unit]")
{
    std::mt19937_64 gen(777);
    std::normal_distribution<double> normal;
    for (size_t nInner : { 0, 1, 15, 16, 17, 100, 255, 256, 1000 })
    {
        std::vector<double> inner(nInner);
        for (auto & v : inner) v = normal(gen);
        std::sort(inner.begin(), inner.end());
        inner.erase(std::unique(inner.begin(), inner.end()), inner.end());
        std::vector<double> x = { -inf, inf, -1e300, 1e300 };
        for (double v : inner) x.insert(x.end(), { v, std::nextafter(v, -inf), std::nextafter(v, inf) });
        for (size_t i = 0; i < 1000; ++i) x.push_back(normal(gen) * 2);
        std::vector<uint32_t> expected(x.size());
        for (size_t i = 0; i < x.size(); ++i) expected[i] = uint32_t(countBelow(inner.data(), inner.size(), x[i]));
        forEachCpu([&](auto cpu) {
            std::vector<uint32_t> bins(x.size());
            QuantileBinner<double, decltype(cpu)::value>::searchBins(inner.data(), inner.size(), x.data(), x.size(), 1, bins.data());
            REQUIRE(bins == expected);
        });
    }
}

TEST("computeBorders gives one bin per value up to maxDataBins distinct values", "[unit]")
{
    const std::vector<double> s = { 1, 1, 2, 5, 5, 5, 9 };
    BinningParams params;
    services::internal::TArray<double, baseCpu> borders;
    size_t nBins = 0;
    bool exact   = false;
    REQUIRE(QuantileBinner<double, baseCpu>::computeBorders(s.data(), s.size(), 4, s.size(), params, true, borders, nBins, exact).ok());
    REQUIRE(exact);
    REQUIRE(nBins == 4);
    REQUIRE(std::vector<double>(borders.get(), borders.get() + nBins) == std::vector<double> { 1, 2, 5, 9 });

    // One value fewer allowed: quantile borders, which are sample values.
    REQUIRE(QuantileBinner<double, baseCpu>::computeBorders(s.data(), s.size(), 3, s.size(), params, true, borders, nBins, exact).ok());
    REQUIRE(!exact);
}

TEST("computeBorders takes borders at sample ranks j / B and merges small bins", "[unit]")
{
    std::vector<double> s(1000);
    for (size_t i = 0; i < s.size(); ++i) s[i] = double(i);
    BinningParams params;
    params.minBinSize = 1;
    services::internal::TArray<double, baseCpu> borders;
    size_t nBins = 0;
    bool exact   = false;
    REQUIRE(QuantileBinner<double, baseCpu>::computeBorders(s.data(), s.size(), 10, s.size(), params, true, borders, nBins, exact).ok());
    REQUIRE(nBins == 10);
    for (size_t j = 1; j < 10; ++j) REQUIRE(borders[j - 1] == double(j * 100 - 1));
    REQUIRE(borders[9] == 999);

    // A value holding half the sample gets a single bin.
    std::vector<double> heavy(1000, 3.0);
    for (size_t i = 0; i < 500; ++i) heavy[i] = double(i) / 1000;
    std::sort(heavy.begin(), heavy.end());
    REQUIRE(QuantileBinner<double, baseCpu>::computeBorders(heavy.data(), heavy.size(), 10, heavy.size(), params, true, borders, nBins, exact).ok());
    REQUIRE(nBins == 6);
    REQUIRE(borders[nBins - 1] == 3.0);
    REQUIRE(borders[nBins - 2] < 3.0);

    // Bins estimated below minBinSize rows merge: 100 sampled rows per bin stand for 100 rows each here.
    params.minBinSize = 150;
    REQUIRE(QuantileBinner<double, baseCpu>::computeBorders(s.data(), s.size(), 10, s.size(), params, true, borders, nBins, exact).ok());
    REQUIRE(nBins == 5);
    REQUIRE(borders[0] == 199);

    // Averages: equal-width borders over the sample's range.
    params.minBinSize = 1;
    params.strategy   = decision_forest::training::averages;
    REQUIRE(QuantileBinner<double, baseCpu>::computeBorders(s.data(), s.size(), 10, s.size(), params, true, borders, nBins, exact).ok());
    REQUIRE(nBins == 10);
    for (size_t j = 1; j < 10; ++j) REQUIRE(std::abs(borders[j - 1] - 999.0 * double(j) / 10) < 1e-9);
}

struct MixedTable
{
    static constexpr size_t p = 6;
    std::vector<double> data;
    MixedTable(size_t nRows, uint64_t seed)
    {
        std::mt19937_64 gen(seed);
        std::normal_distribution<double> normal;
        std::uniform_int_distribution<int> digit(0, 9);
        const double codes[] = { 0, 1, 100 };
        data.resize(nRows * p);
        for (size_t r = 0; r < nRows; ++r)
        {
            double * row = data.data() + r * p;
            row[0]       = normal(gen);                     // continuous
            row[1]       = double(digit(gen));              // low cardinality
            row[2]       = r % 50 == 7 ? nan : normal(gen); // continuous with NaN
            row[3]       = 4.25;                            // constant
            row[4]       = codes[r % 3];                    // categorical, non-contiguous codes
            row[5]       = double(r % 256);                 // 256 values, as a pixel
        }
    }
};

TEST("an exact-mode build bins every row by its borders, the same on every CpuType", "[unit]")
{
    MixedTable t(20000, 1);
    NumericTablePtr x = makeTable(t.data, MixedTable::p, { 4 });
    BinningParams params;
    params.minBinSize = 1;
    Built<baseCpu> reference;
    build(*x, params, 777, reference);
    REQUIRE(reference.status.ok());
    REQUIRE(reference.binned);
    const auto & m = reference.bins;
    requireConsistent(m, t.data);

    REQUIRE(m.binBytes() == 1);
    REQUIRE(m.rowStride() == 8);
    REQUIRE(!m.exactBins(0));
    REQUIRE(m.nBins(0) == params.maxBins);
    REQUIRE(m.exactBins(1));
    REQUIRE(m.nBins(1) == 10);
    REQUIRE(m.hasMissing(2));
    REQUIRE(m.nBins(2) == params.maxBins - 1);
    REQUIRE(m.isConstant(3));
    REQUIRE(m.exactBins(4));
    REQUIRE(m.nBins(4) == 3);
    REQUIRE(m.borders(4)[2] == 100);
    REQUIRE(m.exactBins(5));
    REQUIRE(m.nBins(5) == 256);

    // Exact quantiles: below binSampleRows the sample is the whole column.
    std::vector<double> col(20000);
    for (size_t r = 0; r < col.size(); ++r) col[r] = t.data[r * MixedTable::p];
    std::sort(col.begin(), col.end());
    for (size_t j = 1; j < params.maxBins; ++j)
    {
        const size_t idx = (j * col.size() + params.maxBins - 1) / params.maxBins - 1;
        REQUIRE(m.borders(0)[j - 1] == col[idx]);
    }

    forEachCpu([&](auto cpu) {
        Built<decltype(cpu)::value> other;
        build(*x, params, 777, other);
        REQUIRE(other.status.ok());
        requireEqual(m, other.bins);
    });
}

TEST("the binning sample and the bins do not depend on the thread count, for every engine", "[unit]")
{
    MixedTable t(60000, 2);
    NumericTablePtr x = makeTable(t.data, MixedTable::p, { 4 });
    BinningParams params;
    params.sampleRows = 5000;
    for (int brng : engines)
    {
        if (!canSample(brng)) continue;
        const size_t saved = services::Environment::getInstance()->getNumberOfThreads();
        services::Environment::getInstance()->setNumberOfThreads(1);
        Built<baseCpu> one;
        build(*x, params, 99, one, brng);
        services::Environment::getInstance()->setNumberOfThreads(4);
        Built<baseCpu> many;
        build(*x, params, 99, many, brng);
        services::Environment::getInstance()->setNumberOfThreads(saved);
        REQUIRE(one.status.ok());
        REQUIRE(many.status.ok());
        requireConsistent(many.bins, t.data);
        requireEqual(one.bins, many.bins);
    }
}

TEST("a copy of a bin matrix holds the same bins and rows", "[unit]")
{
    MixedTable t(5000, 21);
    NumericTablePtr x = makeTable(t.data, MixedTable::p, { 4 });
    BinningParams params;
    Built<baseCpu> built;
    build(*x, params, 11, built);
    REQUIRE(built.status.ok());
    REQUIRE(built.binned);
    for (size_t blockRows : { size_t(1), size_t(7), tableBlockRows })
    {
        CAPTURE(blockRows);
        BinMatrix<baseCpu> copy;
        REQUIRE(copy.copyFrom(built.bins, blockRows).ok());
        requireEqual(built.bins, copy);
        requireConsistent(copy, t.data);
    }
}

TEST("a sample sorted in merged chunks gives exact quantiles at every thread count", "[unit]")
{
    // Above 2 * minSortChunk rows a feature is sorted in chunks whose payload shares the merge buffer.
    const size_t n = 300000;
    std::vector<double> data(2 * n);
    std::mt19937_64 gen(5);
    std::uniform_real_distribution<double> u(-1.0, 1.0);
    for (size_t r = 0; r < n; ++r)
    {
        data[2 * r]     = u(gen);
        data[2 * r + 1] = r % 97 == 0 ? nan : std::floor(u(gen) * 1000.0);
    }
    NumericTablePtr x = makeTable(data, 2);
    BinningParams params;
    params.minBinSize  = 1;
    const size_t saved = services::Environment::getInstance()->getNumberOfThreads();
    services::Environment::getInstance()->setNumberOfThreads(1);
    Built<baseCpu> one;
    build(*x, params, 3, one);
    REQUIRE(one.status.ok());
    REQUIRE(one.binned);
    requireConsistent(one.bins, data);

    // Exact quantiles of the continuous feature: the sample is the whole column.
    std::vector<double> col(n);
    for (size_t r = 0; r < n; ++r) col[r] = data[2 * r];
    std::sort(col.begin(), col.end());
    for (size_t j = 1; j < params.maxBins; ++j) REQUIRE(one.bins.borders(0)[j - 1] == col[(j * n + params.maxBins - 1) / params.maxBins - 1]);

    services::Environment::getInstance()->setNumberOfThreads(4);
    forEachCpu([&](auto cpu) {
        Built<decltype(cpu)::value> many;
        build(*x, params, 3, many);
        REQUIRE(many.status.ok());
        requireEqual(one.bins, many.bins);
    });
    services::Environment::getInstance()->setNumberOfThreads(saved);
}

TEST("binning groups hold at most one feature per thread and fit the scratch budget", "[unit]")
{
    // MNIST: 60k sample rows of doubles (16 bytes a value) on 224 threads; the budget alone would take 1118.
    REQUIRE(binGroupFeatures<baseCpu>(60000, 16, 224) == 224);
    // 4M sample rows: the budget holds 16 features.
    REQUIRE(binGroupFeatures<baseCpu>(size_t(1) << 22, 16, 224) == binSampleScratchBytes / ((size_t(1) << 22) * 16));
    REQUIRE(binGroupFeatures<baseCpu>(1000, 16, 1) == 1);
    REQUIRE(binGroupFeatures<baseCpu>(size_t(1) << 30, 16, 8) == 1); // a feature above the budget is its own group
}

TEST("a wide table bins the same whatever the feature groups", "[unit]")
{
    // 42 features in groups of 1, 4, 16 or all, set by the thread count.
    constexpr size_t copies = 7, p = MixedTable::p * copies, nRows = 3000;
    MixedTable t(nRows, 3);
    std::vector<double> wide(nRows * p);
    for (size_t r = 0; r < nRows; ++r)
        for (size_t f = 0; f < p; ++f) wide[r * p + f] = t.data[r * MixedTable::p + f % MixedTable::p];
    std::vector<size_t> categorical;
    for (size_t c = 0; c < copies; ++c) categorical.push_back(c * MixedTable::p + 4);
    NumericTablePtr x = makeTable(wide, p, categorical);
    BinningParams params;
    Built<baseCpu> all;
    build(*x, params, 5, all);
    REQUIRE(all.status.ok());
    requireConsistent(all.bins, wide);
    const size_t saved = services::Environment::getInstance()->getNumberOfThreads();
    for (size_t nThreads : { 1, 4, 16 })
    {
        CAPTURE(nThreads);
        services::Environment::getInstance()->setNumberOfThreads(nThreads);
        Built<baseCpu> grouped;
        build(*x, params, 5, grouped);
        services::Environment::getInstance()->setNumberOfThreads(saved);
        REQUIRE(grouped.status.ok());
        requireEqual(all.bins, grouped.bins);
    }
}

TEST("a table wider than a tile bins the same for any thread count, through a copying table too", "[unit]")
{
    // 150 features: three tiles of 64 u8 bins, or five of 32 u16 bins with maxBins 1000.
    constexpr size_t copies = 25, p = MixedTable::p * copies, nRows = 3000;
    MixedTable t(nRows, 4);
    std::vector<double> wide(nRows * p);
    std::vector<float> wideFloat(nRows * p);
    for (size_t r = 0; r < nRows; ++r)
        for (size_t f = 0; f < p; ++f)
        {
            wideFloat[r * p + f] = float(t.data[r * MixedTable::p + f % MixedTable::p]);
            wide[r * p + f]      = double(wideFloat[r * p + f]);
        }
    std::vector<size_t> categorical;
    for (size_t c = 0; c < copies; ++c) categorical.push_back(c * MixedTable::p + 4);
    NumericTablePtr x = makeTable(wide, p, categorical);
    // ReadRows converts a float table for double binning, so it is assigned in row blocks only.
    NumericTablePtr xFloat = HomogenNumericTable<float>::create(wideFloat.data(), p, nRows);
    for (size_t f : categorical) (*xFloat->getDictionarySharedPtr())[f].featureType = features::DAAL_CATEGORICAL;
    for (size_t maxBins : { 256, 1000 })
    {
        CAPTURE(maxBins);
        BinningParams params;
        params.maxBins = maxBins;
        Built<baseCpu> all;
        build(*x, params, 5, all);
        REQUIRE(all.status.ok());
        REQUIRE(all.bins.binBytes() == (maxBins > 256 ? 2 : 1));
        requireConsistent(all.bins, wide);
        Built<baseCpu> converted;
        build(*xFloat, params, 5, converted);
        REQUIRE(converted.status.ok());
        requireEqual(all.bins, converted.bins);
        const size_t saved = services::Environment::getInstance()->getNumberOfThreads();
        for (size_t nThreads : { 1, 4, 16 })
        {
            CAPTURE(nThreads);
            services::Environment::getInstance()->setNumberOfThreads(nThreads);
            Built<baseCpu> other;
            build(*x, params, 5, other);
            services::Environment::getInstance()->setNumberOfThreads(saved);
            REQUIRE(other.status.ok());
            requireEqual(all.bins, other.bins);
        }
    }
}

TEST("sampling advances the stream by one draw per row, and exact mode does not read it", "[unit]")
{
    std::vector<double> data(20000);
    for (size_t r = 0; r < data.size(); ++r) data[r] = double(r % 977);
    NumericTablePtr x = makeTable(data, 1);
    for (int brng : engines)
    {
        if (!canSample(brng)) continue;
        const std::vector<double> reference = streamDraws(5, data.size() + 1, brng);
        for (size_t sampleRows : { size_t(2000), data.size() })
        {
            BinningParams params;
            params.sampleRows = sampleRows;
            daal::internal::BaseRNGsInst<baseCpu> engine(5, brng);
            BinMatrix<baseCpu> bins;
            bool binned = false;
            REQUIRE(QuantileBinner<double, baseCpu>::build(*x, params, engine.getState(), bins, binned).ok());
            REQUIRE(binned);
            daal::internal::RNGsInst<double, baseCpu> rng;
            double next = 0;
            REQUIRE(rng.uniform(1, &next, engine.getState(), 0.0, 1.0) == 0);
            REQUIRE(next == reference[sampleRows < data.size() ? data.size() : 0]);
        }
    }
}

TEST("an empty binning sample rebins every feature from its full column", "[unit]")
{
    SKIP_IF(!canSample());
    constexpr size_t nRows = 40000;
    std::mt19937_64 gen(4);
    std::normal_distribution<double> normal;
    std::vector<double> data(2 * nRows);
    for (size_t r = 0; r < nRows; ++r)
    {
        data[2 * r]     = normal(gen);
        data[2 * r + 1] = double(r % 5);
    }
    NumericTablePtr x = makeTable(data, 2);
    BinningParams params;
    params.sampleRows = 0;
    Built<baseCpu> b;
    build(*x, params, 8, b);
    REQUIRE(b.status.ok());
    REQUIRE(b.bins.nBins(0) > 1);
    REQUIRE(b.bins.nBins(1) == 5);
    requireConsistent(b.bins, data);
}

TEST("a NaN outside the sample rebins a feature that uses all maxBins data bins", "[unit]")
{
    SKIP_IF(!canSample());
    constexpr size_t nRows = 40000, sampleRows = 4000;
    constexpr uint64_t seed = 5;
    std::mt19937_64 gen(3);
    std::normal_distribution<double> normal;
    std::vector<double> data(nRows);
    for (auto & v : data) v = normal(gen);
    const size_t hidden = rowsOutsideSample(seed, nRows, sampleRows)[10];
    data[hidden]        = nan;
    NumericTablePtr x   = makeTable(data, 1);
    BinningParams params;
    params.sampleRows = sampleRows;
    params.minBinSize = 1;
    Built<baseCpu> b;
    build(*x, params, seed, b);
    REQUIRE(b.status.ok());
    REQUIRE(b.bins.hasMissing(0));
    REQUIRE(b.bins.nBins(0) == params.maxBins - 1);
    requireConsistent(b.bins, data);
}

TEST("a value outside the sample's distinct set rebins a low-cardinality feature with quantile borders", "[unit]")
{
    SKIP_IF(!canSample());
    constexpr size_t nRows = 40000, sampleRows = 4000;
    constexpr uint64_t seed = 6;
    std::vector<double> data(nRows);
    for (size_t r = 0; r < nRows; ++r) data[r] = double(r % 5);
    data[rowsOutsideSample(seed, nRows, sampleRows)[3]] = 7.5;
    NumericTablePtr x                                   = makeTable(data, 1);
    BinningParams params;
    params.sampleRows = sampleRows;
    Built<baseCpu> b;
    build(*x, params, seed, b);
    REQUIRE(b.status.ok());
    REQUIRE(!b.bins.exactBins(0));
    REQUIRE(b.bins.max(0) == 7.5);
    requireConsistent(b.bins, data);
}

TEST("a category outside the sample is added from the full column", "[unit]")
{
    SKIP_IF(!canSample());
    constexpr size_t nRows = 40000, sampleRows = 4000;
    constexpr uint64_t seed = 7;
    std::vector<double> data(nRows);
    for (size_t r = 0; r < nRows; ++r) data[r] = double(r % 3);
    data[rowsOutsideSample(seed, nRows, sampleRows)[0]] = 50;
    NumericTablePtr x                                   = makeTable(data, 1, { 0 });
    BinningParams params;
    params.sampleRows = sampleRows;
    Built<baseCpu> b;
    build(*x, params, seed, b);
    REQUIRE(b.status.ok());
    REQUIRE(b.bins.exactBins(0));
    REQUIRE(b.bins.nBins(0) == 4);
    requireConsistent(b.bins, data);
}

TEST("computeBorders from runs equals computeBorders of the values they hold", "[unit]")
{
    std::mt19937_64 gen(41);
    for (size_t trial = 0; trial < 200; ++trial)
    {
        // Sorted values with repeats, as runs and expanded.
        const size_t nRuns = 1 + gen() % 40;
        std::vector<double> runValues, values;
        std::vector<size_t> runEnds;
        double v = double(gen() % 7) - 3;
        for (size_t r = 0; r < nRuns; ++r)
        {
            v += 0.25 * double(1 + gen() % 8);
            const size_t count = 1 + gen() % 12;
            runValues.push_back(v);
            values.insert(values.end(), count, v);
            runEnds.push_back(values.size());
        }
        BinningParams params;
        params.strategy       = gen() % 2 ? decision_forest::training::quantiles : decision_forest::training::averages;
        params.minBinSize     = 1 + gen() % 6;
        const size_t maxData  = 2 + gen() % 50;
        const bool allowExact = gen() % 2;
        const size_t nRows    = values.size() + gen() % 100;
        CAPTURE(trial, nRuns, maxData, allowExact, params.minBinSize);
        services::internal::TArray<double, baseCpu> a, b;
        size_t nA = 0, nB = 0;
        bool exactA = false, exactB = false;
        REQUIRE(
            QuantileBinner<double, baseCpu>::computeBorders(values.data(), values.size(), maxData, nRows, params, allowExact, a, nA, exactA).ok());
        REQUIRE(QuantileBinner<double, baseCpu>::computeBordersFromRuns(runValues.data(), runEnds.data(), nRuns, maxData, nRows, params, allowExact,
                                                                        b, nB, exactB)
                    .ok());
        REQUIRE(nA == nB);
        REQUIRE(exactA == exactB);
        for (size_t i = 0; i < nA; ++i) REQUIRE(a[i] == b[i]);
    }
}

TEST("a full-column rebin in passes bins as one pass over the column does", "[unit]")
{
    SKIP_IF(!canSample());
    constexpr size_t nRows = 40000, sampleRows = 4000, p = 2;
    constexpr uint64_t seed = 9;
    // Feature 0: categories 0, 1, 2 and two outside the sample; feature 1: NaN but for three rows outside the sample.
    std::vector<double> data(nRows * p);
    for (size_t r = 0; r < nRows; ++r)
    {
        data[r * p]     = double(r % 3);
        data[r * p + 1] = nan;
    }
    const std::vector<size_t> outside = rowsOutsideSample(seed, nRows, sampleRows);
    const size_t picks[]              = { outside[3], outside[outside.size() / 2], outside.back() };
    data[picks[0] * p]                = 50;
    data[picks[2] * p]                = 60;
    for (size_t i = 0; i < 3; ++i) data[picks[i] * p + 1] = 1.5 + double(i);
    NumericTablePtr x = makeTable(data, p, { 0 });
    BinningParams params;
    params.sampleRows = sampleRows;
    Built<baseCpu> onePass, passes;
    build(*x, params, seed, onePass);
    params.columnChunkRows = tableBlockRows; // 10 passes
    build(*x, params, seed, passes);
    REQUIRE(onePass.status.ok());
    REQUIRE(passes.status.ok());
    REQUIRE(passes.bins.nBins(0) == 5);
    REQUIRE(passes.bins.nBins(1) == 3);
    requireEqual(onePass.bins, passes.bins);
    requireConsistent(passes.bins, data);
}

TEST("a full-column rebin in passes takes quantile borders of the whole column", "[unit]")
{
    SKIP_IF(!canSample());
    constexpr size_t nRows = 40000, sampleRows = 4000;
    constexpr uint64_t seed = 11;
    // NaN in every sampled row; outside the sample, repeated values with more distinct values than maxBins, so
    // the rebin takes quantile borders, which depend on the counts the passes merge.
    std::vector<double> data(nRows, nan);
    std::vector<double> column;
    const std::vector<size_t> outside = rowsOutsideSample(seed, nRows, sampleRows);
    for (size_t i = 0; i < outside.size(); ++i)
    {
        const double v   = double((i * 7919) % 300) * (i % 3 ? 1 : 2);
        data[outside[i]] = v;
        column.push_back(v);
    }
    std::sort(column.begin(), column.end());
    NumericTablePtr x = makeTable(data, 1);
    BinningParams params;
    params.sampleRows      = sampleRows;
    params.maxBins         = 32;
    params.columnChunkRows = tableBlockRows; // 10 passes
    Built<baseCpu> b;
    build(*x, params, seed, b);
    REQUIRE(b.status.ok());
    REQUIRE(!b.bins.exactBins(0));
    // The column's own borders: one data bin fewer for the missing bin.
    services::internal::TArray<double, baseCpu> borders;
    size_t nBins = 0;
    bool exact   = true;
    REQUIRE(
        QuantileBinner<double, baseCpu>::computeBorders(column.data(), column.size(), params.maxBins - 1, nRows, params, true, borders, nBins, exact)
            .ok());
    REQUIRE(b.bins.nBins(0) == nBins);
    for (size_t j = 0; j < nBins; ++j) REQUIRE(b.bins.borders(0)[j] == borders[j]);
    requireConsistent(b.bins, data);
}

TEST("sampled borders are within the DKW rank bound of the full column", "[unit]")
{
    SKIP_IF(!canSample());
    // eps = sqrt(ln(2 / delta) / (2 m)) bounds every quantile's rank error with probability 1 - delta.
    constexpr size_t nRows = size_t(1) << 18, sampleRows = size_t(1) << 14;
    constexpr double delta = 1e-3;
    const double eps       = std::sqrt(std::log(2 / delta) / (2 * double(sampleRows)));
    std::mt19937_64 gen(11);
    std::lognormal_distribution<double> skewed;
    std::vector<double> data(nRows);
    for (auto & v : data) v = skewed(gen);
    std::vector<double> sorted = data;
    std::sort(sorted.begin(), sorted.end());
    NumericTablePtr x = makeTable(data, 1);
    BinningParams params;
    params.sampleRows = sampleRows;
    params.minBinSize = 1;
    for (int brng : engines)
    {
        if (!canSample(brng)) continue;
        for (uint64_t seed = 1; seed <= 5; ++seed)
        {
            Built<baseCpu> b;
            build(*x, params, seed, b, brng);
            REQUIRE(b.status.ok());
            const size_t B = b.bins.nBins(0);
            REQUIRE(B == params.maxBins);
            for (size_t j = 1; j < B; ++j)
            {
                const double rank = double(std::upper_bound(sorted.begin(), sorted.end(), b.bins.borders(0)[j - 1]) - sorted.begin()) / double(nRows);
                REQUIRE(std::abs(rank - double(j) / double(B)) <= eps + 1.0 / double(sampleRows));
            }
        }
    }
}

TEST("u16 indices when a feature needs more than 256 bins", "[unit]")
{
    std::vector<double> data(5000);
    for (size_t r = 0; r < data.size(); ++r) data[r] = double(r);
    NumericTablePtr x = makeTable(data, 1);
    BinningParams params;
    params.maxBins    = 1000;
    params.minBinSize = 1;
    Built<baseCpu> b;
    build(*x, params, 1, b);
    REQUIRE(b.status.ok());
    REQUIRE(b.bins.binBytes() == 2);
    REQUIRE(b.bins.nBins(0) == 1000);
    requireConsistent(b.bins, data);
}

TEST("fits that cannot be binned are reported, not binned", "[unit]")
{
    std::vector<double> data(70000);
    for (size_t r = 0; r < data.size(); ++r) data[r] = double(r);
    BinningParams params;
    Built<baseCpu> b;

    params.maxBins = maxU16Bins + 1;
    build(*makeTable(data, 1), params, 1, b);
    REQUIRE(b.status.ok());
    REQUIRE(!b.binned);

    params.maxBins = 0;
    build(*makeTable(data, 1), params, 1, b);
    REQUIRE(b.status.ok());
    REQUIRE(!b.binned);

    params.maxBins = 256;
    build(*makeTable(data, 1, { 0 }), params, 1, b);
    REQUIRE(b.status.ok());
    REQUIRE(!b.binned);
}

TEST("invalid categorical codes and CSR tables are rejected", "[unit]")
{
    BinningParams params;
    for (double bad : { 1.5, -1.0, 16777216.0 })
    {
        std::vector<double> data = { 0, 1, 2, bad };
        Built<baseCpu> b;
        build(*makeTable(data, 1, { 0 }), params, 1, b);
        REQUIRE(!b.status.ok());
    }

    double values[]        = { 1, 2 };
    size_t colIndices[]    = { 1, 1 };
    size_t rowOffsets[]    = { 1, 2, 3 };
    CSRNumericTablePtr csr = CSRNumericTable::create(values, colIndices, rowOffsets, 1, 2);
    Built<baseCpu> b;
    build(*csr, params, 1, b);
    REQUIRE(!b.status.ok());
}

} // namespace daal::algorithms::dtrees::engine::internal::test
