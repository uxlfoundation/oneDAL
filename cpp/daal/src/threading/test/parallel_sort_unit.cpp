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

/// Unit tests for `daal::parallel_index_sort` and `daal::parallel_sort_by_key`: the keys must end up
/// non-decreasing, and the indices move with them.

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <random>
#include <tuple>
#include <utility>
#include <vector>

#include "oneapi/dal/test/engine/common.hpp"
#include "src/threading/threading.h"

namespace daal::test
{
enum class IndexKind
{
    identity,     // 0, 1, ..., n - 1
    shuffled,     // a permutation of 0, ..., n - 1
    sparseRowIds, // distinct row ids from a larger range, as decision forest passes them
};

template <typename FPType>
void checkIndexedSort(std::size_t n, IndexKind kind, int valueRange, unsigned seed)
{
    std::mt19937 gen(seed);
    std::vector<FPType> data(n);
    std::vector<int> index(n);

    // valueRange > 0 draws integers from [0, valueRange) to force ties.
    std::uniform_real_distribution<FPType> realDist(-1, 1);
    std::uniform_int_distribution<int> intDist(0, valueRange > 0 ? valueRange - 1 : 0);
    for (std::size_t i = 0; i < n; ++i)
    {
        data[i] = valueRange > 0 ? FPType(intDist(gen)) : realDist(gen);
    }

    for (std::size_t i = 0; i < n; ++i)
    {
        index[i] = kind == IndexKind::sparseRowIds ? int(3 * i + 7) : int(i);
    }
    if (kind != IndexKind::identity)
    {
        std::shuffle(index.begin(), index.end(), gen);
    }

    std::vector<std::pair<FPType, int> > expected(n);
    for (std::size_t i = 0; i < n; ++i)
    {
        expected[i] = { data[i], index[i] };
    }

    daal::parallel_index_sort<FPType, int>(n, data.data(), index.data());

    INFO("n = " << n << ", first unsorted position " << (std::is_sorted_until(data.begin(), data.end()) - data.begin()));
    REQUIRE(std::is_sorted(data.begin(), data.end()));

    // The sort need not be stable, so compare the pairs as multisets.
    std::vector<std::pair<FPType, int> > actual(n);
    for (std::size_t i = 0; i < n; ++i)
    {
        actual[i] = { data[i], index[i] };
    }
    std::sort(expected.begin(), expected.end());
    std::sort(actual.begin(), actual.end());
    REQUIRE(actual == expected);
}

TEMPLATE_TEST("parallel_sort keeps data and index paired", "[unit][parallel_sort]", float, double)
{
    const std::size_t n  = GENERATE(0, 1, 2, 7, 16, 1000, 4095, 4096, 30000);
    const IndexKind kind = GENERATE(IndexKind::identity, IndexKind::shuffled, IndexKind::sparseRowIds);
    const int valueRange = GENERATE(0, 1, 10);
    checkIndexedSort<TestType>(n, kind, valueRange, 777u + unsigned(n));
}

TEMPLATE_TEST("parallel_sort on already sorted and reversed data", "[unit][parallel_sort]", float, double)
{
    const std::size_t n = GENERATE(2, 100, 4096);
    const bool reversed = GENERATE(false, true);

    std::vector<TestType> data(n);
    std::vector<int> index(n);
    for (std::size_t i = 0; i < n; ++i)
    {
        data[i]  = TestType(reversed ? n - i : i);
        index[i] = int(5 * i + 1);
    }

    daal::parallel_index_sort<TestType, int>(n, data.data(), index.data());

    std::size_t firstMismatch = n;
    for (std::size_t i = 0; i < n && firstMismatch == n; ++i)
    {
        if (data[i] != TestType(reversed ? i + 1 : i) || index[i] != int(5 * (reversed ? n - 1 - i : i) + 1)) firstMismatch = i;
    }
    INFO("n = " << n << ", first mismatch at position " << firstMismatch);
    REQUIRE(firstMismatch == n);
}

// Mirrors decision forest training, which sorts feature lanes by draw rank.
TEST("parallel_index_sort keeps uint32 keys and indices paired", "[unit][parallel_sort]")
{
    const std::size_t n = GENERATE(0, 1, 2, 7, 1000, 4096, 30000);
    std::mt19937 gen(911u + unsigned(n));
    std::uniform_int_distribution<std::uint32_t> keyDist(0, 50);
    std::vector<std::uint32_t> keys(n);
    std::vector<std::uint32_t> index(n);
    std::vector<std::pair<std::uint32_t, std::uint32_t> > expected(n);
    for (std::size_t i = 0; i < n; ++i)
    {
        keys[i]     = keyDist(gen);
        index[i]    = std::uint32_t(i);
        expected[i] = { keys[i], index[i] };
    }

    daal::parallel_index_sort<std::uint32_t, std::uint32_t>(n, keys.data(), index.data());

    REQUIRE(std::is_sorted(keys.begin(), keys.end()));
    std::vector<std::pair<std::uint32_t, std::uint32_t> > actual(n);
    for (std::size_t i = 0; i < n; ++i)
    {
        actual[i] = { keys[i], index[i] };
    }
    std::sort(expected.begin(), expected.end());
    std::sort(actual.begin(), actual.end());
    REQUIRE(actual == expected);
}

// Mirrors the CSR to CSC conversion in implicit ALS: column indices are the keys.
template <typename FPType>
void checkTwoIndexSort(std::size_t n, std::size_t nCols, unsigned seed)
{
    std::mt19937 gen(seed);
    std::uniform_int_distribution<std::size_t> colDist(0, nCols - 1);
    std::uniform_real_distribution<FPType> valDist(-1, 1);
    std::vector<std::size_t> cols(n), rows(n);
    std::vector<FPType> values(n);
    for (std::size_t i = 0; i < n; ++i)
    {
        cols[i]   = colDist(gen);
        values[i] = valDist(gen);
        rows[i]   = i;
    }

    std::vector<std::tuple<std::size_t, FPType, std::size_t> > expected(n), actual(n);
    for (std::size_t i = 0; i < n; ++i)
    {
        expected[i] = { cols[i], values[i], rows[i] };
    }

    daal::parallel_index_sort<std::size_t, FPType, std::size_t>(n, cols.data(), values.data(), rows.data());

    INFO("n = " << n << ", first unsorted position " << (std::is_sorted_until(cols.begin(), cols.end()) - cols.begin()));
    REQUIRE(std::is_sorted(cols.begin(), cols.end()));
    for (std::size_t i = 0; i < n; ++i)
    {
        actual[i] = { cols[i], values[i], rows[i] };
    }
    std::sort(expected.begin(), expected.end());
    std::sort(actual.begin(), actual.end());
    REQUIRE(actual == expected);
}

TEMPLATE_TEST("parallel_index_sort keeps data and two index arrays together", "[unit][parallel_sort]", float, double)
{
    const std::size_t n     = GENERATE(0, 1, 2, 7, 100, 4095, 4096, 30000);
    const std::size_t nCols = n < 30000 ? GENERATE(1, 10, 1000) : GENERATE(1, 10);
    checkTwoIndexSort<TestType>(n, nCols, 777u + unsigned(n));
}

TEMPLATE_TEST("parallel_sort_by_key orders IdxValType with int index by key", "[unit][parallel_sort]", float, double)
{
    const std::size_t n  = GENERATE(0, 1, 2, 7, 100, 4095, 4096, 30000);
    const int valueRange = GENERATE(0, 1, 10);

    std::mt19937 gen(777u + unsigned(n));
    std::uniform_real_distribution<TestType> realDist(-1, 1);
    std::uniform_int_distribution<int> intDist(0, valueRange > 0 ? valueRange - 1 : 0);
    std::vector<daal::IdxValType<TestType, int> > a(n);
    std::vector<std::pair<TestType, int> > expected(n), actual(n);
    for (std::size_t i = 0; i < n; ++i)
    {
        a[i].key    = valueRange > 0 ? TestType(intDist(gen)) : realDist(gen);
        a[i].index  = int(i);
        expected[i] = { a[i].key, a[i].index };
    }

    daal::parallel_sort_by_key(a.data(), a.data() + n);

    const auto keyLess = [](const auto & l, const auto & r) { return l.key < r.key; };
    INFO("n = " << n << ", first unsorted position " << (std::is_sorted_until(a.begin(), a.end(), keyLess) - a.begin()));
    REQUIRE(std::is_sorted(a.begin(), a.end(), keyLess));
    for (std::size_t i = 0; i < n; ++i)
    {
        actual[i] = { a[i].key, a[i].index };
    }
    // Equal keys may come in any order, so compare the pairs as multisets.
    std::sort(expected.begin(), expected.end());
    std::sort(actual.begin(), actual.end());
    REQUIRE(actual == expected);
}

// Callers such as decision forest training keep per-thread state across the sort, so a thread waiting for
// a nested sort must not pick up another task of the enclosing parallel loop.
thread_local std::int64_t activeOuterTask = -1;

TEST("parallel_sort inside a parallel loop does not run other loop tasks", "[unit][parallel_sort]")
{
    const std::int64_t nTasks = 16;
    const std::size_t n       = 20000;
    std::atomic<int> interleaved(0);

    daal::threader_for(nTasks, 1, [&](std::int64_t task) {
        activeOuterTask = task;
        std::vector<int> data(n);
        std::vector<double> keys(n);
        std::vector<int> index(n);
        for (std::size_t i = 0; i < n; ++i)
        {
            data[i]  = int(n - i);
            keys[i]  = double((i * 7919) % n);
            index[i] = int(i);
        }
        daal::parallel_sort(data.data(), data.data() + n);
        daal::parallel_index_sort<double, int>(n, keys.data(), index.data());
        if (activeOuterTask != task) ++interleaved;
        activeOuterTask = -1;
    });

    REQUIRE(interleaved.load() == 0);
}

} // namespace daal::test
