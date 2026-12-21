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
#include "src/algorithms/dbscan/dbscan_utils.h"

namespace daal::algorithms::dbscan::internal
{
TEST("DBSCAN neighborhood reports a failed allocation and stays usable", "[unit]")
{
    Neighborhood<double, DAAL_BASE_CPU> neighborhood;
    REQUIRE(neighborhood.add(7, 1.0) == 0);

    // 2^58 indices take 2^61 bytes, more than any 64-bit address space holds
    const size_t tooManyEntries = size_t(1) << 58;
    REQUIRE(neighborhood.allocateNewEntries(tooManyEntries) != 0);

    REQUIRE(neighborhood.size() == 1);
    REQUIRE(neighborhood.get(0) == 7);

    const size_t entries = 1000;
    REQUIRE(neighborhood.allocateNewEntries(entries) == 0);
    for (size_t i = 0; i < entries; ++i)
    {
        neighborhood.fastAdd(i, 1.0);
    }
    REQUIRE(neighborhood.size() == entries + 1);
    REQUIRE(neighborhood.get(0) == 7);
    REQUIRE(neighborhood.get(entries) == entries - 1);
    REQUIRE(neighborhood.weight() == double(entries + 1));
}

TEST("DBSCAN neighborhood grows by doubling, not by 64x", "[unit]")
{
    Neighborhood<double, DAAL_BASE_CPU> neighborhood;
    for (size_t i = 0; i < 65; ++i)
    {
        REQUIRE(neighborhood.add(i, 1.0) == 0);
    }
    REQUIRE(neighborhood.capacity() == 128);
    for (size_t i = 0; i < 65; ++i)
    {
        REQUIRE(neighborhood.get(i) == i);
    }
}

TEST("DBSCAN neighborhood reserves a batch of entries in one step", "[unit]")
{
    Neighborhood<double, DAAL_BASE_CPU> neighborhood;
    REQUIRE(neighborhood.allocateNewEntries(1000) == 0);
    REQUIRE(neighborhood.capacity() == 1000);

    for (size_t i = 0; i < 1000; ++i)
    {
        neighborhood.fastAdd(i, 1.0);
    }
    REQUIRE(neighborhood.allocateNewEntries(1) == 0);
    REQUIRE(neighborhood.capacity() == 2000);
    REQUIRE(neighborhood.get(999) == 999);
}

TEST("DBSCAN neighborhood counts without storing, then fills borrowed storage", "[unit]")
{
    Neighborhood<double, DAAL_BASE_CPU> neighborhood;
    neighborhood.countOnly();
    REQUIRE(neighborhood.allocateNewEntries(size_t(1) << 58) == 0);
    for (size_t i = 0; i < 100; ++i)
    {
        REQUIRE(neighborhood.add(i, 2.0) == 0);
    }
    REQUIRE(neighborhood.size() == 100);
    REQUIRE(neighborhood.weight() == 200.0);
    REQUIRE(neighborhood.capacity() == 0);

    size_t storage[100] = {};
    neighborhood.attach(storage, 100);
    REQUIRE(neighborhood.size() == 0);
    REQUIRE(neighborhood.allocateNewEntries(100) == 0);
    for (size_t i = 0; i < 100; ++i)
    {
        neighborhood.fastAdd(99 - i, 2.0);
    }
    REQUIRE(neighborhood.capacity() == 100);
    REQUIRE(storage[0] == 99);
    REQUIRE(neighborhood.get(99) == 0);
    REQUIRE(neighborhood.weight() == 200.0);

    // The neighborhood does not free borrowed storage; growing past it copies to its own.
    REQUIRE(neighborhood.add(500, 1.0) == 0);
    REQUIRE(neighborhood.get(100) == 500);
    REQUIRE(neighborhood.get(0) == 99);
    REQUIRE(storage[0] == 99);
}
} // namespace daal::algorithms::dbscan::internal
