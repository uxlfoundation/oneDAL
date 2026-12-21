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
#include "src/algorithms/service_sort.h"

#include <cmath>
#include <limits>
#include <random>
#include <vector>

namespace daal::algorithms::internal
{
TEST("Indexed qSort", "[unit]")
{
    const size_t n = GENERATE(100, 20000000);
    std::vector<float> x(n);
    std::vector<int> idx(n);
    std::mt19937 gen(777);
    std::uniform_real_distribution<float> dist(0, 1);
    for (size_t i = 0; i < n; ++i)
    {
        x[i]   = dist(gen);
        idx[i] = int(i);
    }
    qSort<float, int, DAAL_BASE_CPU>(n, x.data(), idx.data());
    size_t bad = 0;
    for (size_t i = 1; i < n; ++i) bad += x[i - 1] > x[i];
    REQUIRE(bad == 0);
}

TEST("Indexed qSort of up to two elements", "[unit]")
{
    std::vector<float> x { 2.f, 1.f };
    std::vector<int> idx { 10, 20 };
    qSort<float, int, DAAL_BASE_CPU>(2, x.data(), idx.data());
    REQUIRE(x == std::vector<float> { 1.f, 2.f });
    REQUIRE(idx == std::vector<int> { 20, 10 });

    qSort<float, int, DAAL_BASE_CPU>(2, x.data(), idx.data());
    REQUIRE(x == std::vector<float> { 1.f, 2.f });
    REQUIRE(idx == std::vector<int> { 20, 10 });

    qSort<float, int, DAAL_BASE_CPU>(1, x.data() + 1, idx.data() + 1);
    qSort<float, int, DAAL_BASE_CPU>(0, x.data(), idx.data());
    REQUIRE(x == std::vector<float> { 1.f, 2.f });
    REQUIRE(idx == std::vector<int> { 20, 10 });
}

TEST("qSort moves NaN keys to the end", "[unit]")
{
    const float nan = std::numeric_limits<float>::quiet_NaN();
    std::vector<float> x { 3.f, nan, 1.f, nan, 2.f, 0.f };
    REQUIRE(qSort<float, DAAL_BASE_CPU>(x.size(), x.data(), true) == 4);
    REQUIRE(std::vector<float>(x.begin(), x.begin() + 4) == std::vector<float> { 0.f, 1.f, 2.f, 3.f });
    REQUIRE(std::isnan(x[4]));
    REQUIRE(std::isnan(x[5]));

    std::vector<float> allNaN { nan, nan };
    REQUIRE(qSort<float, DAAL_BASE_CPU>(allNaN.size(), allNaN.data(), true) == 0);
}

TEST("Indexed qSort moves NaN keys and their indices to the end", "[unit]")
{
    const double nan = std::numeric_limits<double>::quiet_NaN();
    std::vector<double> x { nan, 2., 1., nan, 0. };
    std::vector<int> idx { 0, 1, 2, 3, 4 };
    REQUIRE((qSort<double, int, DAAL_BASE_CPU>(x.size(), x.data(), idx.data(), true)) == 3);
    REQUIRE(std::vector<double>(x.begin(), x.begin() + 3) == std::vector<double> { 0., 1., 2. });
    REQUIRE(std::vector<int>(idx.begin(), idx.begin() + 3) == std::vector<int> { 4, 2, 1 });
    REQUIRE(((idx[3] == 0 && idx[4] == 3) || (idx[3] == 3 && idx[4] == 0)));
}
} // namespace daal::algorithms::internal
