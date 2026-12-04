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
#include "src/externals/service_math.h"

#include <limits>

namespace daal::internal
{
template <typename T>
void checkClassification()
{
    using Math   = MathInst<T, DAAL_BASE_CPU>;
    using Limits = std::numeric_limits<T>;

    for (T value : { Limits::quiet_NaN(), -Limits::quiet_NaN(), Limits::signaling_NaN() })
    {
        REQUIRE(Math::sIsNaN(value));
        REQUIRE(!Math::sIsInf(value));
        REQUIRE(!Math::sIsFinite(value));
    }

    for (T value : { Limits::infinity(), -Limits::infinity() })
    {
        REQUIRE(!Math::sIsNaN(value));
        REQUIRE(Math::sIsInf(value));
        REQUIRE(!Math::sIsFinite(value));
    }

    for (T value : { T(0), -T(0), T(1), -T(1), Limits::max(), Limits::lowest(), Limits::min(), Limits::denorm_min() })
    {
        REQUIRE(!Math::sIsNaN(value));
        REQUIRE(!Math::sIsInf(value));
        REQUIRE(Math::sIsFinite(value));
    }
}

TEST("NaN, Inf and finiteness tests classify float values", "[unit]")
{
    checkClassification<float>();
}

TEST("NaN, Inf and finiteness tests classify double values", "[unit]")
{
    checkClassification<double>();
}
} // namespace daal::internal
