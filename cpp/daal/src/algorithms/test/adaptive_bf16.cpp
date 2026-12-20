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
#include "src/algorithms/service_adaptive_bf16.h"

#include <vector>

#if !defined(DAAL_REF) && defined(TARGET_X86_64)
namespace daal::internal
{
TEST("Adaptive BF16 preparation limits", "[unit]")
{
    REQUIRE(adaptiveBF16Bytes(nullptr) == 256 * 1024 * 1024);
    REQUIRE(adaptiveBF16Bytes("1") == 1048576);
    for (const char * value : { "", "0", "-1", "2MB", "18446744073709551616" }) REQUIRE(adaptiveBF16Bytes(value) == 0);
    constexpr size_t required = 32769 * 8 + 2 * sizeof(unsigned);
    AdaptiveBF16Budget budget(required);
    REQUIRE_FALSE(budget.take(SIZE_MAX, 2));
    REQUIRE_FALSE(budget.take(1, SIZE_MAX));
    REQUIRE_FALSE(AdaptiveBF16Budget(required - 1).take(1, 32769, true));
    REQUIRE(budget.take(1, 32769, true));
    REQUIRE_FALSE(budget.take(1, 1));
}

TEST("Adaptive kNN charges for packing, residual products and replicated heaps", "[unit]")
{
    REQUIRE_FALSE(useAdaptiveKnn(255, 4096, 784, 10, 2, true, false));
    REQUIRE(useAdaptiveKnn(256, 4096, 784, 10, 2, true, false));
    REQUIRE_FALSE(useAdaptiveKnn(1023, 4096, 784, 10, 8, false, false));
    REQUIRE(useAdaptiveKnn(1024, 4096, 784, 10, 8, false, false));
    REQUIRE_FALSE(useAdaptiveKnn(1024, 4096, 784, 10, 8, false, true));
    REQUIRE(useAdaptiveKnn(2048, 4096, 784, 10, 8, false, true));
    REQUIRE_FALSE(useAdaptiveKnn(2048, 4096, 784, 10, 56, true, false));
    REQUIRE(useAdaptiveKnn(7168, 4096, 784, 10, 56, true, false));
    REQUIRE_FALSE(useAdaptiveKnn(2048, 4096, 784, 129, 8, true, false));
    REQUIRE_FALSE(useAdaptiveKnn(2048, 4096, 63, 10, 8, true, false));
    REQUIRE_FALSE(useAdaptiveKnn(2048, 4096, 16385, 10, 8, true, false));
}

TEST("Adaptive BF16 scans the full input on every preparation", "[unit]")
{
    AdaptiveBF16Operand<DAAL_BASE_CPU> a;
    std::vector<float> x(32769, 1.f / 255.f);
    REQUIRE(a.prepare(x.data(), x.size()));
    REQUIRE_FALSE(a.hasResidual());
    x.back() = 1.004f;
    REQUIRE(a.prepare(x.data(), x.size()));
    REQUIRE(a.hasResidual());
    REQUIRE_FALSE(a.needsSplit(x.data(), x.size()));
    REQUIRE_FALSE(a.prepare(x.data(), x.size(), false));
    REQUIRE(a.needsSplit(x.data() + x.size() - 1, 1));
    x.back() = 1.f;
    REQUIRE(a.prepare(x.data(), x.size()));
    REQUIRE_FALSE(a.hasResidual());
    for (float value : { std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::denorm_min(),
                         std::numeric_limits<float>::max() })
    {
        x.back() = value;
        REQUIRE_FALSE(a.prepare(x.data(), x.size()));
    }
    REQUIRE_FALSE(a.prepare(x.data(), SIZE_MAX));
}

TEST("Rounded operand retains the refinement signal without a residual", "[unit]")
{
    AdaptiveBF16Operand<DAAL_BASE_CPU> operand;
    float values[] = { 1.001f, 1.5f };
    REQUIRE(operand.prepare(values, 2, false, true));
    REQUIRE(operand.rounded());
    REQUIRE_FALSE(operand.hasResidual());
    REQUIRE(operand.prepare(values, 2));
    REQUIRE(operand.hasResidual());
    values[0] = 1.f;
    REQUIRE(operand.prepare(values, 2, false, true));
    REQUIRE_FALSE(operand.rounded());
    values[0] = std::numeric_limits<float>::infinity();
    REQUIRE_FALSE(operand.prepare(values, 2, false, true));
}

TEST("BF16 lower bounds do not discard closer points", "[unit]")
{
    if (!daal_has_amx_bf16()) return;
    constexpr size_t d = 784;
    const bool one     = GENERATE(false, true);
    std::vector<float> x(d, 1.f), y(d, 1.5038f);
    AdaptiveBF16Operand<DAAL_BASE_CPU> a, b;
    REQUIRE(a.prepare(x.data(), d));
    REQUIRE(b.prepare(y.data(), d, true, one));
    float dot = 0;
    a.multiply(b, 0, 0, 1, 1, d, 1, 0, &dot);
    const double diff = double(x[0]) - y[0];
    const float norms = d * (1.f + y[0] * y[0]);
    if (one) REQUIRE(norms - 2 * dot > d * diff * diff);
    REQUIRE(norms * (1 - a.distanceError(b, d)) - 2 * dot <= d * diff * diff);
}

TEST("Adaptive BF16 rectangular product with offsets and accumulation", "[unit]")
{
    if (!daal_has_amx_bf16()) return;
    const bool splitA  = GENERATE(false, true);
    const bool splitB  = GENERATE(false, true);
    const float beta   = GENERATE(0.f, 1.f);
    const float alpha  = beta ? -1.f : 1.f;
    constexpr size_t m = 3, n = 5, k = 67;
    std::vector<float> x((m + 1) * k), y((n + 2) * k), c(m * n, 3.f);
    for (size_t i = 0; i < x.size(); ++i) x[i] = splitA ? 1.004f + (i % 13) * 0.01f : float(i % 199) / 255.f;
    for (size_t i = 0; i < y.size(); ++i) y[i] = splitB ? 0.731f + (i % 17) * 0.01f : float(i % 181) / 255.f;
    AdaptiveBF16Operand<DAAL_BASE_CPU> a, b;
    REQUIRE(a.prepare(x.data(), x.size()));
    REQUIRE(b.prepare(y.data(), y.size()));
    REQUIRE(a.hasResidual() == splitA);
    REQUIRE(b.hasResidual() == splitB);
    a.multiply(b, 1, 2, m, n, k, alpha, beta, c.data());
    for (size_t i = 0; i < m; ++i)
        for (size_t j = 0; j < n; ++j)
        {
            double dot = 0;
            for (size_t l = 0; l < k; ++l) dot += double(x[(i + 1) * k + l]) * y[(j + 2) * k + l];
            REQUIRE(std::abs(c[i * n + j] - (alpha * dot + beta * 3)) < 0.00004 * dot);
        }
}
} // namespace daal::internal
#endif
