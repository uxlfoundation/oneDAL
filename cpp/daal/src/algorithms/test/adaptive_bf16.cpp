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
TEST("Euclidean FP32 kNN skips nested training for full query waves", "[unit]")
{
    REQUIRE(splitKnnTraining(8, 56, true));
    REQUIRE_FALSE(splitKnnTraining(64, 64, true));
    REQUIRE(splitKnnTraining(9, 8, true));
    REQUIRE(splitKnnTraining(49, 33, true));
    REQUIRE_FALSE(splitKnnTraining(50, 33, true));
    REQUIRE_FALSE(splitKnnTraining(64, 33, true));
    REQUIRE(splitKnnTraining(64, 33, false));
    REQUIRE_FALSE(splitKnnTraining(64, 32, false));
}

TEST("CPU GEMM parameters respect workload, cache and worker count", "[unit]")
{
    constexpr size_t l2 = 2 * 1024 * 1024;
    using Params        = AdaptiveGemmParameters;
    const auto small    = Params::select(AdaptiveWorkload::knn, 1024, 64, 8, l2);
    REQUIRE(small.queryBlock == 64);
    REQUIRE(small.trainBlock == 128);
    const auto wide = Params::select(AdaptiveWorkload::knn, 2048, 784, 8, l2);
    REQUIRE(wide.queryBlock == 128);
    REQUIRE(wide.trainBlock == 256);
    REQUIRE(wide.maxProducts == 1);
    REQUIRE(Params::select(AdaptiveWorkload::knn, 2048, 1024, 8, l2).maxProducts == 1);
    REQUIRE(Params::select(AdaptiveWorkload::knn, 2048, 1025, 8, l2).maxProducts == 2);
    REQUIRE(Params::select(AdaptiveWorkload::knn, 2048, 784, 8, l2 / 2).maxProducts == 2);
    REQUIRE(Params::select(AdaptiveWorkload::lloyd, 2048, 784, 8, l2).minColumns == 128);
    const auto streaming = Params::select(AdaptiveWorkload::knn, 2048, 16384, 8, l2);
    REQUIRE(streaming.trainBlock == 128);
    REQUIRE_FALSE(useAdaptiveKnn(2048, 129, 16384, 1, 8, false, false, streaming));
    REQUIRE(useAdaptiveKnn(2048, 512, 16384, 1, 8, false, false, streaming));
    const auto busy = Params::select(AdaptiveWorkload::knn, 1024, 784, 16, l2);
    REQUIRE(useAdaptiveKnn(1024, 4096, 784, 10, 16, false, false, busy));
    REQUIRE(useAdaptiveKnn(1024, 4096, 784, 10, 17, false, false, busy));
    const auto socket = Params::select(AdaptiveWorkload::knn, 1024, 784, 56, l2);
    REQUIRE(socket.queryBlock == 32);
    REQUIRE(useAdaptiveKnn(1024, 4096, 784, 10, 56, false, false, socket));
    REQUIRE(useAdaptiveKnn(1024, 4096, 784, 10, 64, false, false, socket));
    REQUIRE_FALSE(useAdaptiveKnn(1024, 4096, 784, 10, 65, false, false, socket));
    REQUIRE_FALSE(useAdaptiveKnn(1023, 4096, 784, 10, 56, false, false, socket));
    REQUIRE_FALSE(useAdaptiveKnn(1024, 4096, 784, 10, 56, true, true, socket));
    REQUIRE(Params::select(AdaptiveWorkload::knn, 1024, 784, 28, l2).queryBlock == 64);
    REQUIRE(Params::select(AdaptiveWorkload::knn, 1024, 784, 56, l2 / 2).queryBlock == 64);
    REQUIRE(Params::select(AdaptiveWorkload::linear, 2048, 784, 8, l2, 1024).maxProducts == 3);
    REQUIRE(Params::select(AdaptiveWorkload::linear, 2048, 784, 9, l2, 1024).maxProducts == 2);
    REQUIRE(Params::select(AdaptiveWorkload::linear, 2049, 785, 28, l2, 1025).maxProducts == 2);
    REQUIRE(Params::select(AdaptiveWorkload::linear, 2048, 1024, 16, l2, 1024).maxProducts == 3);
    REQUIRE(Params::select(AdaptiveWorkload::linear, 2048, 1024, 17, l2, 1024).maxProducts == 2);
    REQUIRE(Params::select(AdaptiveWorkload::linear, 4096, 1024, 56, l2, 2048).maxProducts == 3);
    REQUIRE(Params::select(AdaptiveWorkload::linear, 4096, 1024, 65, l2, 2048).maxProducts == 2);
    REQUIRE(Params::select(AdaptiveWorkload::linear, 2048, 784, 0, l2, 1024).maxProducts == 2);
    REQUIRE(Params::select(AdaptiveWorkload::linear, 2048, 784, SIZE_MAX, l2, 1024).maxProducts == 2);
    REQUIRE(Params::select(AdaptiveWorkload::linear, 2048, 784, 8, l2, 1023).maxProducts == 2);
    REQUIRE(Params::select(AdaptiveWorkload::linear, 2048, 784, 8, 0, 1024).maxProducts == 2);
    REQUIRE(Params::select(AdaptiveWorkload::radial, 2048, 784, 8, l2).maxProducts == 1);
    GemmHyperparameter hp;
    REQUIRE(hp.setValue(GemmHyperparameter::queryBlock, 32).ok());
    REQUIRE_FALSE(hp.setValue(GemmHyperparameter::trainBlock, 32).ok());
    REQUIRE_FALSE(hp.setValue(GemmHyperparameter::queryBlock, 16).ok());
    REQUIRE_FALSE(hp.setValue(GemmHyperparameter::queryBlock, 0).ok());
    REQUIRE_FALSE(hp.setValue(GemmHyperparameter::trainBlock, 512).ok());
    REQUIRE_FALSE(hp.setValue(GemmHyperparameter::maxProducts, 4).ok());
    Params target;
    REQUIRE_FALSE(hp.read(target).ok());
    REQUIRE(target.queryBlock == 128);
}

TEST("Adaptive BF16 preparation limits", "[unit]")
{
    REQUIRE_FALSE(AdaptiveBF16Budget(0).take(1, 1));
    REQUIRE(AdaptiveBF16Budget().take(4095, 16384));
    // A full 256 MiB payload leaves no room for the block flags.
    REQUIRE_FALSE(AdaptiveBF16Budget().take(4096, 16384));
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

TEST("Adaptive BF16 combines classification flags across lanes and tails", "[unit]")
{
    AdaptiveBF16Operand<DAAL_BASE_CPU> operand;
    std::vector<float> x(257);
    for (size_t i = 0; i < 256; ++i) x[i] = static_cast<float>(i) / 255.f;
    REQUIRE(operand.prepare(x.data(), x.size(), false));
    REQUIRE_FALSE(operand.hasResidual());

    // A negative exact BF16 value breaks the byte grid. Other lanes still need a residual.
    for (size_t i : { 0u, 1u, 15u, 16u, 127u, 128u, 255u, 256u })
    {
        const float saved = x[i];
        x[i]              = -1.f;
        REQUIRE_FALSE(operand.prepare(x.data(), x.size(), false));
        REQUIRE(operand.prepare(x.data(), x.size()));
        REQUIRE(operand.hasResidual());
        x[i] = std::numeric_limits<float>::infinity();
        REQUIRE_FALSE(operand.prepare(x.data(), x.size()));
        x[i] = saved;
    }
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
    x.front() = 1.004f;
    x.back()  = std::numeric_limits<float>::infinity();
    REQUIRE_FALSE(a.prepare(x.data(), x.size()));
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

TEST("BF16 preparation corrects the prefix scale in both directions", "[unit]")
{
    if (!daal_has_amx_bf16()) return;
    constexpr size_t k = 129;
    std::vector<float> x(k, 1.f), y(k);
    y.front() = y.back() = 1.f;
    x.back()             = 1.f / 255.f;
    AdaptiveBF16Operand<DAAL_BASE_CPU> a, b;
    REQUIRE(b.prepare(y.data(), k));
    REQUIRE(a.prepare(x.data(), k));
    REQUIRE_FALSE(a.hasResidual());
    float out = 0;
    a.multiply(b, 0, 0, 1, 1, k, 1.f, 0.f, &out);
    REQUIRE(std::abs(out - (1.0 + 1.0 / 255)) < 1.e-6);

    x.front() = 1.f / 255.f;
    x.back()  = -2.f;
    REQUIRE(a.prepare(x.data(), k));
    REQUIRE(a.hasResidual());
    a.multiply(b, 0, 0, 1, 1, k, 1.f, 0.f, &out);
    REQUIRE(std::abs(out - (1.0 / 255 - 2.0)) < 1.e-6);
}

TEST("Linear and RBF products share only identical input storage within a call", "[unit]")
{
    if (!daal_has_amx_bf16() || daal_get_float32_matmul_precision() != Float32MatmulPrecision::adaptive_bf16) return;
    using Table        = data_management::HomogenNumericTable<float>;
    constexpr size_t k = 64, m = 1024;
    std::vector<float> x(m * k, 1.f), y(x);
    auto a     = Table::create(x.data(), k, m);
    auto alias = Table::create(x.data(), k, m);
    auto copy  = Table::create(y.data(), k, m);
    REQUIRE(a);
    REQUIRE(alias);
    REQUIRE(copy);
    const auto op = GENERATE(AdaptiveWorkload::linear, AdaptiveWorkload::radial);
    auto params   = AdaptiveGemmParameters::select(op);
    AdaptiveKernelProduct<DAAL_BASE_CPU> product;
    product.prepare(*a, *alias, op, params);
    REQUIRE(product.ready);
    REQUIRE(&product.left == &product.rhs());
    product.prepare(*a, *copy, op, params);
    REQUIRE(product.ready);
    REQUIRE(&product.left != &product.rhs());

    x.front() = 2.f;
    product.prepare(*a, *alias, op, params);
    REQUIRE(product.ready);
    float out = 0;
    product.left.multiply(product.rhs(), 0, 0, 1, 1, k, 1.f, 0.f, &out);
    REQUIRE(out == 67.f);
    x.back() = 1.004f;
    product.prepare(*a, *alias, op, params);
    REQUIRE_FALSE(product.ready);
    if (op == AdaptiveWorkload::linear)
    {
        params.maxProducts = 3;
        product.prepare(*a, *alias, op, params);
        REQUIRE(product.ready);
        REQUIRE(product.rhs().hasResidual());
    }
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
