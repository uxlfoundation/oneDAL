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
#include <vector>
#include "src/algorithms/dtrees/dtrees_model_impl.h"
#include "algorithms/decision_forest/decision_forest_classification_model_builder.h"
#include "algorithms/decision_forest/decision_forest_classification_predict.h"
#include <type_traits>
#include "oneapi/dal/test/engine/common.hpp"
#include "algorithms/decision_forest/decision_forest_regression_predict.h"
#include "algorithms/decision_forest/decision_forest_regression_training_batch.h"
#include "algorithms/gradient_boosted_trees/gbt_classification_model_builder.h"
#include "algorithms/gradient_boosted_trees/gbt_classification_predict.h"
#include "data_management/data/homogen_numeric_table.h"

namespace daal::algorithms::decision_forest::regression
{
TEMPLATE_TEST("Regression publishes all rows when the result precision differs", "[unit][forest][publish]", float, double)
{
    using namespace data_management;
    using Output   = std::conditional_t<std::is_same_v<TestType, float>, double, float>;
    TestType x[32] = {}, y[32];
    std::fill_n(y, 32, TestType(7));
    training::Batch<TestType> fit;
    fit.input.set(training::data, HomogenNumericTable<TestType>::create(x, 1, 32));
    fit.input.set(training::dependentVariable, HomogenNumericTable<TestType>::create(y, 1, 32));
    fit.parameter().nTrees = 3;
    REQUIRE(fit.compute().ok());
    prediction::Batch<TestType> predict;
    predict.input.set(prediction::model, fit.getResult()->get(training::model));
    for (size_t n : { 2, 1, 2 })
    {
        Output values[3] = { -7, -7, -7 };
        predict.input.set(prediction::data, HomogenNumericTable<TestType>::create(x, 1, n));
        prediction::ResultPtr out(new prediction::Result());
        out->set(prediction::prediction, HomogenNumericTable<Output>::create(values, 1, n));
        REQUIRE(predict.setResult(out).ok());
        REQUIRE(predict.compute().ok());
        for (size_t i = 0; i < 3; ++i) CHECK(values[i] == (i < n ? 7 : -7));
    }
}

TEST("Regression preserves row order across packed and scalar batches", "[unit][forest][regression]")
{
    using namespace data_management;
    constexpr size_t count = 1025;
    std::vector<float> x(2 * count), y(count);
    for (size_t i = 0; i < count; ++i)
    {
        x[2 * i]     = float(i % 2);
        x[2 * i + 1] = float((i / 2) % 2);
        y[i]         = 4 * x[2 * i] - x[2 * i + 1];
    }
    training::Batch<float> fit;
    fit.input.set(training::data, HomogenNumericTable<float>::create(x.data(), 2, 256));
    fit.input.set(training::dependentVariable, HomogenNumericTable<float>::create(y.data(), 1, 256));
    fit.parameter().bootstrap       = false;
    fit.parameter().featuresPerNode = 2;
    fit.parameter().nTrees          = 16;
    REQUIRE(fit.compute().ok());

    prediction::Batch<float> predict;
    predict.input.set(prediction::model, fit.getResult()->get(training::model));
    for (size_t rows : { 127, 128, 129, 255, 256, 257, 1023, 1024, 1025, 1 })
    {
        CAPTURE(rows);
        std::vector<float> values(rows + 1, -7);
        predict.input.set(prediction::data, HomogenNumericTable<float>::create(x.data(), 2, rows));
        prediction::ResultPtr result(new prediction::Result());
        result->set(prediction::prediction, HomogenNumericTable<float>::create(values.data(), 1, rows));
        REQUIRE(predict.setResult(result).ok());
        REQUIRE(predict.compute().ok());
        CHECK(std::equal(values.begin(), values.begin() + rows, y.begin()));
        CHECK(values.back() == -7);
    }
}
} // namespace daal::algorithms::decision_forest::regression

namespace daal::algorithms::gbt::classification
{
TEMPLATE_TEST("Class labels survive grouped and interleaved tree insertion", "[unit][gbt][builder]", float, double)
{
    using namespace data_management;
    for (bool grouped : { false, true })
    {
        ModelBuilder builder(1, 2, 3);
        for (size_t i = 0; i < 6; ++i)
        {
            const size_t label = grouped ? i / 2 : i % 3;
            const size_t round = grouped ? i % 2 : i / 3;
            const auto id      = builder.createTree(1, label);
            builder.addLeafNode(id, ModelBuilder::noParent, 0, label == 1 ? round + 1 : 0, 1);
        }
        auto model = builder.getModel();
        for (size_t prefix : { 1, 2, 0 })
        {
            TestType x = 0;
            prediction::Batch<TestType> predict(3);
            predict.input.set(classifier::prediction::data, HomogenNumericTable<TestType>::create(&x, 1, 1));
            predict.input.set(classifier::prediction::model, model);
            predict.parameter().nIterations       = prefix;
            predict.parameter().resultsToEvaluate = classifier::computeClassProbabilities;
            REQUIRE(predict.compute().ok());
            auto prob = predict.getResult()->get(prediction::probabilities);
            REQUIRE(prob);
            BlockDescriptor<double> block;
            REQUIRE(prob->getBlockOfRows(0, 1, readOnly, block).ok());
            const double weight = std::exp(prefix == 1 ? 1. : 3.);
            for (size_t c = 0; c < 3; ++c) CHECK(std::abs(block.getBlockPtr()[c] - (c == 1 ? weight : 1.) / (2. + weight)) < 1.e-6);
            REQUIRE(prob->releaseBlockOfRows(block).ok());
        }
    }
}
} // namespace daal::algorithms::gbt::classification

namespace daal::algorithms::decision_forest::classification
{
TEST("Float input respects a double threshold immediately below one", "[unit][forest][threshold]")
{
    using namespace data_management;
    namespace rf = decision_forest::classification;
    namespace cp = classifier::prediction;
    for (size_t trees : { 1, 17, 33 })
    {
        rf::ModelBuilder b(2, trees);
        b.setNFeatures(2);
        double cut = std::nextafter(1., 0.);
        for (size_t i = 0; i < trees; i++)
        {
            auto t        = b.createTree(5);
            auto r        = b.addSplitNode(t, b.noParent, 0, 0, cut, 1, 2);
            double left[] = { .75, .25 }, right[] = { .25, .75 };
            b.addLeafNodeByProba(t, r, 0, left, 1);
            auto second = b.addSplitNode(t, r, 1, 1, 0., 1, 2);
            b.addLeafNodeByProba(t, second, 0, left, 1);
            b.addLeafNodeByProba(t, second, 1, right, 1);
        }
        auto model = b.getModel();
        for (auto vote : { rf::prediction::weighted, rf::prediction::unweighted })
        {
            rf::prediction::Batch<float> p(2);
            p.input.set(cp::model, model);
            p.parameter().votingMethod      = vote;
            p.parameter().resultsToEvaluate = classifier::computeClassLabels | classifier::computeClassProbabilities;
            for (size_t rows : { 1, 127, 128, 129, 257, 1 })
            {
                std::vector<float> x(2 * rows, 1), y(rows, -1), pr(rows * 2, -1);
                for (size_t j = 1; j < rows; j += 2) x[2 * j] = std::nextafter(1.f, 0.f);
                for (size_t j = 2; j < rows; j += 4) x[2 * j + 1] = 0;
                p.input.set(cp::data, HomogenNumericTable<float>::create(x.data(), 2, rows));
                cp::ResultPtr out(new cp::Result);
                out->set(cp::prediction, HomogenNumericTable<float>::create(y.data(), 1, rows));
                out->set(cp::probabilities, HomogenNumericTable<float>::create(pr.data(), 2, rows));
                REQUIRE(p.setResult(out).ok());
                REQUIRE(p.compute().ok());

                for (size_t j = 0; j < rows; j++)
                {
                    int expected = x[2 * j] > cut && x[2 * j + 1] > 0;
                    double prob  = vote == rf::prediction::weighted ? (expected ? .75 : .25) : expected;
                    CHECK(y[j] == expected);
                    CHECK(pr[2 * j + 1] == prob);
                    CHECK(pr[2 * j] == 1 - prob);
                }
            }
        }
    }
}
} // namespace daal::algorithms::decision_forest::classification

namespace daal::algorithms::dtrees::internal
{
TEST("Prediction cache retries failed allocation and does not share mutable state", "[unit][forest][gbt]")
{
    PredictionCache<int> cache;
    int builds  = 0;
    auto create = [&]() {
        ++builds;
        return std::make_unique<int>(builds);
    };
    auto fail = [&]() -> std::unique_ptr<int> {
        CHECK(cache.get(create) == nullptr);
        return nullptr;
    };
    CHECK(cache.get(fail) == nullptr);
#if defined(__cpp_exceptions) || defined(_CPPUNWIND)
    auto interrupted = []() -> std::unique_ptr<int> { throw std::bad_alloc(); };
    CHECK(cache.get(interrupted) == nullptr);
#endif
    auto first = cache.get(create);
    REQUIRE(first);
    CHECK(cache.get(create) == first);
    CHECK(builds == 1);
    auto copy = cache;
    CHECK(*copy.get(create) == 2);
    copy = cache;
    CHECK(*copy.get(create) == 3);
    CHECK(*cache.get(create) == 1);
    cache.reset();
    CHECK(*cache.get(create) == 4);
}
} // namespace daal::algorithms::dtrees::internal

namespace daal::algorithms::gbt::classification
{
TEST("A multiclass builder rejects conflicting tree orders", "[unit][gbt][order]")
{
    struct Builder : ModelBuilder
    {
        using ModelBuilder::ModelBuilder;
        using ModelBuilder::createTreeInternal;
    };
    Builder interleaved(1, 2, 3);
    interleaved.createTree(1, 0);
    ModelBuilder::TreeId id = 0;
    CHECK_FALSE(interleaved.createTreeInternal(1, 1, id).ok());
    CHECK(id == static_cast<ModelBuilder::TreeId>(-1));
    Builder legacy(1, 2, 3);
    REQUIRE(legacy.createTreeInternal(1, 0, id).ok());
#ifdef DAAL_NOTHROW_EXCEPTIONS
    CHECK(legacy.createTree(1, 1) == static_cast<ModelBuilder::TreeId>(-1));
    CHECK_FALSE(legacy.getStatus().ok());
#else
    CHECK_THROWS(legacy.createTree(1, 1));
#endif
}
} // namespace daal::algorithms::gbt::classification
