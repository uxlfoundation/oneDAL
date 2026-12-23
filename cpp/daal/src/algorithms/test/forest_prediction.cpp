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
#include "oneapi/dal/test/engine/common.hpp"
#include "algorithms/decision_forest/decision_forest_classification_model_builder.h"
#include "algorithms/decision_forest/decision_forest_classification_predict.h"
#include "data_management/data/homogen_numeric_table.h"

namespace daal::algorithms::decision_forest::classification
{
namespace
{
using namespace data_management;
namespace cp = classifier::prediction;

ModelPtr makeForest(size_t count)
{
    ModelBuilder builder(2, count);
    builder.setNFeatures(1);
    for (size_t i = 0; i < count; ++i)
    {
        auto tree     = builder.createTree(3);
        auto root     = builder.addSplitNode(tree, builder.noParent, 0, 0, 0, 1, 2);
        double first  = i < 9 ? 0.5625 : 0.0;
        double left[] = { first, 1 - first }, right[] = { 0, 1 };
        builder.addLeafNodeByProba(tree, root, 0, left, 1);
        builder.addLeafNodeByProba(tree, root, 1, right, 1);
    }
    return builder.getModel();
}

template <class F, class Output>
struct Prediction
{
    F input[2];
    Output labels[2], probabilities[4];
    prediction::Batch<F> batch { 2 };

    void check(size_t rows, F value, double expected)
    {
        std::fill_n(input, 2, value);
        std::fill_n(labels, 2, Output(-7));
        std::fill_n(probabilities, 4, Output(-7));
        batch.input.set(cp::data, HomogenNumericTable<F>::create(input, 1, rows));
        batch.parameter().resultsToEvaluate = classifier::computeClassLabels | classifier::computeClassProbabilities;
        cp::ResultPtr result(new cp::Result());
        result->set(cp::prediction, HomogenNumericTable<Output>::create(labels, 1, rows));
        result->set(cp::probabilities, HomogenNumericTable<Output>::create(probabilities, 2, rows));
        REQUIRE(batch.setResult(result).ok());
        REQUIRE(batch.compute().ok());
        for (size_t i = 0; i < rows; ++i)
        {
            CHECK(labels[i] == (expected >= 0.5 ? 0 : 1));
            CHECK(std::abs(probabilities[2 * i] - expected) < 1e-6);
            CHECK(std::abs(probabilities[2 * i + 1] - (1 - expected)) < 1e-6);
        }
    }
};

TEST("Forest normalizes accepted rounded probabilities across row counts", "[unit][forest][rounded]")
{
    ModelBuilder builder(2, 1);
    builder.setNFeatures(1);
    auto tree        = builder.createTree(3);
    auto root        = builder.addSplitNode(tree, builder.noParent, 0, 0, 0, 1, 2);
    double weights[] = { 0.5, 0.499995 };
    builder.addLeafNodeByProba(tree, root, 0, weights, 1);
    builder.addLeafNodeByProba(tree, root, 1, weights, 1);
    Prediction<float, float> state;
    state.batch.input.set(cp::model, builder.getModel());
    state.batch.parameter().votingMethod = prediction::weighted;
    for (size_t rows : { 1, 2 }) state.check(rows, 1, weights[0] / (weights[0] + weights[1]));
}

TEST("Forest publishes converted outputs before compute returns", "[unit][forest][publish]")
{
    Prediction<float, double> state;
    state.batch.input.set(cp::model, makeForest(1));
    state.batch.parameter().votingMethod = prediction::weighted;
    state.check(1, 1, 0);
}

TEST("Forest reuses a weighted batch after changing the row count", "[unit][forest][reuse]")
{
    Prediction<double, double> state;
    state.batch.input.set(cp::model, makeForest(1));
    state.batch.parameter().votingMethod = prediction::weighted;
    for (size_t rows : { 2, 1 }) state.check(rows, 0, 0.5625);
}

TEST("Forest normalizes hard and soft votes across a vector boundary", "[unit][forest][vote]")
{
    for (size_t count : { 15, 16, 17 })
    {
        auto model = makeForest(count);
        for (auto vote : { prediction::weighted, prediction::unweighted })
        {
            CAPTURE(count, vote);
            Prediction<float, float> state;
            state.batch.input.set(cp::model, model);
            state.batch.parameter().votingMethod = vote;
            const double probability             = 9.0 / count * (vote == prediction::weighted ? 0.5625 : 1.0);
            state.check(1, 0, probability);
        }
    }
}

TEST("Forest walks all four SIMD groups and the final partial tile", "[unit][forest][batch]")
{
    ModelBuilder builder(2, 33);
    builder.setNFeatures(2);
    for (size_t t = 0; t < 33; ++t)
    {
        const auto tree  = builder.createTree(5);
        const auto root  = builder.addSplitNode(tree, builder.noParent, 0, 0, 0.0, 1, 3);
        const auto child = builder.addSplitNode(tree, root, 0, 1, 0.5, 1, 2);
        double a[] = { 0.75, 0.25 }, b[] = { 0.125, 0.875 }, c[] = { 0.0, 1.0 };
        builder.addLeafNodeByProba(tree, child, 0, a, 1);
        builder.addLeafNodeByProba(tree, child, 1, b, 1);
        builder.addLeafNodeByProba(tree, root, 1, c, 1);
    }
    auto model = builder.getModel();
    for (auto vote : { prediction::weighted, prediction::unweighted })
    {
        prediction::Batch<float> batch(2);
        batch.input.set(cp::model, model);
        batch.parameter().votingMethod      = vote;
        batch.parameter().resultsToEvaluate = classifier::computeClassLabels | classifier::computeClassProbabilities;
        for (size_t rows : { 127, 128, 129, 1025 })
        {
            std::vector<float> x(rows * 2), labels(rows), scores(rows * 2);
            for (size_t i = 0; i < rows; ++i)
            {
                x[2 * i]     = float(i % 3) - 1;
                x[2 * i + 1] = (i % 5) * 0.25f;
            }
            batch.input.set(cp::data, HomogenNumericTable<float>::create(x.data(), 2, rows));
            cp::ResultPtr result(new cp::Result());
            result->set(cp::prediction, HomogenNumericTable<float>::create(labels.data(), 1, rows));
            result->set(cp::probabilities, HomogenNumericTable<float>::create(scores.data(), 2, rows));
            REQUIRE(batch.setResult(result).ok());
            REQUIRE(batch.compute().ok());
            for (size_t i = 0; i < rows; ++i)
            {
                const double p        = x[2 * i] > 0 ? 0 : (x[2 * i + 1] > 0.5f ? 0.125 : 0.75);
                const double expected = vote == prediction::weighted ? p : double(p > 0.5);
                CHECK(labels[i] == (p > 0.5 ? 0 : 1));
                CHECK(std::abs(scores[2 * i] - expected) < 1e-6);
                CHECK(std::abs(scores[2 * i + 1] - (1 - expected)) < 1e-6);
            }
        }
    }
}

struct OutputTable : HomogenNumericTable<double>
{
    OutputTable(double * data, size_t columns) : HomogenNumericTable<double>(data, columns, 1) {}

    using HomogenNumericTable<double>::getBlockOfRows;
    using HomogenNumericTable<double>::releaseBlockOfRows;

    services::Status getBlockOfRows(size_t start, size_t count, ReadWriteMode mode, BlockDescriptor<float> & block) override
    {
        if (failGet) return services::ErrorIncorrectParameter;
        auto status = HomogenNumericTable<double>::getBlockOfRows(start, count, mode, block);
        if (status.ok() && mode == writeOnly) std::fill_n(block.getBlockPtr(), getNumberOfColumns(), -99.0f);
        return status;
    }

    services::Status releaseBlockOfRows(BlockDescriptor<float> & block) override
    {
        ++releases;
        auto status = HomogenNumericTable<double>::releaseBlockOfRows(block);
        if (failRelease) return services::ErrorIncorrectParameter;
        return status;
    }

    bool failGet     = false;
    bool failRelease = false;
    int releases     = 0;
};

TEST("Forest reports output errors and never publishes an unwritten label", "[unit][forest][output_error]")
{
    for (int failure : { 0, 1, 2 })
    {
        CAPTURE(failure);
        float x      = 1;
        double label = -7, probabilities[2] = { -7, -7 };
        prediction::Batch<float> batch(2);
        batch.input.set(cp::model, makeForest(1));
        batch.input.set(cp::data, HomogenNumericTable<float>::create(&x, 1, 1));
        batch.parameter().resultsToEvaluate = classifier::computeClassLabels | classifier::computeClassProbabilities;
        services::SharedPtr<OutputTable> labels(new OutputTable(&label, 1));
        services::SharedPtr<OutputTable> probs(new OutputTable(probabilities, 2));
        cp::ResultPtr result(new cp::Result());
        result->set(cp::prediction, labels);
        result->set(cp::probabilities, probs);
        REQUIRE(batch.setResult(result).ok());
        probs->failGet      = failure == 0;
        probs->failRelease  = failure == 1;
        labels->failRelease = failure == 2;
#ifdef DAAL_NOTHROW_EXCEPTIONS
        CHECK_FALSE(batch.compute().ok());
#else
        CHECK_THROWS_AS(batch.compute(), services::Exception);
#endif
        if (failure != 2) CHECK(label == -7);
        CHECK(labels->releases == (failure == 2 ? 1 : 0));
        CHECK(probs->releases == (failure == 0 ? 0 : 1));
        label = probabilities[0] = probabilities[1] = -7;
        probs->failGet = probs->failRelease = labels->failRelease = false;
        REQUIRE(batch.compute().ok());
        CHECK(label == 1);
        CHECK(probabilities[0] == 0);
        CHECK(labels->releases == (failure == 2 ? 2 : 1));
        CHECK(probs->releases == (failure == 0 ? 1 : 2));
        CHECK(probabilities[1] == 1);
    }
}
} // namespace
} // namespace daal::algorithms::decision_forest::classification
