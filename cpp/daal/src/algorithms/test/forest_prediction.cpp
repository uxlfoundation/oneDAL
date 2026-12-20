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
} // namespace
} // namespace daal::algorithms::decision_forest::classification
