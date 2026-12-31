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

#include <cmath>
#include <limits>
#include <vector>
#include "oneapi/dal/test/engine/common.hpp"
#include "algorithms/gradient_boosted_trees/gbt_classification_model_builder.h"
#include "algorithms/gradient_boosted_trees/gbt_classification_predict.h"
#include "data_management/data/homogen_numeric_table.h"

namespace daal::algorithms::gbt::classification
{
static void checkMulticlass(size_t columns, size_t classes, size_t rounds, const std::vector<size_t> & sizes)
{
    using namespace data_management;
    namespace cp = classifier::prediction;
    ModelBuilder builder(columns, rounds, classes);
    for (size_t i = 0; i < rounds; ++i)
    {
        for (size_t c = 0; c < classes; ++c)
        {
            auto tree   = builder.createTree(17, c);
            auto parent = builder.noParent;
            for (size_t depth = 0; depth < 8; ++depth)
            {
                parent = builder.addSplitNode(tree, parent, 0, columns - 1, double(8 - depth), depth == 0, 2);
                builder.addLeafNode(tree, parent, 1, c == depth % 3 ? 1.0 / 256 : 0, 1);
            }
            builder.addLeafNode(tree, parent, 0, c == 2 ? 1.0 / 256 : 0, 1);
        }
    }
    auto model = builder.getModel();
    REQUIRE(model);
    for (size_t rows : sizes)
    {
        std::vector<float> x(rows * columns), labels(rows), scores(rows * classes);
        for (size_t i = 0; i < rows; ++i) x[(i + 1) * columns - 1] = float(i % 10);
        if (rows % 2) x[columns - 1] = x.back() = std::numeric_limits<float>::quiet_NaN();
        prediction::Batch<float> batch(classes);
        batch.input.set(cp::data, HomogenNumericTable<float>::create(x.data(), columns, rows));
        batch.input.set(cp::model, model);
        batch.parameter().resultsToEvaluate = classifier::computeClassLabels | classifier::computeClassProbabilities;
        cp::ResultPtr result(new cp::Result());
        result->set(cp::prediction, HomogenNumericTable<float>::create(labels.data(), 1, rows));
        result->set(cp::probabilities, HomogenNumericTable<float>::create(scores.data(), classes, rows));
        REQUIRE(batch.setResult(result).ok());
        REQUIRE(batch.compute().ok());
        const double weight = std::exp(rounds / 256.0);
        for (size_t i = 0; i < rows; ++i)
        {
            const size_t best =
                (rows % 2 && (i == 0 || i == rows - 1)) ? 1 : (x[(i + 1) * columns - 1] <= 1 ? 2 : (9 - size_t(x[(i + 1) * columns - 1])) % 3);
            CHECK(labels[i] == best);
            for (size_t c = 0; c < classes; ++c)
            {
                const double expected = (best == c ? weight : 1) / (weight + (classes - 1));
                CHECK(std::abs(scores[i * classes + c] - expected) < 1e-5);
            }
        }
    }
}

TEST("Multiclass GBT keeps interleaved class scores across SIMD blocks", "[unit][gbt][multiclass]")
{
    for (size_t rounds : { 21, 22 }) checkMulticlass(2, 3, rounds, { 1, 8, 15, 16, 17, 31, 32, 33, 79, 80, 81, 255, 256, 257 });
    checkMulticlass(1, 3, 345, { 1, 2, 4, 8, 15, 16, 17, 23, 24, 25, 28, 30, 31, 32, 33, 55, 56, 57, 63, 64, 65, 127, 128, 129, 257, 1025 });
}

TEST("Multiclass GBT checks the last feature at both scratch buffer limits", "[unit][gbt][multiclass]")
{
    for (size_t columns : { 32, 33 })
        for (size_t classes : { 16, 17 })
        {
            CAPTURE(columns, classes);
            checkMulticlass(columns, classes, 65, { 1, 2, 4, 8, 15, 16, 17, 23, 24, 25, 31, 32, 55, 56, 57, 63 });
        }
}
} // namespace daal::algorithms::gbt::classification
