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
#include "algorithms/gradient_boosted_trees/gbt_regression_model_builder.h"
#include "algorithms/gradient_boosted_trees/gbt_regression_predict.h"
#include "data_management/data/homogen_numeric_table.h"
#include <algorithm>
#include <limits>
#include <vector>

namespace daal::algorithms::gbt::regression
{
TEMPLATE_TEST("GBT retains a nonzero bias across the tree parallel cutoff", "[unit][gbt][bias]", float, double)
{
    using namespace data_management;
    ModelBuilder builder(1, 1);
    auto tree = builder.createTree(3);
    auto root = builder.addSplitNode(tree, builder.noParent, 0, 0, 0, 1, 2);
    builder.addLeafNode(tree, root, 0, 0, 1);
    builder.addLeafNode(tree, root, 1, 0, 1);
    auto model                          = builder.getModel();
    constexpr double eps                = std::numeric_limits<double>::epsilon();
    constexpr size_t singleThreadCutoff = 256;
    for (size_t rows : { singleThreadCutoff, singleThreadCutoff + 1 })
    {
        for (double bias : { 0.0, -eps, eps, eps / 2, 2 * eps })
        {
            CAPTURE(rows, bias / eps);
            model->setPredictionBias(bias);
            std::vector<TestType> data(rows), output(rows, -7);
            prediction::Batch<TestType> batch;
            batch.input.set(prediction::model, model);
            batch.input.set(prediction::data, HomogenNumericTable<TestType>::create(data.data(), 1, rows));
            prediction::ResultPtr result(new prediction::Result());
            result->set(prediction::prediction, HomogenNumericTable<TestType>::create(output.data(), 1, rows));
            REQUIRE(batch.setResult(result).ok());
            REQUIRE(batch.compute().ok());
            CHECK(std::all_of(output.begin(), output.end(), [bias](TestType value) { return value == TestType(bias); }));
        }
    }
}

static std::vector<float> predictRows(const ModelPtr & model, std::vector<float> & input, size_t iterations)
{
    using namespace data_management;
    std::vector<float> output(input.size(), std::numeric_limits<float>::quiet_NaN());
    prediction::Batch<float> batch;
    batch.parameter().nIterations = iterations;
    batch.input.set(prediction::model, model);
    batch.input.set(prediction::data, HomogenNumericTable<float>::create(input.data(), 1, input.size()));
    prediction::ResultPtr result(new prediction::Result());
    result->set(prediction::prediction, HomogenNumericTable<float>::create(output.data(), 1, output.size()));
    REQUIRE(batch.setResult(result).ok());
    REQUIRE(batch.compute().ok());
    return output;
}

TEST("GBT regression respects iteration limits and missing directions across batch sizes", "[unit][gbt][prediction]")
{
    for (int defaultLeft : { 0, 1 })
    {
        ModelBuilder builder(1, 513);
        for (size_t i = 0; i < 513; ++i)
        {
            const auto tree = builder.createTree(3);
            const auto root = builder.addSplitNode(tree, builder.noParent, 0, 0, 0.5, defaultLeft, 2);
            builder.addLeafNode(tree, root, 0, double(i + 1), 1);
            builder.addLeafNode(tree, root, 1, -double(i + 1), 1);
        }
        auto model = builder.getModel();
        model->setPredictionBias(0.25);
        for (size_t rows : { 1, 4, 5, 31, 32, 33, 255, 256, 257 })
        {
            std::vector<float> input(rows);
            for (size_t j = 0; j < rows; ++j) input[j] = j % 3 == 0 ? std::numeric_limits<float>::quiet_NaN() : (j % 3 == 1 ? 0.5f : 1.f);
            for (size_t prefix : { 63, 64, 257, 512, 513 })
            {
                CAPTURE(defaultLeft, rows, prefix);
                const auto output = predictRows(model, input, prefix);
                const float sum   = float(prefix * (prefix + 1) / 2);
                for (size_t j = 0; j < rows; ++j)
                {
                    const bool left = j % 3 == 0 ? defaultLeft != 0 : j % 3 == 1;
                    CHECK(output[j] == 0.25f + (left ? sum : -sum));
                }
            }
        }
    }
}

TEST("GBT regression accumulates the requested trees across row and tree block boundaries", "[unit][gbt][batch]")
{
    ModelBuilder builder(1, 1025);
    for (size_t i = 0; i < 1025; ++i)
    {
        // The right leaf at each level adds a tree-specific term plus the one-based level, scaled by 1/16.
        const auto tree = builder.createTree(17);
        auto parent     = builder.noParent;
        for (size_t level = 0; level < 8; ++level)
        {
            parent = builder.addSplitNode(tree, parent, 0, 0, double(7 - level), 1, 2);
            builder.addLeafNode(tree, parent, 1, double(i % 7 + level + 1) / 16, 1);
        }
        builder.addLeafNode(tree, parent, 0, -0.5, 1);
    }
    auto model = builder.getModel();
    model->setPredictionBias(0.3125);
    for (size_t rows : { 31, 32, 33, 79, 80, 81, 127, 128, 129, 255, 256, 257, 1280 })
    {
        std::vector<float> input(rows);
        for (size_t r = 0; r < rows; ++r) input[r] = float(r % 10) - 1;
        for (size_t n : { 63, 64, 65, 1024, 1025 })
        {
            CAPTURE(rows, n);
            const auto output = predictRows(model, input, n);
            for (size_t r = 0; r < rows; ++r)
            {
                const float value = input[r];
                double expected   = 0.3125;
                for (size_t t = 0; t < n; ++t) expected += value <= 0 ? -0.5 : (double(t % 7) + 9 - value) / 16;
                CHECK(output[r] == float(expected));
            }
        }
    }
}

TEST("GBT regression preserves mixed-depth predictions across serialization", "[unit][gbt][serialization]")
{
    using namespace data_management;
    ModelBuilder builder(1, 65);
    for (size_t t = 0; t < 65; ++t)
    {
        const size_t depth = t % 2 == 0 ? 12 : 1;
        const auto tree    = builder.createTree(2 * depth + 1);
        auto parent        = builder.noParent;
        for (size_t level = 0; level < depth; ++level)
        {
            parent = builder.addSplitNode(tree, parent, 0, 0, double(depth - level), 1, 2);
            builder.addLeafNode(tree, parent, 1, double(level + 1), 1);
        }
        builder.addLeafNode(tree, parent, 0, -0.5, 1);
    }
    auto model = builder.getModel();
    model->setPredictionBias(0.3125);
    InputDataArchive archive;
    archive.setSharedPtrObj(model);
    OutputDataArchive restored(archive);
    ModelPtr loaded;
    restored.setSharedPtrObj(loaded);
    REQUIRE(loaded);

    std::vector<float> input(257);
    for (size_t i = 0; i < input.size(); ++i) input[i] = float(i % 14);
    for (const auto & m : { model, loaded })
    {
        const auto output = predictRows(m, input, 65);
        for (size_t i = 0; i < input.size(); ++i)
        {
            const float deep    = input[i] <= 1 ? -0.5f : 14.f - input[i];
            const float shallow = input[i] <= 1 ? -0.5f : 1.f;
            CHECK(output[i] == 33 * deep + 32 * shallow + 0.3125f);
        }
    }
}
} // namespace daal::algorithms::gbt::regression
