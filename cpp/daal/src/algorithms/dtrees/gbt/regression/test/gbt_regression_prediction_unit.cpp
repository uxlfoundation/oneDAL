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

TEST("Compact GBT prediction preserves prefixes, missing routing and row boundaries", "[unit][gbt][compact]")
{
    using namespace data_management;
    ModelBuilder builder(1, 513);
    for (size_t i = 0; i < 513; ++i)
    {
        const auto tree = builder.createTree(3);
        const auto root = builder.addSplitNode(tree, builder.noParent, 0, 0, 0.5, 1, 2);
        builder.addLeafNode(tree, root, 0, double(i + 1), 1);
        builder.addLeafNode(tree, root, 1, -double(i + 1), 1);
    }
    auto model = builder.getModel();
    model->setPredictionBias(0.25);
    for (size_t rows : { 1, 4, 5, 31, 32, 33, 255, 256, 257, 1 })
    {
        for (size_t prefix : { 63, 64, 257, 512, 513 })
        {
            std::vector<float> input(rows, 1), output(rows);
            prediction::Batch<float> batch;
            batch.parameter().nIterations = prefix;
            batch.input.set(prediction::model, model);
            batch.input.set(prediction::data, HomogenNumericTable<float>::create(input.data(), 1, rows));
            prediction::ResultPtr result(new prediction::Result());
            result->set(prediction::prediction, HomogenNumericTable<float>::create(output.data(), 1, rows));
            REQUIRE(batch.setResult(result).ok());
            for (float value : { 0.5f, std::numeric_limits<float>::quiet_NaN(), 1.f })
            {
                CAPTURE(rows, prefix, value);
                for (size_t j = 0; j < rows; ++j) input[j] = j % 3 == 0 ? value : (j % 3 == 1 ? 0.25f : 1.f);
                REQUIRE(batch.compute().ok());
                const float sum = float(prefix * (prefix + 1) / 2);
                for (size_t j = 0; j < rows; ++j) CHECK(output[j] == 0.25f + (input[j] > 0.5f ? -sum : sum));
            }
        }
    }
}

TEST("GBT batch preserves tree order at SIMD and partition boundaries", "[unit][gbt][batch]")
{
    using namespace data_management;
    ModelBuilder builder(1, 1025);
    for (size_t i = 0; i < 1025; ++i)
    {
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
        std::vector<float> input(rows), output(rows);
        for (size_t r = 0; r < rows; ++r) input[r] = float(r % 10) - 1;
        prediction::Batch<float> batch;
        batch.input.set(prediction::model, model);
        batch.input.set(prediction::data, HomogenNumericTable<float>::create(input.data(), 1, rows));
        prediction::ResultPtr result(new prediction::Result());
        result->set(prediction::prediction, HomogenNumericTable<float>::create(output.data(), 1, rows));
        REQUIRE(batch.setResult(result).ok());
        for (size_t n : { 63, 64, 65, 1024, 1025 })
        {
            batch.parameter().nIterations = n;
            REQUIRE(batch.compute().ok());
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

TEST("Sparse GBT stores deep chains without exponential leaf padding", "[unit][gbt][layout]")
{
    const auto archiveSize = [](size_t depth) {
        ModelBuilder builder(1, 1);
        const auto tree = builder.createTree(2 * depth + 1);
        auto parent     = builder.noParent;
        for (size_t i = 0; i < depth; ++i)
        {
            parent = builder.addSplitNode(tree, parent, 0, 0, double(depth - i), 1, 2);
            builder.addLeafNode(tree, parent, 1, double(i), 1);
        }
        builder.addLeafNode(tree, parent, 0, -1, 1);
        auto model = builder.getModel();
        data_management::InputDataArchive archive;
        archive.setSharedPtrObj(model);
        return archive.getSizeOfArchive();
    };
    CHECK(archiveSize(10) < 2 * archiveSize(6));
}

TEST("Mixed depth GBT preserves prediction across model serialization", "[unit][gbt][mixed]")
{
    using namespace data_management;
    for (bool deepFirst : { false, true })
    {
        ModelBuilder builder(1, 1025);
        for (size_t t = 0; t < 1025; ++t)
        {
            const size_t levels = ((t == 0) == deepFirst) ? 9 : 1;
            const auto tree     = builder.createTree(2 * levels + 1);
            auto parent         = builder.noParent;
            for (size_t depth = 0; depth < levels; ++depth)
            {
                parent = builder.addSplitNode(tree, parent, 0, 0, double(levels - depth), 1, 2);
                builder.addLeafNode(tree, parent, 1, double(depth + 1), 1);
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
        std::vector<float> input(257), output(257);
        for (size_t i = 0; i < input.size(); ++i) input[i] = float(i % 12);
        prediction::Batch<float> batch;
        batch.input.set(prediction::data, HomogenNumericTable<float>::create(input.data(), 1, input.size()));
        prediction::ResultPtr result(new prediction::Result());
        result->set(prediction::prediction, HomogenNumericTable<float>::create(output.data(), 1, output.size()));
        REQUIRE(batch.setResult(result).ok());
        for (const auto & m : { model, loaded })
        {
            batch.input.set(prediction::model, m);
            REQUIRE(batch.compute().ok());
            for (size_t i = 0; i < input.size(); ++i)
            {
                const double deep     = input[i] <= 1 ? -0.5 : std::max(1.0, 11.0 - input[i]);
                const double shallow  = input[i] <= 1 ? -0.5 : 1.0;
                const double expected = deepFirst ? deep + 1024 * shallow : shallow + 1024 * deep;
                CHECK(output[i] == expected + 0.3125);
            }
        }
    }
}
} // namespace daal::algorithms::gbt::regression
