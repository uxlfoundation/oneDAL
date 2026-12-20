// Copyright contributors to the oneDAL project
// SPDX-License-Identifier: Apache-2.0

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
} // namespace daal::algorithms::gbt::regression
