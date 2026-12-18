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

#include "algorithms/kmeans/kmeans_batch.h"
#include "data_management/data/homogen_numeric_table.h"
#include "oneapi/dal/test/engine/common.hpp"

namespace oneapi::dal::kmeans::test {

TEMPLATE_TEST("DAAL dense Lloyd weights binary categorical features",
              "[kmeans][batch][categorical]",
              float,
              double) {
    using float_t = TestType;
    namespace dm = daal::data_management;
    namespace km = daal::algorithms::kmeans;

    const auto gamma = GENERATE(10, 4, 1, 0);
    const auto categorical = GENERATE(true, false);
    const auto iterations = GENERATE(1, 2);
    const auto exact_objective = GENERATE(true, false);
    CAPTURE(gamma, categorical, iterations, exact_objective);

    const float_t middle = GENERATE(0.0, 0.5);
    CAPTURE(middle);
    float_t values[] = { 0, 0, middle, 1, 3, 1 };
    float_t initial_centers[] = { 0, 0, 3, 1 };
    auto data =
        dm::HomogenNumericTable<float_t>::create(dm::DictionaryIface::notEqual, values, 2, 3);
    auto centers = dm::HomogenNumericTable<float_t>::create(dm::DictionaryIface::notEqual,
                                                            initial_centers,
                                                            2,
                                                            2);
    if (categorical) {
        for (auto table : { data, centers }) {
            auto dictionary = table->getDictionarySharedPtr();
            (*dictionary)[1].featureType = dm::features::DAAL_CATEGORICAL;
            (*dictionary)[1].categoryNumber = 2;
            REQUIRE(table->getFeatureType(0) == dm::features::DAAL_CONTINUOUS);
        }
    }

    km::Batch<float_t> algorithm(2, iterations);
    algorithm.parameter().gamma = gamma;
    algorithm.parameter().resultsToEvaluate = km::computeCentroids | km::computeAssignments;
    if (exact_objective) {
        algorithm.parameter().resultsToEvaluate |= km::computeExactObjectiveFunction;
    }
    algorithm.input.set(km::data, data);
    algorithm.input.set(km::inputCentroids, centers);
    REQUIRE(algorithm.compute().ok());
    const auto result = algorithm.getResult();

    // Larger gamma puts the middle row in the second cluster. Centroids remain means.
    const bool weighted = categorical && gamma > 3;
    const float_t expected_centers[] = { weighted ? float_t(0) : middle / 2,
                                         weighted ? float_t(0) : float_t(0.5),
                                         weighted ? (middle + 3) / 2 : float_t(3),
                                         1 };
    dm::BlockDescriptor<float_t> block;
    const auto centroid_table = result->get(km::centroids);
    REQUIRE(centroid_table->getBlockOfRows(0, 2, dm::readOnly, block).ok());
    for (std::size_t i = 0; i < 4; ++i) {
        REQUIRE(block.getBlockPtr()[i] == expected_centers[i]);
    }
    REQUIRE(centroid_table->releaseBlockOfRows(block).ok());

    dm::BlockDescriptor<int> assignments;
    const auto assignment_table = result->get(km::assignments);
    REQUIRE(assignment_table->getBlockOfRows(0, 3, dm::readOnly, assignments).ok());
    REQUIRE(assignments.getBlockPtr()[0] == 0);
    REQUIRE(assignments.getBlockPtr()[1] == (weighted ? 1 : 0));
    REQUIRE(assignments.getBlockPtr()[2] == 1);
    REQUIRE(assignment_table->releaseBlockOfRows(assignments).ok());

    if (exact_objective) {
        const float_t delta = weighted ? 3 - middle : middle + gamma;
        const float_t expected_objective =
            categorical ? delta * delta / 2 : (middle * middle + 1) / 2;
        const auto objective_table = result->get(km::objectiveFunction);
        REQUIRE(objective_table->getBlockOfRows(0, 1, dm::readOnly, block).ok());
        REQUIRE(block.getBlockPtr()[0] == expected_objective);
        REQUIRE(objective_table->releaseBlockOfRows(block).ok());
    }
}

} // namespace oneapi::dal::kmeans::test
