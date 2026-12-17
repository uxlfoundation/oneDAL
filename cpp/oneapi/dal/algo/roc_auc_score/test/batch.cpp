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
#include <numeric>
#include <vector>

#include "oneapi/dal/algo/roc_auc_score/compute.hpp"
#include "oneapi/dal/table/homogen.hpp"

#include "oneapi/dal/test/engine/fixtures.hpp"
#include "oneapi/dal/test/engine/math.hpp"

namespace oneapi::dal::roc_auc_score::test {

namespace te = dal::test::engine;

template <typename TestType>
class roc_auc_score_batch_test : public te::float_algo_fixture<std::tuple_element_t<0, TestType>> {
public:
    using Float = std::tuple_element_t<0, TestType>;
    using Method = std::tuple_element_t<1, TestType>;

    double compute_score(const std::vector<Float>& labels, const std::vector<Float>& scores) {
        const std::int64_t row_count = labels.size();
        const table y0 = homogen_table::wrap(labels.data(), row_count, 1);
        const table y1 = homogen_table::wrap(scores.data(), row_count, 1);
        const auto desc = roc_auc_score::descriptor<Float, Method>{};
        return this->compute(desc, y0, y1).get_score();
    }

    /// Mann-Whitney rank-sum form with average ranks for ties.
    static double reference_score(const std::vector<Float>& labels,
                                  const std::vector<Float>& scores) {
        const std::size_t n = scores.size();
        std::vector<std::size_t> order(n);
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
            return scores[a] < scores[b];
        });
        double positive_rank_sum = 0.0;
        double positives = 0.0;
        for (std::size_t i = 0; i < n;) {
            std::size_t j = i;
            while (j < n && scores[order[j]] == scores[order[i]]) {
                ++j;
            }
            const double average_rank = 0.5 * double(i + 1 + j);
            for (std::size_t k = i; k < j; ++k) {
                if (labels[order[k]] != Float(0)) {
                    positive_rank_sum += average_rank;
                    positives += 1.0;
                }
            }
            i = j;
        }
        const double negatives = double(n) - positives;
        return (positive_rank_sum - 0.5 * positives * (positives + 1.0)) / (positives * negatives);
    }

    /// Scores with `distinct_count` values so tie groups span tiles and work-groups.
    static void make_data(std::int64_t row_count,
                          std::int64_t distinct_count,
                          std::vector<Float>& labels,
                          std::vector<Float>& scores) {
        labels.resize(row_count);
        scores.resize(row_count);
        for (std::int64_t i = 0; i < row_count; ++i) {
            const std::int64_t bucket = (i * 7919) % distinct_count;
            scores[i] = Float(bucket) / Float(distinct_count);
            labels[i] = Float((bucket + (i * 31) % 17) > distinct_count / 2);
        }
    }

    void check_against_reference(std::int64_t row_count, std::int64_t distinct_count) {
        std::vector<Float> labels, scores;
        make_data(row_count, distinct_count, labels, scores);
        const double expected = reference_score(labels, scores);
        const double actual = compute_score(labels, scores);
        CAPTURE(row_count, distinct_count, expected, actual);
        REQUIRE(std::abs(actual - expected) < 1e-12);
    }
};

using roc_auc_types = COMBINE_TYPES((float, double), (roc_auc_score::method::dense));

TEMPLATE_LIST_TEST_M(roc_auc_score_batch_test,
                     "roc_auc_score small example",
                     "[roc_auc_score][integration][batch]",
                     roc_auc_types) {
    SKIP_IF(this->not_float64_friendly());
    using Float = std::tuple_element_t<0, TestType>;
    const std::vector<Float> labels = { 0, 0, 1, 1 };
    const std::vector<Float> scores = { 0.1, 0.4, 0.35, 0.8 };
    REQUIRE(this->compute_score(labels, scores) == 0.75);
}

TEMPLATE_LIST_TEST_M(roc_auc_score_batch_test,
                     "roc_auc_score all scores tied",
                     "[roc_auc_score][integration][batch]",
                     roc_auc_types) {
    SKIP_IF(this->not_float64_friendly());
    using Float = std::tuple_element_t<0, TestType>;
    const std::vector<Float> labels = { 0, 1, 1, 0, 1, 0, 0 };
    const std::vector<Float> scores(labels.size(), Float(0.5));
    REQUIRE(this->compute_score(labels, scores) == 0.5);
}

TEMPLATE_LIST_TEST_M(roc_auc_score_batch_test,
                     "roc_auc_score ties positive and negative zero",
                     "[roc_auc_score][integration][batch]",
                     roc_auc_types) {
    SKIP_IF(this->not_float64_friendly());
    using Float = std::tuple_element_t<0, TestType>;
    // Positives at +0.0 and negatives at -0.0 score 1.0 instead of 0.5 if the zeros split.
    const std::int64_t row_count = GENERATE(5, 100003);
    std::vector<Float> labels(row_count), scores(row_count);
    for (std::int64_t i = 0; i < row_count; ++i) {
        labels[i] = Float(i % 2);
        scores[i] = (i % 2) ? Float(0) : -Float(0);
    }
    scores[0] = Float(-1);
    const double expected = this->reference_score(labels, scores);
    CAPTURE(row_count, expected);
    REQUIRE(std::abs(this->compute_score(labels, scores) - expected) < 1e-12);
}

TEMPLATE_LIST_TEST_M(roc_auc_score_batch_test,
                     "roc_auc_score matches rank-sum reference",
                     "[roc_auc_score][integration][batch]",
                     roc_auc_types) {
    SKIP_IF(this->not_float64_friendly());
    const std::int64_t row_count = GENERATE(2047, 2049, 100003, 3000017);
    const std::int64_t distinct_count = GENERATE(1, 3, 97, 1000003);
    this->check_against_reference(row_count, distinct_count);
}

TEMPLATE_LIST_TEST_M(roc_auc_score_batch_test,
                     "roc_auc_score rejects a single class",
                     "[roc_auc_score][integration][batch]",
                     roc_auc_types) {
    SKIP_IF(this->not_float64_friendly());
    using Float = std::tuple_element_t<0, TestType>;
    const std::vector<Float> labels = { 1, 1, 1 };
    const std::vector<Float> scores = { 0.1, 0.2, 0.3 };
    REQUIRE_THROWS_AS(this->compute_score(labels, scores), domain_error);
}

} // namespace oneapi::dal::roc_auc_score::test
