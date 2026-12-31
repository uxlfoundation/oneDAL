/*******************************************************************************
* Copyright 2021 Intel Corporation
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

#include <array>
#include <cmath>
#include <limits>
#include <type_traits>

#include "oneapi/dal/algo/dbscan/test/fixture.hpp"
#include "oneapi/dal/test/engine/blobs.hpp"

namespace oneapi::dal::dbscan::test {

template <typename TestType>
class dbscan_batch_test : public dbscan_test<TestType, dbscan_batch_test<TestType>> {};

using dbscan_types = COMBINE_TYPES((float, double),
                                   (dbscan::method::brute_force,
                                    dbscan::method::kd_tree,
                                    dbscan::method::ball_tree));
using dbscan_tree_types = COMBINE_TYPES((float, double),
                                        (dbscan::method::kd_tree, dbscan::method::ball_tree));

TEMPLATE_LIST_TEST_M(dbscan_batch_test,
                     "dbscan compute mode check",
                     "[dbscan][batch]",
                     dbscan_types) {
    SKIP_IF(this->not_float64_friendly());
    using float_t = std::tuple_element_t<0, TestType>;

    constexpr float_t data[] = { 0.0, 5.0, 0.0, 0.0, 0.0, 1.0, 1.0, 4.0,
                                 0.0, 0.0, 1.0, 0.0, 0.0, 5.0, 1.0 };
    const auto x = homogen_table::wrap(data, 3, 5);

    constexpr double epsilon = 0.01;
    constexpr std::int64_t min_observations = 1;

    result_option_id res_all = result_option_id(dal::result_option_id_base(mask_full));

    const result_option_id compute_mode = GENERATE_COPY(result_options::responses,
                                                        result_options::core_flags,
                                                        result_options::core_observations,
                                                        result_options::core_observation_indices,
                                                        res_all);

    this->mode_checks(compute_mode, x, table{}, epsilon, min_observations);
}

TEMPLATE_LIST_TEST_M(dbscan_batch_test,
                     "dbscan degenerated test",
                     "[dbscan][batch]",
                     dbscan_types) {
    SKIP_IF(this->not_float64_friendly());
    using float_t = std::tuple_element_t<0, TestType>;

    constexpr float_t data[] = { 0.0, 5.0, 0.0, 0.0, 0.0, 1.0, 1.0, 4.0,
                                 0.0, 0.0, 1.0, 0.0, 0.0, 5.0, 1.0 };
    const auto x = homogen_table::wrap(data, 3, 5);

    constexpr double epsilon = 0.01;
    constexpr std::int64_t min_observations = 1;

    constexpr float_t weights[] = { 1.0, 1.1, 1, 2 };
    const auto w = homogen_table::wrap(weights, 3, 1);

    constexpr std::int32_t responses[] = { 0, 1, 2 };
    const auto r = homogen_table::wrap(responses, 3, 1);

    this->run_checks(x, w, epsilon, min_observations, r);
}

TEMPLATE_LIST_TEST_M(dbscan_batch_test, "dbscan boundary test", "[dbscan][batch]", dbscan_types) {
    SKIP_IF(this->not_float64_friendly());
    using float_t = std::tuple_element_t<0, TestType>;

    constexpr std::int64_t min_observations = 2;
    constexpr float_t data1[] = { 0.0, 1.0 };
    constexpr std::int32_t responses1[] = { 0, 0 };
    const auto x1 = homogen_table::wrap(data1, 2, 1);
    const auto r1 = homogen_table::wrap(responses1, 2, 1);
    constexpr double epsilon1 = 2.0;
    this->run_checks(x1, table{}, epsilon1, min_observations, r1);

    constexpr float_t data2[] = { 0.0, 1.0, 1.0 };
    constexpr std::int32_t responses2[] = { 0, 0, 0 };
    const auto x2 = homogen_table::wrap(data2, 3, 1);
    const auto r2 = homogen_table::wrap(responses2, 3, 1);
    constexpr double epsilon2 = 1.0;
    this->run_checks(x2, table{}, epsilon2, min_observations, r2);

    constexpr std::int32_t responses3[] = { -1, 0, 0 };
    const auto r3 = homogen_table::wrap(responses3, 3, 1);
    constexpr double epsilon3 = 0.999;
    this->run_checks(x2, table{}, epsilon3, min_observations, r3);
}

TEMPLATE_LIST_TEST_M(dbscan_batch_test, "dbscan weight test", "[dbscan][batch]", dbscan_types) {
    SKIP_IF(this->not_float64_friendly());
    using float_t = std::tuple_element_t<0, TestType>;

    constexpr float_t data[] = { 0.0, 1.0 };
    const auto x = homogen_table::wrap(data, 2, 1);

    constexpr std::int64_t min_observations = 6;

    constexpr std::int32_t responses1[] = { -1, -1 };
    const auto r_none = homogen_table::wrap(responses1, 2, 1);

    constexpr std::int32_t responses2[] = { 0, -1 };
    const auto r_first = homogen_table::wrap(responses2, 2, 1);

    constexpr std::int32_t responses3[] = { 0, 1 };
    const auto r_both = homogen_table::wrap(responses3, 2, 1);

    constexpr float_t weights1[] = { 5, 5 };
    const auto w1 = homogen_table::wrap(weights1, 2, 1);

    constexpr float_t weights2[] = { 6, 5 };
    const auto w2 = homogen_table::wrap(weights2, 2, 1);

    constexpr float_t weights3[] = { 6, 6 };
    const auto w3 = homogen_table::wrap(weights3, 2, 1);

    constexpr double epsilon1 = 0.5;
    this->run_checks(x, table{}, epsilon1, min_observations, r_none);
    this->run_checks(x, w1, epsilon1, min_observations, r_none);
    this->run_checks(x, w2, epsilon1, min_observations, r_first);
    this->run_checks(x, w3, epsilon1, min_observations, r_both);
}

TEMPLATE_LIST_TEST_M(dbscan_batch_test,
                     "dbscan simple core observations test #1",
                     "[dbscan][batch]",
                     dbscan_types) {
    SKIP_IF(this->not_float64_friendly());
    using float_t = std::tuple_element_t<0, TestType>;

    constexpr float_t data[] = { 0.0, 2.0, 3.0, 4.0, 6.0, 8.0, 2.0, 2.0 };
    const auto x = homogen_table::wrap(data, 8, 1);

    constexpr double epsilon = 1;
    constexpr std::int64_t min_observations = 1;

    constexpr std::int32_t responses[] = { 0, 1, 1, 1, 2, 3, 1, 1 };
    const auto r = homogen_table::wrap(responses, 8, 1);

    this->run_checks(x, table{}, epsilon, min_observations, r);
}

TEMPLATE_LIST_TEST_M(dbscan_batch_test,
                     "dbscan simple core observations test #2",
                     "[dbscan][batch]",
                     dbscan_types) {
    SKIP_IF(this->not_float64_friendly());
    using float_t = std::tuple_element_t<0, TestType>;

    constexpr float_t data[] = { 0.0, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0 };
    const auto x = homogen_table::wrap(data, 7, 1);

    constexpr double epsilon = 1;
    constexpr std::int64_t min_observations = 2;

    constexpr std::int32_t responses[] = { -1, 0, 0, 0, -1, -1, -1 };
    const auto r = homogen_table::wrap(responses, 7, 1);

    this->run_checks(x, table{}, epsilon, min_observations, r);
}

TEMPLATE_LIST_TEST_M(dbscan_batch_test,
                     "dbscan simple core observations test #3",
                     "[dbscan][batch]",
                     dbscan_types) {
    SKIP_IF(this->not_float64_friendly());
    using float_t = std::tuple_element_t<0, TestType>;

    constexpr float_t data[] = { 0.0, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0 };
    const auto x = homogen_table::wrap(data, 7, 1);

    constexpr double epsilon = 1;
    constexpr std::int64_t min_observations = 3;

    constexpr std::int32_t responses[] = { -1, 0, 0, 0, -1, -1, -1 };
    const auto r = homogen_table::wrap(responses, 7, 1);

    this->run_checks(x, table{}, epsilon, min_observations, r);
}

TEMPLATE_LIST_TEST_M(dbscan_batch_test,
                     "dbscan simple core observations test #4",
                     "[dbscan][batch]",
                     dbscan_types) {
    SKIP_IF(this->not_float64_friendly());
    using float_t = std::tuple_element_t<0, TestType>;

    constexpr float_t data[] = { 0.0, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0 };
    const auto x = homogen_table::wrap(data, 7, 1);

    constexpr double epsilon = 1;
    constexpr std::int64_t min_observations = 4;

    constexpr std::int32_t responses[] = { -1, -1, -1, -1, -1, -1, -1 };
    const auto r = homogen_table::wrap(responses, 7, 1);

    this->run_checks(x, table{}, epsilon, min_observations, r);
}

TEMPLATE_LIST_TEST_M(dbscan_batch_test,
                     "dbscan metrics match the definition on reference distances",
                     "[dbscan][batch]",
                     dbscan_types) {
    SKIP_IF(this->not_float64_friendly());
    using float_t = std::tuple_element_t<0, TestType>;
    using method_t = std::tuple_element_t<1, TestType>;

    struct metric_case {
        distance_metric metric;
        double degree;
    };
    const metric_case c = GENERATE(metric_case{ distance_metric::euclidean, 2.0 },
                                   metric_case{ distance_metric::manhattan, 2.0 },
                                   metric_case{ distance_metric::minkowski, 3.0 },
                                   metric_case{ distance_metric::minkowski, 0.5 },
                                   metric_case{ distance_metric::chebyshev, 2.0 },
                                   metric_case{ distance_metric::cosine, 2.0 });
    // 2 and 5 columns take the narrow and the wide GPU kernels; 20 also takes the early exit.
    // 37 makes the CPU Minkowski batch split each row into 32-value chunks and a partial one.
    const std::int64_t column_count = GENERATE(2, 5, 20, 37);
    const bool weighted = GENERATE(false, true);
    const bool mem_save_mode = GENERATE(false, true);
    CAPTURE(static_cast<int>(c.metric), c.degree, column_count, weighted, mem_save_mode);
    // The tree methods reject the metrics their bounds do not hold for.
    constexpr bool is_tree = !std::is_same_v<method_t, dbscan::method::brute_force>;
    SKIP_IF(is_tree && (c.metric == distance_metric::cosine || c.degree < 1.0));

    constexpr std::int64_t row_count = 120;
    constexpr std::int64_t min_observations = 5;
    const auto x = te::make_blobs<float_t>(40, 3, column_count, 4.0, 3.0);
    std::vector<float_t> w(row_count, 1);
    for (std::int64_t i = 0; weighted && i < row_count; i++) {
        w[i] = float_t(1 + i % 3);
    }

    const auto dist = this->reference_distances(x, column_count, c.metric, c.degree);
    const double epsilon = this->pick_epsilon(dist, row_count, 0.03);

    const auto desc =
        dbscan::descriptor<float_t, method_t>(epsilon, min_observations)
            .set_mem_save_mode(mem_save_mode)
            .set_metric(c.metric)
            .set_degree(c.degree)
            // The CPU fills the core flags only when the core indices are requested too.
            .set_result_options(result_options::responses | result_options::core_flags |
                                result_options::core_observation_indices);
    const auto result =
        te::compute(this->get_policy(),
                    desc,
                    homogen_table::wrap(x.data(), row_count, column_count),
                    weighted ? table{ homogen_table::wrap(w.data(), row_count, 1) } : table{});
    this->check_against_definition(result, dist, w, epsilon, min_observations);
}

TEMPLATE_LIST_TEST_M(dbscan_batch_test,
                     "dbscan tree methods give the brute-force result",
                     "[dbscan][batch]",
                     dbscan_tree_types) {
    SKIP_IF(this->not_float64_friendly());
    using float_t = std::tuple_element_t<0, TestType>;
    using method_t = std::tuple_element_t<1, TestType>;

    const distance_metric metric = GENERATE(distance_metric::euclidean,
                                            distance_metric::manhattan,
                                            distance_metric::minkowski,
                                            distance_metric::chebyshev);
    const std::int64_t column_count = GENERATE(2, 7, 30);
    const std::int64_t leaf_size = GENERATE(1, 30);
    const bool mem_save_mode = GENERATE(false, true);
    CAPTURE(static_cast<int>(metric), column_count, leaf_size, mem_save_mode);

    // Integer coordinates put many pairs exactly at epsilon, so a pruned neighbor would show.
    constexpr std::int64_t row_count = 400;
    std::vector<float_t> x(row_count * column_count);
    for (std::size_t k = 0; k < x.size(); k++) {
        x[k] = float_t((k * 7919 + k / column_count * 104729) % 9);
    }
    const auto x_table = homogen_table::wrap(x.data(), row_count, column_count);
    const double epsilon = metric == distance_metric::chebyshev ? 2.0 : 3.0 * column_count / 2;
    constexpr std::int64_t min_observations = 4;
    const auto options = result_options::responses | result_options::core_flags |
                         result_options::core_observation_indices;

    const auto brute_desc =
        dbscan::descriptor<float_t, dbscan::method::brute_force>(epsilon, min_observations)
            .set_mem_save_mode(true)
            .set_metric(metric)
            .set_degree(3.0)
            .set_result_options(options);
    const auto tree_desc = dbscan::descriptor<float_t, method_t>(epsilon, min_observations)
                               .set_mem_save_mode(mem_save_mode)
                               .set_metric(metric)
                               .set_degree(3.0)
                               .set_leaf_size(leaf_size)
                               .set_result_options(options);
    const auto brute = te::compute(this->get_policy(), brute_desc, x_table, table{});
    const auto tree = te::compute(this->get_policy(), tree_desc, x_table, table{});

    REQUIRE(tree.get_cluster_count() == brute.get_cluster_count());
    const auto tree_flags = row_accessor<const std::int32_t>(tree.get_core_flags()).pull();
    const auto brute_flags = row_accessor<const std::int32_t>(brute.get_core_flags()).pull();
    const auto tree_labels = row_accessor<const std::int32_t>(tree.get_responses()).pull();
    const auto brute_labels = row_accessor<const std::int32_t>(brute.get_responses()).pull();
    for (std::int64_t i = 0; i < row_count; i++) {
        CAPTURE(i);
        REQUIRE(tree_flags[i] == brute_flags[i]);
        REQUIRE(tree_labels[i] == brute_labels[i]);
    }
}

TEMPLATE_LIST_TEST_M(dbscan_batch_test,
                     "dbscan tree methods give the brute-force result where float32 rounds",
                     "[dbscan][batch]",
                     dbscan_tree_types) {
    SKIP_IF(this->not_float64_friendly());
    using float_t = std::tuple_element_t<0, TestType>;
    using method_t = std::tuple_element_t<1, TestType>;

    struct rounding_case {
        std::vector<float_t> x;
        distance_metric metric;
        double degree;
        double epsilon;
    };
    // A ball far from the query, whose distance rounds by more than epsilon; a Minkowski epsilon
    // whose power underflows; and float rows the norm expansion would put at distance 0.
    const rounding_case c = GENERATE(
        rounding_case{ { float_t(-4), float_t(-5), float_t(100000000), float_t(-100000008) },
                       distance_metric::manhattan,
                       2.0,
                       1.0 },
        rounding_case{ { 0, float_t(0.1) }, distance_metric::minkowski, 100.0, 0.01 },
        rounding_case{ { float_t(16777216), float_t(16777218) },
                       distance_metric::euclidean,
                       2.0,
                       0.5 });
    const bool mem_save_mode = GENERATE(false, true);
    CAPTURE(static_cast<int>(c.metric), mem_save_mode);

    const std::int64_t row_count = std::int64_t(c.x.size());
    const auto x_table = homogen_table::wrap(c.x.data(), row_count, 1);
    constexpr std::int64_t min_observations = 2;
    const auto options = result_options::responses | result_options::core_flags |
                         result_options::core_observation_indices;
    const auto brute_desc =
        dbscan::descriptor<float_t, dbscan::method::brute_force>(c.epsilon, min_observations)
            .set_mem_save_mode(true)
            .set_metric(c.metric)
            .set_degree(c.degree)
            .set_result_options(options);
    const auto tree_desc = dbscan::descriptor<float_t, method_t>(c.epsilon, min_observations)
                               .set_mem_save_mode(mem_save_mode)
                               .set_metric(c.metric)
                               .set_degree(c.degree)
                               .set_leaf_size(2)
                               .set_result_options(options);
    const auto brute = te::compute(this->get_policy(), brute_desc, x_table, table{});
    const auto tree = te::compute(this->get_policy(), tree_desc, x_table, table{});

    REQUIRE(tree.get_cluster_count() == brute.get_cluster_count());
    const auto tree_flags = row_accessor<const std::int32_t>(tree.get_core_flags()).pull();
    const auto brute_flags = row_accessor<const std::int32_t>(brute.get_core_flags()).pull();
    for (std::int64_t i = 0; i < row_count; i++) {
        CAPTURE(i);
        REQUIRE(tree_flags[i] == brute_flags[i]);
    }
}

TEMPLATE_LIST_TEST_M(dbscan_batch_test,
                     "dbscan tree methods give the brute-force result on NaN data",
                     "[dbscan][batch]",
                     dbscan_tree_types) {
    SKIP_IF(this->not_float64_friendly());
    using float_t = std::tuple_element_t<0, TestType>;
    using method_t = std::tuple_element_t<1, TestType>;

    const float_t nan = std::numeric_limits<float_t>::quiet_NaN();
    std::vector<float_t> x = { 0, nan, float_t(0.5), 10, nan, float_t(10.5), 11, 1 };
    const std::int64_t row_count = std::int64_t(x.size());
    const auto x_table = homogen_table::wrap(x.data(), row_count, 1);
    const bool mem_save_mode = GENERATE(false, true);
    CAPTURE(mem_save_mode);

    constexpr double epsilon = 1.0;
    constexpr std::int64_t min_observations = 2;
    const auto options = result_options::responses | result_options::core_flags |
                         result_options::core_observation_indices;
    const auto brute_desc =
        dbscan::descriptor<float_t, dbscan::method::brute_force>(epsilon, min_observations)
            .set_mem_save_mode(true)
            .set_result_options(options);
    const auto tree_desc = dbscan::descriptor<float_t, method_t>(epsilon, min_observations)
                               .set_mem_save_mode(mem_save_mode)
                               .set_leaf_size(1)
                               .set_result_options(options);
    const auto brute = te::compute(this->get_policy(), brute_desc, x_table, table{});
    const auto tree = te::compute(this->get_policy(), tree_desc, x_table, table{});

    REQUIRE(tree.get_cluster_count() == brute.get_cluster_count());
    const auto tree_responses = row_accessor<const std::int32_t>(tree.get_responses()).pull();
    const auto brute_responses = row_accessor<const std::int32_t>(brute.get_responses()).pull();
    const auto tree_flags = row_accessor<const std::int32_t>(tree.get_core_flags()).pull();
    const auto brute_flags = row_accessor<const std::int32_t>(brute.get_core_flags()).pull();
    for (std::int64_t i = 0; i < row_count; i++) {
        CAPTURE(i);
        REQUIRE(tree_responses[i] == brute_responses[i]);
        REQUIRE(tree_flags[i] == brute_flags[i]);
    }
}

TEMPLATE_LIST_TEST_M(dbscan_batch_test,
                     "dbscan tree methods sum the weights as brute force does",
                     "[dbscan][batch]",
                     dbscan_tree_types) {
    SKIP_IF(this->not_float64_friendly());
    using float_t = std::tuple_element_t<0, TestType>;
    using method_t = std::tuple_element_t<1, TestType>;

    // One column, rows 32 down to 0, all within epsilon of each other: the tree visits them
    // in an order other than the input one, which a rounded weight sum would show.
    constexpr std::int64_t row_count = 33;
    std::vector<float_t> x(row_count);
    for (std::int64_t i = 0; i < row_count; i++) {
        x[i] = float_t(row_count - 1 - i);
    }
    const auto x_table = homogen_table::wrap(x.data(), row_count, 1);
    constexpr double epsilon = 64.0;
    constexpr std::int64_t min_observations = 1;

    // Fractional weights that reach exactly 1 only in some orders.
    std::vector<float_t> fractional(row_count, float_t(0));
    for (std::int64_t i = 0; i < 4; i++) {
        fractional[i] = float_t(0.01);
    }
    fractional[row_count - 1] = float_t(0.96);

    // Signed weights whose sum is 0 or 1 depending on whether the 1 is added before the big
    // values cancel: the big value is exact, but adding 1 to it rounds the 1 away.
    const float_t big = std::is_same_v<float_t, float> ? float_t(1e8) : float_t(1e17);
    std::vector<float_t> cancelling(row_count, float_t(0));
    cancelling[0] = float_t(1);
    cancelling[1] = big;
    cancelling[2] = -big;
    std::vector<float_t> cancelling_last(row_count, float_t(0));
    cancelling_last[row_count - 3] = float_t(1);
    cancelling_last[row_count - 2] = big;
    cancelling_last[row_count - 1] = -big;

    const auto weights = GENERATE_COPY(fractional, cancelling, cancelling_last);
    const std::int64_t leaf_size = GENERATE(1, 2, 4, 30);
    const bool mem_save_mode = GENERATE(false, true);
    CAPTURE(weights[0], weights[row_count - 1], leaf_size, mem_save_mode);
    const auto w_table = homogen_table::wrap(weights.data(), row_count, 1);

    const auto options = result_options::responses | result_options::core_flags;
    // Without memory saving, brute force sums each neighborhood in input order.
    const auto brute_desc =
        dbscan::descriptor<float_t, dbscan::method::brute_force>(epsilon, min_observations)
            .set_mem_save_mode(false)
            .set_result_options(options);
    const auto tree_desc = dbscan::descriptor<float_t, method_t>(epsilon, min_observations)
                               .set_mem_save_mode(mem_save_mode)
                               .set_leaf_size(leaf_size)
                               .set_result_options(options);
    const auto brute = te::compute(this->get_policy(), brute_desc, x_table, w_table);
    const auto tree = te::compute(this->get_policy(), tree_desc, x_table, w_table);

    REQUIRE(tree.get_cluster_count() == brute.get_cluster_count());
    const auto tree_flags = row_accessor<const std::int32_t>(tree.get_core_flags()).pull();
    const auto brute_flags = row_accessor<const std::int32_t>(brute.get_core_flags()).pull();
    const auto tree_labels = row_accessor<const std::int32_t>(tree.get_responses()).pull();
    const auto brute_labels = row_accessor<const std::int32_t>(brute.get_responses()).pull();
    for (std::int64_t i = 0; i < row_count; i++) {
        CAPTURE(i);
        REQUIRE(tree_flags[i] == brute_flags[i]);
        REQUIRE(tree_labels[i] == brute_labels[i]);
    }
}

TEMPLATE_LIST_TEST_M(dbscan_batch_test,
                     "dbscan gives a border row the first cluster that reaches it",
                     "[dbscan][batch]",
                     dbscan_types) {
    SKIP_IF(this->not_float64_friendly());
    using float_t = std::tuple_element_t<0, TestType>;

    // Row 0 is a border row of the clusters of rows 1-4 and rows 5-8, so the first of them gets it.
    constexpr float_t data[] = { 2.0, 3.0, 3.4, 3.7, 4.0, 0.0, 0.3, 0.6, 1.0 };
    constexpr std::int32_t ref_responses[] = { 0, 0, 0, 0, 0, 1, 1, 1, 1 };
    const auto x = homogen_table::wrap(data, 9, 1);
    const auto r = homogen_table::wrap(ref_responses, 9, 1);
    const bool mem_save_mode = GENERATE(false, true);
    CAPTURE(mem_save_mode);
    const auto desc = this->get_descriptor(1.0, 4).set_mem_save_mode(mem_save_mode);
    const auto result = te::compute(this->get_policy(), desc, x, table{});
    REQUIRE(result.get_cluster_count() == 2);
    this->check_responses_against_ref(result.get_responses(), r);
}

TEMPLATE_LIST_TEST_M(dbscan_batch_test,
                     "dbscan memory modes give the same result",
                     "[dbscan][batch]",
                     dbscan_types) {
    SKIP_IF(this->not_float64_friendly());
    using float_t = std::tuple_element_t<0, TestType>;
    using method_t = std::tuple_element_t<1, TestType>;

    // Overlapping blobs, shuffled so the clusters interleave in row order and share border rows.
    // Multiples of 1/8 keep the brute-force distances exact in both modes, many of them at epsilon.
    constexpr std::int64_t row_count = 6000;
    constexpr std::int64_t column_count = 3;
    const auto blobs = te::make_blobs<float_t>(row_count / 6, 6, column_count, 2.0, 3.0);
    std::vector<float_t> x(blobs.size());
    for (std::int64_t i = 0; i < row_count; i++) {
        const std::int64_t from = (i * 7919) % row_count;
        for (std::int64_t k = 0; k < column_count; k++) {
            x[i * column_count + k] = std::round(blobs[from * column_count + k] * 8) / 8;
        }
    }
    std::vector<float_t> w(row_count);
    for (std::int64_t i = 0; i < row_count; i++) {
        w[i] = float_t(0.25 + 0.5 * (i % 3));
    }
    const auto x_table = homogen_table::wrap(x.data(), row_count, column_count);
    const auto w_table = homogen_table::wrap(w.data(), row_count, 1);
    const bool weighted = GENERATE(false, true);
    CAPTURE(weighted);
    const table weights = weighted ? table{ w_table } : table{};

    const auto options = result_options::responses | result_options::core_flags |
                         result_options::core_observation_indices;
    auto desc = dbscan::descriptor<float_t, method_t>(0.5, 16).set_result_options(options);
    const auto stored =
        te::compute(this->get_policy(), desc.set_mem_save_mode(false), x_table, weights);
    const auto saved =
        te::compute(this->get_policy(), desc.set_mem_save_mode(true), x_table, weights);

    REQUIRE(stored.get_cluster_count() > 1);
    REQUIRE(saved.get_cluster_count() == stored.get_cluster_count());
    const auto stored_flags = row_accessor<const std::int32_t>(stored.get_core_flags()).pull();
    const auto saved_flags = row_accessor<const std::int32_t>(saved.get_core_flags()).pull();
    const auto stored_labels = row_accessor<const std::int32_t>(stored.get_responses()).pull();
    const auto saved_labels = row_accessor<const std::int32_t>(saved.get_responses()).pull();
    std::int64_t noise_count = 0;
    std::int64_t border_count = 0;
    for (std::int64_t i = 0; i < row_count; i++) {
        CAPTURE(i);
        REQUIRE(saved_flags[i] == stored_flags[i]);
        REQUIRE(saved_labels[i] == stored_labels[i]);
        noise_count += stored_labels[i] < 0;
        border_count += stored_labels[i] >= 0 && !stored_flags[i];
    }
    REQUIRE(noise_count > 0);
    REQUIRE(border_count > 0);
}

TEMPLATE_LIST_TEST_M(dbscan_batch_test,
                     "dbscan cosine metric handles zero rows like scikit-learn",
                     "[dbscan][batch]",
                     dbscan_types) {
    SKIP_IF(this->not_float64_friendly());
    using float_t = std::tuple_element_t<0, TestType>;
    using method_t = std::tuple_element_t<1, TestType>;
    constexpr bool is_tree = !std::is_same_v<method_t, dbscan::method::brute_force>;
    SKIP_IF(is_tree);

    // Two zero rows, at cosine distance 1 from every other row including each other, then two
    // collinear rows. Reference: sklearn.cluster.DBSCAN(eps, min_samples=m, metric="cosine") on
    // its unchunked path, where the self-distance is forced to 0 and a zero row is its own neighbor.
    constexpr float_t narrow_data[] = { 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 2.0, 2.0 };
    const auto x_narrow = homogen_table::wrap(narrow_data, 4, 2);
    constexpr float_t wide_data[] = { 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                                      1.0, 1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0, 2.0 };
    const auto x_wide = homogen_table::wrap(wide_data, 4, 5);

    struct zero_row_case {
        double epsilon;
        std::int64_t min_observations;
        std::array<std::int32_t, 4> responses;
    };
    const zero_row_case c = GENERATE(zero_row_case{ 0.1, 1, { 0, 1, 2, 2 } },
                                     zero_row_case{ 0.1, 2, { -1, -1, 0, 0 } },
                                     zero_row_case{ 1.0, 4, { 0, 0, 0, 0 } });
    const auto r = homogen_table::wrap(c.responses.data(), 4, 1);
    // On CPU the two memory modes are separate distance code paths.
    for (const auto& x : { x_narrow, x_wide }) {
        for (bool mem_save_mode : { false, true }) {
            CAPTURE(c.epsilon, c.min_observations, x.get_column_count(), mem_save_mode);
            const auto desc = this->get_descriptor(c.epsilon, c.min_observations)
                                  .set_mem_save_mode(mem_save_mode)
                                  .set_metric(distance_metric::cosine);
            const auto result = te::compute(this->get_policy(), desc, x, table{});
            this->check_responses_against_ref(result.get_responses(), r);
        }
    }
}

TEMPLATE_LIST_TEST_M(dbscan_batch_test,
                     "dbscan gold data clusters test",
                     "[dbscan][batch]",
                     dbscan_types) {
    SKIP_IF(this->not_float64_friendly());

    const auto x = gold_dataset::get_data().get_table(this->get_homogen_table_id());

    double epsilon = gold_dataset::get_epsilon();
    std::int64_t min_observations = gold_dataset::get_min_observations();

    const auto r = gold_dataset::get_expected_responses().get_table(this->get_homogen_table_id());

    this->run_checks(x, table{}, epsilon, min_observations, r);
}

TEMPLATE_LIST_TEST_M(dbscan_batch_test,
                     "dbscan gold data clusters weights test",
                     "[dbscan][batch]",
                     dbscan_types) {
    SKIP_IF(this->not_float64_friendly());

    const auto x = gold_dataset::get_data().get_table(this->get_homogen_table_id());
    const auto weights = gold_dataset::get_weights().get_table(this->get_homogen_table_id());
    double epsilon = gold_dataset::get_epsilon();
    std::int64_t min_observations = gold_dataset::get_min_observations();

    const auto r =
        gold_dataset::get_expected_responses_with_weights().get_table(this->get_homogen_table_id());

    this->run_checks(x, weights, epsilon, min_observations, r);
}

TEMPLATE_LIST_TEST_M(dbscan_batch_test,
                     "dbscan gold data dbi test",
                     "[dbscan][batch]",
                     dbscan_types) {
    SKIP_IF(this->not_float64_friendly());
    using float_t = std::tuple_element_t<0, TestType>;
    const auto x = gold_dataset::get_data().get_table(this->get_homogen_table_id());

    double epsilon = gold_dataset::get_epsilon();
    std::int64_t min_observations = gold_dataset::get_min_observations();

    float_t ref_dbi = gold_dataset::get_expected_dbi();

    this->dbi_determenistic_checks(x, epsilon, min_observations, ref_dbi, 1.0e-3);
}

TEMPLATE_LIST_TEST_M(dbscan_batch_test,
                     "mnist: samples=10K, epsilon=1.7e3, min_observations=3",
                     "[dbscan][nightly][batch][external-dataset]",
                     dbscan_types) {
    SKIP_IF(this->not_float64_friendly());
    using float_t = std::tuple_element_t<0, TestType>;

    const te::dataframe data =
        te::dataframe_builder{ "workloads/mnist/dataset/mnist_test.csv" }.build();

    const table x = data.get_table(this->get_policy(), this->get_homogen_table_id());

    constexpr double epsilon = 1.7e3;
    constexpr std::int64_t min_observations = 3;
    constexpr float_t ref_dbi = 1.584515;

    this->dbi_determenistic_checks(x, epsilon, min_observations, ref_dbi, 1.0e-3);
}

TEMPLATE_LIST_TEST_M(dbscan_batch_test,
                     "hepmass: samples=10K, epsilon=5, min_observations=3",
                     "[dbscan][nightly][batch][external-dataset]",
                     dbscan_types) {
    SKIP_IF(this->not_float64_friendly());
    using float_t = std::tuple_element_t<0, TestType>;

    const te::dataframe data = GENERATE_DATAFRAME(
        te::dataframe_builder{ "workloads/hepmass/dataset/hepmass_10t_test.csv" });
    const table x = data.get_table(this->get_policy(), this->get_homogen_table_id());

    constexpr double epsilon = 5;
    constexpr std::int64_t min_observations = 3;
    constexpr float_t ref_dbi = 0.78373;

    this->dbi_determenistic_checks(x, epsilon, min_observations, ref_dbi, 1.0e-3);
}

TEMPLATE_LIST_TEST_M(dbscan_batch_test,
                     "road_network: samples=20K, epsilon=1.0e3, min_observations=220",
                     "[dbscan][nightly][batch][external-dataset]",
                     dbscan_types) {
    SKIP_IF(this->not_float64_friendly());
    using float_t = std::tuple_element_t<0, TestType>;

    const te::dataframe data = GENERATE_DATAFRAME(
        te::dataframe_builder{ "workloads/road_network/dataset/road_network_20t_cluster.csv" });
    const table x = data.get_table(this->get_policy(), this->get_homogen_table_id());

    constexpr double epsilon = 1.0e3;
    constexpr std::int64_t min_observations = 220;
    constexpr float_t ref_dbi = float_t(0.00036);

    this->dbi_determenistic_checks(x, epsilon, min_observations, ref_dbi, 1.0e-1);
}

} // namespace oneapi::dal::dbscan::test
