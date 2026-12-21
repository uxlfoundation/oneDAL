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

#include <limits>
#include <numeric>
#include <random>

#include "oneapi/dal/algo/dbscan/test/fixture.hpp"

namespace oneapi::dal::dbscan::test {

template <typename TestType>
class dbscan_params_test : public dbscan_test<TestType, dbscan_params_test<TestType>> {
public:
    using base_t = dbscan_test<TestType, dbscan_params_test<TestType>>;
    using float_t = typename base_t::float_t;
    using result_t = typename base_t::result_t;

    /// Gaussian blobs around `center_count` random centers, so that the data has dense clusters,
    /// border rows and noise.
    static std::vector<float_t> make_blobs(std::int64_t row_count,
                                           std::int64_t column_count,
                                           std::int64_t center_count,
                                           std::uint32_t seed) {
        std::mt19937 rng(seed);
        std::uniform_real_distribution<double> center_dist(-10.0, 10.0);
        std::normal_distribution<double> noise(0.0, 1.0);
        std::vector<double> centers(center_count * column_count);
        for (auto& c : centers) {
            c = center_dist(rng);
        }
        std::vector<float_t> data(row_count * column_count);
        for (std::int64_t i = 0; i < row_count; i++) {
            const std::int64_t c = i % center_count;
            for (std::int64_t k = 0; k < column_count; k++) {
                data[i * column_count + k] =
                    static_cast<float_t>(centers[c * column_count + k] + noise(rng));
            }
        }
        return data;
    }

    static std::vector<double> distances(const std::vector<float_t>& data,
                                         std::int64_t row_count,
                                         std::int64_t column_count) {
        std::vector<double> row_a(column_count), row_b(column_count);
        std::vector<double> dist(row_count * row_count);
        for (std::int64_t i = 0; i < row_count; i++) {
            for (std::int64_t j = 0; j < row_count; j++) {
                for (std::int64_t k = 0; k < column_count; k++) {
                    row_a[k] = data[i * column_count + k];
                    row_b[k] = data[j * column_count + k];
                }
                dist[i * row_count + j] = base_t::reference_distance(row_a.data(),
                                                                     row_b.data(),
                                                                     column_count,
                                                                     distance_metric::euclidean,
                                                                     2.0);
            }
        }
        return dist;
    }

    result_t run(const dbscan::descriptor<float_t, method::brute_force>& desc,
                 std::int64_t kd_tree_max_column_count,
                 const table& data,
                 const table& weights) {
        detail::compute_parameters<task::clustering> params{};
        params.set_cpu_kd_tree_max_column_count(kd_tree_max_column_count);
        return this->compute(desc, params, data, weights);
    }

    template <typename T>
    static std::vector<T> pull(const table& t) {
        if (t.get_row_count() == 0) {
            return {};
        }
        const auto arr = row_accessor<const T>(t).pull();
        return std::vector<T>(arr.get_data(), arr.get_data() + arr.get_count());
    }
};

using dbscan_types = COMBINE_TYPES((float, double), (dbscan::method::brute_force));

TEMPLATE_LIST_TEST_M(dbscan_params_test,
                     "dbscan includes a non-finite singleton in its own neighborhood",
                     "[dbscan][params]",
                     dbscan_types) {
    SKIP_IF(this->not_float64_friendly());
    SKIP_IF(this->get_policy().is_gpu());
    using float_t = std::tuple_element_t<0, TestType>;

    const bool nan = GENERATE(false, true);
    const float_t value =
        nan ? std::numeric_limits<float_t>::quiet_NaN() : std::numeric_limits<float_t>::infinity();
    const auto x = homogen_table::wrap(&value, 1, 1);
    const auto desc = dbscan::descriptor<float_t, method::brute_force>(1, 1);
    const auto brute = this->run(desc, 0, x, table{});
    const auto routed = this->run(desc, 1, x, table{});
    REQUIRE(brute.get_cluster_count() == 1);
    REQUIRE(routed.get_cluster_count() == brute.get_cluster_count());
}

TEMPLATE_LIST_TEST_M(dbscan_params_test,
                     "dbscan preserves signed weight cancellation",
                     "[dbscan][params]",
                     dbscan_types) {
    SKIP_IF(this->not_float64_friendly());
    SKIP_IF(this->get_policy().is_gpu());
    using float_t = std::tuple_element_t<0, TestType>;

    constexpr std::int64_t n = 33;
    std::vector<float_t> data(n);
    data[1] = 32;
    std::iota(data.begin() + 2, data.end(), float_t(1));
    std::vector<float_t> weights(n);
    weights[0] = float_t(1) / std::numeric_limits<float_t>::epsilon() * 4;
    weights[1] = -weights[0];
    weights[2] = 1;
    const auto x = homogen_table::wrap(data.data(), n, 1);
    const auto w = homogen_table::wrap(weights.data(), n, 1);
    const auto desc = dbscan::descriptor<float_t, method::brute_force>(64, 1)
                          .set_mem_save_mode(false)
                          .set_result_options(result_options::core_flags |
                                              result_options::core_observation_indices);

    const auto brute = this->run(desc, 0, x, w);
    const auto routed = this->run(desc, 1, x, w);
    REQUIRE(brute.get_cluster_count() == 1);
    REQUIRE(routed.get_cluster_count() == brute.get_cluster_count());
    REQUIRE(this->template pull<std::int32_t>(routed.get_core_flags()) ==
            this->template pull<std::int32_t>(brute.get_core_flags()));
}

TEMPLATE_LIST_TEST_M(dbscan_params_test,
                     "dbscan k-d tree matches brute force",
                     "[dbscan][params]",
                     dbscan_types) {
    SKIP_IF(this->not_float64_friendly());
    SKIP_IF(this->get_policy().is_gpu());
    using float_t = std::tuple_element_t<0, TestType>;

    const std::int64_t row_count = GENERATE(1, 7, 132, 500, 1100);
    const std::int64_t column_count = GENERATE(1, 2, 5);
    const bool weighted = GENERATE(false, true);
    const double epsilon = 1.0;
    const std::int64_t min_observations = 6;
    CAPTURE(row_count, column_count, weighted);

    const auto data = this->make_blobs(row_count, column_count, 4, 7777);
    std::vector<float_t> weights(row_count, float_t(1));
    if (weighted) {
        for (std::int64_t i = 0; i < row_count; i++) {
            weights[i] = float_t(1 + i % 3);
        }
    }
    const auto x = homogen_table::wrap(data.data(), row_count, column_count);
    const auto w = weighted ? homogen_table::wrap(weights.data(), row_count, 1) : table{};

    const auto desc =
        dbscan::descriptor<float_t, method::brute_force>(epsilon, min_observations)
            .set_result_options(result_options::responses | result_options::core_flags |
                                result_options::core_observation_indices |
                                result_options::core_observations);

    const auto brute = this->run(desc, 0, x, w);
    const auto kd_tree = this->run(desc, column_count, x, w);

    this->check_against_definition(kd_tree,
                                   this->distances(data, row_count, column_count),
                                   weights,
                                   epsilon,
                                   min_observations);

    REQUIRE(kd_tree.get_cluster_count() == brute.get_cluster_count());
    REQUIRE(this->template pull<std::int32_t>(kd_tree.get_responses()) ==
            this->template pull<std::int32_t>(brute.get_responses()));
    REQUIRE(this->template pull<std::int32_t>(kd_tree.get_core_flags()) ==
            this->template pull<std::int32_t>(brute.get_core_flags()));
    // Zero core observations give empty tables on both paths, not 0 x 0 homogen
    REQUIRE(kd_tree.get_core_observation_indices().get_kind() ==
            brute.get_core_observation_indices().get_kind());
    REQUIRE(kd_tree.get_core_observations().get_kind() == brute.get_core_observations().get_kind());
    REQUIRE(this->template pull<std::int32_t>(kd_tree.get_core_observation_indices()) ==
            this->template pull<std::int32_t>(brute.get_core_observation_indices()));
    REQUIRE(this->template pull<float_t>(kd_tree.get_core_observations()) ==
            this->template pull<float_t>(brute.get_core_observations()));
}

TEMPLATE_LIST_TEST_M(dbscan_params_test,
                     "dbscan k-d tree is not used for non-Euclidean metrics",
                     "[dbscan][params]",
                     dbscan_types) {
    SKIP_IF(this->not_float64_friendly());
    SKIP_IF(this->get_policy().is_gpu());
    using float_t = std::tuple_element_t<0, TestType>;

    const std::int64_t row_count = 200, column_count = 3;
    const auto data = this->make_blobs(row_count, column_count, 3, 42);
    const auto x = homogen_table::wrap(data.data(), row_count, column_count);
    const auto desc = dbscan::descriptor<float_t, method::brute_force>(1.5, 4)
                          .set_metric(distance_metric::manhattan)
                          .set_result_options(result_options::responses);

    const auto brute = this->run(desc, 0, x, table{});
    const auto routed = this->run(desc, column_count, x, table{});
    REQUIRE(routed.get_cluster_count() == brute.get_cluster_count());
    REQUIRE(this->template pull<std::int32_t>(routed.get_responses()) ==
            this->template pull<std::int32_t>(brute.get_responses()));
}

} // namespace oneapi::dal::dbscan::test
