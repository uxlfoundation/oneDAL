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
#include <limits>

#include "oneapi/dal/algo/dbscan/compute.hpp"
#include "oneapi/dal/table/row_accessor.hpp"

#include "oneapi/dal/test/engine/common.hpp"
#include "oneapi/dal/test/engine/fixtures.hpp"

namespace oneapi::dal::dbscan::test {

namespace te = dal::test::engine;

template <typename TestType>
class dbscan_badarg_test : public te::algo_fixture {
public:
    using Float = std::tuple_element_t<0, TestType>;
    using Method = std::tuple_element_t<1, TestType>;
    static constexpr std::int64_t row_count = 5;
    static constexpr std::int64_t bad_weight_element_count = 2;

    auto get_descriptor() const {
        return dbscan::descriptor<float, Method>(1.0, 2);
    }

    table get_data() const {
        return homogen_table::wrap(compute_data_.data(), compute_data_.size(), 1);
    }

    table get_weights() const {
        return homogen_table::wrap(weights_.data(), weights_.size(), 1);
    }

    table get_bad_weights() const {
        return homogen_table::wrap(bad_weights_.data(), bad_weights_.size(), 1);
    }

    table get_two_column_weights() const {
        return homogen_table::wrap(two_column_weights_.data(), two_column_weights_.size() / 2, 2);
    }

private:
    static constexpr std::array<float, row_count> compute_data_ = { 1.0, 1.0, 2.0, 2.0, 1.0 };

    static constexpr std::array<float, row_count> weights_ = { 1.0, 1.0, 2.0, 2.0, 1.0 };

    static constexpr std::array<float, 2 * row_count> two_column_weights_ = { 1.0, 1.0, 2.0, 2.0,
                                                                              1.0, 1.0, 1.0, 2.0,
                                                                              2.0, 1.0 };

    static constexpr std::array<float, bad_weight_element_count> bad_weights_ = { 1.0, 1.0 };
};

using dbscan_types = COMBINE_TYPES((float, double), (dbscan::method::brute_force));

#define DBSCAN_BADARG_TEST(name) \
    TEMPLATE_LIST_TEST_M(dbscan_badarg_test, name, "[dbscan][badarg]", dbscan_types)

DBSCAN_BADARG_TEST("accepts positive min observations") {
    REQUIRE_NOTHROW(this->get_descriptor().set_min_observations(1));
}

DBSCAN_BADARG_TEST("throws if epsilon is negative") {
    REQUIRE_THROWS_AS(this->get_descriptor().set_epsilon(-1.0), domain_error);
}

DBSCAN_BADARG_TEST("accepts positive epsilon") {
    REQUIRE_NOTHROW(this->get_descriptor().set_epsilon(1.0));
}

DBSCAN_BADARG_TEST("throws if minkowski degree is not positive and finite") {
    REQUIRE_THROWS_AS(this->get_descriptor().set_degree(0.0), domain_error);
    REQUIRE_THROWS_AS(this->get_descriptor().set_degree(-1.0), domain_error);
    REQUIRE_THROWS_AS(this->get_descriptor().set_degree(std::numeric_limits<double>::quiet_NaN()),
                      domain_error);
    REQUIRE_THROWS_AS(this->get_descriptor().set_degree(std::numeric_limits<double>::infinity()),
                      domain_error);
}

DBSCAN_BADARG_TEST("accepts positive minkowski degree") {
    REQUIRE_NOTHROW(this->get_descriptor().set_degree(3.0));
}

DBSCAN_BADARG_TEST("accepts every supported metric") {
    for (auto metric : { distance_metric::euclidean,
                         distance_metric::manhattan,
                         distance_metric::minkowski,
                         distance_metric::chebyshev,
                         distance_metric::cosine }) {
        REQUIRE_NOTHROW(
            this->compute(this->get_descriptor().set_metric(metric), this->get_data(), table{}));
    }
}

DBSCAN_BADARG_TEST("throws if metric is out of range") {
    // The descriptor stores any value; compute rejects it.
    const auto metric = static_cast<distance_metric>(5);
    REQUIRE_THROWS_AS(
        this->compute(this->get_descriptor().set_metric(metric), this->get_data(), table{}),
        invalid_argument);
}

// Is it reasonable in case of negative weights?
/*
DBSCAN_BADARG_TEST("throws if min_observatons is negative") {
    REQUIRE_THROWS_AS(this->get_descriptor().set_min_observations(-1), domain_error);
}
*/

DBSCAN_BADARG_TEST("throws if weights row count does not match data row count") {
    REQUIRE_THROWS_AS(
        this->compute(this->get_descriptor(), this->get_data(), this->get_bad_weights()),
        invalid_argument);
}

DBSCAN_BADARG_TEST("throws if data is empty") {
    REQUIRE_THROWS_AS(this->compute(this->get_descriptor(), table{}, this->get_weights()),
                      invalid_argument);
}

DBSCAN_BADARG_TEST("accepts empty weights") {
    REQUIRE_NOTHROW(this->compute(this->get_descriptor(), this->get_data(), table{}));
}

DBSCAN_BADARG_TEST("throws if weights column count does not equal 1") {
    REQUIRE_THROWS_AS(
        this->compute(this->get_descriptor(), this->get_data(), this->get_two_column_weights()),
        invalid_argument);
}

DBSCAN_BADARG_TEST("accepts weights matching data dimension") {
    REQUIRE_NOTHROW(this->compute(this->get_descriptor(), this->get_data(), this->get_weights()));
}

DBSCAN_BADARG_TEST("throws if leaf size is less than one") {
    REQUIRE_THROWS_AS(this->get_descriptor().set_leaf_size(0), domain_error);
    REQUIRE_NOTHROW(this->get_descriptor().set_leaf_size(1));
}

using dbscan_tree_types = COMBINE_TYPES((float, double),
                                        (dbscan::method::kd_tree, dbscan::method::ball_tree));

TEMPLATE_LIST_TEST_M(dbscan_badarg_test,
                     "tree methods throw for cosine and Minkowski degrees below one",
                     "[dbscan][badarg]",
                     dbscan_tree_types) {
    const auto cosine = this->get_descriptor().set_metric(distance_metric::cosine);
    REQUIRE_THROWS_AS(this->compute(cosine, this->get_data(), table{}), invalid_argument);
    const auto low_degree =
        this->get_descriptor().set_metric(distance_metric::minkowski).set_degree(0.5);
    REQUIRE_THROWS_AS(this->compute(low_degree, this->get_data(), table{}), invalid_argument);
    const auto degree_one =
        this->get_descriptor().set_metric(distance_metric::minkowski).set_degree(1.0);
    REQUIRE_NOTHROW(this->compute(degree_one, this->get_data(), table{}));
}

} // namespace oneapi::dal::dbscan::test
