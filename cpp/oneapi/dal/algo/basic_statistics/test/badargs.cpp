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
#include <vector>

#include "oneapi/dal/algo/basic_statistics/compute.hpp"
#include "oneapi/dal/algo/basic_statistics/partial_compute.hpp"
#include "oneapi/dal/algo/basic_statistics/finalize_compute.hpp"
#include "oneapi/dal/table/row_accessor.hpp"

#include "oneapi/dal/test/engine/common.hpp"
#include "oneapi/dal/test/engine/fixtures.hpp"

namespace oneapi::dal::basic_statistics::test {

namespace te = dal::test::engine;

template <typename TestType>
class bs_badarg_test : public te::algo_fixture {
public:
    using Float = std::tuple_element_t<0, TestType>;
    using Method = std::tuple_element_t<1, TestType>;

    auto get_descriptor() const {
        return basic_statistics::descriptor<Float, Method>{};
    }
};

using bs_types = COMBINE_TYPES((float, double), (basic_statistics::method::dense));

#define BS_BADARG_TEST(name) \
    TEMPLATE_LIST_TEST_M(bs_badarg_test, name, "[basic_statistics_kernel][badarg]", bs_types)

BS_BADARG_TEST("throws if data is empty") {
    const auto desc = this->get_descriptor();

    REQUIRE_THROWS_AS(this->compute(desc, homogen_table{}), domain_error);
}

// The partial statistics are updated in place, so a block with another column count used to
// write out of them.
BS_BADARG_TEST("throws if a partial block does not match the partial result") {
    using Float = std::tuple_element_t<0, TestType>;
    SKIP_IF((std::is_same_v<Float, double> && !this->get_policy().has_native_float64()));
    constexpr std::int64_t row_count = 8;
    const std::vector<Float> values(row_count * 4, Float(1));
    const auto wide = homogen_table::wrap(values.data(), row_count, 4);
    const auto narrow = homogen_table::wrap(values.data(), row_count, 3);

    const auto desc =
        this->get_descriptor().set_result_options(result_options::min | result_options::mean);
    const auto partial = this->partial_compute(desc, partial_compute_result<>{}, wide);

    REQUIRE_THROWS_AS(this->partial_compute(desc, partial, narrow), invalid_argument);
    REQUIRE_NOTHROW(this->partial_compute(desc, partial, wide));
}

BS_BADARG_TEST("throws if the partial result is empty or inconsistent") {
    using Float = std::tuple_element_t<0, TestType>;
    SKIP_IF((std::is_same_v<Float, double> && !this->get_policy().has_native_float64()));
    const auto desc =
        this->get_descriptor().set_result_options(result_options::min | result_options::mean);
    REQUIRE_THROWS_AS(this->finalize_compute(desc, partial_compute_result<>{}), domain_error);

    const std::vector<Float> values(16, Float(1));
    const auto data = homogen_table::wrap(values.data(), 4, 4);
    const auto n_rows = homogen_table::wrap(values.data(), 1, 1);
    const auto stat = homogen_table::wrap(values.data(), 1, 4);
    const auto partial = partial_compute_result<>{}
                             .set_partial_n_rows(n_rows)
                             .set_partial_min(stat)
                             .set_partial_max(stat)
                             .set_partial_sum(homogen_table::wrap(values.data(), 1, 3));
    REQUIRE_THROWS_AS(this->partial_compute(desc, partial, data), invalid_argument);
    REQUIRE_THROWS_AS(this->finalize_compute(desc, partial), invalid_argument);

    INFO("the mean needs the partial sum");
    const auto no_sum =
        partial_compute_result<>{}.set_partial_n_rows(n_rows).set_partial_min(stat).set_partial_max(
            stat);
    REQUIRE_THROWS_AS(this->finalize_compute(desc, no_sum), invalid_argument);
}

// The kernels read min and max as a pair and the three sums as a unit.
BS_BADARG_TEST("throws if the partial result lacks part of a group the kernels read") {
    using Float = std::tuple_element_t<0, TestType>;
    SKIP_IF((std::is_same_v<Float, double> && !this->get_policy().has_native_float64()));
    const std::vector<Float> values(16, Float(1));
    const auto data = homogen_table::wrap(values.data(), 4, 4);
    const auto n_rows = homogen_table::wrap(values.data(), 1, 1);
    const auto stat = homogen_table::wrap(values.data(), 1, 4);

    const auto min_desc = this->get_descriptor().set_result_options(result_options::min);
    const auto min_only =
        partial_compute_result<>{}.set_partial_n_rows(n_rows).set_partial_min(stat);
    REQUIRE_THROWS_AS(this->partial_compute(min_desc, min_only, data), invalid_argument);
    REQUIRE_THROWS_AS(this->finalize_compute(min_desc, min_only), invalid_argument);

    const auto mean_desc = this->get_descriptor().set_result_options(result_options::mean);
    const auto sum_only =
        partial_compute_result<>{}.set_partial_n_rows(n_rows).set_partial_sum(stat);
    REQUIRE_THROWS_AS(this->partial_compute(mean_desc, sum_only, data), invalid_argument);
    REQUIRE_THROWS_AS(this->finalize_compute(mean_desc, sum_only), invalid_argument);
}

BS_BADARG_TEST("accepts the partial results it produces for a single statistic") {
    using Float = std::tuple_element_t<0, TestType>;
    SKIP_IF((std::is_same_v<Float, double> && !this->get_policy().has_native_float64()));
    const std::vector<Float> first = { 1, 5, 2, 6, 3, 7 };
    const std::vector<Float> second = { 0, 9, 4, 8, 5, 4 };
    const auto option = GENERATE(result_options::min, result_options::max, result_options::mean);
    const auto desc = this->get_descriptor().set_result_options(option);

    auto partial = this->partial_compute(desc,
                                         partial_compute_result<>{},
                                         homogen_table::wrap(first.data(), 3, 2));
    partial = this->partial_compute(desc, partial, homogen_table::wrap(second.data(), 3, 2));
    const auto result = this->finalize_compute(desc, partial);

    const auto pull = [](const table& t) {
        return row_accessor<const Float>(t).pull({ 0, -1 });
    };
    if (option == result_options::min) {
        const auto min = pull(result.get_min());
        REQUIRE(min[0] == Float(0));
        REQUIRE(min[1] == Float(4));
    }
    else if (option == result_options::max) {
        const auto max = pull(result.get_max());
        REQUIRE(max[0] == Float(5));
        REQUIRE(max[1] == Float(9));
    }
    else {
        const auto mean = pull(result.get_mean());
        REQUIRE(mean[0] == Float(15) / 6);
        REQUIRE(mean[1] == Float(39) / 6);
    }
}

} // namespace oneapi::dal::basic_statistics::test
