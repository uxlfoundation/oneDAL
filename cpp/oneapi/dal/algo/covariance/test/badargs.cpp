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

#include "oneapi/dal/algo/covariance/compute.hpp"
#include "oneapi/dal/algo/covariance/partial_compute.hpp"
#include "oneapi/dal/algo/covariance/finalize_compute.hpp"
#include "oneapi/dal/table/row_accessor.hpp"

#include "oneapi/dal/test/engine/common.hpp"
#include "oneapi/dal/test/engine/fixtures.hpp"

namespace oneapi::dal::covariance::test {

namespace te = dal::test::engine;

template <typename TestType>
class covariance_badarg_test : public te::algo_fixture {
public:
    using Float = std::tuple_element_t<0, TestType>;
    using Method = std::tuple_element_t<1, TestType>;

    auto get_descriptor() const {
        return covariance::
            descriptor<float, covariance::method::dense, covariance::task::compute>{};
    }
};

using cov_types = COMBINE_TYPES((float, double),
                                (covariance::method::dense),
                                (covariance::task::compute));

#define COVARIANCE_BADARG_TEST(name) \
    TEMPLATE_LIST_TEST_M(covariance_badarg_test, name, "[covariance][badarg]", cov_types)

COVARIANCE_BADARG_TEST("throws if input data is empty") {
    const auto covariance_desc = this->get_descriptor();

    REQUIRE_THROWS_AS(this->compute(covariance_desc, homogen_table{}), domain_error);
}

// The partial sums and cross-product are updated in place, so a block with another column count
// used to write out of them.
COVARIANCE_BADARG_TEST("throws if a partial block does not match the partial result") {
    using Float = std::tuple_element_t<0, TestType>;
    SKIP_IF((std::is_same_v<Float, double> && !this->get_policy().has_native_float64()));
    constexpr std::int64_t row_count = 8;
    const std::vector<Float> values(row_count * 4, Float(1));
    const auto wide = homogen_table::wrap(values.data(), row_count, 4);
    const auto narrow = homogen_table::wrap(values.data(), row_count, 3);

    const auto desc =
        covariance::descriptor<Float, covariance::method::dense, covariance::task::compute>{};
    const auto partial = this->partial_compute(desc, partial_compute_result<>{}, wide);

    REQUIRE_THROWS_AS(this->partial_compute(desc, partial, narrow), invalid_argument);
    REQUIRE_NOTHROW(this->partial_compute(desc, partial, wide));
}

COVARIANCE_BADARG_TEST("throws if input data is empty and parameters are passed explicitly") {
    using Float = std::tuple_element_t<0, TestType>;
    const auto desc =
        covariance::descriptor<Float, covariance::method::dense, covariance::task::compute>{};
    const auto params = detail::compute_parameters<covariance::task::compute>{};
    REQUIRE_THROWS_AS(this->compute(desc, params, homogen_table{}), domain_error);
}

COVARIANCE_BADARG_TEST("throws if the partial result is empty or inconsistent") {
    using Float = std::tuple_element_t<0, TestType>;
    SKIP_IF((std::is_same_v<Float, double> && !this->get_policy().has_native_float64()));
    const auto desc =
        covariance::descriptor<Float, covariance::method::dense, covariance::task::compute>{};
    REQUIRE_THROWS_AS(this->finalize_compute(desc, partial_compute_result<>{}), domain_error);

    const std::vector<Float> values(16, Float(1));
    const auto data = homogen_table::wrap(values.data(), 4, 4);
    const auto partial = partial_compute_result<>{}
                             .set_partial_n_rows(homogen_table::wrap(values.data(), 1, 1))
                             .set_partial_sum(homogen_table::wrap(values.data(), 1, 4))
                             .set_partial_crossproduct(homogen_table::wrap(values.data(), 3, 3));
    REQUIRE_THROWS_AS(this->partial_compute(desc, partial, data), invalid_argument);
    REQUIRE_THROWS_AS(this->finalize_compute(desc, partial), invalid_argument);
}

} // namespace oneapi::dal::covariance::test
