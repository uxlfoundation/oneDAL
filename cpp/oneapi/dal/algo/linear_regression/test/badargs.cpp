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

#include <vector>

#include "oneapi/dal/algo/linear_regression/partial_train.hpp"
#include "oneapi/dal/algo/linear_regression/finalize_train.hpp"
#include "oneapi/dal/algo/linear_regression/infer.hpp"
#include "oneapi/dal/algo/linear_regression/train.hpp"
#include "oneapi/dal/table/homogen.hpp"

#include "oneapi/dal/test/engine/common.hpp"
#include "oneapi/dal/test/engine/fixtures.hpp"

namespace oneapi::dal::linear_regression::test {

namespace te = dal::test::engine;

template <typename TestType>
class lr_badarg_test : public te::float_algo_fixture<std::tuple_element_t<0, TestType>> {};

using lr_badarg_types = COMBINE_TYPES((float, double),
                                      (linear_regression::method::norm_eq),
                                      (linear_regression::task::regression));

#define LR_BADARG_TEST(name) \
    TEMPLATE_LIST_TEST_M(lr_badarg_test, name, "[linear_regression][badarg]", lr_badarg_types)

// The partial xtx and xty are updated in place, so a block of another shape used to write out of them.
LR_BADARG_TEST("throws if a partial block does not match the partial result") {
    using Float = std::tuple_element_t<0, TestType>;
    using Method = std::tuple_element_t<1, TestType>;
    using Task = std::tuple_element_t<2, TestType>;
    SKIP_IF(this->not_float64_friendly());
    constexpr std::int64_t row_count = 8;
    const std::vector<Float> values(row_count * 3, Float(1));
    const auto x3 = homogen_table::wrap(values.data(), row_count, 3);
    const auto x2 = homogen_table::wrap(values.data(), row_count, 2);
    const auto y2 = homogen_table::wrap(values.data(), row_count, 2);
    const auto y1 = homogen_table::wrap(values.data(), row_count, 1);

    const bool compute_intercept = GENERATE(false, true);
    const auto desc = descriptor<Float, Method, Task>(compute_intercept);
    const auto partial = this->partial_train(desc, partial_train_result<Task>{}, x3, y2);

    REQUIRE_THROWS_AS(this->partial_train(desc, partial, x3, y1), invalid_argument);
    REQUIRE_THROWS_AS(this->partial_train(desc, partial, x2, y2), invalid_argument);
    REQUIRE_NOTHROW(this->partial_train(desc, partial, x3, y2));

    INFO("the same checks run when train parameters are passed explicitly");
    const auto params = detail::train_parameters<Task>{};
    REQUIRE_THROWS_AS(this->partial_train_with_parameters(params, desc, partial, x3, y1),
                      invalid_argument);
    REQUIRE_THROWS_AS(this->partial_train_with_parameters(params, desc, partial, x2, y2),
                      invalid_argument);
    REQUIRE_NOTHROW(this->partial_train_with_parameters(params, desc, partial, x3, y2));
}

LR_BADARG_TEST("throws if the partial result is empty or inconsistent") {
    using Float = std::tuple_element_t<0, TestType>;
    using Method = std::tuple_element_t<1, TestType>;
    using Task = std::tuple_element_t<2, TestType>;
    SKIP_IF(this->not_float64_friendly());
    const auto desc = descriptor<Float, Method, Task>(false);
    REQUIRE_THROWS_AS(this->finalize_train(desc, partial_train_result<Task>{}), domain_error);

    const std::vector<Float> values(16, Float(1));
    const auto x = homogen_table::wrap(values.data(), 4, 3);
    const auto y = homogen_table::wrap(values.data(), 4, 1);
    const auto partial = partial_train_result<Task>{}
                             .set_partial_xtx(homogen_table::wrap(values.data(), 3, 3))
                             .set_partial_xty(homogen_table::wrap(values.data(), 1, 2));
    REQUIRE_THROWS_AS(this->partial_train(desc, partial, x, y), invalid_argument);
    REQUIRE_THROWS_AS(this->finalize_train(desc, partial), invalid_argument);

    INFO("the same checks run when train parameters are passed explicitly");
    const auto params = detail::train_parameters<Task>{};
    REQUIRE_THROWS_AS(this->finalize_train(desc, params, partial_train_result<Task>{}),
                      domain_error);
    REQUIRE_THROWS_AS(this->finalize_train(desc, params, partial), invalid_argument);
    REQUIRE_THROWS_AS(this->train(desc, params, homogen_table{}, y), domain_error);
}

LR_BADARG_TEST("throws if the model does not match the infer data") {
    using Float = std::tuple_element_t<0, TestType>;
    using Method = std::tuple_element_t<1, TestType>;
    using Task = std::tuple_element_t<2, TestType>;
    SKIP_IF(this->not_float64_friendly());
    constexpr std::int64_t row_count = 8;
    std::vector<Float> values(row_count * 3);
    for (std::size_t i = 0; i < values.size(); ++i) {
        values[i] = Float((i * 7) % 11);
    }
    const auto x3 = homogen_table::wrap(values.data(), row_count, 3);
    const auto x2 = homogen_table::wrap(values.data(), row_count, 2);
    const auto y = homogen_table::wrap(values.data(), row_count, 1);

    const auto desc = descriptor<Float, Method, Task>(true);
    const auto model = this->train(desc, x3, y).get_model();
    REQUIRE_THROWS_AS(this->infer(desc, x2, model), invalid_argument);
    REQUIRE_THROWS_AS(this->infer(desc, x3, linear_regression::model<Task>{}), domain_error);
    REQUIRE_NOTHROW(this->infer(desc, x3, model));
}

} // namespace oneapi::dal::linear_regression::test
