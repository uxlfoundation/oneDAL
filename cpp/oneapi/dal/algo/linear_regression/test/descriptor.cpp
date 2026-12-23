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

#include <type_traits>

#include "oneapi/dal/algo/linear_regression/common.hpp"

#include "oneapi/dal/test/engine/common.hpp"

namespace oneapi::dal::linear_regression::test {

// set_compute_intercept() used to be const and to call a base member that does not exist,
// so any call to it failed to compile.
TEST("set_compute_intercept sets the flag and chains", "[linear_regression][descriptor]") {
    using desc_t = descriptor<float, method::norm_eq, task::regression>;
    desc_t desc;
    REQUIRE(desc.get_compute_intercept());

    auto& same = desc.set_compute_intercept(false);
    static_assert(std::is_same_v<decltype(same), desc_t&>);
    REQUIRE(&same == &desc);
    REQUIRE_FALSE(desc.get_compute_intercept());

    REQUIRE(desc_t{}.set_compute_intercept(false).set_alpha(0.5).get_alpha() == 0.5);
    desc.set_compute_intercept(true);
    REQUIRE(desc.get_compute_intercept());
}

// The intercept result option needs compute_intercept, whichever of the two is set first.
TEST("intercept result option and compute_intercept(false) conflict in either order",
     "[linear_regression][descriptor]") {
    using desc_t = descriptor<float, method::norm_eq, task::regression>;

    desc_t intercept_first;
    intercept_first.set_result_options(result_options::intercept);
    REQUIRE_THROWS_AS(intercept_first.set_compute_intercept(false), domain_error);
    REQUIRE(intercept_first.get_compute_intercept());

    desc_t flag_first;
    flag_first.set_compute_intercept(false);
    REQUIRE_THROWS_AS(flag_first.set_result_options(result_options::intercept), domain_error);

    desc_t coefficients_only;
    coefficients_only.set_result_options(result_options::coefficients);
    REQUIRE_NOTHROW(coefficients_only.set_compute_intercept(false));
    REQUIRE_FALSE(coefficients_only.get_compute_intercept());
}

} // namespace oneapi::dal::linear_regression::test
