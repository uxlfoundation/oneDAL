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

#include <chrono>
#include <thread>

#include "oneapi/dal/test/engine/fixtures.hpp"

#include "oneapi/dal/backend/primitives/blas.hpp"
#include "oneapi/dal/backend/primitives/element_wise.hpp"
#include "oneapi/dal/algo/pca/backend/gpu/misc.hpp"

namespace oneapi::dal::pca::backend::test {

namespace pr = dal::backend::primitives;
namespace te = dal::test::engine;

template <typename TestType>
class pca_misc_test : public te::float_algo_fixture<TestType> {
public:
    using float_t = TestType;

    void check_crossproduct_with_delayed_data() {
        auto& q = this->get_queue();
        constexpr std::int64_t row_count = 64;
        constexpr std::int64_t column_count = 4;

        auto data = pr::ndarray<float_t, 2>::empty(q, { row_count, column_count });
        float_t* data_ptr = data.get_mutable_data();
        for (std::int64_t i = 0; i < row_count * column_count; i++) {
            data_ptr[i] = float_t(0);
        }
        auto data_event = q.submit([&](sycl::handler& cgh) {
            cgh.host_task([=]() {
                std::this_thread::sleep_for(std::chrono::milliseconds(200));
                for (std::int64_t i = 0; i < row_count * column_count; i++) {
                    data_ptr[i] = float_t(1);
                }
            });
        });

        auto [xtx, xtx_event] = compute_crossproduct(q, data, { data_event });
        const auto xtx_host = xtx.to_host(q, { xtx_event });
        const float_t* xtx_ptr = xtx_host.get_data();
        for (std::int64_t i = 0; i < column_count * column_count; i++) {
            CAPTURE(i);
            REQUIRE(xtx_ptr[i] == float_t(row_count));
        }
    }
};

using pca_misc_types = std::tuple<float, double>;

TEMPLATE_LIST_TEST_M(pca_misc_test,
                     "crossproduct waits for its dependencies",
                     "[pca][unit]",
                     pca_misc_types) {
    SKIP_IF(this->not_float64_friendly());
    SKIP_IF(this->get_policy().is_cpu());
    this->check_crossproduct_with_delayed_data();
}

} // namespace oneapi::dal::pca::backend::test
