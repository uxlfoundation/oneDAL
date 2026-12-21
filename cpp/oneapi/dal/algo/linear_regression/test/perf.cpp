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

#include "oneapi/dal/algo/linear_regression/test/fixture.hpp"
#include "oneapi/dal/test/engine/tables.hpp"
#include "oneapi/dal/test/engine/io.hpp"

namespace oneapi::dal::linear_regression::test {

namespace te = dal::test::engine;
namespace la = te::linalg;
namespace linear_regression = oneapi::dal::linear_regression;

template <typename TestType>
class lr_perf_test : public lr_test<TestType, lr_perf_test<TestType>> {
public:
    void generate_dimensions() {
        this->t_count_ = GENERATE(307, 12999);
        this->s_count_ = GENERATE(10000);
        this->f_count_ = GENERATE(2, 17);
        this->r_count_ = GENERATE(2, 15);
        this->intercept_ = GENERATE(0, 1);
    }
};

TEMPLATE_LIST_TEST_M(lr_perf_test, "lr performance", "[lr][perf]", lr_types) {
    SKIP_IF(this->not_float64_friendly());

    this->generate(777);

    this->run_and_check_ridge();
}

} // namespace oneapi::dal::linear_regression::test
