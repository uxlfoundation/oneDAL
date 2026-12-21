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
#include "oneapi/dal/test/engine/perf.hpp"

namespace oneapi::dal::linear_regression::test {

namespace te = dal::test::engine;
namespace la = te::linalg;
namespace linear_regression = oneapi::dal::linear_regression;

template <typename TestType>
class lr_perf_test : public lr_test<TestType, lr_perf_test<TestType>> {
public:
    using base_t = lr_test<TestType, lr_perf_test<TestType>>;
    using float_t = typename base_t::float_t;
    using train_result_t = typename base_t::train_result_t;

    void generate_dimensions() {
        this->t_count_ = GENERATE(307, 12999);
        this->s_count_ = GENERATE(10000);
        this->f_count_ = GENERATE(2, 17);
        this->r_count_ = GENERATE(2, 15);
        this->intercept_ = GENERATE(0, 1);
    }

    std::string get_config(double alpha) {
        return fmt::format("device={} float={} train_rows={} infer_rows={} features={} "
                           "responses={} intercept={} alpha={}",
                           te::get_device_name(this->get_policy()),
                           std::is_same_v<float_t, float> ? "float" : "double",
                           this->s_count_,
                           this->t_count_,
                           this->f_count_,
                           this->r_count_,
                           this->intercept_,
                           alpha);
    }

    void run_and_measure(bool ridge, std::int64_t seed = 888, double tol = 1e-2) {
        table x_train, y_train, x_test, y_test;
        std::tie(x_train, y_train, x_test, y_test) = this->prepare_inputs(seed, tol);

        const double alpha = ridge ? double(this->alpha_) : 0.0;
        const auto desc = this->get_descriptor(alpha);
        const auto config = this->get_config(alpha);
        auto& policy = this->get_policy();

        train_result_t train_res;
        const auto train_stats = te::measure(policy, [&]() {
            train_res = this->train(desc, x_train, y_train);
        });
        te::log_perf("lr_train", config, train_stats);

        const auto model = train_res.get_model();
        const auto infer_stats = te::measure(policy, [&]() {
            this->infer(desc, x_test, model);
        });
        te::log_perf("lr_infer", config, infer_stats);

        // Ridge shrinks the coefficients, so it is checked against its optimality conditions.
        if (ridge) {
            this->check_ridge_optimality(x_train, y_train, train_res, alpha);
        }
        else {
            this->check_if_close(train_res.get_coefficients(), this->beta_, tol);
            if (desc.get_result_options().test(result_options::intercept)) {
                this->check_if_close(train_res.get_intercept(), this->bias_, tol);
            }
        }
    }
};

TEMPLATE_LIST_TEST_M(lr_perf_test, "lr performance", "[lr][perf]", lr_types) {
    SKIP_IF(this->not_float64_friendly());

    this->generate(777);

    const bool ridge = GENERATE(false, true);
    this->run_and_measure(ridge);
}

} // namespace oneapi::dal::linear_regression::test
