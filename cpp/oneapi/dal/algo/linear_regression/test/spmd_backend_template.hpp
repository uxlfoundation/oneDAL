/*******************************************************************************
* Copyright 2022 Intel Corporation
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
namespace de = dal::detail;
namespace la = te::linalg;

/// The SPMD tests of linear regression. The ranks are threads of the test process, or its
/// processes over the SPMD backend named by `PARALLEL_BACKEND` if the including file defines it.
template <typename TestType>
class lr_spmd_test : public lr_test<TestType, lr_spmd_test<TestType>> {
public:
    using base_t = lr_test<TestType, lr_spmd_test<TestType>>;

    using float_t = typename base_t::float_t;
    using train_input_t = typename base_t::train_input_t;
    using train_result_t = typename base_t::train_result_t;

    void generate_dimensions() {
        if (fewer_rows_than_features_) {
            this->t_count_ = 307;
            this->s_count_ = 24;
            this->f_count_ = 17;
            this->r_count_ = GENERATE(1, 3);
        }
        else {
            this->t_count_ = GENERATE(307, 5097, 17777);
            this->s_count_ = GENERATE(111, 777, 3737);
            this->f_count_ = GENERATE(2, 17);
            this->r_count_ = GENERATE(1, 15);
        }
        this->intercept_ = GENERATE(0, 1);
    }

    /// Makes two or more ranks each hold fewer rows than features, so the reference
    /// coefficients are recovered only when the ranks are reduced together.
    void use_fewer_rows_than_features() {
        fewer_rows_than_features_ = true;
    }

    /// Runs the calling test once per rank count where the ranks are threads. With a
    /// `PARALLEL_BACKEND` the launcher of the test sets the rank count.
    void use_rank_counts(std::initializer_list<std::int64_t> rank_counts) {
#ifndef PARALLEL_BACKEND
        rank_count_ = GENERATE_COPY(values(rank_counts));
#endif
    }

    train_result_t merge_train_result_override(const std::vector<train_result_t>& results) {
        return results[0];
    }

    template <typename... Args>
    std::vector<train_input_t> split_train_input_override(std::int64_t split_count,
                                                          Args&&... args) {
        const train_input_t input{ std::forward<Args>(args)... };

        const auto split_x =
            te::split_table_by_rows<float_t>(this->get_policy(), input.get_data(), split_count);
        const auto split_y = te::split_table_by_rows<float_t>(this->get_policy(),
                                                              input.get_responses(),
                                                              split_count);

        std::vector<train_input_t> split_input;
        split_input.reserve(split_count);

        for (std::int64_t i = 0; i < split_count; ++i) {
            split_input.emplace_back(split_x.at(i), split_y.at(i));
        }

        return split_input;
    }

    template <typename... Args>
    train_result_t train_override(Args&&... args) {
#ifdef PARALLEL_BACKEND
        // Every rank gets the same model.
        auto comm = this->template get_spmd_communicator<PARALLEL_BACKEND>();
        return this->train_on_rank(comm, std::forward<Args>(args)...);
#else
        return this->train_via_spmd_threads_and_merge(rank_count_, std::forward<Args>(args)...);
#endif
    }

private:
    std::int64_t rank_count_ = 1;
    bool fewer_rows_than_features_ = false;
};

TEMPLATE_LIST_TEST_M(lr_spmd_test, "LR common flow", "[lr][spmd]", lr_types) {
#ifdef ONEDAL_DATA_PARALLEL
    // SPMD training with a queue is implemented for GPU devices only.
    SKIP_IF(this->get_policy().is_cpu());
    SKIP_IF(this->not_float64_friendly());
#endif

    this->generate(777);
    this->use_rank_counts({ 2, 3 });

    this->run_and_check_linear();
}

TEMPLATE_LIST_TEST_M(lr_spmd_test, "RR common flow", "[rr][spmd]", lr_types) {
#ifdef ONEDAL_DATA_PARALLEL
    SKIP_IF(this->get_policy().is_cpu());
    SKIP_IF(this->not_float64_friendly());
#endif

    this->generate(777);
    this->use_rank_counts({ 2, 3 });

    this->run_and_check_ridge();
}

TEMPLATE_LIST_TEST_M(lr_spmd_test,
                     "LR with fewer rows on a rank than features",
                     "[lr][spmd]",
                     lr_types) {
#ifdef ONEDAL_DATA_PARALLEL
    SKIP_IF(this->get_policy().is_cpu());
    SKIP_IF(this->not_float64_friendly());
#endif

    this->use_fewer_rows_than_features();
    this->generate(777);
    this->use_rank_counts({ 2, 3 });

    this->run_and_check_linear();
}

TEMPLATE_LIST_TEST_M(lr_spmd_test,
                     "RR with fewer rows on a rank than features",
                     "[rr][spmd]",
                     lr_types) {
#ifdef ONEDAL_DATA_PARALLEL
    SKIP_IF(this->get_policy().is_cpu());
    SKIP_IF(this->not_float64_friendly());
#endif

    this->use_fewer_rows_than_features();
    this->generate(777);
    this->use_rank_counts({ 2, 3 });

    this->run_and_check_ridge();
}

} // namespace oneapi::dal::linear_regression::test
