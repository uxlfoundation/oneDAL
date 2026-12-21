/*******************************************************************************
* Copyright 2020 Intel Corporation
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

#pragma once

#include "oneapi/dal/algo/pca/infer_types.hpp"
#include "oneapi/dal/detail/error_messages.hpp"

namespace oneapi::dal::pca::detail {
namespace v1 {

template <typename Context, typename Float, typename Method, typename Task, typename... Options>
struct infer_ops_dispatcher {
    infer_result<Task> operator()(const Context&,
                                  const descriptor_base<Task>&,
                                  const infer_input<Task>&) const;
};

template <typename Descriptor>
struct infer_ops {
    using float_t = typename Descriptor::float_t;
    using method_t = method::by_default;
    using task_t = typename Descriptor::task_t;
    using input_t = infer_input<task_t>;
    using result_t = infer_result<task_t>;

    void check_preconditions(const Descriptor& desc, const input_t& input) const {
        using msg = dal::detail::error_messages;

        if (!input.get_data().has_data()) {
            throw domain_error(msg::input_data_is_empty());
        }

        if (desc.get_component_count() > 0) {
            if (input.get_model().get_eigenvectors().get_row_count() !=
                desc.get_component_count()) {
                throw invalid_argument(msg::input_model_eigenvectors_rc_neq_desc_component_count());
            }
        }
        else {
            if (input.get_model().get_eigenvectors().get_row_count() !=
                input.get_data().get_column_count()) {
                throw invalid_argument(msg::input_model_eigenvectors_rc_neq_input_data_cc());
            }
        }

        if (input.get_model().get_eigenvectors().get_column_count() !=
            input.get_data().get_column_count()) {
            throw invalid_argument(msg::input_model_eigenvectors_cc_neq_input_data_cc());
        }

        // The kernels read these tables as flat vectors, so a column vector is accepted too.
        const auto& model = input.get_model();
        const std::int64_t column_count = input.get_data().get_column_count();
        const auto element_count = [](const table& t) {
            return t.get_row_count() * t.get_column_count();
        };
        if (desc.get_normalization_mode() != normalization::none && model.get_means().has_data() &&
            element_count(model.get_means()) != column_count) {
            throw invalid_argument(msg::input_model_means_cc_neq_input_data_cc());
        }
        if (desc.get_normalization_mode() == normalization::zscore &&
            model.get_variances().has_data() &&
            element_count(model.get_variances()) != column_count) {
            throw invalid_argument(msg::input_model_variances_cc_neq_input_data_cc());
        }
        if (desc.whiten() && model.get_eigenvalues().has_data() &&
            element_count(model.get_eigenvalues()) < model.get_eigenvectors().get_row_count()) {
            throw invalid_argument(msg::input_model_eigenvalues_cc_lt_desc_component_count());
        }
    }

    void check_postconditions(const Descriptor& desc,
                              const input_t& input,
                              const result_t& result) const {
        ONEDAL_ASSERT(result.get_transformed_data().has_data());
        ONEDAL_ASSERT(result.get_transformed_data().get_row_count() ==
                      input.get_data().get_row_count());

        if (desc.get_component_count() > 0) {
            ONEDAL_ASSERT(result.get_transformed_data().get_column_count() ==
                          desc.get_component_count());
        }
        else {
            ONEDAL_ASSERT(result.get_transformed_data().get_column_count() ==
                          input.get_data().get_column_count());
        }
    }

    template <typename Context>
    auto operator()(const Context& ctx, const Descriptor& desc, const input_t& input) const {
        check_preconditions(desc, input);
        const auto result =
            infer_ops_dispatcher<Context, float_t, method_t, task_t>()(ctx, desc, input);
        check_postconditions(desc, input, result);
        return result;
    }
};

} // namespace v1

using v1::infer_ops;

} // namespace oneapi::dal::pca::detail
