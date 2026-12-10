/*******************************************************************************
* Copyright 2023 Intel Corporation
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

#include <type_traits>

#include "oneapi/dal/algo/pca/train_types.hpp"
#include "oneapi/dal/detail/error_messages.hpp"

namespace oneapi::dal::pca::detail {
namespace v1 {

template <typename Context, typename Float, typename Method, typename Task, typename... Options>
struct partial_train_ops_dispatcher {
    partial_train_result<Task> operator()(const Context&,
                                          const descriptor_base<Task>&,
                                          const partial_train_input<Task>&) const;
};

/// Checks that the tables of a non-empty partial result have consistent sizes. The
/// cross-product is `p x p` for the covariance method and `1 x p` for the SVD one.
///
/// @tparam Method      The method the partial result was computed with
/// @param[in] partial  A partial result with `partial_n_rows` set
/// @return             The column count the partial result was computed for
template <typename Method, typename Task>
inline std::int64_t check_partial_result(const partial_train_result<Task>& partial) {
    using msg = dal::detail::error_messages;
    const auto& n_rows = partial.get_partial_n_rows();
    const auto& sum = partial.get_partial_sum();
    const auto& crossproduct = partial.get_partial_crossproduct();
    const std::int64_t column_count = sum.get_column_count();
    const std::int64_t crossproduct_row_count =
        std::is_same_v<Method, method::svd> ? 1 : column_count;
    if (n_rows.get_row_count() != 1 || n_rows.get_column_count() != 1 || !sum.has_data() ||
        sum.get_row_count() != 1 || !crossproduct.has_data() ||
        crossproduct.get_row_count() != crossproduct_row_count ||
        crossproduct.get_column_count() != column_count) {
        throw invalid_argument(msg::partial_result_is_inconsistent());
    }
    return column_count;
}

template <typename Descriptor>
struct partial_train_ops {
    using float_t = typename Descriptor::float_t;
    using method_t = typename Descriptor::method_t;
    using task_t = typename Descriptor::task_t;
    using input_t = partial_train_input<task_t>;
    using result_t = partial_train_result<task_t>;

    void check_preconditions(const Descriptor& params, const input_t& input) const {
        using msg = dal::detail::error_messages;

        if (!input.get_data().has_data()) {
            throw domain_error(msg::input_data_is_empty());
        }

        // The kernels add the block to a non-empty partial result in place and trust its sizes.
        const auto& prev = input.get_prev();
        if (prev.get_partial_n_rows().has_data() &&
            check_partial_result<method_t>(prev) != input.get_data().get_column_count()) {
            throw invalid_argument(msg::input_data_cc_neq_partial_result_cc());
        }
    }

    void check_postconditions(const Descriptor& params,
                              const input_t& input,
                              const result_t& result) const {
        ONEDAL_ASSERT(result.get_partial_n_rows().get_row_count() == 1);
        ONEDAL_ASSERT(result.get_partial_sum().get_column_count() ==
                      input.get_data().get_column_count());
        ONEDAL_ASSERT(result.get_partial_crossproduct().get_column_count() ==
                      input.get_data().get_column_count());
    }

    template <typename Context>
    auto operator()(const Context& ctx,
                    const Descriptor& desc,
                    const partial_train_input<task_t>& input) const {
        check_preconditions(desc, input);
        const auto result =
            partial_train_ops_dispatcher<Context, float_t, method_t, task_t>()(ctx, desc, input);
        check_postconditions(desc, input, result);
        return result;
    }
};

} // namespace v1

using v1::partial_train_ops;

} // namespace oneapi::dal::pca::detail
