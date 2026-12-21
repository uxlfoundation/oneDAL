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

#include "oneapi/dal/algo/dbscan/compute_types.hpp"
#include "oneapi/dal/detail/error_messages.hpp"

#include <type_traits>

namespace oneapi::dal::dbscan::detail {
namespace v1 {

template <typename Context, typename Float, typename Method, typename Task, typename... Options>
struct compute_ops_dispatcher {
    compute_result<Task> operator()(const Context&,
                                    const descriptor_base<Task>&,
                                    const compute_input<Task>&) const;
};

template <typename Descriptor>
struct compute_ops {
    using float_t = typename Descriptor::float_t;
    using method_t = typename Descriptor::method_t;
    using task_t = typename Descriptor::task_t;
    using input_t = compute_input<task_t>;
    using result_t = compute_result<task_t>;

    void check_preconditions(const Descriptor& params, const input_t& input) const {
        using msg = dal::detail::error_messages;

        if (!(input.get_data().has_data())) {
            throw invalid_argument(msg::input_data_is_empty());
        }
        if (input.get_weights().has_data()) {
            if (input.get_weights().get_row_count() != 0 &&
                input.get_weights().get_row_count() != input.get_data().get_row_count()) {
                throw invalid_argument(msg::input_data_rc_neq_input_weights_rc());
            }
            if (input.get_weights().get_column_count() != 1) {
                throw invalid_argument(msg::weights_column_count_ne_1());
            }
        }
        if constexpr (!std::is_same_v<method_t, method::brute_force>) {
            // The tree bounds need a metric; cosine and Minkowski below degree 1 are not.
            if (params.get_metric() == distance_metric::cosine ||
                (params.get_metric() == distance_metric::minkowski && params.get_degree() < 1.0)) {
                throw invalid_argument(msg::dbscan_metric_not_compatible_with_tree_methods());
            }
        }
    }

    void check_postconditions(const Descriptor& params,
                              const input_t& input,
                              const result_t& result) const {}

    template <typename Context>
    auto operator()(const Context& ctx, const Descriptor& desc, const input_t& input) const {
        check_preconditions(desc, input);
        const auto result =
            compute_ops_dispatcher<Context, float_t, method_t, task_t>()(ctx, desc, input);
        check_postconditions(desc, input, result);
        return result;
    }
};

} // namespace v1

using v1::compute_ops;

} // namespace oneapi::dal::dbscan::detail
