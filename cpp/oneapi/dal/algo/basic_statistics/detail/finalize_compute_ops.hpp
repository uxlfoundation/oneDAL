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

#include "oneapi/dal/algo/basic_statistics/compute_types.hpp"
#include "oneapi/dal/algo/basic_statistics/detail/partial_compute_ops.hpp"
#include "oneapi/dal/detail/error_messages.hpp"

namespace oneapi::dal::basic_statistics::detail {
namespace v1 {

template <typename Context, typename Float, typename Method, typename Task, typename... Options>
struct finalize_compute_ops_dispatcher {
    compute_result<Task> operator()(const Context&,
                                    const descriptor_base<Task>&,
                                    const partial_compute_result<Task>&) const;
};

template <typename Descriptor>
struct finalize_compute_ops {
    using float_t = typename Descriptor::float_t;
    using method_t = typename Descriptor::method_t;
    using task_t = typename Descriptor::task_t;
    using input_t = partial_compute_result<task_t>;
    using result_t = compute_result<task_t>;

    void check_preconditions(const Descriptor& desc, const input_t& input) const {
        using msg = dal::detail::error_messages;
        if (!input.get_partial_n_rows().has_data()) {
            throw domain_error(msg::partial_result_is_empty());
        }
        check_partial_result(input);

        const auto res = desc.get_result_options();
        const auto from_sum = result_options::sum | result_options::mean |
                              result_options::second_order_raw_moment | result_options::variance |
                              result_options::standard_deviation | result_options::variation;
        if ((res.test(result_options::min) && !input.get_partial_min().has_data()) ||
            (res.test(result_options::max) && !input.get_partial_max().has_data()) ||
            (res.test(from_sum) && !input.get_partial_sum().has_data()) ||
            (res.test(result_options::sum_squares) &&
             !input.get_partial_sum_squares().has_data()) ||
            (res.test(result_options::sum_squares_centered) &&
             !input.get_partial_sum_squares_centered().has_data())) {
            throw invalid_argument(msg::partial_result_is_inconsistent());
        }
    }

    void check_postconditions(const Descriptor& params,
                              const input_t& input,
                              const result_t& result) const {}

    template <typename Context>
    auto operator()(const Context& ctx,
                    const Descriptor& desc,
                    const partial_compute_result<task_t>& input) const {
        check_preconditions(desc, input);
        const auto result =
            finalize_compute_ops_dispatcher<Context, float_t, method_t, task_t>()(ctx, desc, input);
        check_postconditions(desc, input, result);
        return result;
    }
};

} // namespace v1

using v1::finalize_compute_ops;

} // namespace oneapi::dal::basic_statistics::detail
