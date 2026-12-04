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
#include "oneapi/dal/detail/error_messages.hpp"

namespace oneapi::dal::basic_statistics::detail {
namespace v1 {

template <typename Context, typename Float, typename Method, typename Task, typename... Options>
struct partial_compute_ops_dispatcher {
    partial_compute_result<Task> operator()(const Context&,
                                            const descriptor_base<Task>&,
                                            const partial_compute_input<Task>&) const;
};

/// Which groups of partial statistics have to be accumulated across `partial_compute`
/// calls to satisfy the result options of `desc`. min/max are carried as a pair, and the
/// sums triplet is accumulated as a unit, because finalize derives mean, variance,
/// standard deviation, variation and the second order raw moment from it.
struct required_partials {
    bool min_max;
    bool sums;
};

/// @param[in] desc  The descriptor whose result options are read
/// @return           The groups that a partial result for `desc` holds
template <typename Task>
inline required_partials get_required_partials(const descriptor_base<Task>& desc) {
    const auto res_op = desc.get_result_options();
    const bool min_max = res_op.test(result_options::min) || res_op.test(result_options::max);
    const bool sums =
        res_op.test(result_options::sum) || res_op.test(result_options::sum_squares) ||
        res_op.test(result_options::sum_squares_centered) || res_op.test(result_options::mean) ||
        res_op.test(result_options::variance) ||
        res_op.test(result_options::second_order_raw_moment) ||
        res_op.test(result_options::standard_deviation) || res_op.test(result_options::variation);
    // A partial result with neither group written is useless: `finalize_compute` would read
    // an empty table for whatever it is asked for. Fall back to the sums, which are what
    // all but two of the result options are derived from.
    return { min_max, sums || !min_max };
}

/// Throws if a non-empty partial result lacks a group of statistics that the kernels read
/// for `desc`; see `get_required_partials`.
///
/// @param[in] desc     The descriptor of the step that reads the partial result
/// @param[in] partial  A partial result with `partial_n_rows` set
template <typename Task>
inline void check_required_partials(const descriptor_base<Task>& desc,
                                    const partial_compute_result<Task>& partial) {
    const auto required = get_required_partials(desc);
    const bool has_min_max =
        partial.get_partial_min().has_data() && partial.get_partial_max().has_data();
    const bool has_sums = partial.get_partial_sum().has_data() &&
                          partial.get_partial_sum_squares().has_data() &&
                          partial.get_partial_sum_squares_centered().has_data();
    if ((required.min_max && !has_min_max) || (required.sums && !has_sums)) {
        throw invalid_argument(dal::detail::error_messages::partial_result_is_inconsistent());
    }
}

/// Checks that the tables of a non-empty partial result have consistent sizes.
///
/// @param[in] partial  A partial result with `partial_n_rows` set
/// @return             The column count of its statistics, or -1 if none is present
template <typename Task>
inline std::int64_t check_partial_result(const partial_compute_result<Task>& partial) {
    using msg = dal::detail::error_messages;
    const auto& n_rows = partial.get_partial_n_rows();
    if (n_rows.get_row_count() != 1 || n_rows.get_column_count() != 1) {
        throw invalid_argument(msg::partial_result_is_inconsistent());
    }
    std::int64_t column_count = -1;
    for (const table* statistic : { &partial.get_partial_min(),
                                    &partial.get_partial_max(),
                                    &partial.get_partial_sum(),
                                    &partial.get_partial_sum_squares(),
                                    &partial.get_partial_sum_squares_centered() }) {
        if (!statistic->has_data()) {
            continue;
        }
        if (column_count < 0) {
            column_count = statistic->get_column_count();
        }
        if (statistic->get_row_count() != 1 || statistic->get_column_count() != column_count) {
            throw invalid_argument(msg::partial_result_is_inconsistent());
        }
    }
    return column_count;
}

template <typename Descriptor>
struct partial_compute_ops {
    using float_t = typename Descriptor::float_t;
    using method_t = typename Descriptor::method_t;
    using task_t = typename Descriptor::task_t;
    using input_t = partial_compute_input<task_t>;
    using result_t = partial_compute_result<task_t>;

    void check_preconditions(const Descriptor& params, const input_t& input) const {
        using msg = dal::detail::error_messages;
        const auto& data = input.get_data();
        if (!input.get_data().has_data()) {
            throw domain_error(msg::input_data_is_empty());
        }
        const auto& weights = input.get_weights();
        if (weights.has_data()) {
            const auto r_count = weights.get_row_count();
            if (r_count != data.get_row_count())
                throw domain_error(msg::weight_dimension_doesnt_match_data_dimension());

            const auto c_count = weights.get_column_count();
            if (c_count != std::int64_t(1))
                throw domain_error(msg::weights_column_count_ne_1());
        }

        // The kernels update a non-empty partial result in place and trust its sizes.
        const auto& prev = input.get_prev();
        if (prev.get_partial_n_rows().has_data()) {
            check_required_partials(params, prev);
            const std::int64_t column_count = check_partial_result(prev);
            if (column_count >= 0 && column_count != data.get_column_count()) {
                throw invalid_argument(msg::input_data_cc_neq_partial_result_cc());
            }
        }
    }

    void check_postconditions(const Descriptor& params,
                              const input_t& input,
                              const result_t& result) const {
        ONEDAL_ASSERT(result.get_partial_n_rows().get_row_count() == 1);
        ONEDAL_ASSERT(result.get_partial_n_rows().get_column_count() == 1);
    }

    template <typename Context>
    auto operator()(const Context& ctx,
                    const Descriptor& desc,
                    const partial_compute_input<task_t>& input) const {
        check_preconditions(desc, input);
        const auto result =
            partial_compute_ops_dispatcher<Context, float_t, method_t, task_t>()(ctx, desc, input);
        check_postconditions(desc, input, result);
        return result;
    }
};

} // namespace v1

using v1::get_required_partials;
using v1::partial_compute_ops;
using v1::required_partials;

} // namespace oneapi::dal::basic_statistics::detail
