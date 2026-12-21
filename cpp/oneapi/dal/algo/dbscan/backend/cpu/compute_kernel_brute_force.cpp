/*******************************************************************************
* Copyright 2021 Intel Corporation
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

#include <algorithm>
#include <cmath>

#include "oneapi/dal/backend/interop/common.hpp"
#include "oneapi/dal/backend/interop/table_conversion.hpp"
#include "oneapi/dal/algo/dbscan/backend/cpu/compute_kernel.hpp"
#include "oneapi/dal/algo/dbscan/backend/fill_core_flags.hpp"
#include "oneapi/dal/algo/dbscan/backend/cpu/kd_tree_impl.hpp"
#include "oneapi/dal/detail/error_messages.hpp"
#include "oneapi/dal/exceptions.hpp"
#include "oneapi/dal/table/row_accessor.hpp"

#include <daal/src/algorithms/dbscan/dbscan_kernel.h>

namespace oneapi::dal::dbscan::backend {

using dal::backend::context_cpu;

using descriptor_t = detail::descriptor_base<task::clustering>;
using result_t = compute_result<task::clustering>;
using input_t = compute_input<task::clustering>;

namespace daal_dbscan = daal::algorithms::dbscan;
namespace interop = dal::backend::interop;

template <typename Float, daal::internal::CpuType Cpu>
using daal_dbscan_default_dense_t =
    daal_dbscan::internal::DBSCANBatchKernel<Float, daal_dbscan::defaultDense, Cpu>;

template <typename Float, daal::internal::CpuType Cpu>
class dbscan_compute_wrapper {
public:
    template <typename... Args>
    auto compute(bool mem_save_mode, Args&&... args) {
        if (mem_save_mode == false) {
            return daal_dbscan::internal::DBSCANBatchKernel<Float, daal_dbscan::defaultDense, Cpu>{}
                .computeNoMemSave(std::forward<Args>(args)...);
        }
        return daal_dbscan::internal::DBSCANBatchKernel<Float, daal_dbscan::defaultDense, Cpu>{}
            .computeMemSave(std::forward<Args>(args)...);
    }
};

static daal::algorithms::internal::PairwiseDistanceType convert_metric(distance_metric metric) {
    using daal::algorithms::internal::PairwiseDistanceType;
    switch (metric) {
        case distance_metric::euclidean: return PairwiseDistanceType::euclidean;
        case distance_metric::manhattan: return PairwiseDistanceType::manhattan;
        case distance_metric::minkowski: return PairwiseDistanceType::minkowski;
        case distance_metric::chebyshev: return PairwiseDistanceType::chebyshev;
        case distance_metric::cosine: return PairwiseDistanceType::cosine;
    }
    throw invalid_argument(dal::detail::error_messages::unknown_distance_type());
}

template <typename Float>
static result_t call_daal_kernel(const context_cpu& ctx,
                                 const descriptor_t& desc,
                                 const table& data,
                                 const table& weights) {
    const std::int64_t row_count = data.get_row_count();
    const std::int64_t column_count = data.get_column_count();

    const double epsilon = desc.get_epsilon();
    const std::int64_t min_observations = desc.get_min_observations();

    daal_dbscan::Parameter par(epsilon, dal::detail::integral_cast<std::size_t>(min_observations));
    par.memorySavingMode = desc.get_mem_save_mode();
    if (desc.get_result_options().test(result_options::core_observation_indices)) {
        par.resultsToCompute = daal_dbscan::computeCoreIndices;
    }
    else if (desc.get_result_options().test(result_options::core_observations)) {
        par.resultsToCompute = daal_dbscan::computeCoreObservations;
    }
    if (desc.get_result_options().test(result_options::core_observations)) {
        par.resultsToCompute |= daal_dbscan::computeCoreObservations;
    }

    const auto daal_data = interop::convert_to_daal_table<Float>(data);
    const auto daal_weights = interop::convert_to_daal_table<Float>(weights);

    array<int> arr_responses = array<int>::empty(row_count * 1);
    array<int> arr_cluster_count = array<int>::empty(1);

    const auto daal_responses = interop::convert_to_daal_homogen_table(arr_responses, row_count, 1);
    const auto daal_core_observation_indices = interop::empty_daal_homogen_table<int>(1);
    const auto daal_core_observations = interop::empty_daal_homogen_table<Float>(column_count);
    const auto daal_cluster_count = interop::convert_to_daal_homogen_table(arr_cluster_count, 1, 1);

    interop::status_to_exception(interop::call_daal_kernel<Float, dbscan_compute_wrapper>(
        ctx,
        par.memorySavingMode,
        daal_data.get(),
        daal_weights.get(),
        daal_responses.get(),
        daal_cluster_count.get(),
        daal_core_observation_indices.get(),
        daal_core_observations.get(),
        &par,
        convert_metric(desc.get_metric()),
        desc.get_degree()));

    auto core_observation_indices =
        interop::convert_from_daal_homogen_table<int>(daal_core_observation_indices);
    auto core_observations =
        interop::convert_from_daal_homogen_table<Float>(daal_core_observations);
    auto results = result_t()
                       .set_cluster_count(arr_cluster_count[0])
                       .set_result_options(desc.get_result_options());

    if (desc.get_result_options().test(result_options::responses)) {
        results.set_responses(dal::homogen_table::wrap(arr_responses, row_count, 1));
    }
    if (desc.get_result_options().test(result_options::core_flags)) {
        auto arr_core_flags = fill_core_flags(core_observation_indices, row_count);
        results.set_core_flags(dal::homogen_table::wrap(arr_core_flags, row_count, 1));
    }

    if (desc.get_result_options().test(result_options::core_observation_indices)) {
        results.set_core_observation_indices(core_observation_indices);
    }

    if (desc.get_result_options().test(result_options::core_observations)) {
        results.set_core_observations(core_observations);
    }

    return results;
}

/// The k-d tree route supports the Euclidean distance only
static bool is_euclidean(const descriptor_t& desc) {
    return desc.get_metric() == distance_metric::euclidean ||
           (desc.get_metric() == distance_metric::minkowski && desc.get_degree() == 2.0);
}

template <typename Float>
static result_t compute_kd_tree(const context_cpu& ctx,
                                const descriptor_t& desc,
                                const table& data,
                                const table& weights) {
    const std::int64_t row_count = data.get_row_count();
    const std::int64_t column_count = data.get_column_count();

    const auto data_rows = row_accessor<const Float>(data).pull();
    // NaNs violate the partition ordering, and non-finite rows need DAAL's self-membership rule.
    const auto* values = data_rows.get_data();
    if (!std::all_of(values, values + data_rows.get_count(), [](Float x) {
            return std::isfinite(x);
        })) {
        return call_daal_kernel<Float>(ctx, desc, data, weights);
    }
    array<Float> weight_rows;
    if (weights.has_data()) {
        weight_rows = row_accessor<const Float>(weights).pull();
        // Cancellation makes signed weight sums sensitive to tree traversal order.
        const auto* w = weight_rows.get_data();
        if (!std::all_of(w, w + row_count, [](Float x) {
                return x >= Float(0);
            })) {
            return call_daal_kernel<Float>(ctx, desc, data, weights);
        }
    }

    const auto clusters =
        kd_tree::compute<Float>(values,
                                weights.has_data() ? weight_rows.get_data() : nullptr,
                                row_count,
                                column_count,
                                desc.get_epsilon(),
                                static_cast<double>(desc.get_min_observations()));

    const auto& options = desc.get_result_options();
    auto results = result_t().set_cluster_count(clusters.cluster_count).set_result_options(options);

    if (options.test(result_options::responses)) {
        auto arr = array<std::int32_t>::empty(row_count);
        std::copy(clusters.responses.begin(), clusters.responses.end(), arr.get_mutable_data());
        results.set_responses(dal::homogen_table::wrap(arr, row_count, 1));
    }
    if (options.test(result_options::core_flags)) {
        auto arr = array<std::int32_t>::empty(row_count);
        std::copy(clusters.is_core.begin(), clusters.is_core.end(), arr.get_mutable_data());
        results.set_core_flags(dal::homogen_table::wrap(arr, row_count, 1));
    }

    const bool need_indices = options.test(result_options::core_observation_indices);
    const bool need_observations = options.test(result_options::core_observations);
    if (need_indices || need_observations) {
        std::int64_t core_count = 0;
        for (const auto flag : clusters.is_core) {
            core_count += flag;
        }
        if (core_count == 0) {
            // No core observations: empty tables (kind "empty", not a 0 x 0
            // homogen table), as the DAAL kernel returns
            if (need_indices) {
                results.set_core_observation_indices(dal::table{});
            }
            if (need_observations) {
                results.set_core_observations(dal::table{});
            }
            return results;
        }
        auto indices = array<std::int32_t>::empty(core_count);
        auto observations = array<Float>::empty(core_count * column_count);
        auto indices_ptr = indices.get_mutable_data();
        auto observations_ptr = observations.get_mutable_data();
        const Float* data_ptr = data_rows.get_data();
        std::int64_t k = 0;
        for (std::int64_t i = 0; i < row_count; ++i) {
            if (clusters.is_core[i]) {
                indices_ptr[k] = dal::detail::integral_cast<std::int32_t>(i);
                std::copy(data_ptr + i * column_count,
                          data_ptr + (i + 1) * column_count,
                          observations_ptr + k * column_count);
                ++k;
            }
        }
        if (need_indices) {
            results.set_core_observation_indices(dal::homogen_table::wrap(indices, core_count, 1));
        }
        if (need_observations) {
            results.set_core_observations(
                dal::homogen_table::wrap(observations, core_count, column_count));
        }
    }
    return results;
}

template <typename Float>
static result_t compute(const context_cpu& ctx,
                        const descriptor_t& desc,
                        const detail::compute_parameters<task::clustering>& params,
                        const input_t& input) {
    const auto& data = input.get_data();
    if (!desc.get_mem_save_mode() && is_euclidean(desc) &&
        data.get_column_count() <= params.get_cpu_kd_tree_max_column_count()) {
        return compute_kd_tree<Float>(ctx, desc, data, input.get_weights());
    }
    return call_daal_kernel<Float>(ctx, desc, data, input.get_weights());
}

template <typename Float>
struct compute_kernel_cpu<Float, method::brute_force, task::clustering> {
    result_t operator()(const context_cpu& ctx,
                        const descriptor_t& desc,
                        const detail::compute_parameters<task::clustering>& params,
                        const input_t& input) const {
        return compute<Float>(ctx, desc, params, input);
    }
};

template struct compute_kernel_cpu<float, method::brute_force, task::clustering>;
template struct compute_kernel_cpu<double, method::brute_force, task::clustering>;

} // namespace oneapi::dal::dbscan::backend
