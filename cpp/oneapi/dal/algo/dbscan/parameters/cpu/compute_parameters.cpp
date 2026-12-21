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

#include "oneapi/dal/algo/dbscan/parameters/cpu/compute_parameters.hpp"

namespace oneapi::dal::dbscan::parameters {

using dal::backend::context_cpu;

/// Proposes the largest number of columns for which DBSCAN on CPU uses the k-d tree radius
/// search instead of the brute-force pairwise distances.
///
/// A k-d tree prunes fewer pairs as the number of columns grows, while the brute-force cost
/// does not depend on it as much; the measured break-even (2x Intel Xeon Platinum 8480+,
/// all threads) was at 8-10 columns for 50'000 rows, about 12 for 200'000 rows and 14-16 for
/// 500'000-2'000'000 rows (blobs and SUSY), since brute force grows as n^2 and the tree
/// as about n log n. The proposed values stay below the break-even to keep a margin.
///
/// @param[in] ctx          Context that stores the information about the available CPU extensions
/// @param[in] row_count    Number of rows in the input dataset
///
/// @return Largest number of columns to use the k-d tree for; 0 disables it.
std::int64_t propose_kd_tree_max_column_count(const context_cpu& ctx,
                                              const std::int64_t row_count) {
    if (row_count >= 500'000) {
        return 12;
    }
    return row_count >= 100'000 ? 10 : 8;
}

template <typename Float, typename Task>
struct compute_parameters_cpu<Float, method::brute_force, Task> {
    using params_t = detail::compute_parameters<Task>;
    params_t operator()(const context_cpu& ctx,
                        const detail::descriptor_base<Task>& desc,
                        const compute_input<Task>& input) const {
        const auto row_count = input.get_data().get_row_count();
        return params_t{}.set_cpu_kd_tree_max_column_count(
            propose_kd_tree_max_column_count(ctx, row_count));
    }
};

template struct ONEDAL_EXPORT compute_parameters_cpu<float, method::brute_force, task::clustering>;
template struct ONEDAL_EXPORT compute_parameters_cpu<double, method::brute_force, task::clustering>;

} // namespace oneapi::dal::dbscan::parameters
