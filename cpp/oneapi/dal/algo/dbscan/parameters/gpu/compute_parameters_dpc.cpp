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

#include "oneapi/dal/algo/dbscan/parameters/gpu/compute_parameters.hpp"

namespace oneapi::dal::dbscan::parameters {

using dal::backend::context_gpu;

/// The GPU kernel has no hyperparameters; the CPU ones keep their default values.
template <typename Float, typename Task>
struct compute_parameters_gpu<Float, method::brute_force, Task> {
    using params_t = detail::compute_parameters<Task>;
    params_t operator()(const context_gpu& ctx,
                        const detail::descriptor_base<Task>& desc,
                        const compute_input<Task>& input) const {
        return params_t{};
    }
};

template struct ONEDAL_EXPORT compute_parameters_gpu<float, method::brute_force, task::clustering>;
template struct ONEDAL_EXPORT compute_parameters_gpu<double, method::brute_force, task::clustering>;

} // namespace oneapi::dal::dbscan::parameters
