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

#pragma once

#include <optional>
#include <type_traits>
#include "oneapi/dal/detail/parameters/system_parameters.hpp"
#include "oneapi/dal/backend/interop/error_converter.hpp"
#include <daal/src/algorithms/service_gemm_parameters.h>
#include "oneapi/dal/detail/cpu.hpp"

namespace oneapi::dal::backend::interop {

template <typename Float>
inline std::optional<daal::internal::GemmHyperparameter> select_gemm_parameters(
    daal::internal::AdaptiveWorkload workload,
    std::int64_t rows,
    std::int64_t features,
    std::int64_t columns = 0) {
#if defined(TARGET_X86_64)
    using namespace daal::internal;
    if constexpr (std::is_same_v<Float, float>) {
        static const bool amx =
            dal::detail::detect_cpu_features() & std::uint64_t(dal::detail::cpu_feature::amx_bf16);
        if (amx && features >= 64 && features <= 16384 && rows >= 128) {
            const dal::detail::system_parameters sys;
            const auto p = AdaptiveGemmParameters::select(workload,
                                                          rows,
                                                          features,
                                                          sys.get_max_number_of_threads(),
                                                          sys.get_l2_cache_size(),
                                                          columns);
            using hp = GemmHyperparameter;
            hp result;
            auto status = result.setValue(hp::queryBlock, p.queryBlock);
            status |= result.setValue(hp::trainBlock, p.trainBlock);
            status |= result.setValue(hp::coldQueries, p.coldQueries);
            status |= result.setValue(hp::warmQueries, p.warmQueries);
            status |= result.setValue(hp::minRows, p.minRows);
            status |= result.setValue(hp::minColumns, p.minColumns);
            status |= result.setValue(hp::maxProducts, p.maxProducts);
            status_to_exception(status);
            return result;
        }
    }
#else
    (void)workload;
    (void)rows;
    (void)features;
    (void)columns;
#endif
    return std::nullopt;
}

} // namespace oneapi::dal::backend::interop
