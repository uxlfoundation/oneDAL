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

#include <algorithm>
#include <vector>

#include "oneapi/dal/test/engine/common.hpp"
#include "oneapi/dal/algo/kmeans/train.hpp"
#include "oneapi/dal/table/homogen.hpp"
#include "oneapi/dal/table/row_accessor.hpp"
#include "daal/src/services/service_defines.h"

namespace oneapi::dal::kmeans::test {

TEST("adaptive BF16 updates Lloyd centers across iterations", "[kmeans][integration]") {
    constexpr std::int64_t k = 128, d = 64, batch = k + 3;
    const auto copies = GENERATE(1, 16);
    const auto n = copies * batch;
    std::vector<float> x(n * d), c(k * d);
    // The first boundary moves from 50 to 39. Point 48 must change clusters.
    c[d] = 100.f;
    x[d] = 48.f;
    x[2 * d] = 52.f;
    x[3 * d] = 54.f;
    x[4 * d] = 56.f;
    for (std::int64_t i = 2; i < k; ++i) {
        c[i * d + i / 2] = x[(i + 3) * d + i / 2] = i % 2 ? -120.f : 120.f;
    }
    for (int copy = 1; copy < copies; ++copy) {
        std::copy_n(x.data(), batch * d, x.data() + copy * batch * d);
    }
    struct restore_precision {
        daal::internal::Float32MatmulPrecision old = daal_get_float32_matmul_precision();
        ~restore_precision() {
            daal_set_float32_matmul_precision(old);
        }
    } restore;
    daal_set_float32_matmul_precision(daal::internal::Float32MatmulPrecision::adaptive_bf16);
    const auto desc = descriptor<float>().set_cluster_count(k).set_max_iteration_count(5);
    const auto result =
        dal::train(desc, homogen_table::wrap(x.data(), n, d), homogen_table::wrap(c.data(), k, d));
    const auto centers = row_accessor<const float>(result.get_model().get_centroids()).pull();
    REQUIRE(centers[0] == 0.f);
    REQUIRE(centers[d] == 52.5f);
    for (std::int64_t i = 2 * d; i < k * d; ++i) {
        REQUIRE(centers[i] == c[i]);
    }
    const auto labels = row_accessor<const std::int32_t>(result.get_responses()).pull();
    for (std::int64_t i = 0; i < n; ++i) {
        const auto j = i % batch;
        REQUIRE(labels[i] == (j == 0 ? 0 : (j < 5 ? 1 : j - 3)));
    }
}

} // namespace oneapi::dal::kmeans::test
