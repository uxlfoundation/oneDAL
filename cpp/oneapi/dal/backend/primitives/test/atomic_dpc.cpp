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

#include "oneapi/dal/array.hpp"
#include "oneapi/dal/backend/atomic.hpp"
#include "oneapi/dal/backend/common.hpp"
#include "oneapi/dal/test/engine/common.hpp"

namespace oneapi::dal::backend::test {

TEMPLATE_TEST("atomic_local_add sums the addends of a work-group", "[atomic]", float, double) {
    DECLARE_TEST_POLICY(policy);
    auto& q = policy.get_queue();
    SKIP_IF((std::is_same_v<TestType, double> && !q.get_device().has(sycl::aspect::fp64)));

    constexpr std::int64_t group_count = 16;
    const std::int64_t wg_size = device_max_wg_size(q);

    auto sums = array<TestType>::zeros(q, group_count);
    TestType* const sums_ptr = sums.get_mutable_data();

    q.submit([&](sycl::handler& cgh) {
         sycl::local_accessor<TestType, 1> local_sum(1, cgh);
         cgh.parallel_for(
             sycl::nd_range<1>(group_count * wg_size, wg_size),
             [=](sycl::nd_item<1> item) {
                 TestType* const local_ptr =
                     local_sum.template get_multi_ptr<sycl::access::decorated::yes>().get_raw();
                 if (item.get_local_id(0) == 0) {
                     local_ptr[0] = 0;
                 }
                 sycl::group_barrier(item.get_group());
                 atomic_local_add(local_ptr, TestType(1));
                 sycl::group_barrier(item.get_group());
                 if (item.get_local_id(0) == 0) {
                     sums_ptr[item.get_group(0)] = local_ptr[0];
                 }
             });
     }).wait_and_throw();

    for (std::int64_t i = 0; i < group_count; i++) {
        CAPTURE(i);
        REQUIRE(sums[i] == TestType(wg_size));
    }
}

} // namespace oneapi::dal::backend::test
