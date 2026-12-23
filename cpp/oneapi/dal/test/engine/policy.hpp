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

// Benchmarks include this header, so it must not include Catch2: its BENCHMARK macro clashes with Google Benchmark.
#include <memory>
#include <utility>

#include "oneapi/dal/train.hpp"
#include "oneapi/dal/infer.hpp"
#include "oneapi/dal/compute.hpp"
#include "oneapi/dal/partial_compute.hpp"
#include "oneapi/dal/finalize_compute.hpp"
#include "oneapi/dal/partial_train.hpp"
#include "oneapi/dal/finalize_train.hpp"
#include "oneapi/dal/exceptions.hpp"

#ifdef ONEDAL_DATA_PARALLEL
#include <sycl/sycl.hpp>
#endif

namespace oneapi::dal::test::engine {

class host_test_policy {
public:
    bool is_cpu() const {
        return true;
    }

    bool is_gpu() const {
        return false;
    }

    bool has_native_float64() const {
        return true;
    }
};

template <typename... Args>
inline auto train(host_test_policy& policy, Args&&... args) {
    return dal::train(std::forward<Args>(args)...);
}

template <typename... Args>
inline auto infer(host_test_policy& policy, Args&&... args) {
    return dal::infer(std::forward<Args>(args)...);
}

template <typename... Args>
inline auto compute(host_test_policy& policy, Args&&... args) {
    return dal::compute(std::forward<Args>(args)...);
}

template <typename... Args>
inline auto partial_compute(host_test_policy& policy, Args&&... args) {
    return dal::partial_compute(std::forward<Args>(args)...);
}

template <typename... Args>
inline auto finalize_compute(host_test_policy& policy, Args&&... args) {
    return dal::finalize_compute(std::forward<Args>(args)...);
}

template <typename... Args>
inline auto partial_train(host_test_policy& policy, Args&&... args) {
    return dal::partial_train(std::forward<Args>(args)...);
}

template <typename... Args>
inline auto finalize_train(host_test_policy& policy, Args&&... args) {
    return dal::finalize_train(std::forward<Args>(args)...);
}
#ifdef ONEDAL_DATA_PARALLEL
class test_queue_provider {
public:
    static test_queue_provider& get_instance();

    sycl::queue& get_global_queue() const {
        if (!queue_) {
            throw internal_error{ "Test queue provider is not initialized" };
        }
        return *queue_;
    }

    void init(const sycl::queue& queue) {
        queue_.reset(new sycl::queue{ queue });
    }

    void reset() {
        queue_.reset();
    }

private:
    test_queue_provider() = default;

    std::unique_ptr<sycl::queue> queue_;
};

inline const sycl::queue& get_global_queue() {
    return test_queue_provider::get_instance().get_global_queue();
}

class device_test_policy {
public:
    device_test_policy(const sycl::queue& queue) : queue_(queue) {}

    device_test_policy() : queue_(get_global_queue()) {}

    sycl::queue& get_queue() {
        return queue_;
    }

    bool is_cpu() const {
        return queue_.get_device().is_cpu();
    }

    bool is_gpu() const {
        return queue_.get_device().is_gpu();
    }

    bool has_native_float64() const;

private:
    sycl::queue queue_;
};

template <typename... Args>
inline auto train(device_test_policy& policy, Args&&... args) {
    return dal::train(policy.get_queue(), std::forward<Args>(args)...);
}

template <typename... Args>
inline auto infer(device_test_policy& policy, Args&&... args) {
    return dal::infer(policy.get_queue(), std::forward<Args>(args)...);
}

template <typename... Args>
inline auto compute(device_test_policy& policy, Args&&... args) {
    return dal::compute(policy.get_queue(), std::forward<Args>(args)...);
}

template <typename... Args>
inline auto partial_compute(device_test_policy& policy, Args&&... args) {
    return dal::partial_compute(policy.get_queue(), std::forward<Args>(args)...);
}

template <typename... Args>
inline auto finalize_compute(device_test_policy& policy, Args&&... args) {
    return dal::finalize_compute(policy.get_queue(), std::forward<Args>(args)...);
}

template <typename... Args>
inline auto partial_train(device_test_policy& policy, Args&&... args) {
    return dal::partial_train(policy.get_queue(), std::forward<Args>(args)...);
}

template <typename... Args>
inline auto finalize_train(device_test_policy& policy, Args&&... args) {
    return dal::finalize_train(policy.get_queue(), std::forward<Args>(args)...);
}
#endif

} // namespace oneapi::dal::test::engine
