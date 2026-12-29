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

#include "oneapi/dal/algo/dbscan/common.hpp"
#include "oneapi/dal/exceptions.hpp"

#include <cmath>

namespace oneapi::dal::dbscan {
namespace detail {

result_option_id get_responses_id() {
    return result_option_id::make_by_index(0);
}

result_option_id get_core_observation_indices_id() {
    return result_option_id::make_by_index(1);
}

result_option_id get_core_observations_id() {
    return result_option_id::make_by_index(2);
}

result_option_id get_core_flags_id() {
    return result_option_id::make_by_index(3);
}

template <typename Task>
const result_option_id default_result_options = result_options::responses;

namespace v1 {

template <typename Task>
class descriptor_impl : public base {
public:
    std::int64_t min_observations;
    double epsilon;
    bool mem_save_mode;
    distance_metric metric = distance_metric::euclidean;
    double degree = 2.0;
    std::int64_t leaf_size = 30;
    result_option_id result_options = default_result_options<Task>;
};

template <typename Task>
class model_impl : public base {
public:
    table centroids;
};

template <typename Task>
descriptor_base<Task>::descriptor_base() : impl_(new descriptor_impl<Task>{}) {}

template <typename Task>
std::int64_t descriptor_base<Task>::get_min_observations() const {
    return impl_->min_observations;
}

template <typename Task>
double descriptor_base<Task>::get_epsilon() const {
    return impl_->epsilon;
}

template <typename Task>
bool descriptor_base<Task>::get_mem_save_mode() const {
    return impl_->mem_save_mode;
}

template <typename Task>
void descriptor_base<Task>::set_epsilon_impl(double value) {
    if (value <= 0) {
        throw domain_error(dal::detail::error_messages::cluster_count_leq_zero());
    }
    impl_->epsilon = value;
}

template <typename Task>
void descriptor_base<Task>::set_min_observations_impl(std::int64_t value) {
    impl_->min_observations = value;
}

template <typename Task>
void descriptor_base<Task>::set_mem_save_mode_impl(bool value) {
    impl_->mem_save_mode = value;
}

template <typename Task>
distance_metric descriptor_base<Task>::get_metric() const {
    return impl_->metric;
}

template <typename Task>
double descriptor_base<Task>::get_degree() const {
    return impl_->degree;
}

template <typename Task>
void descriptor_base<Task>::set_metric_impl(distance_metric value) {
    impl_->metric = value;
}

template <typename Task>
void descriptor_base<Task>::set_degree_impl(double value) {
    if (!(value > 0.0) || !std::isfinite(value)) {
        throw domain_error(dal::detail::error_messages::invalid_minkowski_degree());
    }
    impl_->degree = value;
}

template <typename Task>
std::int64_t descriptor_base<Task>::get_leaf_size() const {
    return impl_->leaf_size;
}

template <typename Task>
void descriptor_base<Task>::set_leaf_size_impl(std::int64_t value) {
    if (value < 1) {
        throw domain_error(dal::detail::error_messages::dbscan_leaf_size_lt_one());
    }
    impl_->leaf_size = value;
}

template <typename Task>
result_option_id descriptor_base<Task>::get_result_options() const {
    return impl_->result_options;
}

template <typename Task>
void descriptor_base<Task>::set_result_options_impl(const result_option_id& value) {
    using msg = dal::detail::error_messages;
    if (!bool(value)) {
        throw domain_error(msg::empty_set_of_result_options());
    }
    impl_->result_options = value;
}

template class ONEDAL_EXPORT descriptor_base<task::clustering>;

} // namespace v1
} // namespace detail

} // namespace oneapi::dal::dbscan
