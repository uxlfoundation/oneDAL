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

#pragma once

#include "oneapi/dal/test/engine/common.hpp"
#include "oneapi/dal/test/engine/spmd.hpp"
#include "oneapi/dal/test/engine/dataframe.hpp"
#include "oneapi/dal/test/engine/thread_communicator.hpp"

#include "oneapi/dal/detail/memory.hpp"
#include "oneapi/dal/table/homogen.hpp"
#include "oneapi/dal/table/row_accessor.hpp"

namespace oneapi::dal::test::engine {

class policy_fixture {
public:
    auto& get_policy() {
        return policy_;
    }

#ifdef ONEDAL_DATA_PARALLEL
    sycl::queue& get_queue() {
        return policy_.get_queue();
    }
#endif

    table get_device_table(const dataframe& df, const table_id& id) {
        // If test is running in data parallel mode, then the table should be created on device
        // Otherwise, the table should be created on host
#ifdef ONEDAL_DATA_PARALLEL
        return df.get_table(this->get_policy(), id, sycl::usm::alloc::device);
#else
        return df.get_table(this->get_policy(), id);
#endif
    }

private:
    DECLARE_TEST_POLICY(policy_);
};

class algo_fixture : public policy_fixture {
public:
    template <typename... Args>
    auto train(Args&&... args) {
        return oneapi::dal::test::engine::train(get_policy(), std::forward<Args>(args)...);
    }

    template <class Descriptor, class Parameters, typename... Args>
    auto train_with_parameters(Parameters params, Descriptor descriptor, Args&&... args) {
        return oneapi::dal::test::engine::train(get_policy(),
                                                descriptor,
                                                params,
                                                std::forward<Args>(args)...);
    }

    template <typename... Args>
    auto infer(Args&&... args) {
        return oneapi::dal::test::engine::infer(get_policy(), std::forward<Args>(args)...);
    }

    template <typename... Args>
    auto compute(Args&&... args) {
        return oneapi::dal::test::engine::compute(get_policy(), std::forward<Args>(args)...);
    }

    template <typename... Args>
    auto partial_compute(Args&&... args) {
        return oneapi::dal::test::engine::partial_compute(get_policy(),
                                                          std::forward<Args>(args)...);
    }

    template <typename... Args>
    auto finalize_compute(Args&&... args) {
        return oneapi::dal::test::engine::finalize_compute(get_policy(),
                                                           std::forward<Args>(args)...);
    }

    template <typename... Args>
    auto partial_train(Args&&... args) {
        return oneapi::dal::test::engine::partial_train(get_policy(), std::forward<Args>(args)...);
    }

    template <class Descriptor, class Parameters, typename... Args>
    auto partial_train_with_parameters(Parameters params, Descriptor descriptor, Args&&... args) {
        return oneapi::dal::test::engine::partial_train(get_policy(),
                                                        descriptor,
                                                        params,
                                                        std::forward<Args>(args)...);
    }

    template <typename... Args>
    auto finalize_train(Args&&... args) {
        return oneapi::dal::test::engine::finalize_train(get_policy(), std::forward<Args>(args)...);
    }
};

template <typename Float>
class float_algo_fixture : public algo_fixture {
public:
    using float_t = Float;

    bool not_float64_friendly() {
        constexpr bool is_double = std::is_same_v<Float, double>;
        return is_double && !this->get_policy().has_native_float64();
    }

    table_id get_homogen_table_id() const {
        return table_id::homogen<Float>();
    }
};

template <typename TestType, typename Derived>
class crtp_base_algo_fixture : public float_algo_fixture<std::tuple_element_t<0, TestType>> {
public:
    using base_t = float_algo_fixture<std::tuple_element_t<0, TestType>>;
    using float_t = std::tuple_element_t<0, TestType>;
    using derived_t = Derived;

    template <typename... Args>
    auto train(Args&&... args) {
        return derived().train_override(std::forward<Args>(args)...);
    }

    template <typename... Args>
    auto infer(Args&&... args) {
        return derived().infer_override(std::forward<Args>(args)...);
    }

    template <typename... Args>
    auto compute(Args&&... args) {
        return derived().compute_override(std::forward<Args>(args)...);
    }

    template <typename... Args>
    auto partial_compute(Args&&... args) {
        return derived().partial_compute_override(std::forward<Args>(args)...);
    }

    template <typename... Args>
    auto finalize_compute(Args&&... args) {
        return derived().finalize_compute_override(std::forward<Args>(args)...);
    }

    template <typename... Args>
    auto partial_train(Args&&... args) {
        return derived().partial_train_override(std::forward<Args>(args)...);
    }

    template <typename... Args>
    auto finalize_train(Args&&... args) {
        return derived().finalize_train_override(std::forward<Args>(args)...);
    }

    template <typename... Args>
    auto split_train_input(Args&&... args) {
        return derived().split_train_input_override(std::forward<Args>(args)...);
    }

    template <typename... Args>
    auto merge_train_result(Args&&... args) {
        return derived().merge_train_result_override(std::forward<Args>(args)...);
    }

    template <typename... Args>
    auto split_finalize_train_input(Args&&... args) {
        return derived().split_finalize_train_input_override(std::forward<Args>(args)...);
    }

    template <typename... Args>
    auto merge_finalize_train_result(Args&&... args) {
        return derived().merge_finalize_train_result_override(std::forward<Args>(args)...);
    }

    template <typename... Args>
    auto split_compute_input(Args&&... args) {
        return derived().split_compute_input_override(std::forward<Args>(args)...);
    }

    template <typename... Args>
    auto merge_compute_result(Args&&... args) {
        return derived().merge_compute_result_override(std::forward<Args>(args)...);
    }

    template <typename... Args>
    auto split_finalize_compute_input(Args&&... args) {
        return derived().split_finalize_compute_input_override(std::forward<Args>(args)...);
    }

    template <typename... Args>
    auto merge_finalize_compute_result(Args&&... args) {
        return derived().merge_finalize_compute_result_override(std::forward<Args>(args)...);
    }

    template <typename... Args>
    auto split_infer_input(Args&&... args) {
        return derived().split_infer_input_override(std::forward<Args>(args)...);
    }

    template <typename... Args>
    auto merge_infer_result(Args&&... args) {
        return derived().merge_infer_result_override(std::forward<Args>(args)...);
    }

    template <typename... Args>
    auto train_override(Args&&... args) {
        return base_t::train(std::forward<Args>(args)...);
    }

    template <typename... Args>
    auto infer_override(Args&&... args) {
        return base_t::infer(std::forward<Args>(args)...);
    }

    template <typename... Args>
    auto compute_override(Args&&... args) {
        return base_t::compute(std::forward<Args>(args)...);
    }

    template <typename... Args>
    auto partial_compute_override(Args&&... args) {
        return base_t::partial_compute(std::forward<Args>(args)...);
    }

    template <typename... Args>
    auto finalize_compute_override(Args&&... args) {
        return base_t::finalize_compute(std::forward<Args>(args)...);
    }

    template <typename... Args>
    auto partial_train_override(Args&&... args) {
        return base_t::partial_train(std::forward<Args>(args)...);
    }

    template <typename... Args>
    auto finalize_train_override(Args&&... args) {
        return base_t::finalize_train(std::forward<Args>(args)...);
    }

    template <typename... Args>
    auto split_train_input_override(Args&&... args) {
        ONEDAL_ASSERT(!"This method must be overriden in the derived class");
    }

    template <typename... Args>
    auto merge_train_result_override(Args&&... args) {
        ONEDAL_ASSERT(!"This method must be overriden in the derived class");
    }

    template <typename... Args>
    auto split_compute_input_override(Args&&... args) {
        ONEDAL_ASSERT(!"This method must be overriden in the derived class");
    }

    template <typename... Args>
    auto merge_compute_result_override(Args&&... args) {
        ONEDAL_ASSERT(!"This method must be overriden in the derived class");
    }

    template <typename... Args>
    auto split_finalize_compute_input_override(Args&&... args) {
        ONEDAL_ASSERT(!"This method must be overriden in the derived class");
    }

    template <typename... Args>
    auto merge_finalize_compute_result_override(Args&&... args) {
        ONEDAL_ASSERT(!"This method must be overriden in the derived class");
    }

    template <typename... Args>
    auto split_infer_input_override(Args&&... args) {
        ONEDAL_ASSERT(!"This method must be overriden in the derived class");
    }

    template <typename... Args>
    auto merge_infer_result_override(Args&&... args) {
        ONEDAL_ASSERT(!"This method must be overriden in the derived class");
    }

    Derived& derived() {
        return *(static_cast<Derived*>(this));
    }
};

template <typename TestType, typename Derived>
class crtp_algo_fixture : public crtp_base_algo_fixture<TestType, Derived> {
    using crtp_base_algo_fixture<TestType, Derived>::derived;

public:
    //    using crtp_base_algo_fixture<TestType, Derived>::not_float64_friendly;
    template <typename Descriptor, typename... Args>
    auto train_via_spmd_threads(std::int64_t thread_count, const Descriptor& desc, Args&&... args) {
        ONEDAL_ASSERT(thread_count > 0);

        CAPTURE(thread_count);

#ifdef ONEDAL_DATA_PARALLEL
        using comm_t = thread_communicator<spmd::device_memory_access::usm>;
        comm_t comm{ this->get_queue(), thread_count };
#else
        using comm_t = thread_communicator<spmd::device_memory_access::none>;
        comm_t comm{ thread_count };
#endif
        const auto input_per_rank =
            this->split_train_input(thread_count, std::forward<Args>(args)...);
        ONEDAL_ASSERT(input_per_rank.size() ==
                      dal::detail::integral_cast<std::size_t>(thread_count));

        const auto results = comm.map([&](std::int64_t rank) {
            return dal::test::engine::spmd_train(this->get_policy(),
                                                 comm,
                                                 desc,
                                                 input_per_rank[rank]);
        });
        ONEDAL_ASSERT(results.size() == dal::detail::integral_cast<std::size_t>(thread_count));

        return results;
    }

    template <typename Descriptor, typename... Args>
    auto train_via_spmd_threads_and_merge(std::int64_t thread_count,
                                          const Descriptor& desc,
                                          Args&&... args) {
        const auto results = this->train_via_spmd_threads( //
            thread_count,
            desc,
            std::forward<Args>(args)...);

        return this->merge_train_result(results);
    }

    template <typename Descriptor, typename... Args>
    auto finalize_train_via_spmd_threads(std::int64_t thread_count,
                                         const Descriptor& desc,
                                         Args&&... args) {
        ONEDAL_ASSERT(thread_count > 0);

        CAPTURE(thread_count);
#ifdef ONEDAL_DATA_PARALLEL
        using comm_t = thread_communicator<spmd::device_memory_access::usm>;
        comm_t comm{ this->get_queue(), thread_count };
#else
        using comm_t = thread_communicator<spmd::device_memory_access::none>;
        comm_t comm{ thread_count };
#endif

        const auto input_per_rank =
            this->split_finalize_train_input(thread_count, std::forward<Args>(args)...);
        ONEDAL_ASSERT(input_per_rank.size() ==
                      dal::detail::integral_cast<std::size_t>(thread_count));

        const auto results = comm.map([&](std::int64_t rank) {
            return dal::test::engine::spmd_finalize_train(this->get_policy(),
                                                          comm,
                                                          desc,
                                                          input_per_rank[rank]);
        });
        ONEDAL_ASSERT(results.size() == dal::detail::integral_cast<std::size_t>(thread_count));

        return results;
    }

    template <typename Descriptor, typename... Args>
    auto finalize_train_via_spmd_threads_and_merge(std::int64_t thread_count,
                                                   const Descriptor& desc,
                                                   Args&&... args) {
        const auto results = this->finalize_train_via_spmd_threads( //
            thread_count,
            desc,
            std::forward<Args>(args)...);

        return this->merge_finalize_train_result(results);
    }

    template <typename Descriptor, typename... Args>
    auto compute_via_spmd_threads(std::int64_t thread_count,
                                  const Descriptor& desc,
                                  Args&&... args) {
        ONEDAL_ASSERT(thread_count > 0);

        CAPTURE(thread_count);
#ifdef ONEDAL_DATA_PARALLEL
        using comm_t = thread_communicator<spmd::device_memory_access::usm>;
        comm_t comm{ this->get_queue(), thread_count };
#else
        using comm_t = thread_communicator<spmd::device_memory_access::none>;
        comm_t comm{ thread_count };
#endif

        const auto input_per_rank =
            this->split_compute_input(thread_count, std::forward<Args>(args)...);
        ONEDAL_ASSERT(input_per_rank.size() ==
                      dal::detail::integral_cast<std::size_t>(thread_count));

        const auto results = comm.map([&](std::int64_t rank) {
            return dal::test::engine::spmd_compute(this->get_policy(),
                                                   comm,
                                                   desc,
                                                   input_per_rank[rank]);
        });
        ONEDAL_ASSERT(results.size() == dal::detail::integral_cast<std::size_t>(thread_count));

        return results;
    }

    template <typename Descriptor, typename... Args>
    auto compute_via_spmd_threads_and_merge(std::int64_t thread_count,
                                            const Descriptor& desc,
                                            Args&&... args) {
        const auto results = this->compute_via_spmd_threads( //
            thread_count,
            desc,
            std::forward<Args>(args)...);

        return this->merge_compute_result(results);
    }

    template <typename Descriptor, typename... Args>
    auto finalize_compute_via_spmd_threads(std::int64_t thread_count,
                                           const Descriptor& desc,
                                           Args&&... args) {
        ONEDAL_ASSERT(thread_count > 0);

        CAPTURE(thread_count);
#ifdef ONEDAL_DATA_PARALLEL
        using comm_t = thread_communicator<spmd::device_memory_access::usm>;
        comm_t comm{ this->get_queue(), thread_count };
#else
        using comm_t = thread_communicator<spmd::device_memory_access::none>;
        comm_t comm{ thread_count };
#endif

        const auto input_per_rank =
            this->split_finalize_compute_input(thread_count, std::forward<Args>(args)...);
        ONEDAL_ASSERT(input_per_rank.size() ==
                      dal::detail::integral_cast<std::size_t>(thread_count));

        const auto results = comm.map([&](std::int64_t rank) {
            return dal::test::engine::spmd_finalize_compute(this->get_policy(),
                                                            comm,
                                                            desc,
                                                            input_per_rank[rank]);
        });
        ONEDAL_ASSERT(results.size() == dal::detail::integral_cast<std::size_t>(thread_count));

        return results;
    }

    template <typename Descriptor, typename... Args>
    auto finalize_compute_via_spmd_threads_and_merge(std::int64_t thread_count,
                                                     const Descriptor& desc,
                                                     Args&&... args) {
        const auto results = this->finalize_compute_via_spmd_threads( //
            thread_count,
            desc,
            std::forward<Args>(args)...);

        return this->merge_finalize_compute_result(results);
    }

    template <typename Descriptor, typename... Args>
    auto infer_via_spmd_threads(std::int64_t thread_count, const Descriptor& desc, Args&&... args) {
        ONEDAL_ASSERT(thread_count > 0);

        CAPTURE(thread_count);
#ifdef ONEDAL_DATA_PARALLEL
        using comm_t = thread_communicator<spmd::device_memory_access::usm>;
        comm_t comm{ this->get_queue(), thread_count };
#else
        using comm_t = thread_communicator<spmd::device_memory_access::none>;
        comm_t comm{ thread_count };
#endif

        const auto input_per_rank =
            this->split_infer_input(thread_count, std::forward<Args>(args)...);
        ONEDAL_ASSERT(input_per_rank.size() ==
                      dal::detail::integral_cast<std::size_t>(thread_count));

        const auto results = comm.map([&](std::int64_t rank) {
            return dal::test::engine::spmd_infer(this->get_policy(),
                                                 comm,
                                                 desc,
                                                 input_per_rank[rank]);
        });
        ONEDAL_ASSERT(results.size() == dal::detail::integral_cast<std::size_t>(thread_count));

        return results;
    }

    template <typename Descriptor, typename... Args>
    auto infer_via_spmd_threads_and_merge(std::int64_t thread_count,
                                          const Descriptor& desc,
                                          Args&&... args) {
        const auto results = this->infer_via_spmd_threads( //
            thread_count,
            desc,
            std::forward<Args>(args)...);

        return this->merge_infer_result(results);
    }

    /// The communicator of the SPMD backend `Backend`, such as `spmd::backend::mpi`, with the
    /// ranks the test was launched with. A DPC++ build gets it on the queue of the test.
    template <typename Backend>
    auto& get_spmd_communicator() {
        // One per process, never destroyed: oneCCL needs about half a second to create one, and
        // it could not be destroyed after the `MPI_Finalize` at the end of the run.
#ifdef ONEDAL_DATA_PARALLEL
        static auto* const comm = new auto(spmd::make_communicator<Backend>(this->get_queue()));
#else
        static auto* const comm = new auto(spmd::make_communicator<Backend>());
#endif
        return *comm;
    }

    /// Trains on the part of the input that belongs to the rank of the calling process.
    ///
    /// @param[in] comm  Communicator between the ranks
    /// @param[in] desc  Descriptor of the algorithm
    /// @param[in] args  The whole input, the same on every rank
    template <typename Communicator, typename Descriptor, typename... Args>
    auto train_on_rank(Communicator& comm, const Descriptor& desc, Args&&... args) {
        const auto input_per_rank =
            this->split_train_input(comm.get_rank_count(), std::forward<Args>(args)...);
        return dal::preview::train(comm, desc, input_per_rank.at(comm.get_rank()));
    }

    /// Computes on the part of the input that belongs to the rank of the calling process.
    ///
    /// @param[in] comm  Communicator between the ranks
    /// @param[in] desc  Descriptor of the algorithm
    /// @param[in] args  The whole input, the same on every rank
    template <typename Communicator, typename Descriptor, typename... Args>
    auto compute_on_rank(Communicator& comm, const Descriptor& desc, Args&&... args) {
        const auto input_per_rank =
            this->split_compute_input(comm.get_rank_count(), std::forward<Args>(args)...);
        return dal::preview::compute(comm, desc, input_per_rank.at(comm.get_rank()));
    }

#ifdef ONEDAL_DATA_PARALLEL
    /// Gathers the one-column tables the ranks hold into one table, in rank order.
    ///
    /// @param[in] comm   Communicator between the ranks
    /// @param[in] local  The rows of the calling rank
    ///
    /// @return The rows of all ranks, the same table on every rank
    template <typename Communicator>
    table gather_column(Communicator& comm, const table& local) {
        using float_t = std::tuple_element_t<0, TestType>;
        ONEDAL_ASSERT(local.get_column_count() == 1);
        auto& queue = this->get_queue();
        const std::int64_t row_count = local.get_row_count();
        const std::int64_t rank_count = comm.get_rank_count();

        auto recv_counts = dal::array<std::int64_t>::zeros(rank_count);
        recv_counts.get_mutable_data()[comm.get_rank()] = row_count;
        comm.allreduce(recv_counts, spmd::reduce_op::sum).wait();
        auto displs = dal::array<std::int64_t>::zeros(rank_count);
        std::int64_t total_row_count = 0;
        for (std::int64_t i = 0; i < rank_count; ++i) {
            displs.get_mutable_data()[i] = total_row_count;
            total_row_count += recv_counts[i];
        }

        const auto pulled =
            row_accessor<const float_t>(local).pull(queue, { 0, -1 }, sycl::usm::alloc::device);
        auto send = dal::array<float_t>::empty(queue, row_count, sycl::usm::alloc::device);
        dal::detail::memcpy(queue,
                            send.get_mutable_data(),
                            pulled.get_data(),
                            sizeof(float_t) * row_count);
        auto gathered =
            dal::array<float_t>::empty(queue, total_row_count, sycl::usm::alloc::device);
        comm.allgatherv(send, gathered, recv_counts.get_data(), displs.get_data()).wait();
        return dal::homogen_table::wrap(gathered, total_row_count, 1);
    }
#endif
};

} // namespace oneapi::dal::test::engine
