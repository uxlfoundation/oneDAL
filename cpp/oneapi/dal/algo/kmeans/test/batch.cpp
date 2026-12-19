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
#include <map>
#include <numeric>
#include <random>
#include <vector>

#include "oneapi/dal/algo/kmeans/test/fixture.hpp"
#include "oneapi/dal/table/csr_accessor.hpp"
namespace oneapi::dal::kmeans::test {

template <typename TestType>
class kmeans_batch_test : public kmeans_test<TestType, kmeans_batch_test<TestType>> {};

/*
TEMPLATE_LIST_TEST_M(kmeans_batch_test,
                     "kmeans degenerated test",
                     "[kmeans][batch]",
                     kmeans_types) {
    // number of observations is equal to number of centroids (obvious clustering)
    SKIP_IF(this->not_float64_friendly());

    using Float = std::tuple_element_t<0, TestType>;
    Float data[] = { 0.0, 5.0, 0.0, 0.0, 0.0, 1.0, 1.0, 4.0, 0.0, 0.0, 1.0, 0.0, 0.0, 5.0, 1.0 };
    const auto x = homogen_table::wrap(data, 3, 5);

    Float responses[] = { 0, 1, 2 };
    const auto y = homogen_table::wrap(responses, 3, 1);
    this->exact_checks(x, x, x, y, 3, 2, 0.0, 0.0, false);
}

TEMPLATE_LIST_TEST_M(kmeans_batch_test, "kmeans relocation test", "[kmeans][batch]", kmeans_types) {
    // relocation of empty cluster to the best candidate
    SKIP_IF(this->not_float64_friendly());

    using Float = std::tuple_element_t<0, TestType>;
    Float data[] = { 0, 0, 0.5, 0, 0.5, 1, 1, 1 };
    const auto x = homogen_table::wrap(data, 4, 2);

    Float initial_centroids[] = { 0.5, 0.5, 3, 3 };
    const auto c_init = homogen_table::wrap(initial_centroids, 2, 2);

    Float final_centroids[] = { 0.25, 0, 0.75, 1 };
    const auto c_final = homogen_table::wrap(final_centroids, 2, 2);

    std::int64_t responses[] = { 0, 0, 1, 1 };
    const auto y = homogen_table::wrap(responses, 4, 1);

    Float expected_obj_function = 0.25;
    std::int64_t expected_n_iters = 4;
    this->exact_checks_with_reordering(x,
                                       c_init,
                                       c_final,
                                       y,
                                       2,
                                       expected_n_iters + 1,
                                       0.0,
                                       expected_obj_function,
                                       false);
}
*/

TEMPLATE_LIST_TEST_M(kmeans_batch_test,
                     "kmeans empty clusters test",
                     "[kmeans][batch]",
                     kmeans_types) {
    SKIP_IF(this->not_float64_friendly());
    // The empty-cluster relocation path is shared between the dense and the CSR
    // kernels, so the same tiny regression runs on both; `make_data_table` builds the
    // matching table type (see fixture.hpp).
    this->data_indexing_ = GENERATE(sparse_indexing::zero_based, sparse_indexing::one_based);
    this->check_empty_clusters();
}

TEMPLATE_LIST_TEST_M(kmeans_batch_test,
                     "kmeans empty clusters test with distinct initial centroids",
                     "[kmeans][batch]",
                     kmeans_types) {
    SKIP_IF(this->not_float64_friendly());
    this->data_indexing_ = GENERATE(sparse_indexing::zero_based, sparse_indexing::one_based);
    this->check_empty_clusters_distinct_inits();
}

TEMPLATE_LIST_TEST_M(kmeans_batch_test,
                     "kmeans empty clusters test on all-duplicate data",
                     "[kmeans][batch]",
                     kmeans_types) {
    SKIP_IF(this->not_float64_friendly());
    this->data_indexing_ = GENERATE(sparse_indexing::zero_based, sparse_indexing::one_based);
    this->check_empty_clusters_all_duplicates();
}

TEMPLATE_LIST_TEST_M(kmeans_batch_test,
                     "kmeans empty clusters test on duplicated groups",
                     "[kmeans][batch]",
                     kmeans_types) {
    SKIP_IF(this->not_float64_friendly());
    this->data_indexing_ = GENERATE(sparse_indexing::zero_based, sparse_indexing::one_based);
    this->check_empty_clusters_duplicate_groups();
}

TEMPLATE_LIST_TEST_M(kmeans_batch_test,
                     "kmeans empty clusters test with a drained source cluster",
                     "[kmeans][batch]",
                     kmeans_types) {
    SKIP_IF(this->not_float64_friendly());
    this->data_indexing_ = GENERATE(sparse_indexing::zero_based, sparse_indexing::one_based);
    this->check_empty_clusters_drained_source();
}

TEMPLATE_LIST_TEST_M(kmeans_batch_test,
                     "kmeans smoke train/infer test",
                     "[kmeans][batch]",
                     kmeans_types) {
    SKIP_IF(this->not_float64_friendly());
    SKIP_IF(this->is_sparse_method());
    this->check_on_smoke_data();
}

TEMPLATE_LIST_TEST_M(kmeans_batch_test,
                     "kmeans train/infer on gold data",
                     "[kmeans][batch]",
                     kmeans_types) {
    SKIP_IF(this->not_float64_friendly());
    SKIP_IF(this->is_sparse_method());
    this->check_on_gold_data();
}

TEMPLATE_LIST_TEST_M(kmeans_batch_test,
                     "kmeans block test",
                     "[kmeans][batch][nightly][block]",
                     kmeans_types) {
    // This test is not stable on CPU
    // TODO: Remove the following `SKIP_IF` once stability problem is resolved
    SKIP_IF(this->get_policy().is_cpu());
    SKIP_IF(this->is_sparse_method());
    SKIP_IF(this->not_float64_friendly());
    this->check_on_large_data_with_one_cluster();
}

TEMPLATE_LIST_TEST_M(kmeans_batch_test,
                     "kmeans partial centroids stress test",
                     "[kmeans][batch][nightly][stress]",
                     kmeans_types) {
    SKIP_IF(this->not_float64_friendly());
    SKIP_IF(this->is_sparse_method());
    this->partial_centroids_stress_test();
}

TEMPLATE_LIST_TEST_M(kmeans_batch_test,
                     "kmeans dense inference is stable across repeated calls",
                     "[kmeans][batch]",
                     kmeans_types) {
    SKIP_IF(this->not_float64_friendly());
    SKIP_IF(this->is_sparse_method());
    SKIP_IF(this->get_policy().is_gpu());
    using Float = std::tuple_element_t<0, TestType>;

    // Large enough that a thread waiting in MKL gemm inside the assignment step picks up another block.
    constexpr std::int64_t row_count = 10000;
    constexpr std::int64_t column_count = 200;
    constexpr std::int64_t cluster_count = 512;

    const auto id = this->get_homogen_table_id();
    const table x = te::dataframe_builder{ row_count, column_count }
                        .fill_normal(0, 1, 7777)
                        .build()
                        .get_table(this->get_policy(), id);
    const table centroids = te::dataframe_builder{ cluster_count, column_count }
                                .fill_normal(0, 1, 8888)
                                .build()
                                .get_table(this->get_policy(), id);
    const auto model = kmeans::model<>{}.set_centroids(centroids);
    const auto desc = this->get_descriptor(cluster_count);

    const auto pull = [](const table& t) {
        const auto ary = row_accessor<const Float>(t).pull();
        return std::vector<Float>(ary.get_data(), ary.get_data() + ary.get_count());
    };
    const auto reference = pull(this->infer(desc, model, x).get_responses());
    for (int r = 0; r < 5; ++r) {
        CAPTURE(r);
        REQUIRE(pull(this->infer(desc, model, x).get_responses()) == reference);
    }
}

TEMPLATE_LIST_TEST_M(kmeans_batch_test,
                     "higgs: samples=1M, iters=3",
                     "[kmeans][batch][external-dataset][higgs]",
                     kmeans_types) {
    SKIP_IF(this->not_float64_friendly());
    SKIP_IF(this->is_sparse_method());

    const std::int64_t iters = 3;
    const std::string higgs_path = "workloads/higgs/dataset/higgs_1m_test.csv";

    SECTION("clusters=10") {
        this->test_on_dataset(higgs_path, 10, iters, 3.1997724684, 14717484.0);
    }

    SECTION("clusters=100") {
        this->test_on_dataset(higgs_path, 100, iters, 2.7450205195, 10704352.0);
    }

    SECTION("cluster=250") {
        this->test_on_dataset(higgs_path, 250, iters, 2.5923397174, 9335216.0);
    }
}

TEMPLATE_LIST_TEST_M(kmeans_batch_test,
                     "susy: samples=0.5M, iters=10",
                     "[kmeans][nightly][batch][external-dataset][susy]",
                     kmeans_types) {
    SKIP_IF(this->not_float64_friendly());
    SKIP_IF(this->is_sparse_method());

    const std::int64_t iters = 10;
    const std::string susy_path = "workloads/susy/dataset/susy_test.csv";

    SECTION("clusters=10") {
        this->test_on_dataset(susy_path, 10, iters, 1.7730860782, 3183696.0);
    }

    SECTION("clusters=100") {
        this->test_on_dataset(susy_path, 100, iters, 1.9384844916, 1757022.625);
    }

    SECTION("cluster=250") {
        this->test_on_dataset(susy_path, 250, iters, 1.8950113604, 1400958.5);
    }
}

TEMPLATE_LIST_TEST_M(kmeans_batch_test,
                     "epsilon: samples=80K, iters=2",
                     "[kmeans][nightly][batch][external-dataset][epsilon]",
                     kmeans_types) {
    SKIP_IF(this->not_float64_friendly());
    SKIP_IF(this->is_sparse_method());

    const std::int64_t iters = 2;
    const std::string epsilon_path = "workloads/epsilon/dataset/epsilon_80k_train.csv";

    SECTION("clusters=512") {
        this->test_on_dataset(epsilon_path, 512, iters, 6.9367580565, 50128.640625, 1.0e-3);
    }

    SECTION("clusters=1024") {
        this->test_on_dataset(epsilon_path, 1024, iters, 5.59003873, 49518.75, 1.0e-3);
    }

    SECTION("cluster=2048") {
        this->test_on_dataset(epsilon_path, 2048, iters, 4.3202752143, 48437.6015625, 1.0e-3);
    }
}

TEMPLATE_LIST_TEST_M(kmeans_batch_test,
                     "higgs: samples=1M, iters=3 optional results",
                     "[kmeans][batch][external-dataset][higgs]",
                     kmeans_types) {
    SKIP_IF(this->not_float64_friendly());
    SKIP_IF(this->is_sparse_method());

    const std::int64_t iters = 3;
    const std::string higgs_path = "workloads/higgs/dataset/higgs_1m_test.csv";

    SECTION("clusters=10") {
        this->test_optional_results_on_dataset(higgs_path, 10, iters, 3.1997724684, 14717484.0);
    }

    SECTION("clusters=100") {
        this->test_optional_results_on_dataset(higgs_path, 100, iters, 2.7450205195, 10704352.0);
    }

    SECTION("cluster=250") {
        this->test_optional_results_on_dataset(higgs_path, 250, iters, 2.5923397174, 9335216.0);
    }
}

TEMPLATE_LIST_TEST_M(kmeans_batch_test,
                     "susy: samples=0.5M, iters=10 optional results",
                     "[kmeans][nightly][batch][external-dataset][susy]",
                     kmeans_types) {
    SKIP_IF(this->not_float64_friendly());
    SKIP_IF(this->is_sparse_method());

    const std::int64_t iters = 10;
    const std::string susy_path = "workloads/susy/dataset/susy_test.csv";

    SECTION("clusters=10") {
        this->test_optional_results_on_dataset(susy_path, 10, iters, 1.7730860782, 3183696.0);
    }

    SECTION("clusters=100") {
        this->test_optional_results_on_dataset(susy_path, 100, iters, 1.9384844916, 1757022.625);
    }

    SECTION("cluster=250") {
        this->test_optional_results_on_dataset(susy_path, 250, iters, 1.8950113604, 1400958.5);
    }
}

TEMPLATE_LIST_TEST_M(kmeans_batch_test,
                     "epsilon: samples=80K, iters=2 optional results",
                     "[kmeans][nightly][batch][external-dataset][epsilon]",
                     kmeans_types) {
    SKIP_IF(this->not_float64_friendly());
    SKIP_IF(this->is_sparse_method());

    const std::int64_t iters = 2;
    const std::string epsilon_path = "workloads/epsilon/dataset/epsilon_80k_train.csv";

    SECTION("clusters=512") {
        this->test_optional_results_on_dataset(epsilon_path,
                                               512,
                                               iters,
                                               6.9367580565,
                                               50128.640625,
                                               1.0e-3);
    }

    SECTION("clusters=1024") {
        this->test_optional_results_on_dataset(epsilon_path,
                                               1024,
                                               iters,
                                               5.59003873,
                                               49518.75,
                                               1.0e-3);
    }

    SECTION("cluster=2048") {
        this->test_optional_results_on_dataset(epsilon_path,
                                               2048,
                                               iters,
                                               4.3202752143,
                                               48437.6015625,
                                               1.0e-3);
    }
}

TEMPLATE_LIST_TEST_M(kmeans_batch_test,
                     "kmeans objective function is exact on close points",
                     "[kmeans][batch]",
                     kmeans_types) {
    SKIP_IF(this->not_float64_friendly());
    SKIP_IF(this->is_sparse_method());
    this->check_exact_objective_on_close_points();
}

TEMPLATE_LIST_TEST_M(kmeans_batch_test,
                     "kmeans exact objective function with a NaN row",
                     "[kmeans][batch]",
                     kmeans_types) {
    SKIP_IF(this->not_float64_friendly());
    SKIP_IF(this->is_sparse_method());
    this->check_exact_objective_with_nan_row();
}

#ifdef ONEDAL_DATA_PARALLEL
TEMPLATE_LIST_TEST_M(kmeans_batch_test,
                     "kmeans gives the same result on the host and the device",
                     "[kmeans][batch]",
                     kmeans_types) {
    SKIP_IF(this->not_float64_friendly());
    SKIP_IF(this->is_sparse_method());
    this->check_host_and_device_agree(0);
}

TEMPLATE_LIST_TEST_M(
    kmeans_batch_test,
    "kmeans gives the same objective on the host and the device far from the origin",
    "[kmeans][batch]",
    kmeans_types) {
    SKIP_IF(this->not_float64_friendly());
    SKIP_IF(this->is_sparse_method());
    this->check_host_and_device_agree(1e4);
}
#endif

TEMPLATE_LIST_TEST_M(kmeans_batch_test,
                     "KMmeans sparse default cases",
                     "[kmeans][batch][external-dataset]",
                     kmeans_types_csr) {
    SKIP_IF(!this->is_sparse_method());
    SKIP_IF(this->not_float64_friendly());

    using Float = std::tuple_element_t<0, TestType>;

    const float nnz_fraction = 0.05;
    this->data_indexing_ = GENERATE(sparse_indexing::zero_based, sparse_indexing::one_based);

    SECTION("cluster=5") {
        auto input = oneapi::dal::test::engine::csr_make_blobs<Float>(5,
                                                                      50,
                                                                      20,
                                                                      nnz_fraction,
                                                                      this->data_indexing_);
        bool init_centroids = true;
        this->test_on_sparse_data(input, 10, 0.01, init_centroids);
    }

    SECTION("cluster=16") {
        bool init_centroids = true;
        auto input = oneapi::dal::test::engine::csr_make_blobs<Float>(16,
                                                                      200,
                                                                      100,
                                                                      nnz_fraction,
                                                                      this->data_indexing_);
        this->test_on_sparse_data(input, 10, 0.01, init_centroids);
    }

    SECTION("cluster=128") {
        SKIP_IF(this->get_policy().is_cpu());
        bool init_centroids = true;
        auto input = oneapi::dal::test::engine::csr_make_blobs<Float>(128,
                                                                      100000,
                                                                      200,
                                                                      nnz_fraction,
                                                                      this->data_indexing_);
        this->test_on_sparse_data(input, 10, 0.01, init_centroids);
    }

    SECTION("cluster=5") {
        auto input = oneapi::dal::test::engine::csr_make_blobs<Float>(5,
                                                                      50,
                                                                      20,
                                                                      nnz_fraction,
                                                                      this->data_indexing_);
        bool init_centroids = false;
        this->test_on_sparse_data(input, 20, 0.01, init_centroids);
    }

    SECTION("cluster=16") {
        bool init_centroids = false;
        auto input = oneapi::dal::test::engine::csr_make_blobs<Float>(16,
                                                                      200,
                                                                      100,
                                                                      nnz_fraction,
                                                                      this->data_indexing_);
        this->test_on_sparse_data(input, 10, 0.01, init_centroids);
    }

    SECTION("cluster=32") {
        SKIP_IF(this->get_policy().is_cpu());
        bool init_centroids = false;
        auto input = oneapi::dal::test::engine::csr_make_blobs<Float>(32,
                                                                      10000,
                                                                      100,
                                                                      nnz_fraction,
                                                                      this->data_indexing_);
        this->test_on_sparse_data(input, 30, 0.01, init_centroids);
    }
}

TEMPLATE_LIST_TEST_M(kmeans_batch_test,
                     "KMeans sparse repeated runs are deterministic",
                     "[kmeans][batch]",
                     kmeans_types_csr) {
    SKIP_IF(!this->is_sparse_method());
    SKIP_IF(this->not_float64_friendly());
    using Float = std::tuple_element_t<0, TestType>;

    // Guards against uninitialized reads in the centroid-shift path:
    // the same input + initial centroids must produce identical
    // centroids and objective value across independent train() calls.
    constexpr std::int64_t cluster_count = 16;
    constexpr std::int64_t row_count = 200;
    constexpr std::int64_t column_count = 100;
    constexpr std::int64_t max_iter = 10;
    constexpr float accuracy_threshold = 0.01;
    constexpr float nnz_fraction = 0.05;
    constexpr int trials = 5;

    this->data_indexing_ = GENERATE(sparse_indexing::zero_based, sparse_indexing::one_based);

    auto input = oneapi::dal::test::engine::csr_make_blobs<Float>(cluster_count,
                                                                  row_count,
                                                                  column_count,
                                                                  nnz_fraction,
                                                                  this->data_indexing_);
    const auto data = input.get_data(this->get_policy());
    const auto initial_centroids = input.get_initial_centroids();
    auto desc = this->get_descriptor(cluster_count, max_iter, accuracy_threshold);

    const auto baseline = this->train(desc, data, initial_centroids);
    const auto baseline_centroids =
        row_accessor<const Float>(baseline.get_model().get_centroids()).pull({ 0, -1 });
    const double baseline_obj = baseline.get_objective_function_value();
    const std::int64_t baseline_iters = baseline.get_iteration_count();

    for (int t = 1; t < trials; ++t) {
        const auto trial = this->train(desc, data, initial_centroids);
        REQUIRE(trial.get_iteration_count() == baseline_iters);
        REQUIRE(trial.get_objective_function_value() == baseline_obj);

        const auto trial_centroids =
            row_accessor<const Float>(trial.get_model().get_centroids()).pull({ 0, -1 });
        REQUIRE(trial_centroids.get_count() == baseline_centroids.get_count());
        for (std::int64_t i = 0; i < baseline_centroids.get_count(); ++i) {
            REQUIRE(trial_centroids[i] == baseline_centroids[i]);
        }
    }
}

// Enough rows per cluster that several GPU work-groups add into the same centroid.
TEMPLATE_LIST_TEST_M(kmeans_batch_test,
                     "KMeans sparse repeated runs on many rows are deterministic",
                     "[kmeans][batch]",
                     kmeans_types_csr) {
    SKIP_IF(!this->is_sparse_method());
    SKIP_IF(this->not_float64_friendly());
    using Float = std::tuple_element_t<0, TestType>;
    // Eight clusters are eight dense columns in the sparse gemm of the GPU kernel.
    SKIP_IF((std::is_same_v<Float, double> && !this->get_policy().has_float64_sparse_gemm()));

    constexpr std::int64_t cluster_count = 8;
    constexpr std::int64_t row_count = 20000;
    constexpr std::int64_t column_count = 32;
    constexpr float nnz_fraction = 0.2;
    constexpr int trials = 5;

    auto input = oneapi::dal::test::engine::csr_make_blobs<Float>(cluster_count,
                                                                  row_count,
                                                                  column_count,
                                                                  nnz_fraction,
                                                                  sparse_indexing::one_based);
    const auto data = input.get_data(this->get_policy());
    const auto initial_centroids = input.get_initial_centroids();
    const auto desc = this->get_descriptor(cluster_count, 20, 0.0);

    const auto baseline = this->train(desc, data, initial_centroids);
    const auto baseline_centroids =
        row_accessor<const Float>(baseline.get_model().get_centroids()).pull({ 0, -1 });

    for (int t = 1; t < trials; ++t) {
        const auto trial = this->train(desc, data, initial_centroids);
        REQUIRE(trial.get_iteration_count() == baseline.get_iteration_count());
        REQUIRE(trial.get_objective_function_value() == baseline.get_objective_function_value());
        const auto trial_centroids =
            row_accessor<const Float>(trial.get_model().get_centroids()).pull({ 0, -1 });
        for (std::int64_t i = 0; i < baseline_centroids.get_count(); ++i) {
            REQUIRE(trial_centroids[i] == baseline_centroids[i]);
        }
    }
}

// The GPU sums the centroids in local memory, which holds fewer columns than this.
TEMPLATE_LIST_TEST_M(kmeans_batch_test,
                     "KMeans sparse trains on data wider than the GPU local memory",
                     "[kmeans][batch]",
                     kmeans_types_csr) {
    SKIP_IF(!this->is_sparse_method());
    SKIP_IF(this->not_float64_friendly());
    using Float = std::tuple_element_t<0, TestType>;

    constexpr std::int64_t cluster_count = 4;
    constexpr std::int64_t row_count = 256;
    constexpr std::int64_t column_count = 40009;
    constexpr float nnz_fraction = 0.002;

    auto input = oneapi::dal::test::engine::csr_make_blobs<Float>(cluster_count,
                                                                  row_count,
                                                                  column_count,
                                                                  nnz_fraction,
                                                                  sparse_indexing::one_based);
    const auto data = input.get_data(this->get_policy());
    const auto initial_centroids = input.get_initial_centroids();
    const auto desc = this->get_descriptor(cluster_count, 5, 0.0);

    const auto first = this->train(desc, data, initial_centroids);
    const auto second = this->train(desc, data, initial_centroids);
    const auto first_centroids =
        row_accessor<const Float>(first.get_model().get_centroids()).pull({ 0, -1 });
    const auto second_centroids =
        row_accessor<const Float>(second.get_model().get_centroids()).pull({ 0, -1 });
    REQUIRE(first_centroids.get_count() == cluster_count * column_count);
    for (std::int64_t i = 0; i < first_centroids.get_count(); ++i) {
        REQUIRE(std::isfinite(first_centroids[i]));
        REQUIRE(first_centroids[i] == second_centroids[i]);
    }
}

// Partial sums of this many centroids would exceed the GPU scratch cap, so they are summed directly.
TEMPLATE_LIST_TEST_M(
    kmeans_batch_test,
    "KMeans sparse centroids are the means of their rows when the GPU scratch is capped",
    "[kmeans][batch]",
    kmeans_types_csr) {
    SKIP_IF(!this->is_sparse_method());
    SKIP_IF(this->not_float64_friendly());
    using Float = std::tuple_element_t<0, TestType>;

    constexpr std::int64_t cluster_count = 512;
    constexpr std::int64_t row_count = 2048;
    constexpr std::int64_t column_count = 40009;
    constexpr float nnz_fraction = 0.002;

    auto input = oneapi::dal::test::engine::csr_make_blobs<Float>(cluster_count,
                                                                  row_count,
                                                                  column_count,
                                                                  nnz_fraction,
                                                                  sparse_indexing::one_based);
    const auto data = input.get_data(this->get_policy());
    const auto initial_centroids = input.get_initial_centroids();

    // No iteration: the responses are the assignment to the initial centroids.
    const auto assigned =
        this->train(this->get_descriptor(cluster_count, 0, 0.0), data, initial_centroids);
    const auto updated =
        this->train(this->get_descriptor(cluster_count, 1, 0.0), data, initial_centroids);

    const auto responses =
        row_accessor<const std::int32_t>(assigned.get_responses()).pull({ 0, -1 });
    const auto centroids =
        row_accessor<const Float>(updated.get_model().get_centroids()).pull({ 0, -1 });

    // Summed from the one-based CSR arrays: the dense data would not fit into a test.
    const auto values = input.data_.get_data();
    const auto column_indices = input.column_indices_.get_data();
    const auto row_offsets = input.row_offsets_.get_data();
    std::vector<std::int64_t> counts(cluster_count, 0);
    std::map<std::int64_t, double> sums;
    for (std::int64_t i = 0; i < row_count; ++i) {
        const std::int64_t c = responses[i];
        ++counts[c];
        for (std::int64_t k = row_offsets[i] - 1; k < row_offsets[i + 1] - 1; ++k) {
            sums[c * column_count + column_indices[k] - 1] += values[k];
        }
    }
    // Empty clusters are relocated to far points, which is not under test here.
    std::int64_t checked = 0;
    std::int64_t mismatches = 0;
    for (std::int64_t c = 0; c < cluster_count; ++c) {
        if (counts[c] == 0) {
            continue;
        }
        ++checked;
        for (std::int64_t j = 0; j < column_count; ++j) {
            const auto sum = sums.find(c * column_count + j);
            const double expected = sum == sums.end() ? 0.0 : sum->second / counts[c];
            const double error = std::abs(centroids[c * column_count + j] - expected);
            mismatches += !(error <= 1e-5 * std::max(1.0, std::abs(expected)));
        }
    }
    REQUIRE(checked > 0);
    REQUIRE(mismatches == 0);
}

// Enough blocks for every thread, so a result that depends on the thread schedule would show.
TEMPLATE_LIST_TEST_M(kmeans_batch_test,
                     "KMeans CSR responses are the nearest centroids in every run",
                     "[kmeans][batch]",
                     kmeans_types_csr) {
    SKIP_IF(this->not_float64_friendly());
    SKIP_IF(this->get_policy().is_gpu());
    using Float = std::tuple_element_t<0, TestType>;

    constexpr std::int64_t row_count = 5000;
    constexpr std::int64_t column_count = 4;
    constexpr std::int64_t cluster_count = 5;
    constexpr float nnz_fraction = 0.5;
    constexpr int run_count = 2;

    const auto input =
        oneapi::dal::test::engine::csr_make_blobs<Float>(cluster_count,
                                                         row_count,
                                                         column_count,
                                                         nnz_fraction,
                                                         sparse_indexing::zero_based);
    const auto data = input.get_data(this->get_policy());
    const auto initial_centroids = input.get_initial_centroids();
    const auto desc = this->get_descriptor(cluster_count, 5, Float(0));

    const auto pull = [](const table& t) {
        const auto ary = row_accessor<const Float>(t).pull();
        return std::vector<Float>(ary.get_data(), ary.get_data() + ary.get_count());
    };
    const auto dense = pull(input.get_dense_data(this->get_policy()));
    // Near-ties may go either way, so a response only has to be as close as the nearest centroid.
    const double tie_tol = std::is_same_v<Float, double> ? 1e-10 : 1e-4;
    const auto count_not_nearest = [&](const std::vector<Float>& centroids,
                                       const std::vector<Float>& responses) {
        std::int64_t count = 0;
        for (std::int64_t i = 0; i < row_count; ++i) {
            std::vector<double> dist(cluster_count, 0.0);
            for (std::int64_t c = 0; c < cluster_count; ++c) {
                for (std::int64_t j = 0; j < column_count; ++j) {
                    const double d = double(dense[i * column_count + j]) -
                                     double(centroids[c * column_count + j]);
                    dist[c] += d * d;
                }
            }
            const double nearest = *std::min_element(dist.begin(), dist.end());
            const auto response = std::int64_t(responses[i]);
            count += dist[response] > nearest + tie_tol * std::max(1.0, nearest);
        }
        return count;
    };

    const auto first = this->train(desc, data, initial_centroids);
    const auto first_centroids = pull(first.get_model().get_centroids());
    const auto first_responses = pull(first.get_responses());
    REQUIRE(count_not_nearest(first_centroids, first_responses) == 0);
    for (int run = 1; run < run_count; ++run) {
        CAPTURE(run);
        const auto result = this->train(desc, data, initial_centroids);
        const auto centroids = pull(result.get_model().get_centroids());
        const auto responses = pull(result.get_responses());
        REQUIRE(count_not_nearest(centroids, responses) == 0);
        REQUIRE(result.get_iteration_count() == first.get_iteration_count());
        REQUIRE(result.get_objective_function_value() == first.get_objective_function_value());
        REQUIRE(centroids == first_centroids);
        REQUIRE(responses == first_responses);
    }
}

TEMPLATE_LIST_TEST_M(kmeans_batch_test,
                     "KMeans CSR exact objective accounts for unstored features",
                     "[kmeans][batch]",
                     kmeans_types_csr) {
    SKIP_IF(!this->is_sparse_method());
    SKIP_IF(this->not_float64_friendly());
    using Float = std::tuple_element_t<0, TestType>;

    // Regression test for the CSR exact-objective bug. Before the fix,
    // PostProcessing<lloydCSR>::computeExactObjectiveFunction summed
    // (x_j - c_j)^2 only over the stored entries of a row, which drops the
    // c_j^2 contribution from features where the row has an implicit zero
    // and the centroid is non-zero. The previous csr_make_blobs-based test
    // did not trigger this.
    //
    constexpr std::int64_t row_count = 3;
    constexpr std::int64_t column_count = 3;
    constexpr std::int64_t cluster_count = 2;
    constexpr std::int64_t max_iter = 1;
    constexpr double accuracy_threshold = 0.0;

    const Float data_vals[] = { Float(10), Float(10), Float(20) };
    const Float dense_vals[] = { Float(10), Float(0), Float(0), Float(0), Float(10),
                                 Float(0),  Float(0), Float(0), Float(20) };
    const Float init_centroids_vals[] = { Float(5), Float(5), Float(0),
                                          Float(0), Float(0), Float(20) };

    const auto indexing = GENERATE(sparse_indexing::zero_based, sparse_indexing::one_based);
    const std::int64_t shift = (indexing == sparse_indexing::one_based) ? 1 : 0;
    const std::int64_t col_indices[] = { 0 + shift, 1 + shift, 2 + shift };
    const std::int64_t row_offsets[] = { 0 + shift, 1 + shift, 2 + shift, 3 + shift };

    const auto csr_data = csr_table::wrap<Float>(data_vals,
                                                 col_indices,
                                                 row_offsets,
                                                 row_count,
                                                 column_count,
                                                 indexing);
    const auto dense_data = homogen_table::wrap(dense_vals, row_count, column_count);
    const auto initial_centroids =
        homogen_table::wrap(init_centroids_vals, cluster_count, column_count);

    const auto csr_desc =
        kmeans::descriptor<Float, kmeans::method::lloyd_csr>{}
            .set_cluster_count(cluster_count)
            .set_max_iteration_count(max_iter)
            .set_accuracy_threshold(accuracy_threshold)
            .set_result_options(kmeans::result_options::compute_exact_objective_function);
    const auto dense_desc =
        kmeans::descriptor<Float, kmeans::method::lloyd_dense>{}
            .set_cluster_count(cluster_count)
            .set_max_iteration_count(max_iter)
            .set_accuracy_threshold(accuracy_threshold)
            .set_result_options(kmeans::result_options::compute_exact_objective_function);

    const auto csr_result = this->train(csr_desc, csr_data, initial_centroids);
    const auto dense_result = this->train(dense_desc, dense_data, initial_centroids);

    // Both start from the same explicit initial centroids and update
    // in-place, so responses correspond index-wise and centroids match
    // numerically.
    this->check_response_match(csr_result.get_responses(), dense_result.get_responses());

    const auto csr_centroids =
        row_accessor<const Float>(csr_result.get_model().get_centroids()).pull({ 0, -1 });
    const auto dense_centroids =
        row_accessor<const Float>(dense_result.get_model().get_centroids()).pull({ 0, -1 });
    REQUIRE(csr_centroids.get_count() == dense_centroids.get_count());
    const Float centroid_tol = std::is_same_v<Float, double> ? Float(1e-10) : Float(1e-5);
    for (std::int64_t i = 0; i < csr_centroids.get_count(); ++i) {
        REQUIRE(this->check_value_with_ref_tol(csr_centroids[i], dense_centroids[i], centroid_tol));
    }

    // Core assertion: dense objective is 100, buggy CSR objective is 50;
    // this fails on main and passes with the postprocessing fix.
    const Float csr_obj = static_cast<Float>(csr_result.get_objective_function_value());
    const Float dense_obj = static_cast<Float>(dense_result.get_objective_function_value());
    const Float obj_tol = std::is_same_v<Float, double> ? Float(1e-10) : Float(1e-5);
    CAPTURE(csr_obj, dense_obj);
    REQUIRE(this->check_value_with_ref_tol(csr_obj, dense_obj, obj_tol));
}

TEMPLATE_LIST_TEST_M(kmeans_batch_test,
                     "KMeans CSR run with a seeded random initialization is reproducible",
                     "[kmeans][batch]",
                     kmeans_types_csr) {
    SKIP_IF(!this->is_sparse_method());
    SKIP_IF(this->not_float64_friendly());
    using Float = std::tuple_element_t<0, TestType>;

    // The response comparison across the CSR and dense paths is relaxed
    // rather than strict: the distance math is not fp-equivalent between
    // the two representations (dense sums (x_j - c_j)^2 over all features,
    // CSR sums (x_j^2 - 2 x_j c_j) over stored features and adds ||c||^2),
    // so a point near a decision boundary can flip cluster on one path
    // only due to rounding. Over `max_iter` iterations these differences
    // can amplify, so we allow a small fraction of points to disagree on
    // cluster assignment while still requiring centroid agreement within
    // tolerance and objective agreement within tolerance.
    constexpr std::int64_t cluster_count = 4;
    constexpr std::int64_t row_count = 100;
    constexpr std::int64_t column_count = 20;
    constexpr std::int64_t max_iter = 10;
    constexpr float nnz_fraction = 0.05f;
    constexpr Float accuracy_threshold = Float(0);
    constexpr std::uint32_t seed = 777u;

    this->data_indexing_ = GENERATE(sparse_indexing::zero_based, sparse_indexing::one_based);

    const auto input = oneapi::dal::test::engine::csr_make_blobs<Float>(cluster_count,
                                                                        row_count,
                                                                        column_count,
                                                                        nnz_fraction,
                                                                        this->data_indexing_);
    const auto csr_data = input.get_data(this->get_policy());
    const auto dense_data = input.get_dense_data(this->get_policy());

    // Build initial centroids by seeded row sampling from the dense view.
    const auto pick_seeded_initial_centroids = [&](std::uint32_t s) {
        const auto dense_rows = row_accessor<const Float>(dense_data).pull({ 0, -1 });
        std::vector<std::int64_t> indices(row_count);
        std::iota(indices.begin(), indices.end(), std::int64_t(0));
        std::mt19937 rng(s);
        std::shuffle(indices.begin(), indices.end(), rng);
        auto centroids = array<Float>::empty(cluster_count * column_count);
        auto* const out = centroids.get_mutable_data();
        for (std::int64_t k = 0; k < cluster_count; ++k) {
            const std::int64_t src = indices[k];
            for (std::int64_t j = 0; j < column_count; ++j) {
                out[k * column_count + j] = dense_rows[src * column_count + j];
            }
        }
        return homogen_table::wrap(centroids, cluster_count, column_count);
    };

    const auto csr_desc =
        kmeans::descriptor<Float, kmeans::method::lloyd_csr>{}
            .set_cluster_count(cluster_count)
            .set_max_iteration_count(max_iter)
            .set_accuracy_threshold(accuracy_threshold)
            .set_result_options(kmeans::result_options::compute_exact_objective_function);
    const auto dense_desc =
        kmeans::descriptor<Float, kmeans::method::lloyd_dense>{}
            .set_cluster_count(cluster_count)
            .set_max_iteration_count(max_iter)
            .set_accuracy_threshold(accuracy_threshold)
            .set_result_options(kmeans::result_options::compute_exact_objective_function);

    const auto init1 = pick_seeded_initial_centroids(seed);
    const auto init2 = pick_seeded_initial_centroids(seed);

    const auto csr_run_a = this->train(csr_desc, csr_data, init1);
    const auto csr_run_b = this->train(csr_desc, csr_data, init2);
    const auto dense_run = this->train(dense_desc, dense_data, init1);

    // The same seed has to give a reproducible objective across independent runs. The
    // CPU kernel sums in a fixed partition order and is bit-identical; the GPU
    // reduction combines partial sums in an implementation-defined order, so a few ULPs
    // of drift are expected.
    //
    // The iteration count is only required to be reproducible on the CPU, whose
    // criterion is the deterministic centroid shift. The GPU stops on the objective
    // function itself, and with `accuracy_threshold == 0` the settled improvement is
    // exactly zero, so that comparison is decided by the ULP-level drift: both runs
    // converge, not necessarily on the same iteration.
    if (this->get_policy().is_cpu()) {
        REQUIRE(csr_run_a.get_iteration_count() == csr_run_b.get_iteration_count());
        REQUIRE(csr_run_a.get_objective_function_value() ==
                csr_run_b.get_objective_function_value());
    }
    else {
        REQUIRE(csr_run_a.get_iteration_count() < max_iter);
        REQUIRE(csr_run_b.get_iteration_count() < max_iter);
        const Float repro_tol = std::is_same_v<Float, double> ? Float(1e-12) : Float(1e-5);
        REQUIRE(this->check_value_with_ref_tol(csr_run_a.get_objective_function_value(),
                                               csr_run_b.get_objective_function_value(),
                                               repro_tol));
    }

    // Same seed shared between sparse and dense representations -> centroids
    // must agree within tolerance after matching by nearest centroid, and
    // per-point cluster assignment must agree for the vast majority of rows
    // (a small fraction can flip near decision boundaries due to fp).
    const auto csr_centroids = csr_run_a.get_model().get_centroids();
    const auto dense_centroids = dense_run.get_model().get_centroids();
    auto match_map = array<Float>::zeros(cluster_count);
    this->find_match_centroids(dense_centroids, csr_centroids, column_count, match_map);
    const Float centroid_rel_tol = std::is_same_v<Float, double> ? Float(1e-6) : Float(1e-2);
    this->check_centroid_match_with_rel_tol(match_map,
                                            centroid_rel_tol,
                                            dense_centroids,
                                            csr_centroids);

    const auto csr_responses = row_accessor<const Float>(csr_run_a.get_responses()).pull({ 0, -1 });
    const auto dense_responses =
        row_accessor<const Float>(dense_run.get_responses()).pull({ 0, -1 });
    REQUIRE(csr_responses.get_count() == dense_responses.get_count());
    std::int64_t mismatch_count = 0;
    for (std::int64_t i = 0; i < csr_responses.get_count(); ++i) {
        // find_match_centroids(dense, csr, ...) sets match_map[csr_label]
        // to the corresponding label in dense-centroid space.
        if (dense_responses[i] != match_map[static_cast<std::int64_t>(csr_responses[i])]) {
            ++mismatch_count;
        }
    }
    const double mismatch_ratio =
        static_cast<double>(mismatch_count) / static_cast<double>(csr_responses.get_count());
    const double mismatch_tol = 0.05;
    CAPTURE(mismatch_count, csr_responses.get_count(), mismatch_ratio, mismatch_tol);
    REQUIRE(mismatch_ratio <= mismatch_tol);

    const Float csr_obj = static_cast<Float>(csr_run_a.get_objective_function_value());
    const Float dense_obj = static_cast<Float>(dense_run.get_objective_function_value());
    const Float obj_rel_tol = std::is_same_v<Float, double> ? Float(1e-6) : Float(1e-2);
    CAPTURE(seed, csr_obj, dense_obj);
    REQUIRE(this->check_value_with_ref_tol(csr_obj, dense_obj, obj_rel_tol));
}

#ifdef ONEDAL_DATA_PARALLEL

TEMPLATE_LIST_TEST_M(kmeans_batch_test,
                     "KMmeans sparse cases on large number of rows",
                     "[kmeans][batch][external-dataset]",
                     kmeans_types_csr) {
    SKIP_IF(this->get_policy().is_cpu());
    SKIP_IF(!this->is_sparse_method());
    SKIP_IF(this->not_float64_friendly());
    using Float = std::tuple_element_t<0, TestType>;

    // Check that algorithm does not crash on big number of rows
    constexpr std::int64_t cluster_count = 5;
    std::int64_t rows_count = 1000 * 1000;
    auto device = this->get_queue().get_device();
    std::string device_name = device.template get_info<sycl::info::device::name>();
    if (device_name.find("Data Center GPU Max") != std::string::npos) {
        rows_count = 100 * 1000 * 1000;
    }
    this->data_indexing_ = GENERATE(sparse_indexing::zero_based, sparse_indexing::one_based);
    auto input = oneapi::dal::test::engine::csr_make_blobs<Float>(cluster_count,
                                                                  rows_count,
                                                                  20,
                                                                  0.05,
                                                                  this->data_indexing_);

    auto desc = this->get_descriptor(cluster_count, 10, 0.01);
    const table initial_centroids = input.get_initial_centroids();
    const table data = input.get_data(this->get_policy());
    const auto train_result = this->train(desc, data, initial_centroids);
}

#endif

} // namespace oneapi::dal::kmeans::test
