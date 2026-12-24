/*******************************************************************************
* Copyright 2026 Intel Corporation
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

#include "oneapi/dal/algo/knn/test/fixture.hpp"
#include "oneapi/dal/algo/knn/backend/model_conversion.hpp"
#include "oneapi/dal/detail/parameters/system_parameters.hpp"
#include "oneapi/dal/detail/threading.hpp"
#include "oneapi/dal/detail/cpu.hpp" // detect_cpu_features
#include "oneapi/dal/test/engine/float32_matmul_precision.hpp"

namespace oneapi::dal::knn::test {

template <typename TestType>
class knn_batch_test : public knn_test<TestType, knn_batch_test<TestType>> {};

TEMPLATE_LIST_TEST_M(knn_batch_test,
                     "knn nearest points test require_bf16",
                     "[synthetic-dataset][knn][integration][batch][test]",
                     knn_bf_cls_float_only) {
    SKIP_IF(this->get_policy().is_gpu());
    /// Check if AMX-BF16 is supported and enabled on the system
    SKIP_IF(!(oneapi::dal::detail::detect_cpu_features() &
              uint64_t(oneapi::dal::detail::cpu_feature::amx_bf16)));

    constexpr std::int64_t train_row_count = 513;
    constexpr std::int64_t infer_row_count = 317;
    constexpr std::int64_t column_count = 17;

    CAPTURE(train_row_count, infer_row_count, column_count);

    const auto train_dataframe = GENERATE_DATAFRAME(
        te::dataframe_builder{ train_row_count, column_count }.fill_uniform(-0.2, 0.5));
    const table x_train_table = train_dataframe.get_table(this->get_homogen_table_id());
    const auto infer_dataframe = GENERATE_DATAFRAME(
        te::dataframe_builder{ infer_row_count, column_count }.fill_uniform(-0.2, 0.5));
    const table x_infer_table = infer_dataframe.get_table(this->get_homogen_table_id());

    const table y_train_table = this->arange(train_row_count);

    const auto knn_desc = this->get_descriptor(train_row_count, 1);

    const te::scoped_float32_matmul_precision precision{
        daal::internal::Float32MatmulPrecision::require_bf16
    };

    auto train_result = this->train(knn_desc, x_train_table, y_train_table);
    auto infer_result = this->infer(knn_desc, x_infer_table, train_result.get_model());

    this->exact_nearest_indices_check(x_train_table, x_infer_table, infer_result);
}

TEMPLATE_LIST_TEST_M(knn_batch_test,
                     "BF16 distance blocks preserve nearest indices across repeated calls",
                     "[synthetic-dataset][knn][integration][batch][test]",
                     knn_bf_cls_float_only) {
    SKIP_IF(this->get_policy().is_gpu());
    SKIP_IF(!(oneapi::dal::detail::detect_cpu_features() &
              uint64_t(oneapi::dal::detail::cpu_feature::amx_bf16)));
    constexpr std::int64_t n = 513, d = 64;
    std::vector<float> x(n * d, 3.f), y(n * d, 1.f);
    std::fill_n(x.begin(), d, 1.f);
    std::fill_n(x.begin() + d, d, 1.25f);
    std::fill_n(x.end() - d, d, 2.f);
    std::fill_n(y.end() - d, d, 2.f);
    const auto train = homogen_table::wrap(x.data(), n, d);
    const auto query = homogen_table::wrap(y.data(), n, d);
    const auto desc = this->get_descriptor(n, 1);
    const te::scoped_float32_matmul_precision precision{
        daal::internal::Float32MatmulPrecision::require_bf16
    };
    const auto model = this->train(desc, train, this->arange(n)).get_model();
    for (int i = 0; i < 3; ++i) {
        this->exact_nearest_indices_check(train, query, this->infer(desc, query, model));
    }
}

TEMPLATE_LIST_TEST_M(knn_batch_test,
                     "BF16 distance blocks preserve nearest indices across repeated calls",
                     "[synthetic-dataset][knn][integration][batch][test]",
                     knn_bf_cls_float_only) {
    SKIP_IF(this->get_policy().is_gpu());
    SKIP_IF(!(oneapi::dal::detail::detect_cpu_features() &
              uint64_t(oneapi::dal::detail::cpu_feature::amx_bf16)));
    constexpr std::int64_t n = 513, d = 64;
    std::vector<float> x(n * d, 3.f), y(n * d, 1.f);
    std::fill_n(x.begin(), d, 1.f);
    std::fill_n(x.begin() + d, d, 1.25f);
    std::fill_n(x.end() - d, d, 2.f);
    std::fill_n(y.end() - d, d, 2.f);
    const auto train = homogen_table::wrap(x.data(), n, d);
    const auto query = homogen_table::wrap(y.data(), n, d);
    const auto desc = this->get_descriptor(n, 1);
    struct restore_precision {
        daal::internal::Float32MatmulPrecision old = daal_get_float32_matmul_precision();
        ~restore_precision() {
            daal_set_float32_matmul_precision(old);
        }
    } restore;
    daal_set_float32_matmul_precision(daal::internal::Float32MatmulPrecision::require_bf16);
    const auto model = this->train(desc, train, this->arange(n)).get_model();
    for (int i = 0; i < 3; ++i) {
        this->exact_nearest_indices_check(train, query, this->infer(desc, query, model));
    }
}

TEMPLATE_LIST_TEST_M(knn_batch_test,
                     "adaptive BF16 preserves nearest points across a block boundary",
                     "[synthetic-dataset][knn][integration][batch][test]",
                     knn_bf_cls_float_only) {
    SKIP_IF(this->get_policy().is_gpu());
    constexpr std::int64_t n = 2049, d = 64;
    const float query_value = GENERATE(1.f, 1.0001f);
    std::vector<float> x(n * d, 3.f), y(n * d, query_value);
    std::fill_n(x.begin(), d, 1.001f);
    std::fill_n(x.begin() + d, d, 1.003f);
    std::fill_n(x.end() - d, d, 2.f);
    std::fill_n(y.end() - d, d, 2.f);
    const auto train = homogen_table::wrap(x.data(), n, d);
    const auto query = homogen_table::wrap(y.data(), n, d);
    const auto desc = this->get_descriptor(n, 1);
    struct restore_precision {
        daal::internal::Float32MatmulPrecision old = daal_get_float32_matmul_precision();
        ~restore_precision() {
            daal_set_float32_matmul_precision(old);
        }
    } restore;
    daal_set_float32_matmul_precision(daal::internal::Float32MatmulPrecision::adaptive_bf16);
    const auto model = this->train(desc, train, this->arange(n)).get_model();
    using impl_t = backend::brute_force_model_impl<task::classification>;
    const auto impl = backend::dynamic_cast_to_knn_model<task::classification, impl_t>(model);
    const auto small = homogen_table::wrap(y.data(), 512, d);
    this->exact_nearest_indices_check(train, small, this->infer(desc, small, model));
    REQUIRE_FALSE(impl->get_distance_cache());
    SECTION("nearest indices without requiring cache support") {
        this->exact_nearest_indices_check(train, query, this->infer(desc, query, model));
        std::swap_ranges(x.begin(), x.begin() + d, x.end() - d);
        this->exact_nearest_indices_check(train, query, this->infer(desc, query, model));
    }
#if defined(TARGET_X86_64) && !defined(DAAL_REF)
    SECTION("reuse and invalidate the adaptive distance cache") {
        const oneapi::dal::detail::system_parameters sys;
        SKIP_IF(!daal_has_amx_bf16() ||
                sys.get_top_enabled_cpu_extension() != oneapi::dal::detail::cpu_extension::avx512 ||
                sys.get_l2_cache_size() < 2 * 1024 * 1024);
        // With 64 features each worker needs one 64-row query tile.
        const std::int64_t workers = oneapi::dal::detail::threader_get_max_threads();
        const auto m = std::max(n, 64 * workers + 1);
        std::vector<float> rows(m * d, query_value);
        std::fill_n(rows.end() - d, d, 2.f);
        const auto batch = homogen_table::wrap(rows.data(), m, d);
        this->exact_nearest_indices_check(train, batch, this->infer(desc, batch, model));
        const auto first = impl->get_distance_cache();
        REQUIRE(first);
        this->exact_nearest_indices_check(train, batch, this->infer(desc, batch, model));
        REQUIRE(impl->get_distance_cache() == first);
        std::swap_ranges(x.begin(), x.begin() + d, x.end() - d);
        this->exact_nearest_indices_check(train, small, this->infer(desc, small, model));
        REQUIRE(impl->get_distance_cache() == first);
        this->exact_nearest_indices_check(train, batch, this->infer(desc, batch, model));
        const auto replacement = impl->get_distance_cache();
        REQUIRE(replacement);
        REQUIRE(replacement != first);
        impl->replace_distance_cache(first, nullptr);
        REQUIRE(impl->get_distance_cache() == replacement);
        impl->replace_distance_cache(replacement, nullptr);
        REQUIRE_FALSE(impl->get_distance_cache());
        this->exact_nearest_indices_check(train, batch, this->infer(desc, batch, model));
        REQUIRE(impl->get_distance_cache());
    }
#endif
}

TEMPLATE_LIST_TEST_M(knn_batch_test,
                     "mixed BF16 retains the tenth neighbor across truncation",
                     "[synthetic-dataset][knn][integration][batch][test]",
                     knn_bf_cls_float_only) {
    SKIP_IF(this->get_policy().is_gpu());
    constexpr std::int64_t n = 512, m = 2048, d = 784, k = 10;
    struct restore_precision {
        daal::internal::Float32MatmulPrecision old = daal_get_float32_matmul_precision();
        ~restore_precision() {
            daal_set_float32_matmul_precision(old);
        }
    } restore;
    daal_set_float32_matmul_precision(daal::internal::Float32MatmulPrecision::adaptive_bf16);
    std::vector<float> x(n * d, 4.f), y(m * d, 1.f);
    std::fill_n(x.begin(), 9 * d, 1.f);
    const bool opposite = GENERATE(false, true);
    const auto competitors = GENERATE(9, 17);
    // The first nine are exact matches. The tenth differs by 0.5038 versus 0.505.
    std::fill_n(x.begin() + 9 * d, d, opposite ? 1.5038f : 1.501002f);
    std::fill_n(x.begin() + 10 * d, competitors * d, opposite ? 0.495f : 1.501005f);
    const auto train = homogen_table::wrap(x.data(), n, d);
    const auto query = homogen_table::wrap(y.data(), m, d);
    const auto desc = this->get_descriptor(n, k);
    const auto model = this->train(desc, train, this->arange(n)).get_model();
    const auto result = this->infer(desc, query, model);
    const auto indices = row_accessor<const std::int32_t>(result.get_indices()).pull();
    for (std::int64_t i = 0; i < m; ++i) {
        REQUIRE(indices[i * k + k - 1] == 9);
    }
}

TEMPLATE_LIST_TEST_M(knn_batch_test,
                     "Euclidean kNN preserves a match after a common translation",
                     "[knn][integration][batch]",
                     knn_bf_cls_float_only) {
    SKIP_IF(this->get_policy().is_gpu());
    struct restore_precision {
        daal::internal::Float32MatmulPrecision old = daal_get_float32_matmul_precision();
        ~restore_precision() {
            daal_set_float32_matmul_precision(old);
        }
    } restore;
    using precision = daal::internal::Float32MatmulPrecision;
    daal_set_float32_matmul_precision(precision::adaptive_bf16);
    constexpr std::int64_t n = 129, d = 64;
    const float shift = GENERATE(0.f, 65536.f, -65536.f);
    const std::int64_t m = GENERATE(1, 129, 1025);
    std::vector<float> x(n * d, shift), y(m * d, shift);
    x[(n - 1) * d] += 8.f;
    for (std::int64_t i = 0; i < m; ++i) {
        y[i * d] += 8.f;
    }
    const auto desc = this->get_descriptor(n, 1);
    const auto train = homogen_table::wrap(x.data(), n, d);
    const auto model = this->train(desc, train, this->arange(n)).get_model();
    const auto result = this->infer(desc, homogen_table::wrap(y.data(), m, d), model);
    const auto indices = row_accessor<const std::int32_t>(result.get_indices()).pull();
    for (std::int64_t i = 0; i < m; ++i) {
        REQUIRE(indices[i] == n - 1);
    }
}

} // namespace oneapi::dal::knn::test
