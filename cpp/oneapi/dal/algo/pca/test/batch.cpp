/*******************************************************************************
* Copyright 2020 Intel Corporation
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

#include "oneapi/dal/algo/pca/test/fixture.hpp"

namespace oneapi::dal::pca::test {

namespace te = dal::test::engine;
namespace la = te::linalg;
namespace pca = oneapi::dal::pca;
using pca_types = COMBINE_TYPES((float, double), (pca::method::cov, pca::method::svd));
using pca_types_cov = COMBINE_TYPES((float, double), (pca::method::cov));
using pca_types_svd = COMBINE_TYPES((float, double), (pca::method::svd));
using pca_types_precomputed = COMBINE_TYPES((float, double), (method::precomputed));

template <typename TestType>
class pca_batch_test : public pca_test<TestType, pca_batch_test<TestType>> {};

TEMPLATE_LIST_TEST_M(pca_batch_test, "pca common flow", "[pca][integration][batch]", pca_types) {
    SKIP_IF(this->not_float64_friendly());

    const te::dataframe data =
        GENERATE_DATAFRAME(te::dataframe_builder{ 100, 10 }.fill_uniform(0.2, 0.5),
                           te::dataframe_builder{ 100000, 10 }.fill_uniform(-0.2, 1.5));

    // Homogen floating point type is the same as algorithm's floating point type
    const auto data_table_id = this->get_homogen_table_id();

    const std::int64_t component_count = GENERATE_COPY(0,
                                                       1,
                                                       data.get_column_count(),
                                                       data.get_column_count() - 1,
                                                       data.get_column_count() / 2);

    this->general_checks(data, component_count, data_table_id);
}

TEMPLATE_LIST_TEST_M(pca_batch_test,
                     "pca on gold data",
                     "[pca][integration][batch][gold]",
                     pca_types) {
    SKIP_IF(this->not_float64_friendly());

    const std::int64_t component_count = 0;
    const bool deterministic = true;
    const auto pca_desc = this->get_descriptor(component_count, deterministic);
    const auto gold_data = this->get_gold_data();

    const auto pca_result = te::train(this->get_policy(), pca_desc, gold_data);
    const auto eigenvalues = pca_result.get_eigenvalues();
    const auto eigenvectors = pca_result.get_eigenvectors();

    SECTION("check eigenvalues") {
        const auto gold_eigenvalues = this->get_gold_eigenvalues();
        this->check_eigenvalues(gold_eigenvalues, eigenvalues);
    }

    SECTION("check eigenvectors") {
        const auto gold_eigenvectors = this->get_gold_eigenvectors();
        this->check_eigenvectors(gold_eigenvectors, eigenvectors);
    }
}

TEMPLATE_LIST_TEST_M(pca_batch_test,
                     "pca GPU results are on device",
                     "[pca][integration][batch]",
                     pca_types) {
    SKIP_IF(this->not_float64_friendly());
    SKIP_IF(this->get_policy().is_cpu());
#ifdef ONEDAL_DATA_PARALLEL
    const auto normalization = GENERATE(pca::normalization::none, pca::normalization::zscore);
    const te::dataframe data =
        GENERATE_DATAFRAME(te::dataframe_builder{ 100, 10 }.fill_uniform(-0.2, 1.5));
    const table x = data.get_table(this->get_policy(), this->get_homogen_table_id());

    const auto pca_desc =
        this->get_descriptor(0)
            .set_normalization_mode(normalization)
            .set_result_options(pca::result_options::eigenvectors |
                                pca::result_options::eigenvalues | pca::result_options::vars |
                                pca::result_options::means | pca::result_options::singular_values |
                                pca::result_options::explained_variances_ratio);
    const auto result = this->train(pca_desc, x);

    te::check_if_table_on_device(result.get_eigenvectors());
    te::check_if_table_on_device(result.get_eigenvalues());
    te::check_if_table_on_device(result.get_variances());
    te::check_if_table_on_device(result.get_means());
    te::check_if_table_on_device(result.get_singular_values());
    te::check_if_table_on_device(result.get_explained_variances_ratio());
#endif
}

TEMPLATE_LIST_TEST_M(pca_batch_test,
                     "pca explained variances ratio is eigenvalues over total variance",
                     "[pca][integration][batch]",
                     pca_types_cov) {
    SKIP_IF(this->not_float64_friendly());
    using Float = std::tuple_element_t<0, TestType>;

    const auto pca_desc = this->get_descriptor(0, true).set_result_options(
        pca::result_options::eigenvectors | pca::result_options::eigenvalues |
        pca::result_options::vars | pca::result_options::means |
        pca::result_options::explained_variances_ratio);
    const auto gold_data = this->get_gold_data();

    for (int fit = 0; fit < 4; ++fit) {
        const auto result = te::train(this->get_policy(), pca_desc, gold_data);
        const auto eigenvalues = row_accessor<const Float>(result.get_eigenvalues()).pull();
        const auto vars = row_accessor<const Float>(result.get_variances()).pull();
        const auto ratios =
            row_accessor<const Float>(result.get_explained_variances_ratio()).pull();

        double total = 0;
        for (std::int64_t j = 0; j < vars.get_count(); ++j) {
            total += vars[j];
        }
        REQUIRE(ratios.get_count() == eigenvalues.get_count());
        for (std::int64_t i = 0; i < ratios.get_count(); ++i) {
            CAPTURE(fit, i, ratios[i], eigenvalues[i], total);
            REQUIRE(std::abs(double(ratios[i]) - double(eigenvalues[i]) / total) <= 1e-5);
        }
    }
}

TEMPLATE_LIST_TEST_M(pca_batch_test,
                     "pca common flow higgs",
                     "[external-dataset][pca][integration][batch]",
                     pca_types) {
    SKIP_IF(this->not_float64_friendly());

    const std::int64_t component_count = 0;
    const te::dataframe data =
        GENERATE_DATAFRAME(te::dataframe_builder{ "workloads/higgs/dataset/higgs_100t_train.csv" });

    const auto data_table_id = this->get_homogen_table_id();

    this->general_checks(data, component_count, data_table_id);
}

TEMPLATE_LIST_TEST_M(pca_batch_test,
                     "pca with cov",
                     "[pca][integration][precomputed][batch]",
                     pca_types_precomputed) {
    SKIP_IF(this->not_float64_friendly());

    const std::int64_t component_count = 0;
    const bool deterministic = true;
    const auto pca_desc = this->get_descriptor(component_count, deterministic);
    const auto gold_data = this->get_gold_cor();

    const auto pca_result = te::train(this->get_policy(), pca_desc, gold_data);
    const auto eigenvalues = pca_result.get_eigenvalues();

    const auto eigenvectors = pca_result.get_eigenvectors();

    SECTION("check eigenvalues") {
        const auto gold_eigenvalues = this->get_gold_eigenvalues();
        this->check_eigenvalues(gold_eigenvalues, eigenvalues);
    }

    SECTION("check eigenvectors") {
        const auto gold_eigenvectors = this->get_gold_eigenvectors();
        this->check_eigenvectors(gold_eigenvectors, eigenvectors);
    }
}

} // namespace oneapi::dal::pca::test
