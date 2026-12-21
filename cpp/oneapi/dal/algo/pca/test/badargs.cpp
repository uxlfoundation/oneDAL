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

#include <array>
#include <type_traits>
#include <vector>

#include "oneapi/dal/algo/pca/infer.hpp"
#include "oneapi/dal/algo/pca/partial_train.hpp"
#include "oneapi/dal/algo/pca/train.hpp"
#include "oneapi/dal/algo/pca/finalize_train.hpp"
#include "oneapi/dal/table/row_accessor.hpp"

#include "oneapi/dal/test/engine/common.hpp"
#include "oneapi/dal/test/engine/fixtures.hpp"

namespace oneapi::dal::pca::test {

namespace te = dal::test::engine;

template <typename TestType>
class pca_badarg_test : public te::algo_fixture {
public:
    using Float = std::tuple_element_t<0, TestType>;
    using Method = std::tuple_element_t<1, TestType>;
    static constexpr std::int64_t row_count = 8;
    static constexpr std::int64_t column_count = 2;
    static constexpr std::int64_t element_count = row_count * column_count;

    auto get_descriptor() const {
        return pca::descriptor<float, Method, pca::task::dim_reduction>{};
    }

    table get_train_data(std::int64_t override_row_count = row_count,
                         std::int64_t override_column_count = column_count) const {
        ONEDAL_ASSERT(override_row_count * override_column_count <= element_count);
        return homogen_table::wrap(train_data_.data(), override_row_count, override_column_count);
    }

    table get_infer_data(std::int64_t override_row_count = row_count,
                         std::int64_t override_column_count = column_count) const {
        ONEDAL_ASSERT(override_row_count * override_column_count <= element_count);
        return homogen_table::wrap(infer_data_.data(), override_row_count, override_column_count);
    }

private:
    static constexpr std::array<float, element_count> train_data_ = {
        1.0, 1.0, 2.0, 2.0, 1.0, 2.0, 2.0, 1.0, -1.0, -1.0, -1.0, -2.0, -2.0, -1.0, -2.0, -2.0
    };

    static constexpr std::array<float, element_count> infer_data_ = {
        1.0, 1.0, 2.0, 2.0, 1.0, 2.0, 2.0, 1.0, -1.0, -1.0, -1.0, -2.0, -2.0, -1.0, -2.0, -2.0
    };
};

using pca_types = COMBINE_TYPES((float, double), (pca::method::cov, pca::method::svd));

#define PCA_BADARG_TEST(name) \
    TEMPLATE_LIST_TEST_M(pca_badarg_test, name, "[pca][badarg]", pca_types)

PCA_BADARG_TEST("accepts non-negative component_count") {
    REQUIRE_NOTHROW(this->get_descriptor().set_component_count(0));
}

PCA_BADARG_TEST("throws if component_count is negative") {
    REQUIRE_THROWS_AS(this->get_descriptor().set_component_count(-1), domain_error);
}

PCA_BADARG_TEST("throws if train data is empty") {
    const auto pca_desc = this->get_descriptor().set_component_count(2);

    REQUIRE_THROWS_AS(this->train(pca_desc, homogen_table{}), domain_error);
}

PCA_BADARG_TEST("throws if train data columns less than component count") {
    const auto pca_desc = this->get_descriptor().set_component_count(4);

    REQUIRE_THROWS_AS(this->train(pca_desc, this->get_train_data()), invalid_argument);
}

PCA_BADARG_TEST("throws if infer data is empty") {
    const auto pca_desc = this->get_descriptor().set_component_count(2);
    const auto model = this->train(pca_desc, this->get_train_data()).get_model();

    REQUIRE_THROWS_AS(this->infer(pca_desc, model, homogen_table{}), domain_error);
}

PCA_BADARG_TEST("throws if component count neq eigenvector_rows") {
    auto pca_desc = this->get_descriptor().set_component_count(2);
    const auto model = this->train(pca_desc, this->get_train_data()).get_model();
    pca_desc.set_component_count(4);

    REQUIRE_THROWS_AS(this->infer(pca_desc, model, this->get_infer_data()), invalid_argument);
}

PCA_BADARG_TEST("throws if infer data column count neq eigenvector columns") {
    const auto pca_desc = this->get_descriptor().set_component_count(2);
    const auto model = this->train(pca_desc, this->get_train_data()).get_model();
    const auto infer_data = this->get_infer_data(4, 4);

    REQUIRE_THROWS_AS(this->infer(pca_desc, model, infer_data), invalid_argument);
}

// The partial sums and cross-product are updated in place, so a block with another column count
// used to write out of them.
PCA_BADARG_TEST("throws if a partial block does not match the partial result") {
    using Float = std::tuple_element_t<0, TestType>;
    using Method = std::tuple_element_t<1, TestType>;
    SKIP_IF((std::is_same_v<Float, double> && !this->get_policy().has_native_float64()));
    SKIP_IF((this->get_policy().is_gpu() && std::is_same_v<Method, pca::method::svd>));
    constexpr std::int64_t row_count = 8;
    const std::vector<Float> values(row_count * 4, Float(1));
    const auto wide = homogen_table::wrap(values.data(), row_count, 4);
    const auto narrow = homogen_table::wrap(values.data(), row_count, 3);

    const auto desc =
        pca::descriptor<Float, Method>{}.set_component_count(2).set_deterministic(true);
    const auto partial = this->partial_train(desc, partial_train_result<>{}, wide);

    REQUIRE_THROWS_AS(this->partial_train(desc, partial, narrow), invalid_argument);
    REQUIRE_NOTHROW(this->partial_train(desc, partial, wide));
}

PCA_BADARG_TEST("checks the train data when parameters are passed explicitly") {
    const auto pca_desc = this->get_descriptor().set_component_count(3);
    const auto params = detail::train_parameters<pca::task::dim_reduction>{};
    REQUIRE_THROWS_AS(this->train(pca_desc, params, this->get_train_data()), invalid_argument);
}

PCA_BADARG_TEST("throws if the partial result is empty or inconsistent") {
    const auto pca_desc = this->get_descriptor().set_component_count(2);
    REQUIRE_THROWS_AS(this->finalize_train(pca_desc, partial_train_result<>{}), domain_error);

    const std::vector<float> values(9, 1.0f);
    const auto partial = partial_train_result<>{}
                             .set_partial_n_rows(homogen_table::wrap(values.data(), 1, 1))
                             .set_partial_sum(homogen_table::wrap(values.data(), 1, 2))
                             .set_partial_crossproduct(homogen_table::wrap(values.data(), 3, 3));
    REQUIRE_THROWS_AS(this->partial_train(pca_desc, partial, this->get_train_data()),
                      invalid_argument);
    REQUIRE_THROWS_AS(this->finalize_train(pca_desc, partial), invalid_argument);
}

// The covariance kernels read a `p x p` cross-product, the SVD ones a `1 x p` row.
PCA_BADARG_TEST("throws if the cross-product does not have the shape of the method") {
    const auto pca_desc = this->get_descriptor().set_component_count(2);
    const std::vector<float> values(4, 1.0f);
    constexpr bool is_svd = std::is_same_v<std::tuple_element_t<1, TestType>, pca::method::svd>;
    const std::int64_t wrong_row_count = is_svd ? 2 : 1;
    const auto partial =
        partial_train_result<>{}
            .set_partial_n_rows(homogen_table::wrap(values.data(), 1, 1))
            .set_partial_sum(homogen_table::wrap(values.data(), 1, 2))
            .set_partial_crossproduct(homogen_table::wrap(values.data(), wrong_row_count, 2));
    REQUIRE_THROWS_AS(this->partial_train(pca_desc, partial, this->get_train_data()),
                      invalid_argument);
    REQUIRE_THROWS_AS(this->finalize_train(pca_desc, partial), invalid_argument);
}

PCA_BADARG_TEST("throws if the model statistics do not match the infer data") {
    const auto pca_desc = this->get_descriptor().set_component_count(2);
    const std::vector<float> values(3, 1.0f);
    const auto wide = homogen_table::wrap(values.data(), 1, 3);
    // Copies of a model share their tables, so each case trains its own model.
    const auto train = [&]() {
        return this->train(pca_desc, this->get_train_data()).get_model();
    };

    REQUIRE_THROWS_AS(this->infer(pca_desc, train().set_means(wide), this->get_infer_data()),
                      invalid_argument);
    REQUIRE_THROWS_AS(this->infer(pca_desc, train().set_variances(wide), this->get_infer_data()),
                      invalid_argument);
    REQUIRE_NOTHROW(this->infer(pca_desc, train(), this->get_infer_data()));
}

// scikit-learn-intelex passes the model statistics as column vectors.
PCA_BADARG_TEST("accepts the model statistics as column vectors") {
    const auto normalization_mode = GENERATE(normalization::mean_center, normalization::zscore);
    const bool whiten = GENERATE(false, true);
    const auto pca_desc = this->get_descriptor()
                              .set_component_count(2)
                              .set_normalization_mode(normalization_mode)
                              .set_whiten(whiten);
    const auto as_column = [](const table& t) -> table {
        if (!t.has_data()) {
            return t;
        }
        const auto values = row_accessor<const float>(t).pull({ 0, -1 });
        return homogen_table::wrap(values, values.get_count(), 1);
    };

    const auto model = this->train(pca_desc, this->get_train_data()).get_model();
    const auto expected = this->infer(pca_desc, model, this->get_infer_data());
    auto column_model = this->train(pca_desc, this->get_train_data()).get_model();
    column_model.set_means(as_column(model.get_means()))
        .set_variances(as_column(model.get_variances()))
        .set_eigenvalues(as_column(model.get_eigenvalues()));
    const auto result = this->infer(pca_desc, column_model, this->get_infer_data());

    const auto expected_values =
        row_accessor<const float>(expected.get_transformed_data()).pull({ 0, -1 });
    const auto values = row_accessor<const float>(result.get_transformed_data()).pull({ 0, -1 });
    REQUIRE(values.get_count() == expected_values.get_count());
    for (std::int64_t i = 0; i < values.get_count(); ++i) {
        REQUIRE(values[i] == expected_values[i]);
    }
}

using pca_precomputed_types = COMBINE_TYPES((float), (pca::method::precomputed));

TEMPLATE_LIST_TEST_M(pca_badarg_test,
                     "throws if the precomputed matrix is not square",
                     "[pca][badarg]",
                     pca_precomputed_types) {
    REQUIRE_THROWS_AS(this->train(this->get_descriptor(), this->get_train_data()),
                      invalid_argument);
}

} // namespace oneapi::dal::pca::test
