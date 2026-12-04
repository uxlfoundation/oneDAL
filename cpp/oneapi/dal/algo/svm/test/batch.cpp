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
#include <array>
#include <cmath>
#include <vector>

#include "oneapi/dal/algo/svm/infer.hpp"
#include "oneapi/dal/algo/svm/train.hpp"

#include "oneapi/dal/test/engine/common.hpp"
#include "oneapi/dal/test/engine/dataframe.hpp"
#include "oneapi/dal/test/engine/fixtures.hpp"
#include "oneapi/dal/test/engine/math.hpp"
#include "oneapi/dal/test/engine/metrics/classification.hpp"
#include "oneapi/dal/test/engine/tables.hpp"

#include "oneapi/dal/table/csr.hpp"
#include "oneapi/dal/table/homogen.hpp"
#include "oneapi/dal/table/row_accessor.hpp"

namespace oneapi::dal::svm::test {

namespace te = dal::test::engine;
namespace rbf = dal::rbf_kernel;
namespace linear = dal::linear_kernel;
namespace polynomial = dal::polynomial_kernel;
namespace sigmoid = dal::sigmoid_kernel;

template <typename TestType>
class svm_batch_test : public te::float_algo_fixture<std::tuple_element_t<0, TestType>> {
public:
    using Float = std::tuple_element_t<0, TestType>;
    using Method = std::tuple_element_t<1, TestType>;
    using KernelTypeLinear = linear::descriptor<Float, linear::method::dense>;
    using KernelTypeRBF = rbf::descriptor<Float, rbf::method::dense>;
    using KernelTypePolynomial = polynomial::descriptor<Float, polynomial::method::dense>;
    using KernelTypeSigmoid = sigmoid::descriptor<Float, sigmoid::method::dense>;

    bool not_available_on_device() {
        constexpr bool is_smo = std::is_same_v<Method, svm::method::smo>;
        return this->get_policy().is_gpu() && is_smo;
    }

    bool kernel_not_available_on_device() {
        return this->get_policy().is_gpu();
    }

    bool weights_not_available_on_device() {
        return this->get_policy().is_gpu();
    }

    bool multiclass_not_available_on_device() {
        return this->get_policy().is_gpu();
    }

    te::table_id get_homogen_table_id() const {
        return te::table_id::homogen<Float>();
    }

    template <class KernelType>
    void check_kernel(
        const table& train_data,
        const table& train_responses,
        const svm::descriptor<Float, Method, svm::task::classification, KernelType>& desc,
        const std::int64_t support_vector_count,
        const table& support_indices,
        const table& decision_function,
        const table& responses) {
        CAPTURE(support_vector_count);

        INFO("run training");
        auto train_result = this->train(desc, train_data, train_responses);
        const auto model = train_result.get_model();
        check_train_result(train_data, train_result, support_vector_count, support_indices);

        INFO("run inference");
        const auto infer_result = this->infer(desc, model, train_data);
        check_infer_result(train_data, infer_result, decision_function, responses);
    }

    void check_different_responses(
        const table& train_data,
        const table& train_responses,
        const svm::descriptor<Float, Method, svm::task::classification, KernelTypeLinear>& desc,
        const std::int64_t support_vector_count,
        const table& support_indices,
        const Float* expected_responses) {
        CAPTURE(support_vector_count);

        INFO("run training");
        auto train_result = this->train(desc, train_data, train_responses);
        const auto model = train_result.get_model();
        check_train_result(train_data, train_result, support_vector_count, support_indices);

        INFO("check if first and second class response is expected");
        REQUIRE(model.get_first_class_response() == expected_responses[0]);
        REQUIRE(model.get_second_class_response() == expected_responses[1]);
    }

    void check_weights(
        const table& train_data,
        const table& train_responses,
        const table& train_weights,
        const svm::descriptor<Float, Method, svm::task::classification, KernelTypeLinear>& desc,
        const std::int64_t support_vector_count,
        const table& support_indices,
        const table& test_data,
        const table& expected_decision_function) {
        CAPTURE(support_vector_count);

        INFO("run training");
        auto train_result = this->train(desc, train_data, train_responses, train_weights);
        const auto model = train_result.get_model();
        check_train_result(train_data, train_result, support_vector_count, support_indices);

        INFO("run inference");
        const auto infer_result = this->infer(desc, model, test_data);
        const auto decision_function = infer_result.get_decision_function();

        INFO("check if decision fuction is expected");
        check_table_match(expected_decision_function, decision_function);
    }

    void check_train_result(const table& train_data,
                            const svm::train_result<>& result,
                            const std::int64_t support_vector_count,
                            const table& support_indices) {
        check_shapes(train_data, result, support_vector_count);
        check_nans(result);

        INFO("check if support_indices values is expected");
        check_table_match(support_indices, result.get_support_indices());
    }

    void check_infer_result(const table& infer_data,
                            const svm::infer_result<>& result,
                            const table& decision_function,
                            const table& responses) {
        check_shapes(infer_data, result);
        check_nans(result);

        if (decision_function.has_data()) {
            INFO("check if decision_function values is expected");
            check_table_match(decision_function, result.get_decision_function());
        }

        INFO("check if responses values is expected");
        check_table_match(responses, result.get_responses());
    }

    void check_table_match(const table& reference, const table& actual_value) {
        const double tol = te::get_tolerance<Float>(1e-4, 1e-10);
        const double diff = te::rel_error(reference, actual_value, tol);
        CHECK(diff < tol);
    }

    void check_shapes(const table& train_data,
                      const svm::train_result<>& result,
                      const std::int64_t support_vector_count) {
        const auto [support_vectors, support_indices, coeffs] = unpack_result(result);

        INFO("check if support_vector_count is expected");
        REQUIRE(result.get_support_vector_count() == support_vector_count);

        INFO("check if support_vectors shape is expected");
        REQUIRE(support_vectors.get_row_count() == support_vector_count);
        REQUIRE(support_vectors.get_column_count() == train_data.get_column_count());

        INFO("check if support_indices shape is expected");
        REQUIRE(support_indices.get_row_count() == support_vector_count);
        REQUIRE(support_indices.get_column_count() == 1);

        INFO("check if coeffs shape is expected");
        REQUIRE(coeffs.get_row_count() == support_vector_count);
        REQUIRE(coeffs.get_column_count() == 1);
    }

    void check_nans(const svm::train_result<>& result) {
        const auto [support_vectors, support_indices, coeffs] = unpack_result(result);

        INFO("check if there is no NaN in support_vectors");
        REQUIRE(te::has_no_nans(support_vectors));

        INFO("check if there is no NaN in support_indices");
        REQUIRE(te::has_no_nans(support_indices));

        INFO("check if there is no NaN in coeffs");
        REQUIRE(te::has_no_nans(coeffs));
    }

    void check_shapes(const table& infer_data, const svm::infer_result<>& result) {
        const auto [responses, decision_function] = unpack_result(result);

        INFO("check if responses shape is expected");
        REQUIRE(responses.get_row_count() == infer_data.get_row_count());
        REQUIRE(responses.get_column_count() == 1);

        INFO("check if decision_function shape is expected");
        REQUIRE(decision_function.get_row_count() == infer_data.get_row_count());
        REQUIRE(decision_function.get_column_count() == 1);
    }

    void check_nans(const svm::infer_result<>& result) {
        const auto [responses, decision_function] = unpack_result(result);

        INFO("check if there is no NaN in responses");
        REQUIRE(te::has_no_nans(responses));

        INFO("check if there is no NaN in decision_function");
        REQUIRE(te::has_no_nans(decision_function));
    }

    template <class KernelType>
    void check_kernel_accuracy(
        const table& train_data,
        const table& train_responses,
        const table& test_data,
        const table& test_responses,
        svm::descriptor<Float, Method, svm::task::classification, KernelType>& desc,
        const Float ref_accuracy) {
        INFO("set desctiptor parameters");
        desc.set_accuracy_threshold(0.001);
        desc.set_max_iteration_count(10 * train_data.get_row_count());
        desc.set_cache_size(2048.0);
        desc.set_tau(1.0e-6);

        INFO("run training");
        auto train_result = this->train(desc, train_data, train_responses);
        const auto model = train_result.get_model();
        check_shapes(train_data, train_result, model.get_support_vector_count());
        check_nans(train_result);

        INFO("run inference");
        const auto infer_result = this->infer(desc, model, test_data);
        check_shapes(test_data, infer_result);
        check_nans(infer_result);

        const Float tolerance = 1e-5;

        const auto score_table =
            te::accuracy_score<Float>(infer_result.get_responses(), test_responses, tolerance);
        const auto score = row_accessor<const Float>(score_table).pull({ 0, -1 })[0];

        CAPTURE(score);
        REQUIRE(score >= ref_accuracy);
    }

private:
    static auto unpack_result(const svm::train_result<>& result) {
        const auto support_vectors = result.get_support_vectors();
        const auto support_indices = result.get_support_indices();
        const auto coeffs = result.get_coeffs();
        return std::make_tuple(support_vectors, support_indices, coeffs);
    }

    static auto unpack_result(const svm::infer_result<>& result) {
        const auto responses = result.get_responses();
        const auto decision_function = result.get_decision_function();
        return std::make_tuple(responses, decision_function);
    }
};

using svm_types = COMBINE_TYPES((float, double), (svm::method::thunder, svm::method::smo));
using svm_nightly_types = COMBINE_TYPES((float, double), (svm::method::thunder));

TEMPLATE_LIST_TEST_M(svm_batch_test,
                     "svm polynomial manual dataset",
                     "[svm][integration][batch][polynomial]",
                     svm_types) {
    SKIP_IF(this->not_available_on_device());
    SKIP_IF(this->not_float64_friendly());
    SKIP_IF(this->kernel_not_available_on_device());

    using float_t = std::tuple_element_t<0, TestType>;
    using method_t = std::tuple_element_t<1, TestType>;
    using kernel_t = polynomial::descriptor<float_t, polynomial::method::dense>;

    constexpr std::int64_t row_count_train = 19;
    constexpr std::int64_t column_count = 2;
    constexpr std::int64_t element_count_train = row_count_train * column_count;

    constexpr std::array<float_t, element_count_train> x_data = {
        -5, 2, -4, 1,  -3, 0, -2, -1, -1, -2, 0, -3, 1, -2, 2, -1, 3, 0, 4,
        1,  5, 2,  -1, 1,  0, 1,  1,  1,  -2, 2, -1, 2, 0,  2, 1,  2, 2, 2,
    };
    const auto x_train = homogen_table::wrap(x_data.data(), row_count_train, column_count);

    constexpr std::array<float_t, row_count_train> y_data = { -1, -1, -1, -1, -1, -1, -1,
                                                              -1, -1, -1, -1, 1,  1,  1,
                                                              1,  1,  1,  1,  1 };
    const auto y_train = homogen_table::wrap(y_data.data(), row_count_train, 1);

    constexpr std::int64_t row_count_test = 3;
    constexpr std::int64_t element_count_test = row_count_test * column_count;

    constexpr std::array<float_t, element_count_test> x_data_train = { 0, 0, -1, -1, 1, -1 };
    const auto x_test = homogen_table::wrap(x_data_train.data(), row_count_test, column_count);

    constexpr std::array<float_t, row_count_test> y_data_train = { 1, -1, -1 };
    const auto y_test = homogen_table::wrap(y_data_train.data(), row_count_test, 1);

    const double scale = 1;
    const double shift = 4;
    const double degree = 2;
    const double c = 1;

    const auto kernel_desc = kernel_t{}.set_scale(scale).set_shift(shift).set_degree(degree);
    auto svm_desc =
        svm::descriptor<float_t, method_t, svm::task::classification, kernel_t>{ kernel_desc }
            .set_c(c);

    const double ref_accuracy = 1;

    this->check_kernel_accuracy(x_train, y_train, x_test, y_test, svm_desc, ref_accuracy);
}

TEMPLATE_LIST_TEST_M(svm_batch_test,
                     "svm sigmoid manual dataset",
                     "[svm][integration][batch][sigmoid]",
                     svm_types) {
    SKIP_IF(this->not_available_on_device());
    SKIP_IF(this->not_float64_friendly());
    SKIP_IF(this->kernel_not_available_on_device());

    using float_t = std::tuple_element_t<0, TestType>;
    using method_t = std::tuple_element_t<1, TestType>;
    using kernel_t = sigmoid::descriptor<float_t, sigmoid::method::dense>;

    constexpr std::int64_t row_count_train = 19;
    constexpr std::int64_t column_count = 2;
    constexpr std::int64_t element_count_train = row_count_train * column_count;

    constexpr std::array<float_t, element_count_train> x_data = {
        -5, 2, -4, 1,  -3, 0, -2, -1, -1, -2, 0, -3, 1, -2, 2, -1, 3, 0, 4,
        1,  5, 2,  -1, 1,  0, 1,  1,  1,  -2, 2, -1, 2, 0,  2, 1,  2, 2, 2,
    };
    const auto x_train = homogen_table::wrap(x_data.data(), row_count_train, column_count);

    constexpr std::array<float_t, row_count_train> y_data = { -1, -1, -1, -1, -1, -1, -1,
                                                              -1, -1, -1, -1, 1,  1,  1,
                                                              1,  1,  1,  1,  1 };
    const auto y_train = homogen_table::wrap(y_data.data(), row_count_train, 1);

    constexpr std::int64_t row_count_test = 3;
    constexpr std::int64_t element_count_test = row_count_test * column_count;

    constexpr std::array<float_t, element_count_test> x_data_train = { 0, 0, -1, -1, 1, -1 };
    const auto x_test = homogen_table::wrap(x_data_train.data(), row_count_test, column_count);

    constexpr std::array<float_t, row_count_test> y_data_train = { 1, -1, -1 };
    const auto y_test = homogen_table::wrap(y_data_train.data(), row_count_test, 1);

    const double scale = 1;
    const double shift = 0;
    const double c = 1;

    const auto kernel_desc = kernel_t{}.set_scale(scale).set_shift(shift);
    auto svm_desc =
        svm::descriptor<float_t, method_t, svm::task::classification, kernel_t>{ kernel_desc }
            .set_c(c);

    const double ref_accuracy = 0.66666;

    this->check_kernel_accuracy(x_train, y_train, x_test, y_test, svm_desc, ref_accuracy);
}

TEMPLATE_LIST_TEST_M(svm_batch_test,
                     "svm polynomial mnist 2k",
                     "[svm][integration][batch][polynomial][external-dataset]",
                     svm_types) {
    SKIP_IF(this->not_available_on_device());
    SKIP_IF(this->not_float64_friendly());
    SKIP_IF(this->kernel_not_available_on_device());

    using float_t = std::tuple_element_t<0, TestType>;
    using method_t = std::tuple_element_t<1, TestType>;
    using kernel_t = polynomial::descriptor<float_t, polynomial::method::dense>;

    const te::dataframe train_data =
        GENERATE_DATAFRAME(te::dataframe_builder{ "svm/mnist_train_38_binary.csv" });
    const auto x_train = train_data.get_table(this->get_homogen_table_id(), range(0, -1));
    const auto y_train = train_data.get_table(
        this->get_homogen_table_id(),
        range(train_data.get_column_count() - 1, train_data.get_column_count()));

    const te::dataframe test_data =
        GENERATE_DATAFRAME(te::dataframe_builder{ "svm/mnist_test_38_binary.csv" });
    const table x_test = test_data.get_table(this->get_homogen_table_id(), range(0, -1));
    const table y_test = test_data.get_table(
        this->get_homogen_table_id(),
        range(train_data.get_column_count() - 1, train_data.get_column_count()));

    const auto kernel_desc = kernel_t{}.set_scale(3).set_shift(4).set_degree(3);

    const double c = 1.5e-3;
    auto svm_desc =
        svm::descriptor<float_t, method_t, svm::task::classification, kernel_t>{ kernel_desc }
            .set_c(c);

    const double ref_accuracy = 0.992;

    this->check_kernel_accuracy(x_train, y_train, x_test, y_test, svm_desc, ref_accuracy);
}

TEMPLATE_LIST_TEST_M(svm_batch_test,
                     "svm can classify linear separable surface with big margin",
                     "[svm][integration][batch][linear]",
                     svm_types) {
    // TODO: Fix problem with incorrect number of support vectors on CPU
    SKIP_IF(this->get_policy().is_cpu());
    SKIP_IF(this->not_available_on_device());
    SKIP_IF(this->not_float64_friendly());

    using float_t = std::tuple_element_t<0, TestType>;
    using method_t = std::tuple_element_t<1, TestType>;
    using kernel_t = linear::descriptor<float_t, linear::method::dense>;

    constexpr std::int64_t row_count_train = 6;
    constexpr std::int64_t column_count = 2;
    constexpr std::int64_t element_count_train = row_count_train * column_count;

    constexpr std::array<float_t, element_count_train> x_data = {
        -2.0, -1.0, -1.0, -1.0, -1.0, -2.0, 1.0, 1.0, 1.0, 2.0, 2.0, 1.0,
    };
    const auto x = homogen_table::wrap(x_data.data(), row_count_train, column_count);

    constexpr std::array<float_t, row_count_train> y_data = {
        -1.0, -1.0, -1.0, 1.0, 1.0, 1.0,
    };
    const auto y = homogen_table::wrap(y_data.data(), row_count_train, 1);

    const double scale = 1.0;
    const double c = 1e-1;

    const auto kernel_desc = kernel_t{}.set_scale(scale);
    const auto svm_desc =
        svm::descriptor<float_t, method_t, svm::task::classification, kernel_t>{ kernel_desc }
            .set_c(c);

    constexpr std::int64_t support_vector_count = 6;

    constexpr std::array<float_t, support_vector_count> support_indices_data = { 0, 1, 2, 3, 4, 5 };
    const auto support_indices =
        homogen_table::wrap(support_indices_data.data(), support_vector_count, 1);

    constexpr std::array<float_t, row_count_train> decision_function_data = { -1.0, -2.0 / 3,
                                                                              -1.0, 2.0 / 3,
                                                                              1.0,  1.0 };
    const auto decision_function =
        homogen_table::wrap(decision_function_data.data(), row_count_train, 1);

    constexpr std::array<float_t, row_count_train> responses_data = {
        -1.0, -1.0, -1.0, 1.0, 1.0, 1.0,
    };
    const auto responses = homogen_table::wrap(responses_data.data(), row_count_train, 1);

    this->check_kernel(x,
                       y,
                       svm_desc,
                       support_vector_count,
                       support_indices,
                       decision_function,
                       responses);
}

TEMPLATE_LIST_TEST_M(svm_batch_test,
                     "svm can classify linear not separable surface",
                     "[svm][integration][batch][linear]",
                     svm_types) {
    SKIP_IF(this->not_available_on_device());
    SKIP_IF(this->not_float64_friendly());

    using float_t = std::tuple_element_t<0, TestType>;
    using method_t = std::tuple_element_t<1, TestType>;
    using kernel_t = linear::descriptor<float_t, linear::method::dense>;

    constexpr std::int64_t row_count_train = 8;
    constexpr std::int64_t column_count = 2;
    constexpr std::int64_t element_count_train = row_count_train * column_count;

    constexpr std::array<float_t, element_count_train> x_data = {
        -2.0, -1.0, -1.0, -1.0, -1.0, -2.0, 1.0, 1.0, 1.0, 2.0, 2.0, 1.0, -3.0, -3.0, 3.0, 3.0
    };
    const auto x = homogen_table::wrap(x_data.data(), row_count_train, column_count);

    constexpr std::array<float_t, row_count_train> y_data = { -1.0, -1.0, -1.0, 1.0,
                                                              1.0,  1.0,  1.0,  -1.0 };
    const auto y = homogen_table::wrap(y_data.data(), row_count_train, 1);

    const double scale = 1.0;
    const double c = 1.0;

    const auto kernel_desc = kernel_t{}.set_scale(scale);
    const auto svm_desc =
        svm::descriptor<float_t, method_t, svm::task::classification, kernel_t>{}.set_c(c);

    constexpr std::int64_t support_vector_count = 8;

    constexpr std::array<float_t, support_vector_count> support_indices_data = { 0, 1, 2, 3,
                                                                                 4, 5, 6, 7 };
    const auto support_indices =
        homogen_table::wrap(support_indices_data.data(), support_vector_count, 1);

    constexpr std::array<float_t, row_count_train> decision_function_data = {
        -1.0, -2.0 / 3, -1.0, 2.0 / 3, 1.0, 1.0, -2.0, 2.0
    };
    const auto decision_function =
        homogen_table::wrap(decision_function_data.data(), row_count_train, 1);

    constexpr std::array<float_t, row_count_train> responses_data = { -1.0, -1.0, -1.0, 1.0,
                                                                      1.0,  1.0,  -1.0, 1.0 };
    const auto responses = homogen_table::wrap(responses_data.data(), row_count_train, 1);

    this->check_kernel(x,
                       y,
                       svm_desc,
                       support_vector_count,
                       support_indices,
                       decision_function,
                       responses);
}

TEMPLATE_LIST_TEST_M(svm_batch_test,
                     "svm can classify quadric separable surface with rbf kernel",
                     "[svm][integration][batch][rbf]",
                     svm_types) {
    SKIP_IF(this->not_available_on_device());
    SKIP_IF(this->not_float64_friendly());

    using float_t = std::tuple_element_t<0, TestType>;
    using method_t = std::tuple_element_t<1, TestType>;
    using kernel_t = rbf::descriptor<float_t, rbf::method::dense>;

    constexpr std::int64_t row_count_train = 12;
    constexpr std::int64_t column_count = 2;
    constexpr std::int64_t element_count_train = row_count_train * column_count;

    constexpr std::array<float_t, element_count_train> x_data = {
        -2.0, 0.0, -2.0, -1.0, -2.0, 1.0, 2.0, 0.0, 2.0, -1.0, 2.0, 1.0,
        -1.0, 0.0, -1.0, -0.5, -1.0, 0.5, 1.0, 0.5, 1.0, -0.5, 1.0, 0.5
    };
    const auto x = homogen_table::wrap(x_data.data(), row_count_train, column_count);

    constexpr std::array<float_t, row_count_train> y_data = { -1.0, -1.0, -1.0, -1.0, -1.0, -1.0,
                                                              1.0,  1.0,  1.0,  1.0,  1.0,  1.0 };
    const auto y = homogen_table::wrap(y_data.data(), row_count_train, 1);

    const double sigma = 1.0;
    const double c = 1.0;

    const auto kernel_desc = kernel_t{}.set_sigma(sigma);
    const auto svm_desc =
        svm::descriptor<float_t, method_t, svm::task::classification, kernel_t>{ kernel_desc }
            .set_c(c);

    constexpr std::int64_t support_vector_count = 12;

    constexpr std::array<float_t, support_vector_count> support_indices_data = {
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11
    };
    const auto support_indices =
        homogen_table::wrap(support_indices_data.data(), support_vector_count, 1);

    this->check_kernel(x, y, svm_desc, support_vector_count, support_indices, homogen_table{}, y);
}

TEMPLATE_LIST_TEST_M(svm_batch_test,
                     "svm can classify any two responses",
                     "[svm][integration][batch][linear]",
                     svm_types) {
    // TODO: Fix problem with incorrect number of support vectors on CPU
    SKIP_IF(this->get_policy().is_cpu());
    SKIP_IF(this->not_available_on_device());
    SKIP_IF(this->not_float64_friendly());

    using float_t = std::tuple_element_t<0, TestType>;
    using method_t = std::tuple_element_t<1, TestType>;
    using kernel_t = linear::descriptor<float_t, linear::method::dense>;

    constexpr std::int64_t row_count_train = 6;
    constexpr std::int64_t column_count = 2;
    constexpr std::int64_t element_count_train = row_count_train * column_count;

    using responses_pair_t =
        std::pair<std::array<float_t, row_count_train>, std::array<float_t, 2>>;

    constexpr std::array<float_t, element_count_train> x_data = { -2.0, -1.0, -1.0, -1.0,
                                                                  -1.0, -2.0, 1.0,  1.0,
                                                                  1.0,  2.0,  2.0,  1.0 };
    const auto x = homogen_table::wrap(x_data.data(), row_count_train, column_count);

    responses_pair_t responses =
        GENERATE_COPY(responses_pair_t({ -1.0, -1.0, -1.0, 1.0, 1.0, 1.0 }, { -1.0, 1.0 }),
                      responses_pair_t({ 0.0, 0.0, 0.0, 1.0, 1.0, 1.0 }, { 0.0, 1.0 }),
                      responses_pair_t({ 0.0, 0.0, 0.0, 2.0, 2.0, 2.0 }, { 0.0, 2.0 }),
                      responses_pair_t({ -1.0, -1.0, -1.0, 0.0, 0.0, 0.0 }, { -1.0, 0.0 }));

    const auto y = homogen_table::wrap(responses.first.data(), row_count_train, 1);

    const double scale = 1.0;
    const double c = 1e-1;

    const auto kernel_desc = kernel_t{}.set_scale(scale);
    const auto svm_desc =
        svm::descriptor<float_t, method_t, svm::task::classification, kernel_t>{ kernel_desc }
            .set_c(c);

    constexpr std::int64_t support_vector_count = 6;

    constexpr std::array<float_t, support_vector_count> support_indices_data = { 0, 1, 2, 3, 4, 5 };
    const auto support_indices =
        homogen_table::wrap(support_indices_data.data(), support_vector_count, 1);

    this->check_different_responses(x,
                                    y,
                                    svm_desc,
                                    support_vector_count,
                                    support_indices,
                                    responses.second.data());
}

TEMPLATE_LIST_TEST_M(svm_batch_test,
                     "svm can classify linear separable surface with weights",
                     "[svm][integration][batch][linear]",
                     svm_types) {
    SKIP_IF(this->not_available_on_device());
    SKIP_IF(this->weights_not_available_on_device());
    SKIP_IF(this->not_float64_friendly());

    using float_t = std::tuple_element_t<0, TestType>;
    using method_t = std::tuple_element_t<1, TestType>;
    using kernel_t = linear::descriptor<float_t, linear::method::dense>;

    constexpr std::int64_t row_count_train = 6;
    constexpr std::int64_t column_count = 2;
    constexpr std::int64_t element_count_train = row_count_train * column_count;

    using weights_pair_t = std::pair<std::array<float_t, row_count_train>, std::array<float_t, 1>>;

    constexpr std::array<float_t, element_count_train> x_data = { -2.0, 0.0, -1.0, -1.0, 0.0, -2.0,
                                                                  0.0,  2.0, 1.0,  1.0,  2.0, 0.0 };
    const auto x = homogen_table::wrap(x_data.data(), row_count_train, column_count);

    constexpr std::array<float_t, row_count_train> y_data = {
        -1.0, -1.0, -1.0, 1.0, 1.0, 1.0,
    };
    const auto y = homogen_table::wrap(y_data.data(), row_count_train, 1);

    weights_pair_t weights_data =
        GENERATE_COPY(weights_pair_t({ 1.0, 1.0, 1.0, 1.0, 1.0, 1.0 }, { 0.0 }),
                      weights_pair_t({ 10.0, 0.1, 0.1, 0.1, 0.1, 10.0 }, { -0.44 }),
                      weights_pair_t({ 0.1, 0.1, 10.0, 10.0, 0.1, 0.1 }, { 0.44 }));

    const auto weights = homogen_table::wrap(weights_data.first.data(), row_count_train, 1);

    constexpr std::array<float_t, 2> x_test_data = { -1.0, 1.0 };
    const auto x_test = homogen_table::wrap(x_test_data.data(), 1, column_count);

    const double scale = 1.0;
    const double c = 1e-1;

    const auto kernel_desc = kernel_t{}.set_scale(scale);
    const auto svm_desc =
        svm::descriptor<float_t, method_t, svm::task::classification, kernel_t>{ kernel_desc }
            .set_c(c);

    constexpr std::int64_t support_vector_count = 6;

    constexpr std::array<float_t, support_vector_count> support_indices_data = { 0, 1, 2, 3, 4, 5 };
    const auto support_indices =
        homogen_table::wrap(support_indices_data.data(), support_vector_count, 1);

    const auto decision_function = homogen_table::wrap(weights_data.second.data(), 1, 1);

    this->check_weights(x,
                        y,
                        weights,
                        svm_desc,
                        support_vector_count,
                        support_indices,
                        x_test,
                        decision_function);
}

TEMPLATE_LIST_TEST_M(svm_batch_test,
                     "svm linear gisette 6k x 5k",
                     "[svm][integration][batch][linear][external-dataset]",
                     svm_types) {
    SKIP_IF(this->not_available_on_device());
    SKIP_IF(this->not_float64_friendly());

    using float_t = std::tuple_element_t<0, TestType>;
    using method_t = std::tuple_element_t<1, TestType>;
    using kernel_t = linear::descriptor<float_t, linear::method::dense>;

    const te::dataframe train_data = GENERATE_DATAFRAME(
        te::dataframe_builder{ "workloads/gisette/dataset/gisette_train_6k.csv" });
    const auto x_train = train_data.get_table(this->get_homogen_table_id(), range(0, -1));
    const auto y_train = train_data.get_table(
        this->get_homogen_table_id(),
        range(train_data.get_column_count() - 1, train_data.get_column_count()));

    const te::dataframe test_data = GENERATE_DATAFRAME(
        te::dataframe_builder{ "workloads/gisette/dataset/gisette_test_1k.csv" });
    const table x_test = test_data.get_table(this->get_homogen_table_id(), range(0, -1));
    const table y_test = test_data.get_table(
        this->get_homogen_table_id(),
        range(train_data.get_column_count() - 1, train_data.get_column_count()));

    const double c = 1.5e-3;
    auto svm_desc =
        svm::descriptor<float_t, method_t, svm::task::classification, kernel_t>{}.set_c(c);

    const double ref_accuracy = 0.975;

    this->check_kernel_accuracy(x_train, y_train, x_test, y_test, svm_desc, ref_accuracy);
}

TEMPLATE_LIST_TEST_M(svm_batch_test,
                     "svm rbf covertype 100k x 54",
                     "[svm][integration][batch][rbf][external-dataset]",
                     svm_types) {
    SKIP_IF(this->not_available_on_device());
    SKIP_IF(this->not_float64_friendly());

    using float_t = std::tuple_element_t<0, TestType>;
    using method_t = std::tuple_element_t<1, TestType>;
    using kernel_t = rbf::descriptor<float_t, rbf::method::dense>;

    const te::dataframe train_data = GENERATE_DATAFRAME(
        te::dataframe_builder{ "workloads/covertype/dataset/covertype_binary_train_100k.csv" });
    const auto feature_count = train_data.get_column_count();
    const auto x_train = train_data.get_table(this->get_homogen_table_id(), range(0, -1));
    const auto y_train =
        train_data.get_table(this->get_homogen_table_id(), range(feature_count - 1, feature_count));

    const te::dataframe test_data = GENERATE_DATAFRAME(
        te::dataframe_builder{ "workloads/covertype/dataset/covertype_binary_test_100k.csv" });
    const table x_test = test_data.get_table(this->get_homogen_table_id(), range(0, -1));
    const table y_test =
        test_data.get_table(this->get_homogen_table_id(), range(feature_count - 1, feature_count));

    const auto kernel_desc = kernel_t{}.set_sigma(std::sqrt(feature_count) * 2.0);

    const double c = 1.0e3;
    auto svm_desc =
        svm::descriptor<float_t, method_t, svm::task::classification, kernel_t>{ kernel_desc }
            .set_c(c);

    const double ref_accuracy = 0.9878;

    this->check_kernel_accuracy(x_train, y_train, x_test, y_test, svm_desc, ref_accuracy);
}

TEMPLATE_LIST_TEST_M(svm_batch_test,
                     "svm rbf epsilon 16k x 2k",
                     "[svm][integration][batch][rbf][nightly][external-dataset]",
                     svm_nightly_types) {
    SKIP_IF(this->not_float64_friendly());

    using float_t = std::tuple_element_t<0, TestType>;
    using method_t = std::tuple_element_t<1, TestType>;
    using kernel_t = rbf::descriptor<float_t, rbf::method::dense>;

    const te::dataframe train_data = GENERATE_DATAFRAME(
        te::dataframe_builder{ "workloads/epsilon/dataset/epsilon_16k_train.csv" });
    const auto feature_count = train_data.get_column_count();
    const auto x_train = train_data.get_table(this->get_homogen_table_id(), range(0, -1));
    const auto y_train =
        train_data.get_table(this->get_homogen_table_id(), range(feature_count - 1, feature_count));

    const te::dataframe test_data = GENERATE_DATAFRAME(
        te::dataframe_builder{ "workloads/epsilon/dataset/epsilon_16k_test.csv" });
    const table x_test = test_data.get_table(this->get_homogen_table_id(), range(0, -1));
    const table y_test =
        test_data.get_table(this->get_homogen_table_id(), range(feature_count - 1, feature_count));

    const auto kernel_desc = kernel_t{}.set_sigma(std::sqrt(feature_count) * 2.0);

    const double c = 9.0e2;
    auto svm_desc =
        svm::descriptor<float_t, method_t, svm::task::classification, kernel_t>{}.set_c(c);

    const double ref_accuracy = 0.8538;

    this->check_kernel_accuracy(x_train, y_train, x_test, y_test, svm_desc, ref_accuracy);
}

TEMPLATE_LIST_TEST_M(svm_batch_test,
                     "svm linear higgs 100k x 28",
                     "[svm][integration][batch][linear][nightly][external-dataset]",
                     svm_nightly_types) {
    SKIP_IF(this->not_float64_friendly());

    using float_t = std::tuple_element_t<0, TestType>;
    using method_t = std::tuple_element_t<1, TestType>;
    using kernel_t = linear::descriptor<float_t, linear::method::dense>;

    const te::dataframe train_data =
        GENERATE_DATAFRAME(te::dataframe_builder{ "workloads/higgs/dataset/higgs_100t_train.csv" });
    const auto x_train = train_data.get_table(this->get_homogen_table_id(), range(0, -1));
    const auto y_train = train_data.get_table(
        this->get_homogen_table_id(),
        range(train_data.get_column_count() - 1, train_data.get_column_count()));

    const te::dataframe test_data =
        GENERATE_DATAFRAME(te::dataframe_builder{ "workloads/higgs/dataset/higgs_50t_test.csv" });
    const table x_test = test_data.get_table(this->get_homogen_table_id(), range(0, -1));
    const table y_test = test_data.get_table(
        this->get_homogen_table_id(),
        range(train_data.get_column_count() - 1, train_data.get_column_count()));

    const double c = 1.0;
    auto svm_desc =
        svm::descriptor<float_t, method_t, svm::task::classification, kernel_t>{}.set_c(c);

    const double ref_accuracy = 0.6395;

    this->check_kernel_accuracy(x_train, y_train, x_test, y_test, svm_desc, ref_accuracy);
}

TEMPLATE_LIST_TEST_M(svm_batch_test,
                     "svm linear cifar 50k x 3072",
                     "[svm][integration][batch][linear][weekly][external-dataset]",
                     svm_nightly_types) {
    SKIP_IF(this->not_float64_friendly());

    using float_t = std::tuple_element_t<0, TestType>;
    using method_t = std::tuple_element_t<1, TestType>;
    using kernel_t = linear::descriptor<float_t, linear::method::dense>;

    const te::dataframe train_data = GENERATE_DATAFRAME(
        te::dataframe_builder{ "workloads/cifar/dataset/cifar_50k_train_binary.csv" });
    const auto x_train = train_data.get_table(this->get_homogen_table_id(), range(0, -1));
    const auto y_train = train_data.get_table(
        this->get_homogen_table_id(),
        range(train_data.get_column_count() - 1, train_data.get_column_count()));

    const te::dataframe test_data = GENERATE_DATAFRAME(
        te::dataframe_builder{ "workloads/cifar/dataset/cifar_10k_test_binary.csv" });
    const table x_test = test_data.get_table(this->get_homogen_table_id(), range(0, -1));
    const table y_test = test_data.get_table(
        this->get_homogen_table_id(),
        range(train_data.get_column_count() - 1, train_data.get_column_count()));

    const double c = 1.0e-7;
    auto svm_desc =
        svm::descriptor<float_t, method_t, svm::task::classification, kernel_t>{}.set_c(c);

    const double ref_accuracy = 0.9;

    this->check_kernel_accuracy(x_train, y_train, x_test, y_test, svm_desc, ref_accuracy);
}

TEMPLATE_LIST_TEST_M(svm_batch_test,
                     "svm rbf imdb_drama 121k x 1001",
                     "[svm][integration][batch][rbf][weekly][external-dataset]",
                     svm_nightly_types) {
    SKIP_IF(this->not_float64_friendly());

    using float_t = std::tuple_element_t<0, TestType>;
    using method_t = std::tuple_element_t<1, TestType>;
    using kernel_t = rbf::descriptor<float_t, rbf::method::dense>;

    const te::dataframe train_data = GENERATE_DATAFRAME(
        te::dataframe_builder{ "workloads/imdb_drama/dataset/imdb_drama_120k.csv" });
    const auto feature_count = train_data.get_column_count();
    const auto x_train = train_data.get_table(this->get_homogen_table_id(), range(0, -1));
    const auto y_train =
        train_data.get_table(this->get_homogen_table_id(), range(feature_count - 1, feature_count));

    const te::dataframe test_data = GENERATE_DATAFRAME(
        te::dataframe_builder{ "workloads/imdb_drama/dataset/imdb_drama_120k.csv" });
    const table x_test = test_data.get_table(this->get_homogen_table_id(), range(0, -1));
    const table y_test =
        test_data.get_table(this->get_homogen_table_id(), range(feature_count - 1, feature_count));

    const auto kernel_desc = kernel_t{}.set_sigma(std::sqrt(feature_count) * 2.0);

    const double c = 50;
    auto svm_desc =
        svm::descriptor<float_t, method_t, svm::task::classification, kernel_t>{}.set_c(c);

    const double ref_accuracy = 0.6379;

    this->check_kernel_accuracy(x_train, y_train, x_test, y_test, svm_desc, ref_accuracy);
}

TEMPLATE_LIST_TEST_M(svm_batch_test,
                     "svm rbf epsilon 50k x 2k",
                     "[svm][integration][batch][rbf][weekly][external-dataset]",
                     svm_nightly_types) {
    SKIP_IF(this->not_float64_friendly());

    using float_t = std::tuple_element_t<0, TestType>;
    using method_t = std::tuple_element_t<1, TestType>;
    using kernel_t = rbf::descriptor<float_t, rbf::method::dense>;

    const te::dataframe train_data = GENERATE_DATAFRAME(
        te::dataframe_builder{ "workloads/epsilon/dataset/epsilon_50k_train.csv" });
    const auto feature_count = train_data.get_column_count();
    const auto x_train = train_data.get_table(this->get_homogen_table_id(), range(0, -1));
    const auto y_train =
        train_data.get_table(this->get_homogen_table_id(), range(feature_count - 1, feature_count));

    const te::dataframe test_data = GENERATE_DATAFRAME(
        te::dataframe_builder{ "workloads/epsilon/dataset/epsilon_50k_train.csv" });
    const table x_test = test_data.get_table(this->get_homogen_table_id(), range(0, -1));
    const table y_test =
        test_data.get_table(this->get_homogen_table_id(), range(feature_count - 1, feature_count));

    const auto kernel_desc = kernel_t{}.set_sigma(std::sqrt(feature_count) * 2.0);

    const double c = 1.0e3;
    auto svm_desc =
        svm::descriptor<float_t, method_t, svm::task::classification, kernel_t>{}.set_c(c);

    const double ref_accuracy = 0.8842;

    this->check_kernel_accuracy(x_train, y_train, x_test, y_test, svm_desc, ref_accuracy);
}

TEMPLATE_LIST_TEST_M(svm_batch_test,
                     "svm linear epsilon 80k x 2k",
                     "[svm][integration][batch][linear][weekly][external-dataset]",
                     svm_nightly_types) {
    SKIP_IF(this->not_float64_friendly());

    using float_t = std::tuple_element_t<0, TestType>;
    using method_t = std::tuple_element_t<1, TestType>;
    using kernel_t = linear::descriptor<float_t, linear::method::dense>;

    const te::dataframe train_data = GENERATE_DATAFRAME(
        te::dataframe_builder{ "workloads/epsilon/dataset/epsilon_80k_train.csv" });
    const auto x_train = train_data.get_table(this->get_homogen_table_id(), range(0, -1));
    const auto y_train = train_data.get_table(
        this->get_homogen_table_id(),
        range(train_data.get_column_count() - 1, train_data.get_column_count()));

    const te::dataframe test_data = GENERATE_DATAFRAME(
        te::dataframe_builder{ "workloads/epsilon/dataset/epsilon_80k_train.csv" });
    const table x_test = test_data.get_table(this->get_homogen_table_id(), range(0, -1));
    const table y_test = test_data.get_table(
        this->get_homogen_table_id(),
        range(train_data.get_column_count() - 1, train_data.get_column_count()));

    const double c = 1.0;
    auto svm_desc =
        svm::descriptor<float_t, method_t, svm::task::classification, kernel_t>{}.set_c(c);

    const double ref_accuracy = 0.9025;

    this->check_kernel_accuracy(x_train, y_train, x_test, y_test, svm_desc, ref_accuracy);
}

TEMPLATE_LIST_TEST_M(svm_batch_test,
                     "svm rbf cifar 50k x 3072",
                     "[svm][integration][batch][rbf][weekly][external-dataset]",
                     svm_nightly_types) {
    SKIP_IF(this->not_float64_friendly());

    using float_t = std::tuple_element_t<0, TestType>;
    using method_t = std::tuple_element_t<1, TestType>;
    using kernel_t = rbf::descriptor<float_t, rbf::method::dense>;

    const te::dataframe train_data = GENERATE_DATAFRAME(
        te::dataframe_builder{ "workloads/cifar/dataset/cifar_50k_train_binary.csv" });
    const auto feature_count = train_data.get_column_count();
    const auto x_train = train_data.get_table(this->get_homogen_table_id(), range(0, -1));
    const auto y_train =
        train_data.get_table(this->get_homogen_table_id(), range(feature_count - 1, feature_count));

    const te::dataframe test_data = GENERATE_DATAFRAME(
        te::dataframe_builder{ "workloads/cifar/dataset/cifar_10k_test_binary.csv" });
    const table x_test = test_data.get_table(this->get_homogen_table_id(), range(0, -1));
    const table y_test =
        test_data.get_table(this->get_homogen_table_id(), range(feature_count - 1, feature_count));

    const auto kernel_desc = kernel_t{}.set_sigma(std::sqrt(feature_count) * 2.0);

    const double c = 1.0e-5;
    auto svm_desc =
        svm::descriptor<float_t, method_t, svm::task::classification, kernel_t>{}.set_c(c);

    const double ref_accuracy = 0.8999;

    this->check_kernel_accuracy(x_train, y_train, x_test, y_test, svm_desc, ref_accuracy);
}

TEMPLATE_LIST_TEST_M(svm_batch_test,
                     "svm linear imdb_drama 121k x 1001",
                     "[svm][integration][batch][linear][weekly][external-dataset]",
                     svm_nightly_types) {
    SKIP_IF(this->not_float64_friendly());

    using float_t = std::tuple_element_t<0, TestType>;
    using method_t = std::tuple_element_t<1, TestType>;
    using kernel_t = linear::descriptor<float_t, linear::method::dense>;

    const te::dataframe train_data = GENERATE_DATAFRAME(
        te::dataframe_builder{ "workloads/imdb_drama/dataset/imdb_drama_120k.csv" });
    const auto x_train = train_data.get_table(this->get_homogen_table_id(), range(0, -1));
    const auto y_train = train_data.get_table(
        this->get_homogen_table_id(),
        range(train_data.get_column_count() - 1, train_data.get_column_count()));

    const te::dataframe test_data = GENERATE_DATAFRAME(
        te::dataframe_builder{ "workloads/imdb_drama/dataset/imdb_drama_120k.csv" });
    const table x_test = test_data.get_table(this->get_homogen_table_id(), range(0, -1));
    const table y_test = test_data.get_table(
        this->get_homogen_table_id(),
        range(train_data.get_column_count() - 1, train_data.get_column_count()));

    const double c = 1.0e-3;
    auto svm_desc =
        svm::descriptor<float_t, method_t, svm::task::classification, kernel_t>{}.set_c(c);

    const double ref_accuracy = 0.6379;

    this->check_kernel_accuracy(x_train, y_train, x_test, y_test, svm_desc, ref_accuracy);
}

// ============================================================================
// Reconstructing a multi-class model from its public arrays.
//
// Any model that did not come out of a oneDAL train carries no DAAL interop
// pointer and has to be rebuilt: assembled through the public setters
// (`move_estimator_to`, sklearnex handing over a scikit-learn fit), read back
// from an archive, or a trained model with one array replaced. These cases pin
// down that the rebuilt model infers like the trained one, dense and CSR, and
// that the shapes the rebuild depends on are checked rather than trusted.
// ============================================================================

/// Three well-separated blobs, one per class. The first two columns carry the
/// separation and the last two are zero for most points, so a CSR encoding of
/// the support vectors has an uneven number of non-zeros per row -- which is
/// what exercises the row-offset arithmetic of the sparse rebuild.
template <typename Float>
struct multiclass_blobs {
    static constexpr std::int64_t class_count = 3;
    static constexpr std::int64_t pair_count = class_count * (class_count - 1) / 2;
    static constexpr std::int64_t column_count = 4;
    static constexpr std::int64_t train_row_count = 15;
    static constexpr std::int64_t test_row_count = 6;
    // Class 0 and class 1 are the first two blobs, so the prefix is binary.
    static constexpr std::int64_t binary_train_row_count = 10;

    // clang-format off
    std::array<Float, train_row_count * column_count> x_train_data = {
        -5.0, -5.0, 0.0, 0.0,
        -4.8, -5.2, 0.3, 0.0,
        -5.2, -4.8, 0.0, 0.2,
        -4.9, -5.1, 0.0, 0.0,
        -5.1, -4.9, 0.1, 0.1,
         5.0, -5.0, 0.0, 0.0,
         4.8, -5.2, 0.0, 0.3,
         5.2, -4.8, 0.2, 0.0,
         4.9, -5.1, 0.0, 0.0,
         5.1, -4.9, 0.1, 0.1,
         0.0,  5.0, 0.0, 0.0,
        -0.2,  4.8, 0.0, 0.2,
         0.2,  4.8, 0.3, 0.0,
        -0.1,  5.1, 0.0, 0.0,
         0.1,  5.1, 0.0, 0.0
    };
    std::array<Float, train_row_count> y_train_data = {
        0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2
    };
    std::array<Float, test_row_count * column_count> x_test_data = {
        -5.0, -5.0, 0.0, 0.0,
         5.0, -5.0, 0.0, 0.0,
         0.0,  5.0, 0.0, 0.0,
        -4.5, -4.5, 0.2, 0.0,
         4.5, -4.5, 0.0, 0.2,
         0.5,  4.5, 0.0, 0.0
    };
    // clang-format on

    table x_train() const {
        return homogen_table::wrap(x_train_data.data(), train_row_count, column_count);
    }
    table y_train() const {
        return homogen_table::wrap(y_train_data.data(), train_row_count, 1);
    }
    table x_test() const {
        return homogen_table::wrap(x_test_data.data(), test_row_count, column_count);
    }
    table x_train_binary() const {
        return homogen_table::wrap(x_train_data.data(), binary_train_row_count, column_count);
    }
    table y_train_binary() const {
        return homogen_table::wrap(y_train_data.data(), binary_train_row_count, 1);
    }
};

TEMPLATE_LIST_TEST_M(svm_batch_test,
                     "svm multi-class model can be reconstructed via public setters",
                     "[svm][integration][batch][multiclass][manual-model]",
                     svm_nightly_types) {
    SKIP_IF(this->multiclass_not_available_on_device());
    SKIP_IF(this->not_float64_friendly());

    using float_t = std::tuple_element_t<0, TestType>;
    using method_t = std::tuple_element_t<1, TestType>;
    using kernel_t = linear::descriptor<float_t, linear::method::dense>;
    using blobs_t = multiclass_blobs<float_t>;

    const blobs_t blobs{};
    const auto svm_desc =
        svm::descriptor<float_t, method_t, svm::task::classification, kernel_t>{
            kernel_t{}.set_scale(1.0).set_shift(0.0)
        }
            .set_class_count(blobs_t::class_count)
            .set_c(1.0);

    INFO("train reference multi-class model");
    const auto trained_model = this->train(svm_desc, blobs.x_train(), blobs.y_train()).get_model();

    INFO("training must populate class_count and n_support_per_class");
    REQUIRE(trained_model.get_class_count() == blobs_t::class_count);
    REQUIRE(trained_model.get_n_support_per_class().get_row_count() == 1);
    REQUIRE(trained_model.get_n_support_per_class().get_column_count() == blobs_t::class_count);

    INFO("reference decision_function has class_count*(class_count-1)/2 columns");
    const auto reference =
        this->infer(svm_desc, trained_model, blobs.x_test()).get_decision_function();
    REQUIRE(reference.get_row_count() == blobs_t::test_row_count);
    REQUIRE(reference.get_column_count() == blobs_t::pair_count);

    INFO("rebuild model via public setters only (mirrors move_estimator_to path)");
    auto rebuilt = svm::model<svm::task::classification>{}
                       .set_class_count(blobs_t::class_count)
                       .set_support_vectors(trained_model.get_support_vectors())
                       .set_coeffs(trained_model.get_coeffs())
                       .set_biases(trained_model.get_biases())
                       .set_n_support_per_class(trained_model.get_n_support_per_class());

    const auto rebuilt_df = this->infer(svm_desc, rebuilt, blobs.x_test()).get_decision_function();
    REQUIRE(rebuilt_df.get_row_count() == blobs_t::test_row_count);
    REQUIRE(rebuilt_df.get_column_count() == blobs_t::pair_count);

    INFO("rebuilt decision values must match the trained-model output");
    const double worst = te::abs_error(reference, rebuilt_df);
    CAPTURE(worst);
    REQUIRE(worst < te::get_tolerance<float_t>(1e-4, 1e-10));

    INFO("biases a caller stores as float32 are converted, not reinterpreted");
    // The rebuild pulls biases as `double`; the accessor converts, so a float32
    // table loses only its own precision, which is inside the tolerance here.
    const auto biases_f64 = row_accessor<const double>{ trained_model.get_biases() }.pull();
    std::vector<float> biases_f32(biases_f64.get_count());
    for (std::int64_t i = 0; i < biases_f64.get_count(); ++i) {
        biases_f32[i] = static_cast<float>(biases_f64[i]);
    }
    auto float_biases =
        svm::model<svm::task::classification>{}
            .set_class_count(blobs_t::class_count)
            .set_support_vectors(trained_model.get_support_vectors())
            .set_coeffs(trained_model.get_coeffs())
            .set_biases(homogen_table::wrap(biases_f32.data(), blobs_t::pair_count, 1))
            .set_n_support_per_class(trained_model.get_n_support_per_class());

    const auto float_biases_df =
        this->infer(svm_desc, float_biases, blobs.x_test()).get_decision_function();
    const double worst_float_biases = te::abs_error(reference, float_biases_df);
    CAPTURE(worst_float_biases);
    REQUIRE(worst_float_biases < te::get_tolerance<float_t>(1e-4, 1e-6));
}

TEMPLATE_LIST_TEST_M(svm_batch_test,
                     "svm multi-class model can be reconstructed from csr support vectors",
                     "[svm][integration][batch][multiclass][manual-model][csr]",
                     svm_nightly_types) {
    SKIP_IF(this->multiclass_not_available_on_device());
    SKIP_IF(this->get_policy().is_gpu());
    SKIP_IF(this->not_float64_friendly());

    using float_t = std::tuple_element_t<0, TestType>;
    using method_t = std::tuple_element_t<1, TestType>;
    using kernel_t = linear::descriptor<float_t, linear::method::dense>;
    using blobs_t = multiclass_blobs<float_t>;

    const blobs_t blobs{};
    const auto svm_desc =
        svm::descriptor<float_t, method_t, svm::task::classification, kernel_t>{
            kernel_t{}.set_scale(1.0).set_shift(0.0)
        }
            .set_class_count(blobs_t::class_count)
            .set_c(1.0);

    INFO("train on dense data to obtain the aggregated arrays");
    const auto trained_model = this->train(svm_desc, blobs.x_train(), blobs.y_train()).get_model();
    const auto reference =
        this->infer(svm_desc, trained_model, blobs.x_test()).get_decision_function();

    INFO("re-encode the support vectors as csr, as a sklearn sparse fit would hand them over");
    const auto sv_dense = trained_model.get_support_vectors();
    const auto sv_arr = row_accessor<const float_t>{ sv_dense }.pull();
    const auto sv_csr = te::dense_to_sparse_csr<float_t>(sv_arr.get_data(),
                                                         sv_dense.get_row_count(),
                                                         sv_dense.get_column_count(),
                                                         sparse_indexing::one_based);
    REQUIRE(sv_csr.get_row_count() == sv_dense.get_row_count());
    REQUIRE(sv_csr.get_column_count() == sv_dense.get_column_count());

    auto rebuilt = svm::model<svm::task::classification>{}
                       .set_class_count(blobs_t::class_count)
                       .set_support_vectors(sv_csr)
                       .set_coeffs(trained_model.get_coeffs())
                       .set_biases(trained_model.get_biases())
                       .set_n_support_per_class(trained_model.get_n_support_per_class());

    INFO("a csr model infers csr data and reproduces the dense decision values");
    const auto x_test_csr = te::dense_to_sparse_csr<float_t>(blobs.x_test_data.data(),
                                                             blobs_t::test_row_count,
                                                             blobs_t::column_count,
                                                             sparse_indexing::one_based);
    const auto rebuilt_df = this->infer(svm_desc, rebuilt, x_test_csr).get_decision_function();
    REQUIRE(rebuilt_df.get_row_count() == blobs_t::test_row_count);
    REQUIRE(rebuilt_df.get_column_count() == blobs_t::pair_count);

    const double worst = te::abs_error(reference, rebuilt_df);
    CAPTURE(worst);
    REQUIRE(worst < te::get_tolerance<float_t>(1e-4, 1e-10));

    INFO("one kernel serves both operands, so mixing csr and dense must be refused");
    REQUIRE_THROWS_AS(this->infer(svm_desc, rebuilt, blobs.x_test()), invalid_argument);

    auto rebuilt_dense = svm::model<svm::task::classification>{}
                             .set_class_count(blobs_t::class_count)
                             .set_support_vectors(sv_dense)
                             .set_coeffs(trained_model.get_coeffs())
                             .set_biases(trained_model.get_biases())
                             .set_n_support_per_class(trained_model.get_n_support_per_class());
    REQUIRE_THROWS_AS(this->infer(svm_desc, rebuilt_dense, x_test_csr), invalid_argument);
}

TEMPLATE_LIST_TEST_M(svm_batch_test,
                     "svm multi-class model with all-zero csr support vectors",
                     "[svm][integration][batch][multiclass][manual-model][csr]",
                     svm_nightly_types) {
    SKIP_IF(this->multiclass_not_available_on_device());
    SKIP_IF(this->get_policy().is_gpu());
    SKIP_IF(this->not_float64_friendly());

    using float_t = std::tuple_element_t<0, TestType>;
    using method_t = std::tuple_element_t<1, TestType>;
    using kernel_t = linear::descriptor<float_t, linear::method::dense>;
    using blobs_t = multiclass_blobs<float_t>;

    const blobs_t blobs{};
    const auto svm_desc =
        svm::descriptor<float_t, method_t, svm::task::classification, kernel_t>{
            kernel_t{}.set_scale(1.0).set_shift(0.0)
        }
            .set_class_count(blobs_t::class_count)
            .set_c(1.0);

    const auto trained_model = this->train(svm_desc, blobs.x_train(), blobs.y_train()).get_model();
    const std::int64_t n_sv = trained_model.get_support_vectors().get_row_count();

    INFO("an all-zero support-vector matrix sends the pairwise slices down the empty-block path");
    // `csr_table` cannot hold no values at all (`dal::array<T>::empty(0)` throws),
    // so the matrix keeps one stored zero in its first row. Pairs without that
    // row take the `nnz == 0` branch; the rest slice a stored zero. Either way the
    // kernel sees zero support vectors.
    auto zero_values = dal::array<float_t>::zeros(1);
    auto zero_columns = dal::array<std::int64_t>::empty(1);
    auto zero_offsets = dal::array<std::int64_t>::empty(n_sv + 1);
    zero_columns.get_mutable_data()[0] = 1;
    auto offsets = zero_offsets.get_mutable_data();
    offsets[0] = 1;
    for (std::int64_t r = 1; r <= n_sv; ++r) {
        offsets[r] = 2;
    }
    const auto sv_zero_csr = csr_table::wrap(zero_values,
                                             zero_columns,
                                             zero_offsets,
                                             blobs_t::column_count,
                                             sparse_indexing::one_based);

    auto rebuilt = svm::model<svm::task::classification>{}
                       .set_class_count(blobs_t::class_count)
                       .set_support_vectors(sv_zero_csr)
                       .set_coeffs(trained_model.get_coeffs())
                       .set_biases(trained_model.get_biases())
                       .set_n_support_per_class(trained_model.get_n_support_per_class());

    const auto x_test_csr = te::dense_to_sparse_csr<float_t>(blobs.x_test_data.data(),
                                                             blobs_t::test_row_count,
                                                             blobs_t::column_count,
                                                             sparse_indexing::one_based);
    const auto df = this->infer(svm_desc, rebuilt, x_test_csr).get_decision_function();
    REQUIRE(df.get_row_count() == blobs_t::test_row_count);
    REQUIRE(df.get_column_count() == blobs_t::pair_count);

    INFO("such a model is degenerate but well defined: every decision value is its own bias");
    // With all-zero support vectors nothing distinguishes one test row from
    // another, so each column is constant and carries its sub-model's bias.
    const auto df_arr = row_accessor<const float_t>{ df }.pull();
    const auto biases = row_accessor<const double>{ trained_model.get_biases() }.pull();
    const double tolerance = te::get_tolerance<float_t>(1e-4, 1e-10);
    for (std::int64_t col = 0; col < blobs_t::pair_count; ++col) {
        const double first = static_cast<double>(df_arr[col]);
        for (std::int64_t row = 1; row < blobs_t::test_row_count; ++row) {
            const double value = static_cast<double>(df_arr[row * blobs_t::pair_count + col]);
            CAPTURE(col, row, first, value);
            REQUIRE(std::abs(value - first) < tolerance);
        }
        CAPTURE(col, first, biases[col]);
        REQUIRE(std::abs(std::abs(first) - std::abs(biases[col])) < tolerance);
    }
}

TEMPLATE_LIST_TEST_M(svm_batch_test,
                     "svm rejects multi-class models whose shapes do not add up",
                     "[svm][integration][batch][multiclass][manual-model]",
                     svm_nightly_types) {
    SKIP_IF(this->multiclass_not_available_on_device());
    SKIP_IF(this->not_float64_friendly());

    using float_t = std::tuple_element_t<0, TestType>;
    using method_t = std::tuple_element_t<1, TestType>;
    using kernel_t = linear::descriptor<float_t, linear::method::dense>;
    using blobs_t = multiclass_blobs<float_t>;
    using desc_t = svm::descriptor<float_t, method_t, svm::task::classification, kernel_t>;

    const blobs_t blobs{};
    const auto svm_desc = desc_t{ kernel_t{}.set_scale(1.0).set_shift(0.0) }
                              .set_class_count(blobs_t::class_count)
                              .set_c(1.0);

    const auto trained_model = this->train(svm_desc, blobs.x_train(), blobs.y_train()).get_model();

    const auto base_model = [&]() {
        return svm::model<svm::task::classification>{}
            .set_class_count(blobs_t::class_count)
            .set_support_vectors(trained_model.get_support_vectors())
            .set_coeffs(trained_model.get_coeffs())
            .set_biases(trained_model.get_biases())
            .set_n_support_per_class(trained_model.get_n_support_per_class());
    };

    INFO("class_count below two is out of the documented range");
    REQUIRE_THROWS_AS(svm::model<svm::task::classification>{}.set_class_count(1), domain_error);

    INFO("a descriptor that disagrees with the model must not pick a code path silently");
    const auto binary_desc = desc_t{ kernel_t{}.set_scale(1.0).set_shift(0.0) }.set_c(1.0);
    REQUIRE_THROWS_AS(this->infer(binary_desc, trained_model, blobs.x_test()), invalid_argument);

    INFO("a model that was never given support vectors has nothing to rebuild from");
    // Not the all-zero case above: there is no table to slice at all. The shared
    // infer-input validation catches it before the rebuild, hence `domain_error`
    // rather than the `invalid_argument` the shape checks below raise.
    auto no_svs = base_model().set_support_vectors(table{});
    REQUIRE_THROWS_AS(this->infer(svm_desc, no_svs, blobs.x_test()), domain_error);

    INFO("n_support_per_class is what makes the rebuild possible; absent, refuse");
    auto no_counts = base_model().set_n_support_per_class(table{});
    REQUIRE_THROWS_AS(this->infer(svm_desc, no_counts, blobs.x_test()), invalid_argument);

    INFO("n_support_per_class must be a single row of class_count counts");
    const std::array<std::int32_t, blobs_t::class_count - 1> short_counts = { 1, 1 };
    auto bad_counts = base_model().set_n_support_per_class(
        homogen_table::wrap(short_counts.data(), 1, blobs_t::class_count - 1));
    REQUIRE_THROWS_AS(this->infer(svm_desc, bad_counts, blobs.x_test()), invalid_argument);

    INFO("the per-class counts must sum to the aggregated support-vector count");
    const std::array<std::int32_t, blobs_t::class_count> wrong_sum = { 1, 1, 1 };
    auto bad_sum = base_model().set_n_support_per_class(
        homogen_table::wrap(wrong_sum.data(), 1, blobs_t::class_count));
    REQUIRE_THROWS_AS(this->infer(svm_desc, bad_sum, blobs.x_test()), invalid_argument);

    INFO("a negative count that cancels against a too-large one still has the right sum");
    // The sum check alone accepts this, and the offsets it yields read outside
    // the aggregated support-vector matrix.
    const std::int64_t n_sv_total = trained_model.get_support_vectors().get_row_count();
    REQUIRE(n_sv_total > 1);
    const std::array<std::int32_t, blobs_t::class_count> signed_counts = {
        -1,
        1,
        static_cast<std::int32_t>(n_sv_total)
    };
    auto bad_signed = base_model().set_n_support_per_class(
        homogen_table::wrap(signed_counts.data(), 1, blobs_t::class_count));
    REQUIRE_THROWS_AS(this->infer(svm_desc, bad_signed, blobs.x_test()), invalid_argument);

    INFO("a class with no support vectors cannot be represented as pairwise sub-models");
    const std::array<std::int32_t, blobs_t::class_count> empty_class_counts = {
        0,
        1,
        static_cast<std::int32_t>(n_sv_total - 1)
    };
    auto bad_empty_class = base_model().set_n_support_per_class(
        homogen_table::wrap(empty_class_counts.data(), 1, blobs_t::class_count));
    REQUIRE_THROWS_AS(this->infer(svm_desc, bad_empty_class, blobs.x_test()), invalid_argument);

    INFO("biases must hold one scalar per one-vs-one sub-model");
    const std::array<double, blobs_t::pair_count - 1> short_biases = { 0.0, 0.0 };
    auto bad_biases = base_model().set_biases(
        homogen_table::wrap(short_biases.data(), blobs_t::pair_count - 1, 1));
    REQUIRE_THROWS_AS(this->infer(svm_desc, bad_biases, blobs.x_test()), invalid_argument);
}

TEMPLATE_LIST_TEST_M(svm_batch_test,
                     "svm refuses multi-class support vectors on gpu",
                     "[svm][integration][batch][multiclass][manual-model]",
                     svm_nightly_types) {
    SKIP_IF(this->get_policy().is_cpu());
    SKIP_IF(this->not_available_on_device());
    SKIP_IF(this->not_float64_friendly());

    using float_t = std::tuple_element_t<0, TestType>;
    using method_t = std::tuple_element_t<1, TestType>;
    using kernel_t = linear::descriptor<float_t, linear::method::dense>;
    using blobs_t = multiclass_blobs<float_t>;
    using desc_t = svm::descriptor<float_t, method_t, svm::task::classification, kernel_t>;

    const blobs_t blobs{};
    const auto binary_desc = desc_t{ kernel_t{}.set_scale(1.0).set_shift(0.0) }.set_c(1.0);

    INFO("train a binary model on gpu to get arrays of the right type to re-set");
    const auto binary_model =
        this->train(binary_desc, blobs.x_train_binary(), blobs.y_train_binary()).get_model();
    REQUIRE_NOTHROW(this->infer(binary_desc, binary_model, blobs.x_test()));

    INFO("a multi-class descriptor is refused by the gpu kernel");
    const auto multiclass_desc = desc_t{ kernel_t{}.set_scale(1.0).set_shift(0.0) }
                                     .set_class_count(blobs_t::class_count)
                                     .set_c(1.0);
    REQUIRE_THROWS_AS(this->infer(multiclass_desc, binary_model, blobs.x_test()), unimplemented);

    INFO("so is a model a caller gave multi-class support vectors, binary descriptor or not");
    // Keeping the binary descriptor hides this from the check above, and the
    // binary kernel would read the aggregated arrays as one sub-model.
    auto multiclass_model = svm::model<svm::task::classification>{}
                                .set_class_count(blobs_t::class_count)
                                .set_support_vectors(binary_model.get_support_vectors())
                                .set_coeffs(binary_model.get_coeffs())
                                .set_biases(binary_model.get_biases());
    REQUIRE_THROWS_AS(this->infer(binary_desc, multiclass_model, blobs.x_test()), unimplemented);

    INFO("per-class support-vector counts wider than two entries are multi-class structure too");
    // `class_count` left at its binary default, so only the counts give it away.
    const std::array<std::int32_t, blobs_t::class_count> counts = { 1, 1, 1 };
    auto wide_counts =
        svm::model<svm::task::classification>{}
            .set_support_vectors(binary_model.get_support_vectors())
            .set_coeffs(binary_model.get_coeffs())
            .set_biases(binary_model.get_biases())
            .set_n_support_per_class(homogen_table::wrap(counts.data(), 1, blobs_t::class_count));
    REQUIRE_THROWS_AS(this->infer(binary_desc, wide_counts, blobs.x_test()), unimplemented);
}

TEMPLATE_LIST_TEST_M(svm_batch_test,
                     "svr rbf training is stable across repeated calls",
                     "[svm][integration][batch]",
                     svm_nightly_types) {
    SKIP_IF(this->get_policy().is_gpu());
    SKIP_IF(this->not_float64_friendly());

    using float_t = std::tuple_element_t<0, TestType>;
    using method_t = std::tuple_element_t<1, TestType>;
    using kernel_t = rbf::descriptor<float_t, rbf::method::dense>;
    using desc_t = svm::descriptor<float_t, method_t, svm::task::regression, kernel_t>;

    // Large enough that a thread waiting in MKL gemm inside the RBF kernel picks up another block.
    constexpr std::int64_t row_count = 5000;
    constexpr std::int64_t column_count = 58;

    const auto x_dataframe =
        GENERATE_DATAFRAME(te::dataframe_builder{ row_count, column_count }.fill_normal(0, 1, 26));
    const auto w_dataframe = GENERATE_DATAFRAME(
        te::dataframe_builder{ std::int64_t(1), column_count }.fill_uniform(0, 100, 27));
    const auto x_table = x_dataframe.get_table(this->get_homogen_table_id());
    const auto x = row_accessor<const float_t>(x_table).pull({ 0, -1 });
    const auto w = row_accessor<const float_t>(w_dataframe.get_table(this->get_homogen_table_id()))
                       .pull({ 0, -1 });
    auto y = array<float_t>::zeros(row_count);
    float_t* y_ptr = y.get_mutable_data();
    for (std::int64_t i = 0; i < row_count; ++i) {
        for (std::int64_t j = 0; j < column_count; ++j) {
            y_ptr[i] += x[i * column_count + j] * w[j];
        }
    }
    const auto y_table = homogen_table::wrap(y, row_count, 1);

    const auto desc = desc_t{ kernel_t{}.set_sigma(std::sqrt(500.0)) }
                          .set_c(50.0)
                          .set_epsilon(0.1)
                          .set_accuracy_threshold(0.01);

    const auto reference = this->train(desc, x_table, y_table);
    for (std::int64_t r = 0; r < 2; ++r) {
        INFO("repeat " << r);
        const auto result = this->train(desc, x_table, y_table);
        REQUIRE(result.get_support_vector_count() == reference.get_support_vector_count());
        this->check_table_match(reference.get_model().get_coeffs(),
                                result.get_model().get_coeffs());
    }
}

TEMPLATE_LIST_TEST_M(svm_batch_test,
                     "svm refuses csr data on gpu for two classes",
                     "[svm][integration][batch][manual-model][csr]",
                     svm_nightly_types) {
    SKIP_IF(this->get_policy().is_cpu());
    SKIP_IF(this->not_available_on_device());
    SKIP_IF(this->not_float64_friendly());

    using float_t = std::tuple_element_t<0, TestType>;
    using method_t = std::tuple_element_t<1, TestType>;
    using kernel_t = linear::descriptor<float_t, linear::method::dense>;
    using blobs_t = multiclass_blobs<float_t>;
    using desc_t = svm::descriptor<float_t, method_t, svm::task::classification, kernel_t>;

    const blobs_t blobs{};
    const auto binary_desc = desc_t{ kernel_t{}.set_scale(1.0).set_shift(0.0) }.set_c(1.0);

    const auto binary_model =
        this->train(binary_desc, blobs.x_train_binary(), blobs.y_train_binary()).get_model();
    REQUIRE_NOTHROW(this->infer(binary_desc, binary_model, blobs.x_test()));

    INFO("csr test data is refused, binary descriptor and dense model or not");
    const auto x_test_csr = te::dense_to_sparse_csr<float_t>(blobs.x_test_data.data(),
                                                             blobs_t::test_row_count,
                                                             blobs_t::column_count,
                                                             sparse_indexing::one_based);
    REQUIRE_THROWS_AS(this->infer(binary_desc, binary_model, x_test_csr), unimplemented);

    INFO("so are csr support vectors reaching the kernel on dense test data");
    constexpr std::int64_t sv_count = 2;
    const auto sv_csr = te::dense_to_sparse_csr<float_t>(blobs.x_train_data.data(),
                                                         sv_count,
                                                         blobs_t::column_count,
                                                         sparse_indexing::one_based);
    const std::array<float_t, sv_count> sv_coeffs = { 1.0, -1.0 };
    const std::array<float_t, 1> sv_bias = { 0.0 };
    auto csr_sv_model = svm::model<svm::task::classification>{}
                            .set_support_vectors(sv_csr)
                            .set_coeffs(homogen_table::wrap(sv_coeffs.data(), sv_count, 1))
                            .set_biases(homogen_table::wrap(sv_bias.data(), 1, 1));
    REQUIRE_THROWS_AS(this->infer(binary_desc, csr_sv_model, blobs.x_test()), unimplemented);
}

TEMPLATE_LIST_TEST_M(svm_batch_test,
                     "svm rbf inference is stable across repeated calls",
                     "[svm][integration][batch][manual-model]",
                     svm_nightly_types) {
    SKIP_IF(this->get_policy().is_gpu());
    SKIP_IF(this->not_float64_friendly());

    using float_t = std::tuple_element_t<0, TestType>;
    using method_t = std::tuple_element_t<1, TestType>;
    using kernel_t = rbf::descriptor<float_t, rbf::method::dense>;
    using desc_t = svm::descriptor<float_t, method_t, svm::task::classification, kernel_t>;

    // 32 row blocks and enough support vectors that the RBF kernel goes parallel on non-Intel CPUs.
    constexpr std::int64_t row_count = 4096;
    constexpr std::int64_t sv_count = 1024;
    constexpr std::int64_t column_count = 8;

    const auto id = this->get_homogen_table_id();
    const table x = te::dataframe_builder{ row_count, column_count }
                        .fill_uniform(-1, 1, 7777)
                        .build()
                        .get_table(id);
    const table sv = te::dataframe_builder{ sv_count, column_count }
                         .fill_uniform(-1, 1, 8888)
                         .build()
                         .get_table(id);
    const table coeffs =
        te::dataframe_builder{ sv_count, 1 }.fill_uniform(-50, 50, 9999).build().get_table(id);
    const table biases =
        te::dataframe_builder{ 1, 1 }.fill_uniform(0, 1, 1111).build().get_table(id);

    const auto model = svm::model<svm::task::classification>{}
                           .set_support_vectors(sv)
                           .set_coeffs(coeffs)
                           .set_biases(biases)
                           .set_first_class_response(0)
                           .set_second_class_response(1);
    const auto desc = desc_t{ kernel_t{}.set_sigma(1.0) };

    const auto reference = this->infer(desc, model, x).get_decision_function();
    for (std::int64_t r = 0; r < 50; ++r) {
        INFO("repeat " << r);
        this->check_table_match(reference, this->infer(desc, model, x).get_decision_function());
    }
}

} // namespace oneapi::dal::svm::test
