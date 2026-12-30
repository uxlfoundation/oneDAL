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

#include "oneapi/dal/backend/primitives/sparse_blas/test/fixture.hpp"

namespace oneapi::dal::backend::primitives::test {

namespace te = dal::test::engine;

using gemm_types = COMBINE_TYPES(
    (float, double),
    (transpose_nontrans, transpose_trans),
    (c_order /*, f_order */), /// oneMKL 2024.0 throws 'unimplemented' exception when the matrix B is transposed
    (c_order /*, f_order */),
    (indexing_zero_based, indexing_one_based));

TEMPLATE_LIST_TEST_M(sparse_blas_test, "ones matrix sparse CSR gemm", "[csr][gemm]", gemm_types) {
    // DPC++ Sparse GEMM from micro MKL libs is not supported on CPU
    SKIP_IF(this->get_policy().is_cpu());

    // Test takes too long time if HW emulates float64
    // Temporary workaround: skip tests on architectures that do not support native float64
    SKIP_IF(!this->get_policy().has_native_float64());

    this->generate_dimensions();
    // `has_float64_sparse_gemm` reports oneMKL's fp64 kernel for 8 to 15 dense columns.
    using float_t = std::tuple_element_t<0, TestType>;
    const std::int64_t dense_columns = this->get_dense_column_count();
    SKIP_IF((std::is_same_v<float_t, double> && dense_columns >= 8 && dense_columns <= 15 &&
             !this->get_policy().has_float64_sparse_gemm()));

    this->test_gemm();
}

} // namespace oneapi::dal::backend::primitives::test
