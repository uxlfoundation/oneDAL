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

#include "daal/src/services/service_defines.h"

namespace oneapi::dal::test::engine {

// The precision hint is process-wide, so use this guard in serial tests.
class scoped_float32_matmul_precision {
public:
    explicit scoped_float32_matmul_precision(daal::internal::Float32MatmulPrecision precision)
            : previous_(daal_get_float32_matmul_precision()) {
        daal_set_float32_matmul_precision(precision);
    }

    ~scoped_float32_matmul_precision() {
        daal_set_float32_matmul_precision(previous_);
    }

    scoped_float32_matmul_precision(const scoped_float32_matmul_precision&) = delete;
    scoped_float32_matmul_precision& operator=(const scoped_float32_matmul_precision&) = delete;

private:
    daal::internal::Float32MatmulPrecision previous_;
};

} // namespace oneapi::dal::test::engine
