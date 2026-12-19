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

#include "data_management/data/internal/block_bounds.h"

extern std::size_t nondet_size();

int main() {
    const std::size_t first = nondet_size();
    const std::size_t requested = nondet_size();
    const std::size_t rows = nondet_size();
    const std::size_t row = nondet_size();
    const std::size_t clipped = daal::data_management::internal::clipBlockRowCount(first,
                                                                                 requested,
                                                                                 rows);

    const bool in_request = row >= first && row < rows && row - first < requested;
    const bool in_block = row >= first && row - first < clipped;
    __CPROVER_assert(clipped <= requested, "the block cannot exceed the requested count");
    __CPROVER_assert(first < rows || clipped == 0, "out-of-range requests are empty");
    __CPROVER_assert(first >= rows || first + clipped <= rows, "the endpoint is within the table");
    __CPROVER_assert(in_block == in_request, "the block contains exactly the requested table rows");
}
