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

#ifndef __DAAL_BLOCK_BOUNDS_H__
#define __DAAL_BLOCK_BOUNDS_H__

#include <cstddef>

namespace daal
{
namespace data_management
{
namespace internal
{
inline std::size_t clipBlockRowCount(std::size_t first, std::size_t count, std::size_t rowCount)
{
    if (first >= rowCount) return 0;
    const std::size_t remaining = rowCount - first;
    return count < remaining ? count : remaining;
}
} // namespace internal
} // namespace data_management
} // namespace daal

#endif
