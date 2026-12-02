/* file: service_sort.h */
/*******************************************************************************
* Copyright 2014 Intel Corporation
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

/*
//++
//  Implementation of sorting algorithms.
//--
*/

#ifndef __SERVICE_SORT_H__
#define __SERVICE_SORT_H__

#include "src/services/service_utils.h"
#include "src/algorithms/service_heap.h"
#include "src/services/service_arrays.h"
#include "src/threading/threading.h"
#include "services/collection.h"

#include <type_traits>

#if defined(DAAL_INTEL_CPP_COMPILER)
    #include <immintrin.h>
    #define __RADIX_SORT_CAST32(x) (_castf32_u32(x))
    #define __RADIX_SORT_CAST64(x) (_castf64_u64(x))
#else
    #define __RADIX_SORT_CAST32(x) (*reinterpret_cast<const unsigned int *>(&(x)))
    #define __RADIX_SORT_CAST64(x) (*reinterpret_cast<const DAAL_UINT64 *>(&(x)))
#endif

// x86-simd-sort picks its ISA from the compiler target, so it is usable only in
// translation units built for AVX2 or for AVX-512 with DQ and VL.
#if defined(DAAL_USE_SIMD_SORT) && defined(__AVX2__) && (!defined(__AVX512F__) || (defined(__AVX512DQ__) && defined(__AVX512VL__)))
    #include <cstdint>
    // MSVC rejects `and` in the library's #if (C4067) but still evaluates it as intended.
    // Fixed upstream after v7.0: https://github.com/numpy/x86-simd-sort/pull/249
    #if defined(_MSC_VER) && !defined(__clang__)
        #pragma warning(push)
        #pragma warning(disable : 4067)
    #endif
    #include "x86simdsort-static-incl.h"
    #if defined(_MSC_VER) && !defined(__clang__)
        #pragma warning(pop)
    #endif
    #define DAAL_SIMD_SORT_ENABLED
#endif

namespace daal
{
namespace algorithms
{
namespace internal
{
using namespace daal::internal;
using namespace services::internal;

#if defined(DAAL_SIMD_SORT_ENABLED)
template <typename T>
constexpr bool isSimdSortType = std::is_same_v<T, float> || std::is_same_v<T, double> || std::is_same_v<T, int32_t> || std::is_same_v<T, uint32_t>
                                || std::is_same_v<T, int64_t> || std::is_same_v<T, uint64_t>;

// The cpu check keeps generic (sse2) instantiations on the scalar path even in AVX2 translation units.
template <CpuType cpu, typename... T>
constexpr bool useSimdSort = (cpu >= avx2) && (isSimdSortType<T> && ...);
#endif

// Bitwise NaN test that fast-math cannot fold away; the masks match
// src/data_management/finiteness_checker.h, which cannot be included here.
template <typename T, CpuType cpu>
inline bool isNaN(const T & value)
{
    if constexpr (std::is_same_v<T, float>)
    {
        constexpr unsigned int absMask = 0x7fffffffu;
        constexpr unsigned int expMask = 0x7f800000u;
        return (__RADIX_SORT_CAST32(value) & absMask) > expMask;
    }
    else if constexpr (std::is_same_v<T, double>)
    {
        constexpr DAAL_UINT64 absMask = 0x7fffffffffffffffull;
        constexpr DAAL_UINT64 expMask = 0x7ff0000000000000ull;
        return (__RADIX_SORT_CAST64(value) & absMask) > expMask;
    }
    else
    {
        return false;
    }
}

/**
 *  \brief Moves NaN keys, and the indices paired with them, to the end of the arrays
 *
 *  \return Number of keys that are not NaN; they occupy the front of the arrays
 */
template <typename algorithmDataType, typename algorithmIndexType, CpuType cpu>
size_t moveNaNsToEnd(size_t n, algorithmDataType * x, algorithmIndexType * index)
{
    size_t nNotNaN = n;
    for (size_t i = 0; i < nNotNaN;)
    {
        if (isNaN<algorithmDataType, cpu>(x[i]))
        {
            --nNotNaN;
            daal::services::internal::swap<cpu, algorithmDataType>(x[i], x[nNotNaN]);
            daal::services::internal::swap<cpu, algorithmIndexType>(index[i], index[nNotNaN]);
        }
        else
        {
            ++i;
        }
    }
    return nNotNaN;
}

/**
 * \brief Quick sort function that sorts array x
 *
 * \param n[in]     Length of input arrays
 * \param x[in,out] Array to sort
 */
template <typename algorithmDataType, CpuType cpu>
void qSort(size_t n, algorithmDataType * x)
{
#if defined(DAAL_SIMD_SORT_ENABLED)
    if constexpr (useSimdSort<cpu, algorithmDataType>)
    {
        x86simdsortStatic::qsort(x, n, false);
        return;
    }
#endif
    daal::parallel_sort(x, x + n);
}

/**
 * \brief Sorts array x of daal::IdxValType elements by key; the order of equal keys is unspecified
 *
 * \param n[in]     Length of input array
 * \param x[in,out] Array to sort
 */
template <typename T, CpuType cpu>
void qSortByKey(size_t n, T * x)
{
    daal::parallel_sort_by_key(x, x + n);
}

/**
 *  \brief Quick sort function that sorts array x and rearranges array index
 *         accordingly
 *
 *  \param n[in]      Length of input arrays
 *  \param x          Array that is used as "key" when sorted
 *  \param index      Array that is used as "value" when sorted
 *  \param hasNaN[in] Whether x may contain NaN. If true, NaN keys and their indices are
 *                    moved to the end and the rest is sorted; if false, x must not contain NaN.
 *
 *  \return Number of keys that are not NaN, sorted at the front of the arrays
 */
template <typename algorithmDataType, typename algorithmIndexType, CpuType cpu>
size_t qSort(size_t n, algorithmDataType * x, algorithmIndexType * index, bool hasNaN = false)
{
    // Not the library's hasnan: its std::isnan check can be folded away under -ffast-math.
    const size_t nNotNaN = hasNaN ? moveNaNsToEnd<algorithmDataType, algorithmIndexType, cpu>(n, x, index) : n;
    // Avoid the calls for 2-element arrays.
    if (nNotNaN <= 2)
    {
        if (nNotNaN == 2 && x[1] < x[0])
        {
            daal::services::internal::swap<cpu, algorithmDataType>(x[0], x[1]);
            daal::services::internal::swap<cpu, algorithmIndexType>(index[0], index[1]);
        }
        return nNotNaN;
    }
#if defined(DAAL_SIMD_SORT_ENABLED)
    if constexpr (useSimdSort<cpu, algorithmDataType, algorithmIndexType>)
    {
        x86simdsortStatic::keyvalue_qsort(x, index, nNotNaN, false);
        return nNotNaN;
    }
#endif
    daal::parallel_index_sort(nNotNaN, x, index);
    return nNotNaN;
}

/**
 *  \brief Sorts array x and rearranges arrays w and z accordingly
 *
 *  \param n[in] Length of input arrays
 *  \param x     Array that is used as "key" when sorted
 *  \param w     Array that is used as "value" when sorted
 *  \param z     Array that is used as "value" when sorted
 */
template <typename algorithmFPtype, typename wType, typename zType, CpuType cpu>
void qSort(size_t n, algorithmFPtype * x, wType * w, zType * z)
{
    daal::parallel_index_sort(n, x, w, z);
}

} // namespace internal
} // namespace algorithms
} // namespace daal

#endif
