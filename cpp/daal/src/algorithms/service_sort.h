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
#include "src/externals/service_math.h"
#include "src/threading/threading.h"
#include "services/collection.h"

#include <type_traits>

// x86-simd-sort picks its ISA from the compiler target, so it is usable only in
// translation units built for AVX2 or for AVX-512 with DQ and VL.
#if defined(DAAL_USE_SIMD_SORT) && defined(__AVX2__) && (!defined(__AVX512F__) || (defined(__AVX512DQ__) && defined(__AVX512VL__)))
    #include <cstdint>
    #include "x86simdsort-static-incl.h"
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

    #if defined(__AVX512F__)
constexpr CpuType simdSortMinCpu = avx512;
    #else
constexpr CpuType simdSortMinCpu = avx2;
    #endif

// A qSort<..., cpu> instantiation may be merged with one from a translation unit built for another ISA,
// so it holds SIMD code only if every CPU of type cpu can run this translation unit's ISA.
template <CpuType cpu, typename... T>
constexpr bool useSimdSort = (cpu >= simdSortMinCpu) && (isSimdSortType<T> && ...);

// Sizes at which tbb::parallel_sort on 32 or more threads overtakes the single-threaded SIMD sort; with
// fewer threads, or inside a parallel region, it does not. Templated on cpu to keep ISA copies apart.
template <CpuType cpu>
inline bool preferSimdSort(size_t n, size_t parallelMinSize)
{
    constexpr size_t parallelMinThreads = 32;
    return n < parallelMinSize || daal::threader_get_threads_number() < parallelMinThreads || daal::is_in_parallel();
}
constexpr size_t simdKeySortMaxSize      = size_t(1) << 22;
constexpr size_t simdKeyValueSortMaxSize = size_t(1) << 20;
#endif

// Keys of non-floating-point types are never NaN
template <typename algorithmDataType, CpuType cpu, typename = std::enable_if_t<!std::is_floating_point_v<algorithmDataType> >, typename = void>
size_t moveNaNsToEnd(size_t n, algorithmDataType * x)
{
    return n;
}

/**
 *  \brief Moves NaN keys to the end of the array
 *
 *  \return Number of keys that are not NaN; they occupy the front of the array
 */
template <typename algorithmDataType, CpuType cpu, typename = std::enable_if_t<std::is_floating_point_v<algorithmDataType> > >
size_t moveNaNsToEnd(size_t n, algorithmDataType * x)
{
    size_t nNotNaN = n;
    for (size_t i = 0; i < nNotNaN;)
    {
        if (daal::internal::MathInst<algorithmDataType, cpu>::sIsNaN(x[i]))
        {
            --nNotNaN;
            daal::services::internal::swap<cpu, algorithmDataType>(x[i], x[nNotNaN]);
        }
        else
        {
            ++i;
        }
    }
    return nNotNaN;
}

// Keys of non-floating-point types are never NaN
template <typename algorithmDataType, typename algorithmIndexType, CpuType cpu,
          typename = std::enable_if_t<!std::is_floating_point_v<algorithmDataType> >, typename = void>
size_t moveNaNsToEnd(size_t n, algorithmDataType * x, algorithmIndexType * index)
{
    return n;
}

/**
 *  \brief Moves NaN keys, and the indices paired with them, to the end of the arrays
 *
 *  \return Number of keys that are not NaN; they occupy the front of the arrays
 */
template <typename algorithmDataType, typename algorithmIndexType, CpuType cpu,
          typename = std::enable_if_t<std::is_floating_point_v<algorithmDataType> > >
size_t moveNaNsToEnd(size_t n, algorithmDataType * x, algorithmIndexType * index)
{
    size_t nNotNaN = n;
    for (size_t i = 0; i < nNotNaN;)
    {
        if (daal::internal::MathInst<algorithmDataType, cpu>::sIsNaN(x[i]))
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
 * \brief Sorts array x
 *
 * \param n[in]      Length of input arrays
 * \param x[in,out]  Array to sort
 * \param hasNaN[in] Whether x may contain NaN. If true, NaN keys are moved to the end and
 *                   the rest is sorted; if false, x must not contain NaN.
 *
 * \return Number of keys that are not NaN, sorted at the front of the array
 */
template <typename algorithmDataType, CpuType cpu>
size_t qSort(size_t n, algorithmDataType * x, bool hasNaN = false)
{
    // Not the library's hasnan: its std::isnan check can be folded away under -ffast-math.
    const size_t nNotNaN = hasNaN ? moveNaNsToEnd<algorithmDataType, cpu>(n, x) : n;
    if (nNotNaN < 2) return nNotNaN;
#if defined(DAAL_SIMD_SORT_ENABLED)
    if constexpr (useSimdSort<cpu, algorithmDataType>)
    {
        if (preferSimdSort<cpu>(nNotNaN, simdKeySortMaxSize))
        {
            x86simdsortStatic::qsort(x, nNotNaN, false);
            return nNotNaN;
        }
    }
#endif
    daal::parallel_sort(x, x + nNotNaN);
    return nNotNaN;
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
 *  \brief Sorts array x and rearranges array index accordingly; the order of equal keys is unspecified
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
    // Avoid the threading layer call for 2-element arrays.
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
        if (preferSimdSort<cpu>(nNotNaN, simdKeyValueSortMaxSize))
        {
            x86simdsortStatic::keyvalue_qsort(x, index, nNotNaN, false);
            return nNotNaN;
        }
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
