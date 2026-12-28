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

/*
 * k-d and ball trees shared by the HDBSCAN and DBSCAN tree methods.
 */

#ifndef __HDBSCAN_TREE_BUILD_H__
#define __HDBSCAN_TREE_BUILD_H__

#include <algorithm>

#include "src/algorithms/hdbscan/hdbscan_distance_utils.h"
#include "src/externals/service_math.h"
#include "src/externals/service_memory.h"
#include "src/services/service_arrays.h"
#include "src/services/service_data_utils.h"
#include "src/services/service_defines.h"
#include "src/services/service_utils.h"

namespace daal
{
namespace algorithms
{
namespace hdbscan
{
namespace internal
{

using daal::internal::CpuType;

/// k-d tree node.
///
/// Internal nodes split a range of `pointIndices` at `splitVal` along `splitDim`; leaves have
/// `splitDim < 0`. `componentId` is the Boruvka component of all the node's points, or mixed.
///
/// @tparam FPType Floating-point type
template <typename FPType>
struct KdNode
{
    int splitDim;         ///< Splitting dimension (-1 for leaf)
    FPType splitVal;      ///< Split value along `splitDim` (unused for leaves)
    DAAL_INT left;        ///< Index of left child node (-1 if leaf)
    DAAL_INT right;       ///< Index of right child node (-1 if leaf)
    DAAL_INT pointBegin;  ///< Begin of the node's point-index range
    DAAL_INT pointEnd;    ///< End (exclusive) of the node's point-index range
    DAAL_INT componentId; ///< -1 = mixed components, >= 0 = all points in same component
};

/// Build a k-d tree recursively with per-node axis-aligned bounding boxes.
///
/// Splits at the median of the dimension with the largest spread until at most `maxLeafSize`
/// points remain.
///
/// @tparam algorithmFPType Floating-point type
/// @tparam cpu             CPU dispatch tag
///
/// @param[in]     data         Row-major input buffer of size `nRows x nCols`
/// @param[in,out] pointIndices Permutation of input row ids; reordered in place
/// @param[in]     begin        First index of the current subtree's range
/// @param[in]     end          One past the last index of the current range
/// @param[in]     nCols        Number of features
/// @param[out]    nodes        Output node array (this call writes node `nextNode`)
/// @param[in,out] nextNode     Counter of allocated nodes (post-incremented)
/// @param[in]     maxLeafSize  Max points per leaf
/// @param[out]    bboxLo       Per-node lower bbox bounds, length `totalNodes x nCols`
/// @param[out]    bboxHi       Per-node upper bbox bounds, length `totalNodes x nCols`
///
/// @return Index of the node created by this call
template <typename algorithmFPType, CpuType cpu>
static DAAL_INT buildKdTree(const algorithmFPType * data, DAAL_INT * pointIndices, DAAL_INT begin, DAAL_INT end, size_t nCols,
                            KdNode<algorithmFPType> * nodes, DAAL_INT & nextNode, DAAL_INT maxLeafSize, algorithmFPType * bboxLo,
                            algorithmFPType * bboxHi)
{
    const DAAL_INT nodeIdx         = nextNode++;
    KdNode<algorithmFPType> & node = nodes[nodeIdx];
    node.pointBegin                = begin;
    node.pointEnd                  = end;
    node.componentId               = -1;

    // Compute bounding box and find dimension with largest spread
    algorithmFPType bestSpread = algorithmFPType(-1);
    int bestDim                = 0;
    for (size_t d = 0; d < nCols; d++)
    {
        algorithmFPType lo = daal::services::internal::MaxVal<algorithmFPType>::get();
        algorithmFPType hi = -daal::services::internal::MaxVal<algorithmFPType>::get();
        // Reduction body uses `?:` rather than `if (...) x = ...` per OMP simd conformance.
        PRAGMA_OMP_SIMD_ARGS(reduction(min : lo) reduction(max : hi))
        for (DAAL_INT i = begin; i < end; i++)
        {
            const algorithmFPType val = data[pointIndices[i] * nCols + d];
            lo                        = (val < lo) ? val : lo;
            hi                        = (val > hi) ? val : hi;
        }
        bboxLo[nodeIdx * nCols + d]  = lo;
        bboxHi[nodeIdx * nCols + d]  = hi;
        const algorithmFPType spread = hi - lo;
        if (spread > bestSpread)
        {
            bestSpread = spread;
            bestDim    = static_cast<int>(d);
        }
    }

    const DAAL_INT count = end - begin;
    if (count <= maxLeafSize)
    {
        node.splitDim = -1;
        node.splitVal = 0;
        node.left     = -1;
        node.right    = -1;
        return nodeIdx;
    }

    node.splitDim = bestDim;

    // Median split on the split dimension
    const DAAL_INT mid = begin + count / 2;
    std::nth_element(pointIndices + begin, pointIndices + mid, pointIndices + end,
                     [&](DAAL_INT a, DAAL_INT b) { return data[a * nCols + bestDim] < data[b * nCols + bestDim]; });

    node.splitVal = data[pointIndices[mid] * nCols + bestDim];

    node.left  = buildKdTree<algorithmFPType, cpu>(data, pointIndices, begin, mid, nCols, nodes, nextNode, maxLeafSize, bboxLo, bboxHi);
    node.right = buildKdTree<algorithmFPType, cpu>(data, pointIndices, mid, end, nCols, nodes, nextNode, maxLeafSize, bboxLo, bboxHi);

    return nodeIdx;
}

/// Ball-tree node: hypersphere over a contiguous range of point indices.
///
/// @tparam algorithmFPType Floating-point type
template <typename algorithmFPType>
struct BallNode
{
    DAAL_INT left;          ///< Index of left child node (-1 for leaf)
    DAAL_INT right;         ///< Index of right child node (-1 for leaf)
    DAAL_INT pointBegin;    ///< Begin of the node's point-index range
    DAAL_INT pointEnd;      ///< End (exclusive) of the node's point-index range
    DAAL_INT centerIdx;     ///< Index of the pivot point used as approximate center
    algorithmFPType radius; ///< Max distance from center to any point in this ball
    DAAL_INT componentId;   ///< -1 = mixed components, >= 0 = uniform Boruvka component
};

/// Gather `pointIndices[begin..end)` rows from `data` into a row-major buffer
/// with per-row padding.
///
/// `rowStride >= nCols` keeps every row aligned like the base pointer; padding cells are zero.
///
/// @tparam algorithmFPType Floating-point type
/// @tparam cpu             CPU dispatch tag
///
/// @param[in]  data         Row-major input buffer of size `nRows x nCols`
/// @param[in]  pointIndices Permutation array; rows `[begin, end)` are gathered
/// @param[in]  begin        First index (inclusive) into `pointIndices`
/// @param[in]  end          Last index (exclusive) into `pointIndices`
/// @param[in]  nCols        Number of features
/// @param[in]  rowStride    Row stride of `scratchRows` in elements (`>= nCols`)
/// @param[out] scratchRows  Output, row-major `(end - begin) x rowStride`
template <typename algorithmFPType, CpuType cpu>
static void gatherRows(const algorithmFPType * data, const DAAL_INT * pointIndices, DAAL_INT begin, DAAL_INT end, size_t nCols, size_t rowStride,
                       algorithmFPType * scratchRows)
{
    const DAAL_INT count      = end - begin;
    const size_t rowBytes     = nCols * sizeof(algorithmFPType);
    const size_t paddingBytes = (rowStride - nCols) * sizeof(algorithmFPType);
    const size_t strideBytes  = rowStride * sizeof(algorithmFPType);
    for (DAAL_INT i = 0; i < count; i++)
    {
        const algorithmFPType * src = data + pointIndices[begin + i] * nCols;
        algorithmFPType * dst       = scratchRows + i * rowStride;
        daal::services::internal::daal_memcpy_s(dst, strideBytes, src, rowBytes);
        if (paddingBytes > 0)
        {
            services::internal::service_memset_seq<algorithmFPType, cpu>(dst + nCols, algorithmFPType(0), rowStride - nCols);
        }
    }
}

/// Index of the largest entry in `[0, count)`; tiebreak by first occurrence.
///
/// @tparam algorithmFPType Floating-point type
/// @tparam cpu             CPU dispatch tag
///
/// @param[in] arr   Input array, length `count`
/// @param[in] count Number of entries (must be >= 1)
///
/// @return Index of the maximum element
template <typename algorithmFPType, CpuType cpu>
static DAAL_INT argmaxArray(const algorithmFPType * arr, DAAL_INT count)
{
    DAAL_ASSERT(count > 0);
    algorithmFPType best = arr[0];
    DAAL_INT idx         = 0;
    for (DAAL_INT i = 1; i < count; i++)
    {
        if (arr[i] > best)
        {
            best = arr[i];
            idx  = i;
        }
    }
    return idx;
}

/// Compute distances from `pivotPt` to a contiguous row block and return the argmax.
///
/// @tparam algorithmFPType Floating-point type
/// @tparam cpu             CPU dispatch tag
/// @tparam DistFunc        Metric functor exposing `blockDist`
///
/// @param[in]  pivotPt     Pivot row, length `nCols`
/// @param[in]  scratchRows Row-major batch, size `count x rowStride`
/// @param[in]  rowNorms2   Per-row squared norms, length `count` (may be unused for non-Euclidean)
/// @param[in]  count       Number of rows in the batch
/// @param[in]  nCols       Number of features
/// @param[in]  rowStride   Row stride of `scratchRows` in elements (`>= nCols`)
/// @param[in]  distFunc    Metric functor instance
/// @param[out] outDists    Output distances, length `count`
///
/// @return Index of the row with the maximum distance
template <typename algorithmFPType, daal::internal::CpuType cpu, typename DistFunc>
static DAAL_INT blockDistsAndArgmax(const algorithmFPType * pivotPt, const algorithmFPType * scratchRows, const algorithmFPType * rowNorms2,
                                    DAAL_INT count, size_t nCols, size_t rowStride, const DistFunc & distFunc, algorithmFPType * outDists)
{
    distFunc.template blockDist<cpu>(pivotPt, scratchRows, rowNorms2, count, nCols, rowStride, outDists);
    return argmaxArray<algorithmFPType, cpu>(outDists, count);
}

/// A ball split that leaves either side at most `count / ballTreeMinSplitDivisor` points goes at the
/// median instead, so the depth is at most log(n) / log(8 / 7) + 1.
constexpr DAAL_INT ballTreeMinSplitDivisor = 8;

/// How much closer a point is to the ball center than to the far pivot, the key of the median split.
///
/// Both distances can overflow to infinity for finite data; such a point has no side and gets 0,
/// since a NaN key would break the ordering `std::nth_element` needs.
template <typename algorithmFPType, CpuType cpu>
inline algorithmFPType ballSplitKey(algorithmFPType toCenter, algorithmFPType toFarPivot)
{
    const algorithmFPType key = toCenter - toFarPivot;
    return daal::internal::MathInst<algorithmFPType, cpu>::sIsNaN(key) ? algorithmFPType(0) : key;
}

/// Recursively build a ball-tree node for `pointIndices[begin..end)`.
///
/// The center is the point farthest from the first point, the radius its largest distance, and
/// points closer to the center than to the point farthest from it go left, or the closer half when
/// that leaves either side with at most an eighth of the points. Subtrees are built
/// sequentially, so the node layout is the same on every run.
///
/// @tparam algorithmFPType Floating-point type
/// @tparam cpu             CPU dispatch tag (selects the scratch allocator)
/// @tparam DistFunc        Metric functor exposing `blockDist`
///
/// @param[in]     data         Row-major input buffer
/// @param[in,out] pointIndices Permutation; reordered in-place by the partition
/// @param[in]     begin        First index of the current subtree's range
/// @param[in]     end          One past the last index of the range
/// @param[in]     nCols        Number of features
/// @param[in,out] nodes        Output node array (this call writes node `nextNode`)
/// @param[in,out] nextNode     Counter of allocated nodes; post-incremented per call
/// @param[in]     maxLeafSize  Leaf cutoff
/// @param[in]     distFunc     Metric functor instance
///
/// @return `ErrorMemoryAllocationFailed` if a scratch buffer cannot be allocated
template <typename algorithmFPType, daal::internal::CpuType cpu, typename DistFunc>
static services::Status buildBallTree(const algorithmFPType * data, DAAL_INT * pointIndices, DAAL_INT begin, DAAL_INT end, size_t nCols,
                                      BallNode<algorithmFPType> * nodes, DAAL_INT & nextNode, DAAL_INT maxLeafSize, const DistFunc & distFunc)
{
    const DAAL_INT nodeIdx           = nextNode++;
    BallNode<algorithmFPType> & node = nodes[nodeIdx];
    node.pointBegin                  = begin;
    node.pointEnd                    = end;
    node.componentId                 = -1;
    node.left                        = -1;
    node.right                       = -1;

    const DAAL_INT count = end - begin;

    const size_t rowStride = alignedRowStride<algorithmFPType>(nCols);

    daal::services::internal::TArrayScalable<algorithmFPType, cpu> scratchRowsArr(static_cast<size_t>(count) * rowStride);
    daal::services::internal::TArrayScalable<algorithmFPType, cpu> rowNorms2Arr(count);
    daal::services::internal::TArrayScalable<algorithmFPType, cpu> d2Arr(count);
    daal::services::internal::TArrayScalable<algorithmFPType, cpu> d3Arr(count);
    algorithmFPType * scratchRows = scratchRowsArr.get();
    algorithmFPType * rowNorms2   = rowNorms2Arr.get();
    algorithmFPType * d2          = d2Arr.get();
    algorithmFPType * d3          = d3Arr.get();
    DAAL_CHECK_MALLOC(scratchRows && rowNorms2 && d2 && d3);

    gatherRows<algorithmFPType, cpu>(data, pointIndices, begin, end, nCols, rowStride, scratchRows);
    // Cache ||x_i||^2 once per node; reused by all three pivot sweeps when DistFunc is Euclidean.
    rowNormsSquared<algorithmFPType, cpu>(scratchRows, count, nCols, rowStride, rowNorms2);

    // pivot2 is the point farthest from the first point; d3 is scratch here.
    const DAAL_INT pivot1 = pointIndices[begin];
    const DAAL_INT pos2 =
        blockDistsAndArgmax<algorithmFPType, cpu>(data + pivot1 * nCols, scratchRows, rowNorms2, count, nCols, rowStride, distFunc, d3);
    const DAAL_INT pivot2 = pointIndices[begin + pos2];

    // pivot2 is the center; d2 gives the radius and, against d3, the partition.
    const DAAL_INT pos3 =
        blockDistsAndArgmax<algorithmFPType, cpu>(data + pivot2 * nCols, scratchRows, rowNorms2, count, nCols, rowStride, distFunc, d2);
    const DAAL_INT pivot3 = pointIndices[begin + pos3];

    node.centerIdx = pivot2;

    algorithmFPType maxR = algorithmFPType(0);
    // d2 comes from TArrayScalable, aligned to DAAL_MALLOC_DEFAULT_ALIGNMENT.
    PRAGMA_OMP_SIMD_ARGS(reduction(max : maxR) aligned(d2 : DAAL_MALLOC_DEFAULT_ALIGNMENT))
    for (DAAL_INT i = 0; i < count; i++)
    {
        maxR = (d2[i] > maxR) ? d2[i] : maxR;
    }
    node.radius = maxR;

    if (count <= maxLeafSize || count <= 1)
    {
        return services::Status();
    }

    // Populate d3 (distances to pivot3), then partition.
    blockDistsAndArgmax<algorithmFPType, cpu>(data + pivot3 * nCols, scratchRows, rowNorms2, count, nCols, rowStride, distFunc, d3);

    // Hoare partition on `d2[i] <= d3[i]`; pointIndices, d2 and d3 swap together.
    DAAL_INT lo = 0;
    DAAL_INT hi = count - 1;
    while (lo <= hi)
    {
        if (d2[lo] <= d3[lo])
        {
            lo++;
        }
        else
        {
            services::internal::swap<cpu>(pointIndices[begin + lo], pointIndices[begin + hi]);
            services::internal::swap<cpu>(d2[lo], d2[hi]);
            services::internal::swap<cpu>(d3[lo], d3[hi]);
            hi--;
        }
    }
    DAAL_INT mid = begin + lo;

    // Ties can put almost every point on one side and make the depth linear, so such a split
    // goes at the median of how much closer each point is to the center than to the far pivot.
    const DAAL_INT minSide = count / ballTreeMinSplitDivisor;
    if (lo <= minSide || count - lo <= minSide)
    {
        daal::services::internal::TArrayScalable<DAAL_INT, cpu> orderArr(count);
        DAAL_INT * const order = orderArr.get();
        DAAL_CHECK_MALLOC(order);
        for (DAAL_INT i = 0; i < count; i++)
        {
            d2[i]    = ballSplitKey<algorithmFPType, cpu>(d2[i], d3[i]);
            order[i] = i;
        }
        mid = begin + count / 2;
        std::nth_element(order, order + count / 2, order + count, [&](DAAL_INT a, DAAL_INT b) { return d2[a] < d2[b] || (d2[a] == d2[b] && a < b); });
        for (DAAL_INT i = 0; i < count; i++) order[i] = pointIndices[begin + order[i]];
        for (DAAL_INT i = 0; i < count; i++) pointIndices[begin + i] = order[i];
    }

    // Uneven partitions recurse deeply, so no ancestor keeps its scratch while the subtrees build.
    scratchRowsArr.reset();
    rowNorms2Arr.reset();
    d2Arr.reset();
    d3Arr.reset();

    node.left                   = nextNode;
    const services::Status left = buildBallTree<algorithmFPType, cpu>(data, pointIndices, begin, mid, nCols, nodes, nextNode, maxLeafSize, distFunc);
    if (!left) return left;
    node.right = nextNode;
    return buildBallTree<algorithmFPType, cpu>(data, pointIndices, mid, end, nCols, nodes, nextNode, maxLeafSize, distFunc);
}

} // namespace internal
} // namespace hdbscan
} // namespace algorithms
} // namespace daal

#endif
