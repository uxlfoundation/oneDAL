/* file: hdbscan_distance_utils.h */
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

#include "services/daal_defines.h" // DAAL_MALLOC_DEFAULT_ALIGNMENT
#include "src/algorithms/service_heap.h"
#include "src/externals/service_blas.h"
#include "src/externals/service_math.h"
#include "src/services/service_arrays.h"
#include "src/services/service_data_utils.h"
#include "src/services/service_defines.h"
#include "src/externals/service_memory.h"
#include "src/threading/threading.h"
// knn_heap.h relies on the headers above.
#include "src/algorithms/k_nearest_neighbors/knn_heap.h"

namespace daal
{
namespace algorithms
{
namespace hdbscan
{
namespace internal
{

/// Squared L2 norm of a row with no alignment assumption; see `rowNormSquaredAligned`.
///
/// @tparam FPType Floating-point type
/// @tparam cpu    CPU dispatch tag
///
/// @param[in]  row   Pointer to the start of a row, length `nCols`
/// @param[in]  nCols Number of features (row length)
///
/// @return Sum of squared row entries
template <typename FPType, daal::internal::CpuType cpu>
static FPType rowNormSquared(const FPType * row, size_t nCols)
{
    FPType sum = FPType(0);
    PRAGMA_OMP_SIMD_ARGS(reduction(+ : sum))
    for (size_t d = 0; d < nCols; d++) sum += row[d] * row[d];
    return sum;
}

/// Squared L2 norm of a row that starts on a `DAAL_MALLOC_DEFAULT_ALIGNMENT` boundary.
///
/// @tparam FPType Floating-point type
/// @tparam cpu    CPU dispatch tag
///
/// @param[in]  row   Pointer to the start of an aligned row, length `nCols`
/// @param[in]  nCols Number of features (row length)
///
/// @return Sum of squared row entries
template <typename FPType, daal::internal::CpuType cpu>
static FPType rowNormSquaredAligned(const FPType * row, size_t nCols)
{
    FPType sum = FPType(0);
    PRAGMA_OMP_SIMD_ARGS(reduction(+ : sum) aligned(row : DAAL_MALLOC_DEFAULT_ALIGNMENT))
    for (size_t d = 0; d < nCols; d++) sum += row[d] * row[d];
    return sum;
}

/// Squared L2 norms of the rows of a padded, aligned row-major block; padding cells must be zero.
///
/// @tparam FPType Floating-point type
/// @tparam cpu    CPU dispatch tag
///
/// @param[in]  rows      Row-major buffer of size `count x rowStride`,
///                       base pointer aligned to `DAAL_MALLOC_DEFAULT_ALIGNMENT`
/// @param[in]  count     Number of rows
/// @param[in]  nCols     Number of features per row
/// @param[in]  rowStride Row stride of `rows` in elements (`>= nCols`),
///                       rounded up so `rows + i * rowStride` stays aligned
/// @param[out] outNorms  Output norms, length `count`
template <typename FPType, daal::internal::CpuType cpu>
static void rowNormsSquared(const FPType * rows, DAAL_INT count, size_t nCols, size_t rowStride, FPType * outNorms)
{
    for (DAAL_INT i = 0; i < count; i++) outNorms[i] = rowNormSquaredAligned<FPType, cpu>(rows + i * rowStride, nCols);
}

/// Round `nCols` up so every row of a row-major batch starts on a `DAAL_MALLOC_DEFAULT_ALIGNMENT`
/// boundary when the base pointer does.
///
/// @tparam FPType Floating-point type
/// @param[in] nCols Feature count
/// @return Padded stride in elements (>= `nCols`); equal to `nCols` when the
///         row size is already an aligned multiple.
template <typename FPType>
static inline size_t alignedRowStride(size_t nCols)
{
    constexpr size_t alignBytes = DAAL_MALLOC_DEFAULT_ALIGNMENT;
    constexpr size_t elemPerAln = alignBytes / sizeof(FPType);
    return ((nCols + elemPerAln - 1) / elemPerAln) * elemPerAln;
}

/// Fill the symmetric `nRows x nRows` distance matrix with a metric functor; the upper triangle
/// is computed and mirrored, and the diagonal is zero.
///
/// @tparam FPType       Floating-point type
/// @tparam cpu          CPU dispatch tag
/// @tparam useBlockDist Compute each row with one `blockDist` call instead of `pointDist` per pair;
///                      `blockDist` must accept unaligned rows and no norms
/// @tparam DistFunc     Metric functor exposing `pointDist(a, b, nCols)`
///
/// @param[in]  data     Row-major input buffer of size `nRows x nCols`
/// @param[in]  nRows    Number of rows
/// @param[in]  nCols    Number of features per row
/// @param[in]  distFunc Distance functor instance
/// @param[out] outDist  Row-major output, length `nRows x nRows`
template <typename FPType, daal::internal::CpuType cpu, bool useBlockDist = false, typename DistFunc>
static void fillFullDistMatrix(const FPType * data, size_t nRows, size_t nCols, const DistFunc & distFunc, FPType * outDist)
{
    // Rows per parallel task.
    constexpr size_t blockSize = 256;
    const size_t nBlocks       = (nRows + blockSize - 1) / blockSize;

    daal::threader_for(nBlocks, 1, [&](size_t iBlock) {
        const size_t i_begin = iBlock * blockSize;
        const size_t i_end   = (i_begin + blockSize > nRows) ? nRows : i_begin + blockSize;
        for (size_t i = i_begin; i < i_end; i++)
        {
            const FPType * row_i = data + i * nCols;
            FPType * dist_row    = outDist + i * nRows;
            if constexpr (useBlockDist)
            {
                distFunc.template blockDist<cpu>(row_i, row_i, nullptr, static_cast<DAAL_INT>(nRows - i), nCols, nCols, dist_row + i);
                for (size_t j = i + 1; j < nRows; j++) outDist[j * nRows + i] = dist_row[j];
            }
            else
            {
                for (size_t j = i; j < nRows; j++)
                {
                    const FPType d         = distFunc.template pointDist<cpu>(row_i, data + j * nCols, nCols);
                    dist_row[j]            = d;
                    outDist[j * nRows + i] = d;
                }
            }
            dist_row[i] = FPType(0);
        }
    });
}

/// Accumulate `op(acc, q_d - x_d)` over the features of `count` column-major rows into `out`.
///
/// Rows are taken `blockRows` at a time so the accumulators stay in registers across features.
///
/// @param[in]  query Query point, length `nCols`
/// @param[in]  cols  Column-major block, `cols[d * ld + j]` is feature `d` of row `j`
/// @param[in]  count Number of rows
/// @param[in]  ld    Column stride of `cols`
/// @param[in]  nCols Number of features
/// @param[out] out   Accumulated values, length `count`
/// @param[in]  op    `acc = op(acc, diff)`, starting from zero
template <typename FPType, typename Op>
static inline void accumulateColumns(const FPType * query, const FPType * cols, size_t count, size_t ld, size_t nCols, FPType * out, const Op & op)
{
    constexpr size_t blockRows = 64 / sizeof(FPType) * 2;
    size_t j0                  = 0;
    for (; j0 + blockRows <= count; j0 += blockRows)
    {
        FPType acc[blockRows];
        PRAGMA_OMP_SIMD
        for (size_t j = 0; j < blockRows; j++) acc[j] = FPType(0);
        for (size_t d = 0; d < nCols; d++)
        {
            const FPType qd    = query[d];
            const FPType * col = cols + d * ld + j0;
            PRAGMA_OMP_SIMD
            for (size_t j = 0; j < blockRows; j++) acc[j] = op(acc[j], qd - col[j]);
        }
        PRAGMA_OMP_SIMD
        for (size_t j = 0; j < blockRows; j++) out[j0 + j] = acc[j];
    }
    if (j0 < count)
    {
        const size_t len = count - j0;
        FPType acc[blockRows];
        PRAGMA_OMP_SIMD
        for (size_t j = 0; j < blockRows; j++) acc[j] = FPType(0);
        for (size_t d = 0; d < nCols; d++)
        {
            const FPType qd    = query[d];
            const FPType * col = cols + d * ld + j0;
            PRAGMA_OMP_SIMD
            for (size_t j = 0; j < len; j++) acc[j] = op(acc[j], qd - col[j]);
        }
        for (size_t j = 0; j < len; j++) out[j0 + j] = acc[j];
    }
}

// =========================================================================
// Distance functors used by the tree builds and the Boruvka queries. Each provides
//   - pointDist<cpu>(a, b, nCols): point-to-point distance
//   - bboxLowerBound<cpu>(q, lo, hi, nCols): lower bound of the distance from q to a box
//   - blockDist<cpu>(pivot, rows, rowNorms2, count, nCols, rowStride, out): pivot-to-rows
//     distances; `rowNorms2` is used by Euclidean only, `rowStride >= nCols` is the padded stride.
// Only `EuclideanDist::blockDist` relies on aligned rows (see `alignedRowStride`).
// =========================================================================

/// Euclidean (L2) distance functor.
///
/// `blockDist` uses `||x - p||^2 = ||x||^2 + ||p||^2 - 2 <x, p>` with one xxgemv call.
///
/// @tparam FPType Floating-point type
template <typename FPType>
struct EuclideanDist
{
    /// Compute the squared L2 distance between two rows from their coordinate differences.
    ///
    /// @tparam cpu CPU dispatch tag
    ///
    /// @param[in]  a     First row, length `nCols`
    /// @param[in]  b     Second row, length `nCols`
    /// @param[in]  nCols Number of features
    ///
    /// @return `||a - b||_2^2`
    template <daal::internal::CpuType cpu>
    static FPType squaredPointDist(const FPType * a, const FPType * b, size_t nCols)
    {
        FPType sum = FPType(0);
        PRAGMA_OMP_SIMD_ARGS(reduction(+ : sum))
        for (size_t d = 0; d < nCols; d++)
        {
            const FPType diff = a[d] - b[d];
            sum += diff * diff;
        }
        return sum;
    }

    /// Compute the L2 distance between two rows.
    ///
    /// @tparam cpu CPU dispatch tag
    ///
    /// @param[in]  a     First row, length `nCols`
    /// @param[in]  b     Second row, length `nCols`
    /// @param[in]  nCols Number of features
    ///
    /// @return `||a - b||_2`
    template <daal::internal::CpuType cpu>
    static FPType pointDist(const FPType * a, const FPType * b, size_t nCols)
    {
        return daal::internal::MathInst<FPType, cpu>::sSqrt(squaredPointDist<cpu>(a, b, nCols));
    }

    /// L2 distance from a query point to the nearest point of a box (0 inside the box).
    ///
    /// @tparam cpu CPU dispatch tag
    ///
    /// @param[in]  query Query point, length `nCols`
    /// @param[in]  lo    Per-dimension lower bound, length `nCols`
    /// @param[in]  hi    Per-dimension upper bound, length `nCols`
    /// @param[in]  nCols Number of features
    ///
    /// @return Minimum L2 distance from `query` to the box `[lo, hi]`
    template <daal::internal::CpuType cpu>
    static FPType bboxLowerBound(const FPType * query, const FPType * lo, const FPType * hi, size_t nCols)
    {
        FPType sum = FPType(0);
        // OpenMP: reduction body uses `?:` rather than `if (...) x = ...`.
        PRAGMA_OMP_SIMD_ARGS(reduction(+ : sum))
        for (size_t d = 0; d < nCols; d++)
        {
            const FPType belowLo = (query[d] < lo[d]) ? (lo[d] - query[d]) : FPType(0);
            const FPType aboveHi = (query[d] > hi[d]) ? (query[d] - hi[d]) : FPType(0);
            const FPType excess  = belowLo + aboveHi;
            sum += excess * excess;
        }
        return daal::internal::MathInst<FPType, cpu>::sSqrt(sum);
    }

    /// Squared distance: the reduced form the tree leaves compare.
    template <daal::internal::CpuType cpu>
    FPType toReduced(FPType dist) const
    {
        return dist * dist;
    }

    /// Distance from its reduced form.
    template <daal::internal::CpuType cpu>
    FPType fromReduced(FPType r) const
    {
        return daal::internal::MathInst<FPType, cpu>::sSqrt(r);
    }

    /// Squared distance from a query to a box, `bboxLowerBound` without the root.
    template <daal::internal::CpuType cpu>
    FPType bboxLowerBoundReduced(const FPType * query, const FPType * lo, const FPType * hi, size_t nCols) const
    {
        FPType sum = FPType(0);
        PRAGMA_OMP_SIMD_ARGS(reduction(+ : sum))
        for (size_t d = 0; d < nCols; d++)
        {
            const FPType belowLo = (query[d] < lo[d]) ? (lo[d] - query[d]) : FPType(0);
            const FPType aboveHi = (query[d] > hi[d]) ? (query[d] - hi[d]) : FPType(0);
            const FPType excess  = belowLo + aboveHi;
            sum += excess * excess;
        }
        return sum;
    }

    /// Squared distances from `query` to `count` rows stored column by column with stride `ld`.
    ///
    /// @param[in]  query Query point, length `nCols`
    /// @param[in]  cols  Column-major block, `cols[d * ld + j]` is feature `d` of row `j`
    /// @param[in]  count Number of rows
    /// @param[in]  ld    Column stride of `cols`
    /// @param[in]  nCols Number of features
    /// @param[out] out   Reduced distances, length `count`
    template <daal::internal::CpuType cpu>
    void leafReduced(const FPType * query, const FPType * cols, size_t count, size_t ld, size_t nCols, FPType * out) const
    {
        accumulateColumns(query, cols, count, ld, nCols, out, [](FPType acc, FPType diff) { return acc + diff * diff; });
    }

    /// Vectorized pivot-to-block Euclidean distance via BLAS xxgemv.
    ///
    /// `rowNorms2[i]` must equal `||scratchRows[i]||^2`; negative squared values from round-off
    /// are clamped to zero.
    ///
    /// @tparam cpu CPU dispatch tag for BLAS / vSqrt selection
    ///
    /// @param[in]  pivotPt     Pivot row, length `nCols`
    /// @param[in]  scratchRows Row-major batch, size `count x rowStride`
    /// @param[in]  rowNorms2   Precomputed `||scratchRows[i]||^2`, length `count`
    /// @param[in]  count       Number of rows in the batch
    /// @param[in]  nCols       Number of features
    /// @param[in]  rowStride   Row stride of `scratchRows` in elements (`>= nCols`);
    ///                         padding columns must be zero
    /// @param[out] outDists    Output distances, length `count`
    template <daal::internal::CpuType cpu>
    static void blockDist(const FPType * pivotPt, const FPType * scratchRows, const FPType * rowNorms2, DAAL_INT count, size_t nCols,
                          size_t rowStride, FPType * outDists)
    {
        const FPType pivotNorm2 = rowNormSquared<FPType, cpu>(pivotPt, nCols);

        // outDists = scratchRows * pivotPt  (count vector)
        // Row-major scratchRows is a column-major rowStride x count matrix, so trans=T with m = nCols
        // skips the padding rows.
        const char trans    = 'T';
        const DAAL_INT m    = static_cast<DAAL_INT>(nCols);
        const DAAL_INT n    = count;
        const FPType alpha  = FPType(1);
        const FPType beta   = FPType(0);
        const DAAL_INT lda  = static_cast<DAAL_INT>(rowStride);
        const DAAL_INT incx = 1;
        const DAAL_INT incy = 1;
        daal::internal::BlasInst<FPType, cpu>::xxgemv(&trans, &m, &n, &alpha, scratchRows, &lda, pivotPt, &incx, &beta, outDists, &incy);

        // `rowNorms2` and `outDists` come from TArrayScalable, aligned to DAAL_MALLOC_DEFAULT_ALIGNMENT.
        PRAGMA_OMP_SIMD_ARGS(aligned(rowNorms2, outDists : DAAL_MALLOC_DEFAULT_ALIGNMENT))
        for (DAAL_INT i = 0; i < count; i++)
        {
            const FPType d2 = rowNorms2[i] + pivotNorm2 - FPType(2) * outDists[i];
            outDists[i]     = (d2 < FPType(0)) ? FPType(0) : d2;
        }
        daal::internal::MathInst<FPType, cpu>::vSqrt(count, outDists, outDists);
    }
};

/// Manhattan (L1) distance functor.
///
/// @tparam FPType Floating-point type
template <typename FPType>
struct ManhattanDist
{
    /// Compute `||a - b||_1`.
    ///
    /// @tparam cpu CPU dispatch tag
    ///
    /// @param[in]  a     First row, length `nCols`
    /// @param[in]  b     Second row, length `nCols`
    /// @param[in]  nCols Number of features
    template <daal::internal::CpuType cpu>
    static FPType pointDist(const FPType * a, const FPType * b, size_t nCols)
    {
        FPType sum = FPType(0);
        PRAGMA_OMP_SIMD_ARGS(reduction(+ : sum))
        for (size_t d = 0; d < nCols; d++)
        {
            FPType diff = a[d] - b[d];
            sum += (diff >= FPType(0)) ? diff : -diff;
        }
        return sum;
    }

    /// Minimum L1 distance from query point to a bbox `[lo, hi]`. 0 if inside.
    ///
    /// @tparam cpu CPU dispatch tag
    ///
    /// @param[in]  query Query point, length `nCols`
    /// @param[in]  lo    Lower bound per dimension, length `nCols`
    /// @param[in]  hi    Upper bound per dimension, length `nCols`
    /// @param[in]  nCols Number of features
    template <daal::internal::CpuType cpu>
    static FPType bboxLowerBound(const FPType * query, const FPType * lo, const FPType * hi, size_t nCols)
    {
        FPType sum = FPType(0);
        // OpenMP: reduction body uses `?:` rather than `if (...) x = ...`.
        PRAGMA_OMP_SIMD_ARGS(reduction(+ : sum))
        for (size_t d = 0; d < nCols; d++)
        {
            const FPType belowLo = (query[d] < lo[d]) ? (lo[d] - query[d]) : FPType(0);
            const FPType aboveHi = (query[d] > hi[d]) ? (query[d] - hi[d]) : FPType(0);
            sum += belowLo + aboveHi;
        }
        return sum;
    }

    /// The L1 distance is its own reduced form.
    template <daal::internal::CpuType cpu>
    FPType toReduced(FPType dist) const
    {
        return dist;
    }

    /// Distance from its reduced form.
    template <daal::internal::CpuType cpu>
    FPType fromReduced(FPType r) const
    {
        return r;
    }

    /// Same as `bboxLowerBound`: the distance is its own reduced form.
    template <daal::internal::CpuType cpu>
    FPType bboxLowerBoundReduced(const FPType * query, const FPType * lo, const FPType * hi, size_t nCols) const
    {
        return bboxLowerBound<cpu>(query, lo, hi, nCols);
    }

    /// L1 distances to a column-major block; see `EuclideanDist::leafReduced`.
    template <daal::internal::CpuType cpu>
    void leafReduced(const FPType * query, const FPType * cols, size_t count, size_t ld, size_t nCols, FPType * out) const
    {
        accumulateColumns(query, cols, count, ld, nCols, out, [](FPType acc, FPType diff) { return acc + ((diff >= FPType(0)) ? diff : -diff); });
    }

    /// Pivot-to-block Manhattan distance.
    ///
    /// @tparam cpu CPU dispatch tag (unused for this metric)
    ///
    /// @param[in]  pivotPt     Pivot row, length `nCols`
    /// @param[in]  scratchRows Row-major batch, size `count x rowStride`
    /// @param[in]  rowNorms2   Unused (kept for interface symmetry with Euclidean)
    /// @param[in]  count       Number of rows
    /// @param[in]  nCols       Number of features
    /// @param[in]  rowStride   Row stride of `scratchRows` in elements (`>= nCols`)
    /// @param[out] outDists    Output distances, length `count`
    template <daal::internal::CpuType cpu>
    static void blockDist(const FPType * pivotPt, const FPType * scratchRows, const FPType * /*rowNorms2*/, DAAL_INT count, size_t nCols,
                          size_t rowStride, FPType * outDists)
    {
        for (DAAL_INT i = 0; i < count; i++) outDists[i] = pointDist<cpu>(pivotPt, scratchRows + i * rowStride, nCols);
    }
};

/// Minkowski distance functor of arbitrary degree `p > 0`.
///
/// A multiple of 1/2 up to `maxDegree` is raised by multiplication and `sqrt`; any other `p`
/// stages the terms in a buffer so one `vPowx` call covers many of them.
///
/// @tparam FPType Floating-point type
template <typename FPType>
struct MinkowskiDist
{
    static constexpr int maxDegree     = 8;   ///< Largest degree raised without `vPowx`
    static constexpr size_t powBufSize = 256; ///< Terms per `vPowx` call

    double p;    ///< Minkowski degree
    double invp; ///< Cached `1.0 / p`
    int twoP;    ///< `2p` if `p` is a multiple of 1/2 in `[1, maxDegree]`, else 0

    /// Construct a Minkowski functor of given degree.
    ///
    /// @param[in] degree Minkowski exponent `p > 0`
    MinkowskiDist(double degree) : p(degree), invp(1.0 / degree), twoP(0)
    {
        const double twice = 2.0 * degree;
        if (degree >= 1.0 && degree <= maxDegree && static_cast<double>(static_cast<int>(twice)) == twice) twoP = static_cast<int>(twice);
    }

    /// Compute `(sum_d |a_d - b_d|^p) ^ (1/p)`.
    ///
    /// @tparam cpu CPU dispatch tag
    ///
    /// @param[in]  a     First row, length `nCols`
    /// @param[in]  b     Second row, length `nCols`
    /// @param[in]  nCols Number of features
    template <daal::internal::CpuType cpu>
    FPType pointDist(const FPType * a, const FPType * b, size_t nCols) const
    {
        return root<cpu>(powSum<cpu>(nCols, [&](size_t d) {
            const FPType diff = a[d] - b[d];
            return (diff < FPType(0)) ? -diff : diff;
        }));
    }

    /// Minimum Minkowski distance from a query to a bbox `[lo, hi]`.
    ///
    /// @tparam cpu CPU dispatch tag
    ///
    /// @param[in]  query Query point, length `nCols`
    /// @param[in]  lo    Lower bound per dimension, length `nCols`
    /// @param[in]  hi    Upper bound per dimension, length `nCols`
    /// @param[in]  nCols Number of features
    template <daal::internal::CpuType cpu>
    FPType bboxLowerBound(const FPType * query, const FPType * lo, const FPType * hi, size_t nCols) const
    {
        return root<cpu>(powSum<cpu>(nCols, [&](size_t d) {
            const FPType belowLo = (query[d] < lo[d]) ? (lo[d] - query[d]) : FPType(0);
            const FPType aboveHi = (query[d] > hi[d]) ? (query[d] - hi[d]) : FPType(0);
            return belowLo + aboveHi;
        }));
    }

    /// `dist^p`, the sum before the root.
    template <daal::internal::CpuType cpu>
    FPType toReduced(FPType dist) const
    {
        if (twoP > 0)
        {
            FPType powered = (twoP % 2) ? daal::internal::MathInst<FPType, cpu>::sSqrt(dist) : FPType(1);
            for (int k = 0; k < twoP / 2; k++) powered *= dist;
            return powered;
        }
        return daal::internal::MathInst<FPType, cpu>::sPowx(dist, static_cast<FPType>(p));
    }

    /// Distance from its reduced form.
    template <daal::internal::CpuType cpu>
    FPType fromReduced(FPType r) const
    {
        return root<cpu>(r);
    }

    /// `bboxLowerBound` without the root.
    template <daal::internal::CpuType cpu>
    FPType bboxLowerBoundReduced(const FPType * query, const FPType * lo, const FPType * hi, size_t nCols) const
    {
        return powSum<cpu>(nCols, [&](size_t d) {
            const FPType belowLo = (query[d] < lo[d]) ? (lo[d] - query[d]) : FPType(0);
            const FPType aboveHi = (query[d] > hi[d]) ? (query[d] - hi[d]) : FPType(0);
            return belowLo + aboveHi;
        });
    }

    /// `sum_d |q_d - x_d|^p` to a column-major block; see `EuclideanDist::leafReduced`.
    template <daal::internal::CpuType cpu>
    void leafReduced(const FPType * query, const FPType * cols, size_t count, size_t ld, size_t nCols, FPType * out) const
    {
        PRAGMA_OMP_SIMD
        for (size_t j = 0; j < count; j++) out[j] = FPType(0);
        FPType buf[powBufSize];
        for (size_t j0 = 0; j0 < count; j0 += powBufSize)
        {
            const size_t len = (count - j0 < powBufSize) ? count - j0 : powBufSize;
            for (size_t d = 0; d < nCols; d++)
            {
                const FPType qd    = query[d];
                const FPType * col = cols + d * ld + j0;
                PRAGMA_OMP_SIMD
                for (size_t j = 0; j < len; j++)
                {
                    const FPType diff = qd - col[j];
                    buf[j]            = (diff < FPType(0)) ? -diff : diff;
                }
                if (twoP > 0)
                {
                    PRAGMA_OMP_SIMD
                    for (size_t j = 0; j < len; j++)
                    {
                        const FPType t = buf[j];
                        FPType powered = (twoP % 2) ? daal::internal::MathInst<FPType, cpu>::sSqrt(t) : FPType(1);
                        for (int k = 0; k < twoP / 2; k++) powered *= t;
                        out[j0 + j] += powered;
                    }
                }
                else
                {
                    daal::internal::MathInst<FPType, cpu>::vPowx(len, buf, static_cast<FPType>(p), buf);
                    PRAGMA_OMP_SIMD
                    for (size_t j = 0; j < len; j++) out[j0 + j] += buf[j];
                }
            }
        }
    }

    /// Pivot-to-block Minkowski distance.
    ///
    /// Short rows are packed several to a `vPowx` call, and the roots take one call per block.
    ///
    /// @tparam cpu CPU dispatch tag
    ///
    /// @param[in]  pivotPt     Pivot row, length `nCols`
    /// @param[in]  scratchRows Row-major batch, size `count x rowStride`
    /// @param[in]  rowNorms2   Unused
    /// @param[in]  count       Number of rows
    /// @param[in]  nCols       Number of features
    /// @param[in]  rowStride   Row stride of `scratchRows` in elements (`>= nCols`)
    /// @param[out] outDists    Output distances, length `count`
    template <daal::internal::CpuType cpu>
    void blockDist(const FPType * pivotPt, const FPType * scratchRows, const FPType * /*rowNorms2*/, DAAL_INT count, size_t nCols, size_t rowStride,
                   FPType * outDists) const
    {
        if (count <= 0) return;
        const size_t rowsPerBuf = (nCols > 0) ? powBufSize / nCols : 0;
        if (twoP > 0 || rowsPerBuf < 2)
        {
            for (DAAL_INT i = 0; i < count; i++)
            {
                const FPType * row = scratchRows + i * rowStride;
                outDists[i]        = powSum<cpu>(nCols, [&](size_t d) {
                    const FPType diff = pivotPt[d] - row[d];
                    return (diff < FPType(0)) ? -diff : diff;
                });
            }
        }
        else
        {
            FPType buf[powBufSize];
            const size_t nRows = static_cast<size_t>(count);
            for (size_t i0 = 0; i0 < nRows; i0 += rowsPerBuf)
            {
                const size_t nBufRows = (nRows - i0 < rowsPerBuf) ? nRows - i0 : rowsPerBuf;
                for (size_t r = 0; r < nBufRows; r++)
                {
                    const FPType * row = scratchRows + (i0 + r) * rowStride;
                    PRAGMA_OMP_SIMD
                    for (size_t d = 0; d < nCols; d++)
                    {
                        const FPType diff  = pivotPt[d] - row[d];
                        buf[r * nCols + d] = (diff < FPType(0)) ? -diff : diff;
                    }
                }
                daal::internal::MathInst<FPType, cpu>::vPowx(nBufRows * nCols, buf, static_cast<FPType>(p), buf);
                for (size_t r = 0; r < nBufRows; r++)
                {
                    FPType sum = FPType(0);
                    PRAGMA_OMP_SIMD_ARGS(reduction(+ : sum))
                    for (size_t d = 0; d < nCols; d++) sum += buf[r * nCols + d];
                    outDists[i0 + r] = sum;
                }
            }
        }

        if (twoP == 4)
        {
            daal::internal::MathInst<FPType, cpu>::vSqrt(count, outDists, outDists);
        }
        else if (twoP == 6)
        {
            daal::internal::MathInst<FPType, cpu>::vCbrt(count, outDists, outDists);
        }
        else if (twoP == 8)
        {
            daal::internal::MathInst<FPType, cpu>::vSqrt(count, outDists, outDists);
            daal::internal::MathInst<FPType, cpu>::vSqrt(count, outDists, outDists);
        }
        else if (twoP != 2)
        {
            daal::internal::MathInst<FPType, cpu>::vPowx(count, outDists, static_cast<FPType>(invp), outDists);
        }
    }

private:
    /// `sum_d term(d)^p` over `nCols` non-negative terms.
    ///
    /// @tparam cpu  CPU dispatch tag
    /// @tparam Term Callable returning the `d`-th term
    ///
    /// @param[in] nCols Number of terms
    /// @param[in] term  Term generator
    template <daal::internal::CpuType cpu, typename Term>
    FPType powSum(size_t nCols, const Term & term) const
    {
        FPType sum = FPType(0);
        if (twoP > 0)
        {
            for (size_t d = 0; d < nCols; d++)
            {
                const FPType t = term(d);
                FPType powered = (twoP % 2) ? daal::internal::MathInst<FPType, cpu>::sSqrt(t) : FPType(1);
                for (int k = 0; k < twoP / 2; k++) powered *= t;
                sum += powered;
            }
            return sum;
        }
        FPType buf[powBufSize];
        for (size_t d0 = 0; d0 < nCols; d0 += powBufSize)
        {
            const size_t len = (nCols - d0 < powBufSize) ? nCols - d0 : powBufSize;
            PRAGMA_OMP_SIMD
            for (size_t d = 0; d < len; d++) buf[d] = term(d0 + d);
            daal::internal::MathInst<FPType, cpu>::vPowx(len, buf, static_cast<FPType>(p), buf);
            PRAGMA_OMP_SIMD_ARGS(reduction(+ : sum))
            for (size_t d = 0; d < len; d++) sum += buf[d];
        }
        return sum;
    }

    /// `sum^(1/p)`
    ///
    /// @tparam cpu CPU dispatch tag
    ///
    /// @param[in] sum Sum of powered terms
    template <daal::internal::CpuType cpu>
    FPType root(FPType sum) const
    {
        if (twoP == 2) return sum;
        if (twoP == 4) return daal::internal::MathInst<FPType, cpu>::sSqrt(sum);
        if (twoP == 6) return daal::internal::MathInst<FPType, cpu>::sCbrt(sum);
        if (twoP == 8) return daal::internal::MathInst<FPType, cpu>::sSqrt(daal::internal::MathInst<FPType, cpu>::sSqrt(sum));
        return daal::internal::MathInst<FPType, cpu>::sPowx(sum, static_cast<FPType>(invp));
    }
};

/// Chebyshev (L-infinity) distance functor.
///
/// @tparam FPType Floating-point type
template <typename FPType>
struct ChebyshevDist
{
    /// Compute `max_d |a_d - b_d|`.
    ///
    /// @tparam cpu CPU dispatch tag
    ///
    /// @param[in]  a     First row, length `nCols`
    /// @param[in]  b     Second row, length `nCols`
    /// @param[in]  nCols Number of features
    template <daal::internal::CpuType cpu>
    static FPType pointDist(const FPType * a, const FPType * b, size_t nCols)
    {
        FPType mx = FPType(0);
        // `omp simd` reductions need the `?:` form rather than `if`.
        PRAGMA_OMP_SIMD_ARGS(reduction(max : mx))
        for (size_t d = 0; d < nCols; d++)
        {
            const FPType diff = a[d] - b[d];
            const FPType absd = (diff < FPType(0)) ? -diff : diff;
            mx                = (absd > mx) ? absd : mx;
        }
        return mx;
    }

    /// Minimum Chebyshev distance from a query to a bbox `[lo, hi]`.
    ///
    /// @tparam cpu CPU dispatch tag
    ///
    /// @param[in]  query Query point, length `nCols`
    /// @param[in]  lo    Lower bound per dimension, length `nCols`
    /// @param[in]  hi    Upper bound per dimension, length `nCols`
    /// @param[in]  nCols Number of features
    template <daal::internal::CpuType cpu>
    static FPType bboxLowerBound(const FPType * query, const FPType * lo, const FPType * hi, size_t nCols)
    {
        FPType mx = FPType(0);
        // OpenMP: reduction body uses `?:` rather than `if (...) x = ...`.
        PRAGMA_OMP_SIMD_ARGS(reduction(max : mx))
        for (size_t d = 0; d < nCols; d++)
        {
            const FPType belowLo = (query[d] < lo[d]) ? (lo[d] - query[d]) : FPType(0);
            const FPType aboveHi = (query[d] > hi[d]) ? (query[d] - hi[d]) : FPType(0);
            const FPType excess  = belowLo + aboveHi;
            mx                   = (excess > mx) ? excess : mx;
        }
        return mx;
    }

    /// The L-infinity distance is its own reduced form.
    template <daal::internal::CpuType cpu>
    FPType toReduced(FPType dist) const
    {
        return dist;
    }

    /// Distance from its reduced form.
    template <daal::internal::CpuType cpu>
    FPType fromReduced(FPType r) const
    {
        return r;
    }

    /// Same as `bboxLowerBound`: the distance is its own reduced form.
    template <daal::internal::CpuType cpu>
    FPType bboxLowerBoundReduced(const FPType * query, const FPType * lo, const FPType * hi, size_t nCols) const
    {
        return bboxLowerBound<cpu>(query, lo, hi, nCols);
    }

    /// L-infinity distances to a column-major block; see `EuclideanDist::leafReduced`.
    template <daal::internal::CpuType cpu>
    void leafReduced(const FPType * query, const FPType * cols, size_t count, size_t ld, size_t nCols, FPType * out) const
    {
        accumulateColumns(query, cols, count, ld, nCols, out, [](FPType acc, FPType diff) {
            const FPType absd = (diff < FPType(0)) ? -diff : diff;
            return (absd > acc) ? absd : acc;
        });
    }

    /// Pivot-to-block Chebyshev distance.
    ///
    /// Same rationale as ManhattanDist::blockDist -- no BLAS factorization.
    ///
    /// @tparam cpu CPU dispatch tag (unused for this metric)
    ///
    /// @param[in]  pivotPt     Pivot row, length `nCols`
    /// @param[in]  scratchRows Row-major batch, size `count x rowStride`
    /// @param[in]  rowNorms2   Unused
    /// @param[in]  count       Number of rows
    /// @param[in]  nCols       Number of features
    /// @param[in]  rowStride   Row stride of `scratchRows` in elements (`>= nCols`)
    /// @param[out] outDists    Output distances, length `count`
    template <daal::internal::CpuType cpu>
    static void blockDist(const FPType * pivotPt, const FPType * scratchRows, const FPType * /*rowNorms2*/, DAAL_INT count, size_t nCols,
                          size_t rowStride, FPType * outDists)
    {
        for (DAAL_INT i = 0; i < count; i++) outDists[i] = pointDist<cpu>(pivotPt, scratchRows + i * rowStride, nCols);
    }
};

/// Call `func(dist)` with the L_p distance functor of `pairwiseDistance`.
///
/// @tparam FPType Floating-point type
/// @tparam Func   Callable taking one distance functor
///
/// @param[in] pairwiseDistance Distance metric of the fit
/// @param[in] minkowskiDegree  Exponent `p` for the Minkowski distance
/// @param[in] func             Callable to run with the functor
///
/// @return `ErrorMethodNotSupported` for cosine, which is not an L_p distance
template <typename FPType, typename Func>
static services::Status callWithLpDistance(algorithms::internal::PairwiseDistanceType pairwiseDistance, double minkowskiDegree, const Func & func)
{
    using algorithms::internal::PairwiseDistanceType;
    switch (pairwiseDistance)
    {
    case PairwiseDistanceType::euclidean: func(EuclideanDist<FPType> {}); break;
    case PairwiseDistanceType::manhattan: func(ManhattanDist<FPType> {}); break;
    case PairwiseDistanceType::minkowski: func(MinkowskiDist<FPType>(minkowskiDegree)); break;
    case PairwiseDistanceType::chebyshev: func(ChebyshevDist<FPType> {}); break;
    default: return services::Status(services::ErrorMethodNotSupported);
    }
    return services::Status();
}

/// Rows per leaf distance chunk; leaves larger than this are scanned in pieces.
constexpr size_t leafChunk = 64;

/// Relative slack on reduced-distance filters, so round-off never drops a candidate the exact
/// check would take.
template <typename FPType>
static inline FPType reducedSlack()
{
    return FPType(1) + FPType(1024) * daal::services::internal::EpsilonVal<FPType>::get();
}

/// Copy the rows of every tree leaf into `leafCols` in tree order, one leaf as a column-major
/// block starting at `leafCols + pointBegin * nCols`.
///
/// @param[in]  data         Row-major input, `nRows x nCols`
/// @param[in]  nCols        Number of features
/// @param[in]  nodes        Tree nodes with `pointBegin` / `pointEnd`
/// @param[in]  totalNodes   Number of nodes
/// @param[in]  pointIndices Point-index permutation of the tree
/// @param[out] leafCols     Output, `nRows x nCols`
/// @param[in]  isLeaf       Predicate on a node
template <typename FPType, daal::internal::CpuType cpu, typename Node, typename IsLeaf>
static void buildLeafColumns(const FPType * data, size_t nCols, const Node * nodes, DAAL_INT totalNodes, const DAAL_INT * pointIndices,
                             FPType * leafCols, const IsLeaf & isLeaf)
{
    daal::threader_for(static_cast<size_t>(totalNodes), 64, [&](size_t n) {
        const Node & node = nodes[n];
        if (!isLeaf(node)) return;
        const DAAL_INT begin = node.pointBegin;
        const size_t count   = static_cast<size_t>(node.pointEnd - begin);
        FPType * block       = leafCols + static_cast<size_t>(begin) * nCols;
        for (size_t j = 0; j < count; j++)
        {
            const FPType * row = data + static_cast<size_t>(pointIndices[begin + j]) * nCols;
            for (size_t d = 0; d < nCols; d++) block[d * count + j] = row[d];
        }
    });
}

/// Return the `k`-th smallest entry of `values[0, n)` without modifying or copying the input.
///
/// Keeps a max-heap of the `k` smallest values seen, so the scratch is `k` elements.
///
/// @tparam FPType Floating-point type
/// @tparam cpu    CPU dispatch tag
///
/// @param[in]  values  Input values, length `n`, left untouched
/// @param[in]  n       Number of input values
/// @param[in]  k       Rank to select, `1 <= k <= n`
/// @param[out] heapBuf Caller-owned scratch of at least `k` elements; holds the `k` smallest
///                     values in heap order on return
///
/// @return The `k`-th smallest value of `values[0, n)`
template <typename FPType, daal::internal::CpuType cpu>
static FPType kthSmallestBounded(const FPType * values, size_t n, size_t k, FPType * heapBuf)
{
    const auto less = [](FPType a, FPType b) { return a < b; };
    for (size_t i = 0; i < k; i++) heapBuf[i] = values[i];
    daal::algorithms::internal::makeMaxHeap<cpu>(heapBuf, heapBuf + k, less);

    for (size_t i = k; i < n; i++)
    {
        if (values[i] < heapBuf[0])
        {
            heapBuf[0] = values[i];
            daal::algorithms::internal::internalAdjustMaxHeap<cpu>(heapBuf, heapBuf + k, k, size_t(0), less);
        }
    }
    return heapBuf[0];
}

/// Bounded max-heap of the k nearest neighbors seen so far, on top of the k-NN `Heap`.
///
/// Once full, `push()` replaces the top only for a strictly closer neighbor.
///
/// @tparam FPType Floating-point type used for distances
/// @tparam cpu    CPU dispatch tag
template <typename FPType, daal::internal::CpuType cpu>
struct KnnHeap
{
    /// Construct an empty heap with capacity `cap`; check `ok()` before use.
    ///
    /// @param[in] cap Maximum number of neighbors to keep
    KnnHeap(DAAL_INT cap) : capacity_(cap), ok_(heap_.init(cap)) {}

    KnnHeap(const KnnHeap &)             = delete;
    KnnHeap & operator=(const KnnHeap &) = delete;

    /// True iff the allocation succeeded.
    bool ok() const { return ok_; }

    /// Return the current k-th nearest distance, or `+inf` if the heap isn't full.
    FPType maxDist()
    {
        return (heap_.size() == static_cast<size_t>(capacity_)) ? heap_.getMax()->distance : daal::services::internal::MaxVal<FPType>::get();
    }

    /// Insert a candidate `(dist, idx)`.
    ///
    /// @param[in] dist Candidate distance
    /// @param[in] idx  Candidate point index
    void push(FPType dist, DAAL_INT idx) { heap_.replaceMaxIfNeeded({ dist, static_cast<size_t>(idx) }, static_cast<size_t>(capacity_)); }

private:
    DAAL_INT capacity_;
    daal::internal::Heap<daal::internal::GlobalNeighbors<FPType, cpu>, cpu> heap_;
    bool ok_;
};

} // namespace internal
} // namespace hdbscan
} // namespace algorithms
} // namespace daal
