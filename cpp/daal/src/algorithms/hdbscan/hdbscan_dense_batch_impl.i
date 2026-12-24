/* file: hdbscan_dense_batch_impl.i */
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
 * HDBSCAN brute-force implementation:
 *   1. Full pairwise distance matrix
 *   2. Core distances: the minSamples-th smallest entry of each row
 *   3. Boruvka MST under MRD = max(coreI, coreJ, dist) / alpha, as in scikit-learn's brute path
 *   4. Sort the MST and extract clusters (shared with the tree methods)
 *
 * O(N^2) time and memory for the distance matrix.
 */

#include <cstdint>

#include "src/algorithms/hdbscan/hdbscan_kernel.h"
#include "src/algorithms/hdbscan/hdbscan_boruvka_utils.h"
#include "src/algorithms/hdbscan/hdbscan_cluster_utils.h"
#include "src/algorithms/hdbscan/hdbscan_distance_utils.h"
#include "src/algorithms/service_error_handling.h"
#include "src/algorithms/service_kernel_math.h"
#include "src/algorithms/service_threading.h"
#include "src/data_management/service_numeric_table.h"
#include "src/externals/service_memory.h"
#include "src/services/service_arrays.h"
#include "src/services/service_data_utils.h"
#include "src/services/service_defines.h"
#include "src/services/service_profiler.h"
#include "src/threading/threading.h"

namespace daal
{
namespace algorithms
{
namespace hdbscan
{
namespace internal
{

using daal::internal::CpuType;
using daal::internal::ReadRows;
using daal::internal::WriteOnlyRows;
using daal::services::internal::TArray;
using daal::services::internal::TArrayScalable;

/// Recompute from coordinate differences the squared Euclidean distances that the norm expansion
/// `|a|^2 + |b|^2 - 2ab` does not resolve: its rounding error grows with the norms, not the distance.
///
/// @tparam algorithmFPType Floating-point type
/// @tparam cpu             CPU dispatch tag
///
/// @param[in]     data       Row-major input buffer of size `nRows x nCols`
/// @param[in]     nRows      Number of rows
/// @param[in]     nCols      Number of features per row
/// @param[in,out] distMatrix Expanded squared distances, `nRows x nRows`; the recomputed entries
///                           are written on both sides of the diagonal
///
/// @return Status of the scratch allocation
template <typename algorithmFPType, CpuType cpu>
static services::Status recomputeCancelledDistances(const algorithmFPType * data, size_t nRows, size_t nCols, algorithmFPType * distMatrix)
{
    // A squared distance above this share of the two squared norms loses at most log2(16) = 4
    // bits to the cancellation, so only the smaller ones are recomputed.
    const algorithmFPType resolvedShare = algorithmFPType(1) / algorithmFPType(16);

    TArrayScalable<algorithmFPType, cpu> boundsVec(nRows);
    algorithmFPType * bounds = boundsVec.get();
    DAAL_CHECK_MALLOC(bounds);

    // Every row costs the same, so each thread takes one contiguous share of them.
    daal::static_threader_for(
        nRows, [&](size_t i, size_t /*tid*/) { bounds[i] = resolvedShare * rowNormSquared<algorithmFPType, cpu>(data + i * nCols, nCols); });

    // Row i scans the nRows - i - 1 entries to its right, so the rows are handed out one by one.
    daal::threader_for(nRows, 1, [&](size_t i) {
        const algorithmFPType * rowI = data + i * nCols;
        algorithmFPType * distRow    = distMatrix + i * nRows;
        const algorithmFPType boundI = bounds[i];
        for (size_t j = i + 1; j < nRows; j++)
        {
            if (distRow[j] < boundI + bounds[j])
            {
                const algorithmFPType d   = EuclideanDist<algorithmFPType>::template squaredPointDist<cpu>(rowI, data + j * nCols, nCols);
                distRow[j]                = d;
                distMatrix[j * nRows + i] = d;
            }
        }
    });
    return services::Status();
}

template <typename algorithmFPType, Method method, CpuType cpu>
services::Status HDBSCANBatchKernel<algorithmFPType, method, cpu>::compute(
    const NumericTable * ntData, NumericTable * ntAssignments, NumericTable * ntNClusters, NumericTable * ntProbabilities,
    NumericTable * ntSingleLinkageTree, size_t minClusterSize, size_t minSamples, algorithms::internal::PairwiseDistanceType pairwiseDistance,
    double minkowskiDegree, int clusterSelection, bool allowSingleCluster, double clusterSelectionEpsilon, size_t maxClusterSize, double alpha,
    size_t leafSize)
{
    DAAL_PROFILER_TASK(hdbscan.compute_brute_force);
    const size_t nRows = ntData->getNumberOfRows();
    const size_t nCols = ntData->getNumberOfColumns();

    // The brute-force distance matrix uses the norm expansion, which loses data far from the origin.
    TArrayScalable<algorithmFPType, cpu> centeredValues;
    NumericTablePtr centered;
    if (pairwiseDistance == algorithms::internal::PairwiseDistanceType::euclidean && nRows > 0 && nCols > 0)
    {
        const services::Status centeringStatus = algorithms::internal::copyCentered<algorithmFPType, cpu>(*ntData, centeredValues, centered);
        DAAL_CHECK_STATUS_VAR(centeringStatus);
        ntData = centered.get();
    }

    if (nRows < 2 || minClusterSize < 2)
    {
        WriteOnlyRows<int, cpu> assignBlock(ntAssignments, 0, nRows);
        DAAL_CHECK_BLOCK_STATUS(assignBlock);
        int * assignments = assignBlock.get();
        services::internal::service_memset<int, cpu>(assignments, -1, nRows);

        WriteOnlyRows<algorithmFPType, cpu> probBlock;
        algorithmFPType * probabilities = probBlock.set(ntProbabilities, 0, nRows);
        DAAL_CHECK_BLOCK_STATUS(probBlock);
        if (probabilities)
        {
            services::internal::service_memset<algorithmFPType, cpu>(probabilities, algorithmFPType(0), nRows);
        }

        WriteOnlyRows<int, cpu> ncBlock(ntNClusters, 0, 1);
        DAAL_CHECK_BLOCK_STATUS(ncBlock);
        ncBlock.get()[0] = 0;
        return services::Status();
    }

    // Labels are stored as int32, and there are at most nRows / minClusterSize clusters.
    if (nRows / minClusterSize > static_cast<size_t>(INT32_MAX))
    {
        return services::Status(services::ErrorIncorrectSizeOfInputNumericTable);
    }

    const size_t edgeCount = nRows - 1;

    ReadRows<algorithmFPType, cpu> dataBlock(const_cast<NumericTable *>(ntData), 0, nRows);
    DAAL_CHECK_BLOCK_STATUS(dataBlock);
    const algorithmFPType * data = dataBlock.get();
    // The distance step clamps a non-finite value to a finite one, so checkMst cannot see it.
    DAAL_CHECK(!data_management::internal::valuesAreNotFinite(data, nRows * nCols, false), services::ErrorIncorrectInputNumericTable);

    // =========================================================================
    // Step 1: Compute pairwise distance matrix
    // =========================================================================

    DAAL_OVERFLOW_CHECK_BY_MULTIPLICATION(size_t, nRows, nRows);
    TArrayScalable<algorithmFPType, cpu> distMatrixVec(nRows * nRows);
    algorithmFPType * distMatrix = distMatrixVec.get();
    DAAL_CHECK_MALLOC(distMatrix);

    using algorithms::internal::PairwiseDistanceType;
    using algorithms::internal::EuclideanDistances;
    using algorithms::internal::CosineDistances;

    // Euclidean and cosine use the GEMM-based PairwiseDistances; the other metrics use the
    // functors in hdbscan_distance_utils.h.
    if (pairwiseDistance == PairwiseDistanceType::euclidean)
    {
        DAAL_PROFILER_TASK(hdbscan.compute_distance_matrix);
        // MRD, alpha and clusterSelectionEpsilon all need real L2. finalize() clamps the squared
        // values at 0 before the root, which squared=false does not, so round-off cannot give NaN.
        EuclideanDistances<algorithmFPType, cpu> dist(*ntData, *ntData, /*squared=*/true);
        DAAL_CHECK_STATUS_VAR(dist.init());
        DAAL_CHECK_STATUS_VAR(dist.computeFull(distMatrix));
        const services::Status recomputeStatus = recomputeCancelledDistances<algorithmFPType, cpu>(data, nRows, nCols, distMatrix);
        DAAL_CHECK_STATUS_VAR(recomputeStatus);
        DAAL_CHECK_STATUS_VAR(dist.finalize(nRows * nRows, distMatrix));
        for (size_t i = 0; i < nRows; i++) distMatrix[i * nRows + i] = algorithmFPType(0);
    }
    else if (pairwiseDistance == PairwiseDistanceType::cosine)
    {
        DAAL_PROFILER_TASK(hdbscan.compute_distance_matrix);
        CosineDistances<algorithmFPType, cpu> dist(*ntData, *ntData);
        DAAL_CHECK_STATUS_VAR(dist.init());
        DAAL_CHECK_STATUS_VAR(dist.computeFull(distMatrix));
        // A zero-norm row makes 1 - dot/(aa*bb) divide by zero. scikit-learn
        // normalizes it to the zero vector instead, which puts it at distance 1
        // from every other row; round-off can also move the diagonal off zero.
        for (size_t i = 0; i < nRows; i++)
        {
            const algorithmFPType * row = data + i * nCols;
            bool isZero                 = true;
            for (size_t d = 0; d < nCols && isZero; d++) isZero = (row[d] == algorithmFPType(0));
            if (isZero)
            {
                for (size_t j = 0; j < nRows; j++)
                {
                    distMatrix[i * nRows + j] = algorithmFPType(1);
                    distMatrix[j * nRows + i] = algorithmFPType(1);
                }
            }
        }
        for (size_t i = 0; i < nRows; i++) distMatrix[i * nRows + i] = algorithmFPType(0);
    }
    else if (pairwiseDistance == PairwiseDistanceType::manhattan)
    {
        DAAL_PROFILER_TASK(hdbscan.compute_distance_matrix);
        ManhattanDist<algorithmFPType> mh;
        fillFullDistMatrix<algorithmFPType, cpu>(data, nRows, nCols, mh, distMatrix);
    }
    else if (pairwiseDistance == PairwiseDistanceType::chebyshev)
    {
        DAAL_PROFILER_TASK(hdbscan.compute_distance_matrix);
        ChebyshevDist<algorithmFPType> ch;
        fillFullDistMatrix<algorithmFPType, cpu>(data, nRows, nCols, ch, distMatrix);
    }
    else if (pairwiseDistance == PairwiseDistanceType::minkowski)
    {
        DAAL_PROFILER_TASK(hdbscan.compute_distance_matrix);
        MinkowskiDist<algorithmFPType> mk(minkowskiDegree);
        fillFullDistMatrix<algorithmFPType, cpu>(data, nRows, nCols, mk, distMatrix);
    }
    else
    {
        return services::Status(services::ErrorMethodNotSupported);
    }

    // =========================================================================
    // Step 2: Core distances, from the unscaled distances (alpha is applied in step 3)
    // =========================================================================

    TArray<algorithmFPType, cpu> coreDistsVec(nRows);
    algorithmFPType * coreDistances = coreDistsVec.get();
    DAAL_CHECK_MALLOC(coreDistances);

    // The core distance is the distance to the minSamples-th nearest neighbor, counting the point
    // itself, i.e. the minSamples-th smallest entry of its row.
    const size_t target = (minSamples > 0) ? minSamples - 1 : 0;
    const size_t t      = (target >= nRows) ? nRows - 1 : target;

    {
        DAAL_PROFILER_TASK(hdbscan.compute_core_distances);
        const size_t heapSize = t + 1;
        daal::TlsMem<algorithmFPType, cpu> tlsHeap(heapSize);
        SafeStatus safeStat;

        daal::threader_for(nRows, 1, [&](size_t i) {
            algorithmFPType * heapBuf = tlsHeap.local();
            DAAL_CHECK_MALLOC_THR(heapBuf);

            coreDistances[i] = kthSmallestBounded<algorithmFPType, cpu>(distMatrix + i * nRows, nRows, heapSize, heapBuf);
        });

        DAAL_CHECK_SAFE_STATUS();
    }

    // =========================================================================
    // Step 3: Boruvka MST under mutual reachability distance
    // =========================================================================

    TArray<DAAL_INT, cpu> mstFromVec(edgeCount);
    TArray<DAAL_INT, cpu> mstToVec(edgeCount);
    TArray<algorithmFPType, cpu> mstWeightsVec(edgeCount);
    DAAL_INT * mstFrom           = mstFromVec.get();
    DAAL_INT * mstTo             = mstToVec.get();
    algorithmFPType * mstWeights = mstWeightsVec.get();
    DAAL_CHECK_MALLOC(mstFrom);
    DAAL_CHECK_MALLOC(mstTo);
    DAAL_CHECK_MALLOC(mstWeights);

    {
        DAAL_PROFILER_TASK(hdbscan.build_mst);
        TArray<DAAL_INT, cpu> ufParentVec(nRows);
        TArray<DAAL_INT, cpu> ufRankVec(nRows);
        TArray<DAAL_INT, cpu> componentOfVec(nRows);
        DAAL_INT * ufParent    = ufParentVec.get();
        DAAL_INT * ufRank      = ufRankVec.get();
        DAAL_INT * componentOf = componentOfVec.get();
        DAAL_CHECK_MALLOC(ufParent);
        DAAL_CHECK_MALLOC(ufRank);
        DAAL_CHECK_MALLOC(componentOf);

        TArray<algorithmFPType, cpu> pointBestMrdVec(nRows);
        TArray<DAAL_INT, cpu> pointBestIdxVec(nRows);
        algorithmFPType * pointBestMrd = pointBestMrdVec.get();
        DAAL_INT * pointBestIdx        = pointBestIdxVec.get();
        DAAL_CHECK_MALLOC(pointBestMrd);
        DAAL_CHECK_MALLOC(pointBestIdx);

        TArray<algorithmFPType, cpu> compBestMrdVec(nRows);
        TArray<DAAL_INT, cpu> compBestFromVec(nRows);
        TArray<DAAL_INT, cpu> compBestToVec(nRows);
        algorithmFPType * compBestMrd = compBestMrdVec.get();
        DAAL_INT * compBestFrom       = compBestFromVec.get();
        DAAL_INT * compBestTo         = compBestToVec.get();
        DAAL_CHECK_MALLOC(compBestMrd);
        DAAL_CHECK_MALLOC(compBestFrom);
        DAAL_CHECK_MALLOC(compBestTo);

        PRAGMA_OMP_SIMD
        for (DAAL_INT i = 0; i < nRows; i++)
        {
            ufParent[i]     = i;
            componentOf[i]  = i;
            pointBestIdx[i] = -1;
        }
        services::internal::service_memset_seq<DAAL_INT, cpu>(ufRank, 0, nRows);

        UnionFind uf { ufParent, ufRank };

        size_t edgesAdded    = 0;
        size_t numComponents = nRows;

        // As in scikit-learn's brute path, MRD(a, b) = max(core(a), core(b), dist(a, b)) / alpha;
        // the tree methods scale only the dist term.
        const algorithmFPType invAlpha = static_cast<algorithmFPType>(1.0 / alpha);
        const algorithmFPType inf      = daal::services::internal::MaxVal<algorithmFPType>::get();
        if (alpha != 1.0)
        {
            PRAGMA_OMP_SIMD
            for (size_t i = 0; i < nRows; i++) coreDistances[i] *= invAlpha;
        }

        while (numComponents > 1)
        {
            // Nearest neighbor of each point outside its component, under MRD.
            daal::threader_for(nRows, 1, [&](size_t i) {
                const DAAL_INT myComp = componentOf[i];
                // The outside of a component only shrinks, so a best point still outside it stays the first nearest one.
                if (pointBestIdx[i] >= 0 && componentOf[pointBestIdx[i]] != myComp) return;
                const algorithmFPType * mrdRow = distMatrix + i * nRows;
                const algorithmFPType coreI    = coreDistances[i];
                algorithmFPType bestMrd        = inf;
                DAAL_INT bestIdx               = -1;

                for (size_t j = 0; j < nRows; j++)
                {
                    if (componentOf[j] == myComp) continue;
                    algorithmFPType mrd = mrdRow[j] * invAlpha;
                    mrd                 = (coreI > mrd) ? coreI : mrd;
                    mrd                 = (coreDistances[j] > mrd) ? coreDistances[j] : mrd;
                    if (mrd < bestMrd)
                    {
                        bestMrd = mrd;
                        bestIdx = static_cast<DAAL_INT>(j);
                    }
                }
                pointBestMrd[i] = bestMrd;
                pointBestIdx[i] = bestIdx;
            });

            reduceComponentBestEdges<algorithmFPType>(nRows, componentOf, pointBestMrd, pointBestIdx, compBestMrd, compBestFrom, compBestTo);

            const size_t addedThisRound = mergeComponentsEmitEdges<algorithmFPType>(nRows, compBestMrd, compBestFrom, compBestTo, uf, mstFrom, mstTo,
                                                                                    mstWeights, edgesAdded, numComponents);

            if (addedThisRound == 0) break;

            refreshComponentIds<cpu>(nRows, uf, componentOf);
        }

        services::Status mstStatus = checkMst(edgesAdded, edgeCount, mstWeights);
        DAAL_CHECK_STATUS_VAR(mstStatus);
    }

    // =========================================================================
    // Steps 4-5: Sort MST + Extract clusters
    // =========================================================================

    WriteOnlyRows<int, cpu> assignBlock(ntAssignments, 0, nRows);
    DAAL_CHECK_BLOCK_STATUS(assignBlock);
    int * assignments = assignBlock.get();

    WriteOnlyRows<algorithmFPType, cpu> probBlock;
    algorithmFPType * probabilities = probBlock.set(ntProbabilities, 0, nRows);
    DAAL_CHECK_BLOCK_STATUS(probBlock);

    WriteOnlyRows<algorithmFPType, cpu> sltBlock;
    algorithmFPType * singleLinkageTree = sltBlock.set(ntSingleLinkageTree, 0, edgeCount);
    DAAL_CHECK_BLOCK_STATUS(sltBlock);

    int labelCounter               = 0;
    services::Status extractStatus = sortMstAndExtractClusters<algorithmFPType, cpu>(
        mstFrom, mstTo, mstWeights, nRows, minClusterSize, assignments, labelCounter, clusterSelection, allowSingleCluster, clusterSelectionEpsilon,
        maxClusterSize, probabilities, singleLinkageTree);
    DAAL_CHECK_STATUS_VAR(extractStatus);

    WriteOnlyRows<int, cpu> ncBlock(ntNClusters, 0, 1);
    DAAL_CHECK_BLOCK_STATUS(ncBlock);
    ncBlock.get()[0] = labelCounter;

    return services::Status();
}

} // namespace internal
} // namespace hdbscan
} // namespace algorithms
} // namespace daal
