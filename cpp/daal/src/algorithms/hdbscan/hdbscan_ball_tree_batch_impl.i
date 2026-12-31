/* file: hdbscan_ball_tree_batch_impl.i */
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
 * HDBSCAN implementation using a ball tree with Boruvka's Minimum Spanning
 * Tree (MST) algorithm. Follows McInnes & Healy, "Accelerated Hierarchical
 * Density Based Clustering", https://arxiv.org/abs/1705.07321.
 *
 *   1. Build a ball tree
 *   2. Core distances from k-NN queries on the tree
 *   3. Boruvka MST under MRD with tree-pruned nearest-other-component queries
 *   4. Sort the MST and extract clusters (shared with brute force)
 *
 * The distance lower bound from a point q to a ball (center c, radius r) is max(0, dist(q, c) - r).
 */

#include <cstdint>

#include "src/algorithms/hdbscan/hdbscan_kernel.h"
#include "src/algorithms/hdbscan/hdbscan_boruvka_utils.h"
#include "src/algorithms/hdbscan/hdbscan_cluster_utils.h"
#include "src/algorithms/hdbscan/hdbscan_distance_utils.h"
#include "src/algorithms/hdbscan/hdbscan_tree_build.h"
#include "src/algorithms/service_error_handling.h"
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

/// k-nearest-neighbor query on the ball tree, pruned by hypersphere bounds.
///
/// A child is skipped when its lower bound is not below the current k-th distance.
///
/// @tparam algorithmFPType Floating-point type
/// @tparam cpu             CPU dispatch tag
/// @tparam DistFunc        Metric functor exposing `pointDist`
///
/// @param[in]     data         Row-major input buffer
/// @param[in]     nCols        Number of features
/// @param[in]     nodes        Ball-tree nodes
/// @param[in]     pointIndices Point-index permutation owned by the tree
/// @param[in]     queryPoint   Query row, length `nCols`
/// @param[in]     nodeIdx      Subtree root to visit (caller passes 0)
/// @param[in,out] heap         Bounded max-heap of best-k candidates seen so far
/// @param[in]     distFunc     Metric functor instance
template <typename algorithmFPType, CpuType cpu, typename DistFunc>
static void knnQueryBallTree(const algorithmFPType * data, size_t nCols, const BallNode<algorithmFPType> * nodes, const DAAL_INT * pointIndices,
                             const algorithmFPType * queryPoint, DAAL_INT nodeIdx, KnnHeap<algorithmFPType, cpu> & heap, const DistFunc & distFunc)
{
    const BallNode<algorithmFPType> & node = nodes[nodeIdx];

    // Prune: if the closest point in the ball is farther than current k-th NN
    const algorithmFPType distToCenter = distFunc.template pointDist<cpu>(queryPoint, data + node.centerIdx * nCols, nCols);
    const algorithmFPType lowerBound   = (distToCenter > node.radius) ? (distToCenter - node.radius) : algorithmFPType(0);
    if (lowerBound >= heap.maxDist()) return;

    if (node.left < 0)
    {
        for (DAAL_INT i = node.pointBegin; i < node.pointEnd; i++)
        {
            const DAAL_INT pi          = pointIndices[i];
            const algorithmFPType dist = distFunc.template pointDist<cpu>(queryPoint, data + pi * nCols, nCols);
            heap.push(dist, pi);
        }
        return;
    }

    // Visit nearer child first
    const algorithmFPType dLeft  = distFunc.template pointDist<cpu>(queryPoint, data + nodes[node.left].centerIdx * nCols, nCols);
    const algorithmFPType dRight = distFunc.template pointDist<cpu>(queryPoint, data + nodes[node.right].centerIdx * nCols, nCols);

    if (dLeft <= dRight)
    {
        knnQueryBallTree<algorithmFPType, cpu>(data, nCols, nodes, pointIndices, queryPoint, node.left, heap, distFunc);
        knnQueryBallTree<algorithmFPType, cpu>(data, nCols, nodes, pointIndices, queryPoint, node.right, heap, distFunc);
    }
    else
    {
        knnQueryBallTree<algorithmFPType, cpu>(data, nCols, nodes, pointIndices, queryPoint, node.right, heap, distFunc);
        knnQueryBallTree<algorithmFPType, cpu>(data, nCols, nodes, pointIndices, queryPoint, node.left, heap, distFunc);
    }
}

/// Compute the per-node minimum core distance bottom-up.
///
/// A lower bound for the MRD queries: `MRD(q, p) >= max(c_q, minCoreDistNode[S], dist(q, S))`.
///
/// @tparam algorithmFPType Floating-point type
/// @tparam cpu             CPU dispatch tag
///
/// @param[in]  nodes           Ball-tree nodes
/// @param[in]  pointIndices    Point-index permutation
/// @param[in]  coreDistances   Per-point core distances, length `nRows`
/// @param[out] minCoreDistNode Per-node min core distance, length `totalTreeNodes`
/// @param[in]  nodeIdx         Subtree root (caller passes 0)
///
/// @return Min core distance found in this subtree
template <typename algorithmFPType, CpuType cpu>
static algorithmFPType computeMinCoreDistsBallTree(const BallNode<algorithmFPType> * nodes, const DAAL_INT * pointIndices,
                                                   const algorithmFPType * coreDistances, algorithmFPType * minCoreDistNode, DAAL_INT nodeIdx)
{
    const BallNode<algorithmFPType> & node = nodes[nodeIdx];
    if (node.left < 0)
    {
        algorithmFPType minCD = daal::services::internal::MaxVal<algorithmFPType>::get();
        PRAGMA_OMP_SIMD_ARGS(reduction(min : minCD))
        for (DAAL_INT i = node.pointBegin; i < node.pointEnd; i++)
        {
            const algorithmFPType cd = coreDistances[pointIndices[i]];
            minCD                    = (cd < minCD) ? cd : minCD;
        }
        minCoreDistNode[nodeIdx] = minCD;
        return minCD;
    }

    const algorithmFPType leftMin = computeMinCoreDistsBallTree<algorithmFPType, cpu>(nodes, pointIndices, coreDistances, minCoreDistNode, node.left);
    const algorithmFPType rightMin =
        computeMinCoreDistsBallTree<algorithmFPType, cpu>(nodes, pointIndices, coreDistances, minCoreDistNode, node.right);
    minCoreDistNode[nodeIdx] = (leftMin < rightMin) ? leftMin : rightMin;
    return minCoreDistNode[nodeIdx];
}

/// Refresh per-node component tags after a Boruvka merge round.
///
/// A node gets its points' common component, or -1 if mixed.
///
/// @tparam algorithmFPType Floating-point type
/// @tparam cpu             CPU dispatch tag
///
/// @param[in,out] nodes        Ball-tree nodes (component ids written in place)
/// @param[in]     pointIndices Point-index permutation
/// @param[in]     componentOf  Per-point component id, length `nRows`
/// @param[in]     nodeIdx      Subtree root (caller passes 0)
///
/// @return Shared component id of this subtree, or -1 if mixed
template <typename algorithmFPType, CpuType cpu>
static DAAL_INT updateNodeComponentsBallTree(BallNode<algorithmFPType> * nodes, const DAAL_INT * pointIndices, const DAAL_INT * componentOf,
                                             DAAL_INT nodeIdx)
{
    BallNode<algorithmFPType> & node = nodes[nodeIdx];
    if (node.left < 0)
    {
        const DAAL_INT firstComp = componentOf[pointIndices[node.pointBegin]];
        for (DAAL_INT i = node.pointBegin + 1; i < node.pointEnd; i++)
        {
            if (componentOf[pointIndices[i]] != firstComp)
            {
                node.componentId = -1;
                return -1;
            }
        }
        node.componentId = firstComp;
        return firstComp;
    }
    const DAAL_INT leftComp  = updateNodeComponentsBallTree<algorithmFPType, cpu>(nodes, pointIndices, componentOf, node.left);
    const DAAL_INT rightComp = updateNodeComponentsBallTree<algorithmFPType, cpu>(nodes, pointIndices, componentOf, node.right);
    if (leftComp >= 0 && leftComp == rightComp)
    {
        node.componentId = leftComp;
        return leftComp;
    }
    node.componentId = -1;
    return -1;
}

/// Find the query's nearest point in a different component under MRD on the ball tree.
///
/// Skips subtrees whose points all share the query's component, and subtrees whose MRD lower
/// bound is not below the best so far. Alpha scales only the distance term.
///
/// @tparam algorithmFPType Floating-point type
/// @tparam cpu             CPU dispatch tag
/// @tparam DistFunc        Metric functor exposing `pointDist`
///
/// @param[in]     data            Row-major input buffer
/// @param[in]     nCols           Number of features
/// @param[in]     nodes           Ball-tree nodes
/// @param[in]     pointIndices    Point-index permutation
/// @param[in]     coreDistances   Per-point core distances, length `nRows`
/// @param[in]     minCoreDistNode Per-node minimum core distance
/// @param[in]     componentOf     Per-point component id
/// @param[in]     queryPoint      Query row, length `nCols`
/// @param[in]     queryIdx        Query point index (used by callers for self-skip)
/// @param[in]     queryCoreD      Query's core distance
/// @param[in]     queryComponent  Query's current component id
/// @param[in]     nodeIdx         Subtree root (caller passes 0)
/// @param[in,out] bestMrd         Best MRD found so far (caller seeds with `+inf`)
/// @param[in,out] bestIdx         Index of the best different-component candidate so far
/// @param[in]     distFunc        Metric functor instance (unscaled metric)
/// @param[in]     invAlpha        `1.0 / alpha`, applied only to dist(q,p) inside MRD
template <typename algorithmFPType, CpuType cpu, typename DistFunc>
static void nearestMrdBoruvkaQueryBallTree(const algorithmFPType * data, size_t nCols, const BallNode<algorithmFPType> * nodes,
                                           const DAAL_INT * pointIndices, const algorithmFPType * coreDistances,
                                           const algorithmFPType * minCoreDistNode, const DAAL_INT * componentOf, const algorithmFPType * queryPoint,
                                           DAAL_INT queryIdx, algorithmFPType queryCoreD, DAAL_INT queryComponent, DAAL_INT nodeIdx,
                                           algorithmFPType & bestMrd, DAAL_INT & bestIdx, const DistFunc & distFunc, algorithmFPType invAlpha)
{
    const BallNode<algorithmFPType> & node = nodes[nodeIdx];

    if (node.componentId == queryComponent) return;

    // Ball-tree MRD lower bound: max(dist_to_center - radius, 0) * invAlpha then max with cores
    const algorithmFPType distToCenter = distFunc.template pointDist<cpu>(queryPoint, data + node.centerIdx * nCols, nCols);
    const algorithmFPType bboxMin      = (distToCenter > node.radius) ? (distToCenter - node.radius) : algorithmFPType(0);
    algorithmFPType mrdLB              = bboxMin * invAlpha;
    if (queryCoreD > mrdLB) mrdLB = queryCoreD;
    if (minCoreDistNode[nodeIdx] > mrdLB) mrdLB = minCoreDistNode[nodeIdx];
    if (mrdLB >= bestMrd) return;

    if (node.left < 0)
    {
        for (DAAL_INT i = node.pointBegin; i < node.pointEnd; i++)
        {
            const DAAL_INT pi = pointIndices[i];
            if (componentOf[pi] == queryComponent) continue;

            const algorithmFPType dist = distFunc.template pointDist<cpu>(queryPoint, data + pi * nCols, nCols);
            algorithmFPType mrd        = dist * invAlpha;
            if (queryCoreD > mrd) mrd = queryCoreD;
            if (coreDistances[pi] > mrd) mrd = coreDistances[pi];

            if (mrd < bestMrd)
            {
                bestMrd = mrd;
                bestIdx = pi;
            }
        }
        return;
    }

    // Visit nearer child first
    const algorithmFPType dLeft  = distFunc.template pointDist<cpu>(queryPoint, data + nodes[node.left].centerIdx * nCols, nCols);
    const algorithmFPType dRight = distFunc.template pointDist<cpu>(queryPoint, data + nodes[node.right].centerIdx * nCols, nCols);

    const DAAL_INT nearChild = (dLeft <= dRight) ? node.left : node.right;
    const DAAL_INT farChild  = (dLeft <= dRight) ? node.right : node.left;

    nearestMrdBoruvkaQueryBallTree<algorithmFPType, cpu>(data, nCols, nodes, pointIndices, coreDistances, minCoreDistNode, componentOf, queryPoint,
                                                         queryIdx, queryCoreD, queryComponent, nearChild, bestMrd, bestIdx, distFunc, invAlpha);
    nearestMrdBoruvkaQueryBallTree<algorithmFPType, cpu>(data, nCols, nodes, pointIndices, coreDistances, minCoreDistNode, componentOf, queryPoint,
                                                         queryIdx, queryCoreD, queryComponent, farChild, bestMrd, bestIdx, distFunc, invAlpha);
}

/// Compute core distances and the MST under MRD on a ball tree.
///
/// Core distances from k-NN queries, then Boruvka rounds until one component remains.
///
/// @tparam algorithmFPType Floating-point type
/// @tparam cpu             CPU dispatch tag
/// @tparam DistFunc        Metric functor
///
/// @param[in]     data           Row-major input buffer of size `nRows x nCols`
/// @param[in]     nRows          Number of points
/// @param[in]     nCols          Number of features
/// @param[in]     minSamples     k for core-distance k-NN queries
/// @param[in,out] nodes          Ball-tree nodes (component tags refreshed each round)
/// @param[in]     pointIndices   Point-index permutation produced by buildBallTree
/// @param[in]     totalTreeNodes Number of ball-tree nodes
/// @param[out]    coreDistances  Per-point core distances, length `nRows`
/// @param[out]    mstFrom        Source endpoint per MST edge, length `nRows - 1`
/// @param[out]    mstTo          Target endpoint per MST edge, length `nRows - 1`
/// @param[out]    mstWeights     Edge weights (MRD), length `nRows - 1`
/// @param[in]     distFunc       Metric functor instance (unscaled metric)
/// @param[in]     alpha          Robust single-linkage scaling factor; applied
///                               only to dist(q,p) inside MRD
/// @param[out]    edgesAdded      Number of MST edges emitted; fewer than `nRows - 1` only on
///                                non-finite input
///
/// @return `ErrorMemoryAllocationFailed` if a scratch allocation fails
template <typename algorithmFPType, CpuType cpu, typename DistFunc>
static services::Status computeCoreDistAndMstBallTree(const algorithmFPType * data, size_t nRows, size_t nCols, size_t minSamples,
                                                      BallNode<algorithmFPType> * nodes, DAAL_INT * pointIndices, DAAL_INT totalTreeNodes,
                                                      algorithmFPType * coreDistances, DAAL_INT * mstFrom, DAAL_INT * mstTo,
                                                      algorithmFPType * mstWeights, const DistFunc & distFunc, double alpha, size_t & edgesAdded)
{
    const algorithmFPType invAlpha = static_cast<algorithmFPType>(1.0 / alpha);
    // The core distance is the distance to the minSamples-th nearest neighbor counting the point
    // itself, i.e. the heap top of a size-minSamples query that includes the point.
    const DAAL_INT k = static_cast<DAAL_INT>(minSamples);
    edgesAdded       = 0;
    SafeStatus safeStat;

    // Step 2: Core distances via k-NN on ball tree
    {
        DAAL_PROFILER_TASK(hdbscan.compute_core_distances);
        daal::threader_for(nRows, 1, [&](size_t i) {
            KnnHeap<algorithmFPType, cpu> heap(k);
            DAAL_CHECK_MALLOC_THR(heap.ok());

            knnQueryBallTree<algorithmFPType, cpu>(data, nCols, nodes, pointIndices, data + i * nCols, 0, heap, distFunc);

            coreDistances[i] = heap.maxDist();
        });
        DAAL_CHECK_SAFE_STATUS();
    }
    DAAL_PROFILER_TASK(hdbscan.build_mst);

    if (nCols >= primMinCols)
    {
        return primMst<algorithmFPType, cpu>(data, nRows, nCols, coreDistances, distFunc, invAlpha, mstFrom, mstTo, mstWeights, edgesAdded);
    }

    // Per-node minimum core distances
    TArrayScalable<algorithmFPType, cpu> minCoreDistNodeVec(totalTreeNodes);
    algorithmFPType * minCoreDistNode = minCoreDistNodeVec.get();
    DAAL_CHECK_MALLOC(minCoreDistNode);
    computeMinCoreDistsBallTree<algorithmFPType, cpu>(nodes, pointIndices, coreDistances, minCoreDistNode, 0);

    // Step 3: Boruvka MST
    TArray<DAAL_INT, cpu> ufParentVec(nRows);
    TArray<DAAL_INT, cpu> ufRankVec(nRows);
    TArray<DAAL_INT, cpu> componentOfVec(nRows);
    DAAL_INT * ufParent    = ufParentVec.get();
    DAAL_INT * ufRank      = ufRankVec.get();
    DAAL_INT * componentOf = componentOfVec.get();
    DAAL_CHECK_MALLOC(ufParent && ufRank && componentOf);

    TArrayScalable<algorithmFPType, cpu> pointBestMrdVec(nRows);
    TArray<DAAL_INT, cpu> pointBestIdxVec(nRows);
    algorithmFPType * pointBestMrd = pointBestMrdVec.get();
    DAAL_INT * pointBestIdx        = pointBestIdxVec.get();
    DAAL_CHECK_MALLOC(pointBestMrd && pointBestIdx);

    TArrayScalable<algorithmFPType, cpu> compBestMrdVec(nRows);
    TArray<DAAL_INT, cpu> compBestFromVec(nRows);
    TArray<DAAL_INT, cpu> compBestToVec(nRows);
    algorithmFPType * compBestMrd = compBestMrdVec.get();
    DAAL_INT * compBestFrom       = compBestFromVec.get();
    DAAL_INT * compBestTo         = compBestToVec.get();
    DAAL_CHECK_MALLOC(compBestMrd && compBestFrom && compBestTo);

    PRAGMA_OMP_SIMD
    for (DAAL_INT i = 0; i < nRows; i++)
    {
        ufParent[i]     = i;
        componentOf[i]  = i;
        pointBestIdx[i] = -1;
    }
    services::internal::service_memset_seq<DAAL_INT, cpu>(ufRank, 0, nRows);

    UnionFind uf { ufParent, ufRank };

    updateNodeComponentsBallTree<algorithmFPType, cpu>(nodes, pointIndices, componentOf, 0);

    size_t numComponents = nRows;

    // Nearest neighbor of each point outside its component, under MRD.
    while (numComponents > 1)
    {
        daal::threader_for(nRows, 1, [&](size_t i) {
            const DAAL_INT comp = componentOf[i];
            // The outside of a component only shrinks, so a best point still outside it stays the one the query finds.
            if (pointBestIdx[i] >= 0 && componentOf[pointBestIdx[i]] != comp) return;
            const algorithmFPType * queryPt  = data + i * nCols;
            const algorithmFPType queryCoreD = coreDistances[i];
            algorithmFPType bestMrd          = daal::services::internal::MaxVal<algorithmFPType>::get();
            DAAL_INT bestIdx                 = -1;

            nearestMrdBoruvkaQueryBallTree<algorithmFPType, cpu>(data, nCols, nodes, pointIndices, coreDistances, minCoreDistNode, componentOf,
                                                                 queryPt, static_cast<DAAL_INT>(i), queryCoreD, comp, 0, bestMrd, bestIdx, distFunc,
                                                                 invAlpha);

            pointBestMrd[i] = bestMrd;
            pointBestIdx[i] = bestIdx;
        });

        reduceComponentBestEdges<algorithmFPType>(nRows, componentOf, pointBestMrd, pointBestIdx, compBestMrd, compBestFrom, compBestTo);

        const size_t addedThisRound = mergeComponentsEmitEdges<algorithmFPType>(nRows, compBestMrd, compBestFrom, compBestTo, uf, mstFrom, mstTo,
                                                                                mstWeights, edgesAdded, numComponents);

        if (addedThisRound == 0) break;

        refreshComponentIds<cpu>(nRows, uf, componentOf);

        updateNodeComponentsBallTree<algorithmFPType, cpu>(nodes, pointIndices, componentOf, 0);
    }
    return services::Status();
}

/// Build the ball tree then compute core distances + Boruvka MST under MRD.
///
/// Alpha scales only dist(q, p) inside MRD.
///
/// @tparam algorithmFPType Floating-point type
/// @tparam cpu             CPU dispatch tag
/// @tparam DistFunc        Metric functor
///
/// @param[in]     data          Row-major input buffer of size `nRows x nCols`
/// @param[in]     nRows         Number of points
/// @param[in]     nCols         Number of features
/// @param[in]     minSamples    k for core-distance k-NN queries
/// @param[in]     maxLeafSize   Leaf cutoff passed to buildBallTree
/// @param[out]    nodes         Ball-tree node storage (caller pre-allocates)
/// @param[in,out] pointIndices  Point-index permutation, seeded `[0, nRows)` by caller
/// @param[out]    coreDistances Per-point core distances, length `nRows`
/// @param[out]    mstFrom       Source endpoint per MST edge, length `nRows - 1`
/// @param[out]    mstTo         Target endpoint per MST edge, length `nRows - 1`
/// @param[out]    mstWeights    Edge weights (MRD), length `nRows - 1`
/// @param[in]     distFunc      Metric functor instance (unscaled metric)
/// @param[in]     alpha         Robust single-linkage scaling factor; applied
///                              only to dist(q,p) inside MRD
/// @param[out]    edgesAdded    Number of MST edges emitted, see computeCoreDistAndMstBallTree
///
/// @return Status of computeCoreDistAndMstBallTree
template <typename algorithmFPType, CpuType cpu, typename DistFunc>
static services::Status runBallTreeCoreDistAndMst(const algorithmFPType * data, size_t nRows, size_t nCols, size_t minSamples, DAAL_INT maxLeafSize,
                                                  BallNode<algorithmFPType> * nodes, DAAL_INT * pointIndices, algorithmFPType * coreDistances,
                                                  DAAL_INT * mstFrom, DAAL_INT * mstTo, algorithmFPType * mstWeights, const DistFunc & distFunc,
                                                  double alpha, size_t & edgesAdded)
{
    DAAL_INT nextNode = 0;
    {
        DAAL_PROFILER_TASK(hdbscan.build_ball_tree);
        const services::Status built =
            buildBallTree<algorithmFPType, cpu>(data, pointIndices, 0, static_cast<DAAL_INT>(nRows), nCols, nodes, nextNode, maxLeafSize, distFunc);
        if (!built) return built;
    }
    const DAAL_INT totalTreeNodes = nextNode;
    return computeCoreDistAndMstBallTree<algorithmFPType, cpu>(data, nRows, nCols, minSamples, nodes, pointIndices, totalTreeNodes, coreDistances,
                                                               mstFrom, mstTo, mstWeights, distFunc, alpha, edgesAdded);
}

/// Compute HDBSCAN clustering using the ball-tree based batch implementation.
///
/// @tparam algorithmFPType Floating-point type used for distances and lambdas
/// @tparam method          DAAL Method tag (`ballTree`)
/// @tparam cpu             CPU dispatch tag
///
/// @param[in]  ntData                  Input numeric table of size `N x P`
/// @param[out] ntAssignments           Output `N x 1` table; `-1` is noise, non-negative
///                                     values are cluster ids in `[0, C)`
/// @param[out] ntNClusters             Output `1 x 1` table holding the cluster count `C`
/// @param[out] ntProbabilities         Optional output `N x 1` table holding the membership strength of
///                                     each point in `[0, 1]`; `nullptr` skips the computation
/// @param[out] ntSingleLinkageTree     Optional output `(N - 1) x 4` table holding the single-linkage
///                                     dendrogram, `[left, right, distance, size]` per merge;
///                                     `nullptr` skips it
/// @param[in]  minClusterSize          Minimum cluster size threshold (mcs)
/// @param[in]  minSamples              Number of neighbors used for core distances (k)
/// @param[in]  pairwiseDistance        Distance metric tag
/// @param[in]  minkowskiDegree         Minkowski exponent (used only when metric is minkowski)
/// @param[in]  clusterSelection        0 = Excess of Mass, 1 = leaf
/// @param[in]  allowSingleCluster      If false, reject root-only EOM outcomes
/// @param[in]  clusterSelectionEpsilon Distance threshold for the cluster-epsilon merge pass
/// @param[in]  maxClusterSize          Maximum allowed cluster size; 0 disables the cap
/// @param[in]  alpha                   Robust single-linkage scaling factor
/// @param[in]  leafSize                Maximum points per ball-tree leaf
///
/// @return Status code
template <typename algorithmFPType, Method method, CpuType cpu>
services::Status HDBSCANBatchKernel<algorithmFPType, method, cpu>::compute(
    const NumericTable * ntData, NumericTable * ntAssignments, NumericTable * ntNClusters, NumericTable * ntProbabilities,
    NumericTable * ntSingleLinkageTree, size_t minClusterSize, size_t minSamples, algorithms::internal::PairwiseDistanceType pairwiseDistance,
    double minkowskiDegree, int clusterSelection, bool allowSingleCluster, double clusterSelectionEpsilon, size_t maxClusterSize, double alpha,
    size_t leafSize)
{
    DAAL_PROFILER_TASK(hdbscan.compute_ball_tree);
    const size_t nRows = ntData->getNumberOfRows();
    const size_t nCols = ntData->getNumberOfColumns();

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

    // Step 1: Build ball tree
    const DAAL_INT maxLeafSize = static_cast<DAAL_INT>(leafSize);
    // A binary tree over nRows points has at most 2 * nRows - 1 nodes; 4 * nRows is headroom.
    const DAAL_INT maxNodes = 4 * static_cast<DAAL_INT>(nRows);

    TArray<BallNode<algorithmFPType>, cpu> nodesVec(maxNodes);
    BallNode<algorithmFPType> * nodes = nodesVec.get();
    DAAL_CHECK_MALLOC(nodes);

    TArray<DAAL_INT, cpu> pointIndicesVec(nRows);
    DAAL_INT * pointIndices = pointIndicesVec.get();
    DAAL_CHECK_MALLOC(pointIndices);
    PRAGMA_OMP_SIMD
    for (size_t i = 0; i < nRows; i++) pointIndices[i] = static_cast<DAAL_INT>(i);

    TArray<algorithmFPType, cpu> coreDistsVec(nRows);
    algorithmFPType * coreDistances = coreDistsVec.get();
    DAAL_CHECK_MALLOC(coreDistances);

    TArray<DAAL_INT, cpu> mstFromVec(edgeCount);
    TArray<DAAL_INT, cpu> mstToVec(edgeCount);
    TArray<algorithmFPType, cpu> mstWeightsVec(edgeCount);
    DAAL_INT * mstFrom           = mstFromVec.get();
    DAAL_INT * mstTo             = mstToVec.get();
    algorithmFPType * mstWeights = mstWeightsVec.get();
    DAAL_CHECK_MALLOC(mstFrom);
    DAAL_CHECK_MALLOC(mstTo);
    DAAL_CHECK_MALLOC(mstWeights);

    // Alpha scales only dist(q, p) inside MRD. Cosine is not an L_p distance, so the tree cannot
    // prune with it.
    size_t edgesAdded = 0;
    services::Status mstStatus;
    services::Status status = callWithLpDistance<algorithmFPType>(pairwiseDistance, minkowskiDegree, [&](const auto & distFunc) {
        mstStatus = runBallTreeCoreDistAndMst<algorithmFPType, cpu>(data, nRows, nCols, minSamples, maxLeafSize, nodes, pointIndices, coreDistances,
                                                                    mstFrom, mstTo, mstWeights, distFunc, alpha, edgesAdded);
    });
    DAAL_CHECK_STATUS_VAR(status);
    DAAL_CHECK_STATUS_VAR(mstStatus);
    DAAL_CHECK_STATUS(status, checkMst(edgesAdded, edgeCount, mstWeights));

    // Steps 4-5: Sort MST + Extract clusters (shared with brute_force/kd_tree)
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
