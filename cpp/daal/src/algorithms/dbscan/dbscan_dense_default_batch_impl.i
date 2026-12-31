/* file: dbscan_dense_default_batch_impl.i */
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
//  Implementation of default method for DBSCAN algorithm.
//--
*/

#include "algorithms/algorithm.h"
#include "data_management/data/numeric_table.h"

#include "algorithms/dbscan/dbscan_types.h"
#include "src/algorithms/dbscan/dbscan_utils.h"

using namespace daal::internal;
using namespace daal::services;
using namespace daal::services::internal;

namespace daal
{
namespace algorithms
{
namespace dbscan
{
namespace internal
{
#define __DBSCAN_PREFETCHED_NEIGHBORHOODS_COUNT 64

/// Sums the weight of each neighborhood in the order the stored neighborhoods sum it, so the sums round alike.
template <typename FPType>
struct NeighborhoodWeightVisitor
{
    static const bool ordered = true;
    FPType * weight;

    bool beginRow(size_t i)
    {
        weight[i] = FPType(0);
        return true;
    }

    bool visit(size_t i, const size_t * idx, size_t count, size_t, const FPType * w)
    {
        FPType sum = weight[i];
        if (w)
        {
            for (size_t k = 0; k < count; k++) sum += w[idx[k]];
        }
        else
        {
            for (size_t k = 0; k < count; k++) sum += FPType(1);
        }
        weight[i] = sum;
        return true;
    }
};

/// Joins each core row with its core neighbors, and marks the core rows that have other neighbors.
template <typename FPType, CpuType cpu>
struct CoreUnionVisitor
{
    static const bool ordered = false;
    const int * isCore;
    ConcurrentUnionFind<cpu> * uf;
    unsigned char * hasBorder;

    bool beginRow(size_t i) { return isCore[i]; }

    bool visit(size_t i, const size_t * idx, size_t count, size_t offset, const FPType *)
    {
        for (size_t k = 0; k < count; k++)
        {
            const size_t j = offset + idx[k];
            if (isCore[j])
            {
                uf->unite(i, j);
            }
            else
            {
                hasBorder[i] = 1;
            }
        }
        return true;
    }
};

/// Gives each border row the smallest cluster of a core row whose neighborhood holds it, as the
/// sequential expansion does.
template <typename FPType, CpuType cpu>
struct BorderVisitor
{
    static const bool ordered = false;
    const int * isCore;
    const unsigned char * hasBorder;
    const int * assignments;
    AtomicArray<int, cpu> * borderCluster;

    bool beginRow(size_t i) { return hasBorder[i]; }

    bool visit(size_t i, const size_t * idx, size_t count, size_t offset, const FPType *)
    {
        const int cluster = assignments[i];
        for (size_t k = 0; k < count; k++)
        {
            const size_t j = offset + idx[k];
            if (isCore[j]) continue;
            int current = (*borderCluster)[j].load(std::memory_order_relaxed);
            while (cluster < current && !(*borderCluster)[j].compare_exchange_weak(current, cluster))
            {
            }
        }
        return true;
    }
};

template <typename algorithmFPType, Method method, CpuType cpu>
Status DBSCANBatchKernel<algorithmFPType, method, cpu>::processNeighborhood(size_t clusterId, int * const assignments,
                                                                            const Neighborhood<algorithmFPType, cpu> & neigh, Queue<size_t, cpu> & qu)
{
    for (size_t j = 0; j < neigh.size(); j++)
    {
        const size_t nextObs = neigh.get(j);
        if (assignments[nextObs] == noise)
        {
            assignments[nextObs] = clusterId;
        }
        else if (assignments[nextObs] == undefined)
        {
            assignments[nextObs] = clusterId;
            DAAL_CHECK_STATUS_VAR(qu.push(nextObs));
        }
    }

    return services::Status();
}

template <typename algorithmFPType, Method method, CpuType cpu>
Status DBSCANBatchKernel<algorithmFPType, method, cpu>::processResultsToCompute(DAAL_UINT64 resultsToCompute, int * const isCore,
                                                                                const NumericTable * ntData, NumericTable * ntCoreIndices,
                                                                                NumericTable * ntCoreObservations)
{
    const size_t nRows     = ntData->getNumberOfRows();
    const size_t nFeatures = ntData->getNumberOfColumns();

    size_t nCoreObservations = 0;

    for (size_t i = 0; i < nRows; i++)
    {
        if (!isCore[i])
        {
            continue;
        }
        nCoreObservations++;
    }

    if (nCoreObservations == 0)
    {
        return Status();
    }

    if (resultsToCompute & computeCoreIndices)
    {
        DAAL_CHECK_STATUS_VAR(ntCoreIndices->resize(nCoreObservations));
        WriteRows<int, cpu> coreIndicesRows(ntCoreIndices, 0, nCoreObservations);
        DAAL_CHECK_BLOCK_STATUS(coreIndicesRows);
        int * const coreIndices = coreIndicesRows.get();

        size_t pos = 0;
        for (size_t i = 0; i < nRows; i++)
        {
            if (!isCore[i])
            {
                continue;
            }
            coreIndices[pos] = i;
            pos++;
        }
    }

    if (resultsToCompute & computeCoreObservations)
    {
        DAAL_CHECK_STATUS_VAR(ntCoreObservations->resize(nCoreObservations));
        WriteRows<algorithmFPType, cpu> coreObservationsRows(ntCoreObservations, 0, nCoreObservations);
        DAAL_CHECK_BLOCK_STATUS(coreObservationsRows);
        algorithmFPType * const coreObservations = coreObservationsRows.get();

        size_t pos = 0;
        int result = 0;
        for (size_t i = 0; i < nRows; i++)
        {
            if (!isCore[i])
            {
                continue;
            }
            ReadRows<algorithmFPType, cpu> dataRows(const_cast<NumericTable *>(ntData), i, 1);
            DAAL_CHECK_BLOCK_STATUS(dataRows);
            const algorithmFPType * const data = dataRows.get();

            result |= daal::services::internal::daal_memcpy_s(&(coreObservations[pos * nFeatures]), sizeof(algorithmFPType) * nFeatures, data,
                                                              sizeof(algorithmFPType) * nFeatures);
            pos++;
        }
        if (result)
        {
            return Status(services::ErrorMemoryCopyFailedInternal);
        }
    }

    return Status();
}

template <typename algorithmFPType, Method method, CpuType cpu>
Status DBSCANBatchKernel<algorithmFPType, method, cpu>::computeNoMemSave(const NumericTable * ntData, const NumericTable * ntWeights,
                                                                         NumericTable * ntAssignments, NumericTable * ntNClusters,
                                                                         NumericTable * ntCoreIndices, NumericTable * ntCoreObservations,
                                                                         const Parameter * par, algorithms::internal::PairwiseDistanceType metric,
                                                                         double degree, NeighborhoodSearch search, size_t leafSize)
{
    const size_t nRows                    = ntData->getNumberOfRows();
    const algorithmFPType minObservations = par->minObservations;

    NeighborhoodEngine<method, algorithmFPType, cpu> nEngine(ntData, ntData, ntWeights, par->epsilon, (algorithmFPType)degree, metric, search,
                                                             leafSize);

    DAAL_OVERFLOW_CHECK_BY_MULTIPLICATION(size_t, nRows, sizeof(algorithmFPType));
    DAAL_OVERFLOW_CHECK_BY_MULTIPLICATION(size_t, nRows, sizeof(int));
    TArray<int, cpu> isCoreArray(nRows);
    TArray<unsigned char, cpu> hasBorderArray(nRows);
    DAAL_CHECK_MALLOC(isCoreArray.get() && hasBorderArray.get());
    int * const isCore              = isCoreArray.get();
    unsigned char * const hasBorder = hasBorderArray.get();
    service_memset<unsigned char, cpu>(hasBorder, 0, nRows);

    {
        TArray<algorithmFPType, cpu> weightArray(nRows);
        DAAL_CHECK_MALLOC(weightArray.get());
        NeighborhoodWeightVisitor<algorithmFPType> weights { weightArray.get() };
        DAAL_CHECK_STATUS_VAR(nEngine.visitAll(weights));
        for (size_t i = 0; i < nRows; i++) isCore[i] = (weightArray[i] >= minObservations);
    }

    ConcurrentUnionFind<cpu> uf;
    DAAL_CHECK_STATUS_VAR(uf.init(nRows));
    CoreUnionVisitor<algorithmFPType, cpu> unions { isCore, &uf, hasBorder };
    DAAL_CHECK_STATUS_VAR(nEngine.visitAll(unions));
    uf.flatten(nRows);

    WriteRows<int, cpu> assignRows(ntAssignments, 0, nRows);
    DAAL_CHECK_BLOCK_STATUS(assignRows);
    int * const assignments = assignRows.get();

    // Numbering the roots in row order numbers the clusters as the sequential expansion does.
    int nClusters = 0;
    for (size_t i = 0; i < nRows; i++)
    {
        if (!isCore[i]) continue;
        const size_t root = uf.find(i);
        assignments[i]    = (root == i) ? nClusters++ : assignments[root];
    }

    AtomicArray<int, cpu> borderCluster;
    DAAL_CHECK_STATUS_VAR(borderCluster.init(nRows, MaxVal<int>::get()));
    BorderVisitor<algorithmFPType, cpu> borders { isCore, hasBorder, assignments, &borderCluster };
    DAAL_CHECK_STATUS_VAR(nEngine.visitAll(borders));
    for (size_t i = 0; i < nRows; i++)
    {
        if (isCore[i]) continue;
        const int cluster = borderCluster[i].load(std::memory_order_relaxed);
        assignments[i]    = (cluster == MaxVal<int>::get()) ? noise : cluster;
    }

    WriteRows<int, cpu> nClustersRows(ntNClusters, 0, 1);
    DAAL_CHECK_BLOCK_STATUS(nClustersRows);
    nClustersRows.get()[0] = nClusters;

    if (par->resultsToCompute & (computeCoreIndices | computeCoreObservations))
    {
        DAAL_CHECK_STATUS_VAR(processResultsToCompute(par->resultsToCompute, isCore, ntData, ntCoreIndices, ntCoreObservations));
    }
    return Status();
}

template <typename algorithmFPType, Method method, CpuType cpu>
Status DBSCANBatchKernel<algorithmFPType, method, cpu>::computeMemSave(const NumericTable * ntData, const NumericTable * ntWeights,
                                                                       NumericTable * ntAssignments, NumericTable * ntNClusters,
                                                                       NumericTable * ntCoreIndices, NumericTable * ntCoreObservations,
                                                                       const Parameter * par, algorithms::internal::PairwiseDistanceType metric,
                                                                       double degree, NeighborhoodSearch search, size_t leafSize)
{
    Status s;

    const algorithmFPType epsilon         = par->epsilon;
    const algorithmFPType minObservations = par->minObservations;
    const algorithmFPType minkowskiPower  = (algorithmFPType)degree;

    const size_t nRows = ntData->getNumberOfRows();

    NeighborhoodEngine<method, algorithmFPType, cpu> nEngine(ntData, ntData, ntWeights, epsilon, minkowskiPower, metric, search, leafSize);

    WriteRows<int, cpu> assignRows(ntAssignments, 0, nRows);
    DAAL_CHECK_BLOCK_STATUS(assignRows);
    int * const assignments = assignRows.get();

    service_memset<int, cpu>(assignments, undefined, nRows);

    DAAL_OVERFLOW_CHECK_BY_MULTIPLICATION(size_t, nRows, sizeof(int));

    TArray<int, cpu> isCoreArray(nRows);
    DAAL_CHECK_MALLOC(isCoreArray.get());
    int * const isCore = isCoreArray.get();

    service_memset<int, cpu>(isCore, 0, nRows);

    const size_t prefetchBlockSize = __DBSCAN_PREFETCHED_NEIGHBORHOODS_COUNT;
    TArray<Neighborhood<algorithmFPType, cpu>, cpu> prefetchedNeighs(prefetchBlockSize);
    DAAL_CHECK_MALLOC(prefetchedNeighs.get());

    size_t nClusters = 0;
    Queue<size_t, cpu> qu;

    for (size_t i = 0; i < nRows; i++)
    {
        if (assignments[i] != undefined) continue;

        Neighborhood<algorithmFPType, cpu> curNeigh;
        DAAL_CHECK_STATUS_VAR(nEngine.query(&i, 1, &curNeigh));

        if (curNeigh.weight() < minObservations)
        {
            assignments[i] = noise;
            continue;
        }

        nClusters++;
        isCore[i]      = 1;
        assignments[i] = nClusters - 1;

        qu.reset();

        DAAL_CHECK_STATUS_VAR(processNeighborhood(nClusters - 1, assignments, curNeigh, qu));

        size_t firstPrefetchedPos = 0;
        size_t lastPrefetchedPos  = 0;

        while (!qu.empty())
        {
            const size_t quPos  = qu.head();
            const size_t curObs = qu.pop();

            if (quPos >= lastPrefetchedPos)
            {
                firstPrefetchedPos = lastPrefetchedPos = quPos;
            }

            if (lastPrefetchedPos - firstPrefetchedPos < prefetchBlockSize && lastPrefetchedPos < qu.tail())
            {
                const size_t nextPrefetchPos =
                    firstPrefetchedPos + prefetchBlockSize < qu.tail() ? firstPrefetchedPos + prefetchBlockSize : qu.tail();
                DAAL_CHECK_STATUS_VAR(nEngine.query(qu.getInternalPtr(lastPrefetchedPos), nextPrefetchPos - lastPrefetchedPos,
                                                    &(prefetchedNeighs[lastPrefetchedPos - firstPrefetchedPos]), true));
                lastPrefetchedPos = nextPrefetchPos;
            }

            Neighborhood<algorithmFPType, cpu> & curNeigh = prefetchedNeighs[quPos - firstPrefetchedPos];

            assignments[curObs] = nClusters - 1;
            if (curNeigh.weight() < minObservations) continue;

            isCore[curObs] = 1;

            DAAL_CHECK_STATUS_VAR(processNeighborhood(nClusters - 1, assignments, curNeigh, qu));
        }
    }

    WriteRows<int, cpu> nClustersRows(ntNClusters, 0, 1);
    DAAL_CHECK_BLOCK_STATUS(nClustersRows);
    nClustersRows.get()[0] = nClusters;

    if (par->resultsToCompute & (computeCoreIndices | computeCoreObservations))
    {
        DAAL_CHECK_STATUS_VAR(processResultsToCompute(par->resultsToCompute, isCore, ntData, ntCoreIndices, ntCoreObservations));
    }

    return s;
}

} // namespace internal
} // namespace dbscan
} // namespace algorithms
} // namespace daal
