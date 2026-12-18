/* file: kmeans_lloyd_helper.h */
/*******************************************************************************
* Copyright 2020 Intel Corporation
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
//  Implementation of auxiliary functions used in Lloyd method
//  of K-means algorithm.
//--
*/

#ifndef _KMEANS_LLOYD_HELPER_H__
#define _KMEANS_LLOYD_HELPER_H__

#include "src/externals/service_memory.h"
#include "src/externals/service_math.h"
#include "src/data_management/service_numeric_table.h"
#include "src/services/service_defines.h"
#include "src/algorithms/service_error_handling.h"

#include "src/threading/threading.h"
#include "src/externals/service_blas.h"
#include "src/externals/service_spblas.h"
#include "src/services/service_data_utils.h"
#include "src/services/service_environment.h"
#include "src/algorithms/kmeans/kmeans_csr_helper.h"

namespace daal
{
namespace algorithms
{
namespace kmeans
{
namespace internal
{
using namespace daal::internal;
using namespace daal::services;
using namespace daal::services::internal;

// Offset of the categorical weights in catCoef: p rounded up so that both halves start on a DAAL_MALLOC_DEFAULT_ALIGNMENT boundary.
template <typename algorithmFPType>
inline size_t kmeansCategoricalWeightOffset(const size_t p)
{
    const size_t perLine = DAAL_MALLOC_DEFAULT_ALIGNMENT / sizeof(algorithmFPType);
    return (p + perLine - 1) / perLine * perLine;
}

// catCoef[j] is 1 for continuous features and 0 otherwise, catCoef[offset + j] is gamma for categorical features and 0 otherwise,
// so the distance loop has no branch; catCoef stays empty when all features are continuous.
template <typename algorithmFPType, CpuType cpu>
services::Status kmeansMixedDistanceCoefficients(const NumericTable * ntData, const algorithmFPType gamma, TArray<algorithmFPType, cpu> & catCoef)
{
    const size_t p      = ntData->getNumberOfColumns();
    bool hasCategorical = false;
    for (size_t j = 0; j < p; j++)
    {
        if (ntData->getFeatureType(j) == features::DAAL_CATEGORICAL)
        {
            hasCategorical = true;
            break;
        }
    }
    if (!hasCategorical)
    {
        return services::Status();
    }

    const size_t offset = kmeansCategoricalWeightOffset<algorithmFPType>(p);
    DAAL_OVERFLOW_CHECK_BY_ADDING(size_t, offset, p);
    DAAL_OVERFLOW_CHECK_BY_MULTIPLICATION(size_t, offset + p, sizeof(algorithmFPType));
    catCoef.reset(offset + p);
    DAAL_CHECK_MALLOC(catCoef.get());
    for (size_t j = 0; j < p; j++)
    {
        const bool isCategorical = ntData->getFeatureType(j) == features::DAAL_CATEGORICAL;
        catCoef[j]               = isCategorical ? (algorithmFPType)0.0 : (algorithmFPType)1.0;
        catCoef[offset + j]      = isCategorical ? gamma : (algorithmFPType)0.0;
    }
    return services::Status();
}

// The mixed distance is the continuous norm plus gamma times the categorical norm.
template <typename algorithmFPType, CpuType cpu>
algorithmFPType kmeansMixedDistanceSquared(const algorithmFPType * x, const algorithmFPType * center, const algorithmFPType * catCoef, const size_t p)
{
    const algorithmFPType * const continuousWeight  = catCoef;
    const algorithmFPType * const categoricalWeight = catCoef + kmeansCategoricalWeightOffset<algorithmFPType>(p);
    algorithmFPType continuous                      = 0;
    algorithmFPType categorical                     = 0;
    PRAGMA_OMP_SIMD_ARGS(reduction(+ : continuous, categorical) aligned(continuousWeight, categoricalWeight : DAAL_MALLOC_DEFAULT_ALIGNMENT))
    for (size_t j = 0; j < p; j++)
    {
        const algorithmFPType diff         = x[j] - center[j];
        const algorithmFPType weightedDiff = categoricalWeight[j] * diff;
        continuous += continuousWeight[j] * diff * diff;
        categorical += weightedDiff * weightedDiff;
    }
    const algorithmFPType distance = MathInst<algorithmFPType, cpu>::sSqrt(continuous) + MathInst<algorithmFPType, cpu>::sSqrt(categorical);
    return distance * distance;
}

template <typename algorithmFPType, CpuType cpu>
struct TlsTask
{
    DAAL_NEW_DELETE();

    TlsTask(int dim, int clNum, int maxBlockSize)
    {
        mklBuff  = service_scalable_calloc<algorithmFPType, cpu>(maxBlockSize * clNum);
        cS1      = service_scalable_calloc<algorithmFPType, cpu>(clNum * dim);
        cS0      = service_scalable_calloc<int, cpu>(clNum);
        cValues  = service_scalable_calloc<algorithmFPType, cpu>(clNum);
        cIndices = service_scalable_calloc<size_t, cpu>(clNum);
        // cSources[i] is the cluster the candidate row at cIndices[i] was assigned
        // to, so that seeding an empty cluster with that row can subtract it from
        // the source cluster's aggregates before normalization.
        cSources = service_scalable_calloc<int, cpu>(clNum);
    }

    ~TlsTask()
    {
        if (mklBuff)
        {
            service_scalable_free<algorithmFPType, cpu>(mklBuff);
        }
        if (cS1)
        {
            service_scalable_free<algorithmFPType, cpu>(cS1);
        }
        if (cS0)
        {
            service_scalable_free<int, cpu>(cS0);
        }
        if (cValues)
        {
            service_scalable_free<algorithmFPType, cpu>(cValues);
        }
        if (cIndices)
        {
            service_scalable_free<size_t, cpu>(cIndices);
        }
        if (cSources)
        {
            service_scalable_free<int, cpu>(cSources);
        }
    }

    static TlsTask<algorithmFPType, cpu> * create(const size_t dim, const size_t clNum, const size_t maxBlockSize)
    {
        TlsTask<algorithmFPType, cpu> * result = new TlsTask<algorithmFPType, cpu>(dim, clNum, maxBlockSize);
        if (!result)
        {
            return nullptr;
        }
        if (!result->mklBuff || !result->cS1 || !result->cS0 || !result->cSources)
        {
            delete result;
            return nullptr;
        }
        return result;
    }

    algorithmFPType * mklBuff = nullptr;
    algorithmFPType * cS1     = nullptr;
    int * cS0                 = nullptr;
    algorithmFPType goalFunc  = 0.0;
    size_t cNum               = 0;
    algorithmFPType * cValues = nullptr;
    size_t * cIndices         = nullptr;
    int * cSources            = nullptr;
};

template <Method method, typename algorithmFPType, CpuType cpu>
struct BSHelper
{
    static size_t kmeansGetBlockSize(const size_t nRows, const size_t dim, const size_t clNum);
};

template <typename algorithmFPType, CpuType cpu>
struct BSHelper<lloydDense, algorithmFPType, cpu>
{
    static size_t kmeansGetBlockSize(const size_t nRows, const size_t dim, const size_t clNum)
    {
        const double cacheFullness     = 0.8;
        const size_t maxRowsPerBlock   = 512;
        const size_t minRowsPerBlockL1 = 256;
        const size_t minRowsPerBlockL2 = 8;
        const size_t rowsFitL1         = (getL1CacheSize() / sizeof(algorithmFPType) - (clNum * dim)) / (clNum + dim) * cacheFullness;
        const size_t rowsFitL2         = (getL2CacheSize() / sizeof(algorithmFPType) - (clNum * dim)) / (clNum + dim) * cacheFullness;
        size_t blockSize               = 96;

        if (rowsFitL1 >= minRowsPerBlockL1 && rowsFitL1 <= maxRowsPerBlock)
        {
            blockSize = rowsFitL1;
        }
        else if (rowsFitL2 >= minRowsPerBlockL2 && rowsFitL2 <= maxRowsPerBlock)
        {
            blockSize = rowsFitL2;
        }
        else if (rowsFitL2 >= maxRowsPerBlock)
        {
            blockSize = maxRowsPerBlock;
        }
        return blockSize;
    }
};

template <typename algorithmFPType, CpuType cpu>
struct BSHelper<lloydCSR, algorithmFPType, cpu>
{
    static size_t kmeansGetBlockSize(const size_t nRows, const size_t dim, const size_t clNum) { return 512; }
};

template <typename algorithmFPType>
struct Fp2IntSize
{};
template <>
struct Fp2IntSize<float>
{
    typedef int IntT;
};
template <>
struct Fp2IntSize<double>
{
    typedef __int64 IntT;
};

} // namespace internal
} // namespace kmeans
} // namespace algorithms
} // namespace daal

#endif
