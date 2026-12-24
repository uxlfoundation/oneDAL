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

#ifndef __SERVICE_GEMM_PARAMETERS_H__
#define __SERVICE_GEMM_PARAMETERS_H__

#include "algorithms/algorithm_types.h"

namespace daal::internal
{
enum class AdaptiveWorkload
{
    distance,
    lloyd,
    radial,
    linear,
    knn
};

// Split training only when parallel query blocks leave too many workers idle.
inline bool splitKnnTraining(size_t blocks, size_t workers, bool euclideanFloat)
{
    if (blocks < workers) return true;
    const size_t tail = blocks - workers;
    if (!euclideanFloat) return tail < workers;
    return tail > 0 && tail < workers - workers / 2;
}

struct AdaptiveGemmParameters
{
    size_t queryBlock  = 128;
    size_t trainBlock  = 128;
    size_t coldQueries = 1024;
    size_t warmQueries = 256;
    size_t minRows     = 128;
    size_t minColumns  = 128;
    size_t maxProducts = 2;

    // A single product with a wide training panel amortizes smaller query tiles.
    bool compactKnnTiles() const { return trainBlock == 256 && maxProducts == 1; }

    static AdaptiveGemmParameters select(AdaptiveWorkload op, size_t rows = 0, size_t features = 0, size_t threads = 0, size_t l2 = 0,
                                         size_t columns = 0)
    {
        AdaptiveGemmParameters p;
        if (op == AdaptiveWorkload::linear)
        {
            p.minRows    = 1024;
            p.minColumns = 256;
            if (threads && rows >= 2048 && columns >= 1024 && features >= 512 && l2 >= 2 * 1024 * 1024)
            {
                // Require one full output region per worker to amortize both corrections.
                // Compare region counts by division to avoid multiplying the matrix dimensions.
                const size_t columnRegions = columns / (features >= 1024 ? 512 : 1024);
                if ((threads - 1) / columnRegions < rows / 256) p.maxProducts = 3;
            }
        }
        if (op == AdaptiveWorkload::radial)
        {
            p.minRows = p.minColumns = 512;
            p.queryBlock             = 256;
            p.maxProducts            = 1;
        }
        if (op == AdaptiveWorkload::distance)
        {
            p.minRows     = 256;
            p.maxProducts = 1;
        }
        if (!threads || !l2) return p;
        // Leave enough independent row blocks to feed the workers.
        if (op == AdaptiveWorkload::knn)
        {
            // A single rounded product widens the pruning bound. Survivors still use direct FP32 distances.
            if (features >= 64 && features <= 1024 && l2 >= 2 * 1024 * 1024) p.maxProducts = 1;
            if (features <= 128 || rows / threads < 128) p.queryBlock = 64;
            // A wide training panel can evict the query panel before it is reused.
            if (features >= 512 && l2 >= 2 * 1024 * 1024 && features <= l2 / 256 / sizeof(uint16_t)) p.trainBlock = 256;
            constexpr size_t compactRows = 32;
            if (p.compactKnnTiles() && rows / threads <= compactRows) p.queryBlock = compactRows;
            if (features > l2 / 128 / sizeof(uint16_t)) p.minColumns = 512;
        }
        if (op == AdaptiveWorkload::linear || op == AdaptiveWorkload::radial || op == AdaptiveWorkload::distance || op == AdaptiveWorkload::lloyd)
        {
            p.queryBlock = features <= 128 ? 64 : (rows / threads >= 256 && l2 >= 2 * 1024 * 1024 ? 256 : 128);
        }
        return p;
    }
};

// Transfer the selected values once per call, outside the worker loops.
class GemmHyperparameter : public algorithms::Hyperparameter
{
public:
    enum Id : unsigned
    {
        queryBlock,
        trainBlock,
        coldQueries,
        warmQueries,
        minRows,
        minColumns,
        maxProducts,
        count
    };
    GemmHyperparameter() : algorithms::Hyperparameter(count) {}

    services::Status setValue(Id id, DAAL_INT64 value)
    {
        const bool block = id == queryBlock || id == trainBlock;
        DAAL_CHECK(id < count && value > 0 && value <= INT32_MAX, services::ErrorIncorrectParameter);
        DAAL_CHECK(!block || (id == queryBlock && value == 32) || value == 64 || value == 128 || value == 256, services::ErrorIncorrectParameter);
        DAAL_CHECK(id != maxProducts || value <= 3, services::ErrorIncorrectParameter);
        return algorithms::Hyperparameter::set(id, value);
    }

    services::Status read(AdaptiveGemmParameters & p) const
    {
        DAAL_INT64 values[count];
        for (unsigned i = 0; i < count; ++i)
        {
            const auto status = find(i, values[i]);
            if (!status.ok()) return status;
        }
        p.queryBlock  = values[queryBlock];
        p.trainBlock  = values[trainBlock];
        p.coldQueries = values[coldQueries];
        p.warmQueries = values[warmQueries];
        p.minRows     = values[minRows];
        p.minColumns  = values[minColumns];
        p.maxProducts = values[maxProducts];
        return {};
    }
};
} // namespace daal::internal
#endif
