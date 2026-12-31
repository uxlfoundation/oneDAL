/* file: dtrees_predict_dense_default_impl.i */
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
//  Implementation of auxiliary functions for decision forest predict algorithms
//  (defaultDense) method.
//--
*/

#ifndef __DTREES_PREDICT_DENSE_DEFAULT_IMPL_I__
#define __DTREES_PREDICT_DENSE_DEFAULT_IMPL_I__

#include "src/algorithms/dtrees/dtrees_model_impl.h"
#include "src/services/service_data_utils.h"
#include "src/externals/service_math.h"
#include "src/algorithms/dtrees/dtrees_feature_type_helper.h"
#include "src/services/service_environment.h"
#include "src/services/service_arrays.h"
#include "src/threading/threading.h"
#include <cmath>
#include <limits>
#if defined(__AVX2__)
    #include <immintrin.h>
#endif

namespace daal
{
namespace algorithms
{
namespace dtrees
{
namespace prediction
{
namespace internal
{
using namespace daal::internal;
using namespace dtrees::internal;
// Training keeps child pointers. Published tables address children by row number.
template <typename Node, typename Next>
DAAL_FORCEINLINE const Node * walkToLeaf(const Node * node, const Next & next)
{
    while (node && node->isSplit()) node = next(node);
    return node;
}

template <typename algorithmFPType, typename TreeType, CpuType cpu>
const typename TreeType::NodeType::Base * findNode(const dtrees::internal::Tree & t, const algorithmFPType * x)
{
    const auto & tree    = static_cast<const TreeType &>(t);
    const bool unordered = tree.hasUnorderedFeatureSplits();
    return walkToLeaf(tree.top(), [&](const auto * node) {
        const auto split = TreeType::NodeType::castSplit(node);
        const auto value = x[split->featureIdx];
        const int right  = unordered && split->featureUnordered ?
                               int(value) != int(split->featureValue) :
                               daal::services::internal::SignBit<algorithmFPType, cpu>::get(split->featureValue - value);
        return split->kid[right];
    });
}

template <typename FP>
DAAL_FORCEINLINE const DecisionTreeNode * findOrderedNode(const DecisionTreeNode * root, size_t nNodes, const FP * x)
{
    return walkToLeaf(root, [&](const DecisionTreeNode * node) {
        const size_t child = node->leftIndexOrClass + (x[node->featureIndex] > node->featureValue());
        DAAL_ASSERT(child > 0 && child < nNodes);
        return root + child;
    });
}

template <typename algorithmFPType, typename TreeType, CpuType cpu>
const DecisionTreeNode * findNode(const dtrees::internal::DecisionTreeTable & t, const FeatureTypes & featTypes, const algorithmFPType * x)
{
    const auto root = static_cast<const DecisionTreeNode *>(t.getArray());
    if (!featTypes.hasUnorderedFeatures()) return findOrderedNode(root, t.getNumberOfRows(), x);
    return walkToLeaf(root, [&](const DecisionTreeNode * node) {
        const auto value   = x[node->featureIndex];
        const bool right   = featTypes.isUnordered(node->featureIndex) ? int(value) != int(node->featureValue()) : value > node->featureValue();
        const size_t child = node->leftIndexOrClass + right;
        DAAL_ASSERT(child > 0 && child < t.getNumberOfRows());
        return root + child;
    });
}

// Preserve x > threshold for every representable input, including equality after rounding.
template <typename FP>
DAAL_FORCEINLINE FP splitThreshold(double threshold)
{
    const FP rounded = static_cast<FP>(threshold);
    return rounded > threshold ? std::nextafter(rounded, -std::numeric_limits<FP>::infinity()) : rounded;
}

#if defined(__AVX2__)
    #ifdef __AVX512F__
template <CpuType cpu>
DAAL_FORCEINLINE __mmask16 routeMissing(__m512i bits, __m512 input, __mmask16 right)
{
    const auto defaults = _mm512_test_epi32_mask(bits, _mm512_set1_epi32(CompactNode::missingRight));
    right |= _mm512_mask_cmp_ps_mask(defaults, input, input, _CMP_UNORD_Q);
    return right;
}
    #else
template <CpuType cpu>
DAAL_FORCEINLINE __m256i routeMissing(__m256i bits, __m256 input, __m256i right)
{
    const auto defaults = _mm256_srai_epi32(_mm256_slli_epi32(bits, 16), 31);
    const auto nan      = _mm256_castps_si256(_mm256_cmp_ps(input, input, _CMP_UNORD_Q));
    right               = _mm256_or_si256(right, _mm256_and_si256(nan, defaults));
    return right;
}
    #endif

// SIMD lanes represent either different rows of one tree or different trees for one row.
template <CpuType cpu, bool rows, bool missing = false>
DAAL_FORCEINLINE void walkCompact(const CompactNode * nodes, const uint32_t * roots, const float * x, size_t cols, size_t end, float * values,
                                  uint32_t * indices)
{
    size_t i = 0;
    #ifdef __AVX512F__
    for (; i + 16 <= end; i += 16)
    {
        auto pos = rows ? _mm512_setzero_si512() : _mm512_loadu_si512(&roots[i]);
        const auto rowOffsets =
            _mm512_mullo_epi32(_mm512_set1_epi32(int(cols)), _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15));
        for (;;)
        {
            auto bits   = _mm512_i32gather_epi32(pos, nodes, 8);
            auto val    = _mm512_i32gather_ps(pos, &nodes[0].value, 8);
            auto offset = _mm512_srli_epi32(bits, 16);
            auto live   = _mm512_cmpneq_epi32_mask(offset, _mm512_setzero_si512());
            if (!live)
            {
                if constexpr (rows)
                    _mm512_storeu_si512(indices + i, pos);
                else
                    _mm512_storeu_ps(values + i, val);
                break;
            }
            auto feature = _mm512_and_si512(bits, _mm512_set1_epi32(32767));
            if constexpr (rows) feature = _mm512_add_epi32(feature, rowOffsets);
            auto input = _mm512_i32gather_ps(feature, x + i * cols, 4);
            auto right = _mm512_mask_cmp_ps_mask(live, input, val, _CMP_GT_OQ);
            if constexpr (missing) right = routeMissing<cpu>(bits, input, right);
            pos = _mm512_add_epi32(pos, offset);
            pos = _mm512_mask_add_epi32(pos, right, pos, _mm512_set1_epi32(1));
        }
    }
    #else
    for (; i + 8 <= end; i += 8)
    {
        const auto rowOffsets = _mm256_mullo_epi32(_mm256_set1_epi32(int(cols)), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
        auto pos              = rows ? _mm256_setzero_si256() : _mm256_loadu_si256(reinterpret_cast<const __m256i *>(&roots[i]));
        for (;;)
        {
            auto bits   = _mm256_i32gather_epi32(reinterpret_cast<const int *>(nodes), pos, 8);
            auto val    = _mm256_i32gather_ps(&nodes[0].value, pos, 8);
            auto offset = _mm256_srli_epi32(bits, 16);
            if (_mm256_testz_si256(offset, offset))
            {
                if constexpr (rows)
                    _mm256_storeu_si256(reinterpret_cast<__m256i *>(indices + i), pos);
                else
                    _mm256_storeu_ps(values + i, val);
                break;
            }
            auto feature = _mm256_and_si256(bits, _mm256_set1_epi32(32767));
            if constexpr (rows) feature = _mm256_add_epi32(feature, rowOffsets);
            auto input = _mm256_i32gather_ps(x + i * cols, feature, 4);
            auto right = _mm256_castps_si256(_mm256_cmp_ps(input, val, _CMP_GT_OQ));
            if constexpr (missing) right = routeMissing<cpu>(bits, input, right);
            auto leaf = _mm256_cmpeq_epi32(offset, _mm256_setzero_si256());
            pos       = _mm256_sub_epi32(_mm256_add_epi32(pos, offset), _mm256_andnot_si256(leaf, right));
        }
    }
    #endif
    for (; i < end; ++i)
    {
        auto pos = rows ? 0u : roots[i];
        while (const auto bits = nodes[pos].bits)
        {
            const float input = x[i * cols + (bits & 32767)];
            bool right        = input > nodes[pos].value;
            if constexpr (missing)
                if (daal::internal::MathInst<float, cpu>::sIsNaN(input)) right = (bits & CompactNode::missingRight) != 0;
            pos += (bits >> 16) + right;
        }
        if constexpr (rows)
            indices[i] = pos;
        else
            values[i] = nodes[pos].value;
    }
}

// Each chain follows one vector of rows or trees. A forest consumes leaf indices,
// while GBT adds leaf values in the original tree order.
template <CpuType cpu, bool forest, bool perTree = false, bool missing = false, bool acrossTrees = false, size_t rowsPerTree = 32>
static inline void walkGroups(const CompactNode * nodes, const uint32_t * roots, const float * x, int cols, float * out, uint32_t * leaves)
{
    #ifdef __AVX512F__
    using Index            = __m512i;
    using Value            = __m512;
    constexpr size_t width = 16;
    const auto stride      = _mm512_mullo_epi32(_mm512_set1_epi32(cols), _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15));
    #else
    using Index            = __m256i;
    using Value            = __m256;
    constexpr size_t width = 8;
    const auto stride      = _mm256_mullo_epi32(_mm256_set1_epi32(cols), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
    #endif
    constexpr size_t vectors = rowsPerTree / width;
    constexpr size_t groups  = acrossTrees ? vectors : rowsPerTree / 8;
    Index pos[groups];
    Value val[groups];
    #pragma unroll
    for (size_t k = 0; k < groups; ++k)
    {
    #ifdef __AVX512F__
        if constexpr (acrossTrees)
            pos[k] = _mm512_loadu_si512(roots + width * k);
        else
            pos[k] = _mm512_set1_epi32(forest ? 0 : roots[k / vectors]);
    #else
        if constexpr (acrossTrees)
            pos[k] = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(roots + width * k));
        else
            pos[k] = _mm256_set1_epi32(forest ? 0 : roots[0]);
    #endif
    }
    int active;
    do
    {
        active = 0;
    #pragma unroll
        for (size_t k = 0; k < groups; ++k)
        {
            const float * row = x + width * (forest ? k : k % vectors) * cols;
    #ifdef __AVX512F__
            const auto bits   = _mm512_i32gather_epi32(pos[k], nodes, 8);
            val[k]            = _mm512_i32gather_ps(pos[k], &nodes[0].value, 8);
            const auto offset = _mm512_srli_epi32(bits, 16);
            const auto live   = _mm512_cmpneq_epi32_mask(offset, _mm512_setzero_si512());
            active |= live;
            const auto feature = _mm512_add_epi32(stride, _mm512_and_si512(bits, _mm512_set1_epi32(32767)));
            const auto input   = _mm512_mask_i32gather_ps(_mm512_setzero_ps(), live, feature, row, 4);
            auto right         = _mm512_mask_cmp_ps_mask(live, input, val[k], _CMP_GT_OQ);
            if constexpr (missing) right = routeMissing<cpu>(bits, input, right);
            pos[k] = _mm512_add_epi32(pos[k], offset);
            pos[k] = _mm512_mask_add_epi32(pos[k], right, pos[k], _mm512_set1_epi32(1));
    #else
            const auto bits   = _mm256_i32gather_epi32(reinterpret_cast<const int *>(nodes), pos[k], 8);
            val[k]            = _mm256_i32gather_ps(&nodes[0].value, pos[k], 8);
            const auto offset = _mm256_srli_epi32(bits, 16);
            active |= !_mm256_testz_si256(offset, offset);
            const auto feature = _mm256_add_epi32(stride, _mm256_and_si256(bits, _mm256_set1_epi32(32767)));
            const auto input   = _mm256_i32gather_ps(row, feature, 4);
            auto right         = _mm256_castps_si256(_mm256_cmp_ps(input, val[k], _CMP_GT_OQ));
            if constexpr (missing) right = routeMissing<cpu>(bits, input, right);
            const auto leaf = _mm256_cmpeq_epi32(offset, _mm256_setzero_si256());
            pos[k]          = _mm256_sub_epi32(_mm256_add_epi32(pos[k], offset), _mm256_andnot_si256(leaf, right));
    #endif
        }
    } while (active);

    #pragma unroll
    for (size_t k = 0; k < groups; ++k)
    {
        if constexpr (forest)
        {
    #ifdef __AVX512F__
            _mm512_storeu_si512(leaves + width * k, pos[k]);
    #else
            _mm256_storeu_si256(reinterpret_cast<__m256i *>(leaves + width * k), pos[k]);
    #endif
        }
        else if constexpr (perTree)
        {
    #ifdef __AVX512F__
            _mm512_storeu_ps(out + width * k, val[k]);
    #else
            _mm256_storeu_ps(out + width * k, val[k]);
    #endif
        }
        else
        {
            auto p = out + width * (k % vectors);
    #ifdef __AVX512F__
            _mm512_storeu_ps(p, _mm512_add_ps(_mm512_loadu_ps(p), val[k]));
    #else
            _mm256_storeu_ps(p, _mm256_add_ps(_mm256_loadu_ps(p), val[k]));
    #endif
        }
    }
}

template <CpuType cpu>
class ForestBlock
{
    const ForestPlan * packed = nullptr;

public:
    bool prepare(ForestCache & cache, const DecisionTreeTable * const * trees, size_t count, size_t cols, size_t rows, size_t nodesPerRow = 2)
    {
        if (rows > INT32_MAX || rows < 128 || cols > 32768 || !cols || !count) return false;
        packed = cache.get([&]() -> std::unique_ptr<ForestPlan> {
            size_t total = 0;
            for (size_t t = 0; t < count; ++t)
            {
                const auto n = trees[t]->getNumberOfRows();
                if (!n || n > 65535 || n > INT32_MAX - total) return nullptr;
                total += n;
            }
            if (total / count / nodesPerRow > rows || total > (1u << 23)) return nullptr;
            std::unique_ptr<ForestPlan> plan(new (std::nothrow) ForestPlan);
            if (!plan) return nullptr;
            plan->columns   = cols;
            plan->treeCount = count;
            auto & nodes    = plan->nodes;
            auto & starts   = plan->starts;
            nodes.reset(new (std::nothrow) CompactNode[total]);
            starts.reset(new (std::nothrow) size_t[count]);
            if (!nodes.get() || !starts.get()) return nullptr;
            size_t base = 0;
            for (size_t t = 0; t < count; ++t)
            {
                const auto root = static_cast<const DecisionTreeNode *>(trees[t]->getArray());
                if (!root) return nullptr;
                starts[t]      = base;
                const size_t n = trees[t]->getNumberOfRows();
                for (size_t j = 0; j < n; ++j)
                {
                    const auto & node = root[j];
                    if (!node.isSplit())
                        nodes[base + j] = { 0, 0 };
                    else
                    {
                        const size_t child = node.leftIndexOrClass;
                        if (size_t(node.featureIndex) >= cols || child >= n - 1 || !CompactNode::canEncode(node.featureIndex, child - j))
                            return nullptr;
                        nodes[base + j] = CompactNode::split(node.featureIndex, child - j, splitThreshold<float>(node.featureValue()));
                    }
                }
                base += n;
            }
            return plan;
        });
        return packed && packed->columns == cols && packed->treeCount == count;
    }
    template <class Visit>
    void visit(const float * x, size_t rows, size_t cols, size_t count, const Visit & visitor)
    {
        constexpr size_t tile = 64;
        daal::threader_for((rows - 1) / tile + 1, 1, [&](size_t b) {
            uint32_t leaves[tile];
            const size_t first = b * tile;
            const size_t n     = rows - first < tile ? rows - first : tile;
            for (size_t t = 0; t < count; ++t)
            {
                const auto root = packed->nodes.get() + packed->starts[t];
                const auto data = x + first * cols;
                const auto left = root->bits >> 16;
                if (!left)
                {
                    for (size_t i = 0; i < n; ++i) leaves[i] = 0;
                }
                else if (!root[left].bits && !root[left + 1].bits)
                {
                    const size_t feature = root->bits & 32767;
                    PRAGMA_OMP_SIMD
                    for (size_t i = 0; i < n; ++i) leaves[i] = left + (data[i * cols + feature] > root->value);
                }
                else if (n == tile)
                {
                    walkGroups<cpu, true>(root, nullptr, data, int(cols), nullptr, leaves);
    #ifndef __AVX512F__
                    walkGroups<cpu, true>(root, nullptr, data + 32 * cols, int(cols), nullptr, leaves + 32);
    #endif
                }
                else
                    walkCompact<cpu, true>(root, nullptr, data, cols, n, nullptr, leaves);
                visitor(t, first, n, leaves);
            }
        });
    }
};
#endif

template <typename algorithmFPType>
struct TileDimensions
{
    size_t nRowsTotal    = 0;
    size_t nTreesTotal   = 0;
    size_t nCols         = 0;
    size_t nRowsInBlock  = 0;
    size_t nTreesInBlock = 0;
    size_t nDataBlocks   = 0;
    size_t nTreeBlocks   = 0;

    TileDimensions(const NumericTable & data, size_t nTrees, size_t treeSize, size_t nYPerRow = 1)
        : nTreesTotal(nTrees), nRowsTotal(data.getNumberOfRows()), nCols(data.getNumberOfColumns())
    {
        nRowsInBlock  = services::internal::getNumElementsFitInMemory(services::internal::getL1CacheSize() * 0.8,
                                                                      (nCols + nYPerRow) * sizeof(algorithmFPType), nRowsInBlockDefault);
        nTreesInBlock = services::internal::getNumElementsFitInMemory(services::internal::getLLCacheSize() * 0.8, treeSize, nTrees);
        nDataBlocks   = nRowsTotal / nRowsInBlock + !!(nRowsTotal % nRowsInBlock);
        nTreeBlocks   = nTreesTotal / nTreesInBlock + !!(nTreesTotal % nTreesInBlock);
    }
    static const size_t nRowsInBlockDefault = 500;
};

} /* namespace internal */
} /* namespace prediction */
} /* namespace dtrees */
} /* namespace algorithms */
} /* namespace daal */

#endif
