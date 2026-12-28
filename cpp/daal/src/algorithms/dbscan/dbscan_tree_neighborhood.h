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
 * k-d and ball tree indices for the DBSCAN neighborhood queries.
 */

#ifndef __DBSCAN_TREE_NEIGHBORHOOD_H__
#define __DBSCAN_TREE_NEIGHBORHOOD_H__

#include "src/algorithms/hdbscan/hdbscan_tree_build.h"
#include "src/algorithms/service_kernel_math.h"
#include "src/data_management/finiteness_checker.h"
#include "src/data_management/service_numeric_table.h"
#include "src/services/service_arrays.h"
#include "src/threading/threading.h"

namespace daal
{
namespace algorithms
{
namespace dbscan
{
namespace internal
{
/// Relative margin by which the tree bounds and the Minkowski shortcuts defer to the exact check.
/// 1e-5 is about 80 float32 machine epsilons: above the rounding of a distance, so no true neighbor
/// is dropped, and small enough to add few candidates.
template <typename FPType>
constexpr FPType treeRoundingMargin = FPType(1e-5);

/// How the DBSCAN neighborhoods are found. The result does not depend on it, except that brute force
/// outside the memory-saving mode rounds the Euclidean distances through matrix products.
enum class NeighborhoodSearch
{
    bruteForce,
    kdTree,
    ballTree
};

/// k-d or ball tree over the rows of a table that lists the candidate neighbors of a query.
///
/// A subtree is skipped only when every point in it is farther than `eps`, with a relative margin
/// for rounding. The caller decides each candidate with the direct distance, so the
/// neighborhoods are the same as with memory-saving brute force.
///
/// @tparam FPType Floating-point type
/// @tparam cpu    CPU dispatch tag
template <typename FPType, daal::internal::CpuType cpu>
class TreeNeighborhoodIndex
{
public:
    DAAL_NEW_DELETE();

    /// Build the tree over the rows of `table`.
    ///
    /// @param[in] table    Rows to search
    /// @param[in] search   `NeighborhoodSearch::kdTree` or `NeighborhoodSearch::ballTree`
    /// @param[in] metric   L_p distance of the fit; cosine is not supported
    /// @param[in] degree   Minkowski degree
    /// @param[in] leafSize Maximum number of points in a leaf
    /// @param[out] finite  Whether every value of `table` is finite; the tree is not built otherwise
    services::Status build(const NumericTable * table, NeighborhoodSearch search, algorithms::internal::PairwiseDistanceType metric, double degree,
                           size_t leafSize, bool & finite)
    {
        finite  = true;
        _search = search;
        _metric = metric;
        _degree = degree;
        _nRows  = table->getNumberOfRows();
        _nCols  = table->getNumberOfColumns();
        if (_nRows == 0) return services::Status();

        _rows.set(const_cast<NumericTable *>(table), 0, _nRows);
        DAAL_CHECK_BLOCK_STATUS(_rows);
        _data                     = _rows.get();
        const FPType * const data = _data;
        // Non-finite values break the ordering the tree builders sort and partition by.
        finite = !data_management::internal::valuesAreNotFinite(data, _nRows * _nCols, false);
        if (!finite) return services::Status();

        _pointIndices.reset(_nRows);
        DAAL_CHECK_MALLOC(_pointIndices.get());
        for (size_t i = 0; i < _nRows; i++) _pointIndices[i] = static_cast<DAAL_INT>(i);

        const DAAL_INT nRows       = static_cast<DAAL_INT>(_nRows);
        const DAAL_INT maxLeafSize = static_cast<DAAL_INT>(leafSize > 0 ? leafSize : 1);
        // The HDBSCAN tree methods size the node arrays the same way.
        const size_t maxNodes = 4 * _nRows;
        DAAL_INT nextNode     = 0;

        if (_search == NeighborhoodSearch::kdTree)
        {
            DAAL_OVERFLOW_CHECK_BY_MULTIPLICATION(size_t, maxNodes, _nCols);
            _kdNodes.reset(maxNodes);
            _bboxLo.reset(maxNodes * _nCols);
            _bboxHi.reset(maxNodes * _nCols);
            DAAL_CHECK_MALLOC(_kdNodes.get() && _bboxLo.get() && _bboxHi.get());
            hdbscan::internal::buildKdTree<FPType, cpu>(data, _pointIndices.get(), 0, nRows, _nCols, _kdNodes.get(), nextNode, maxLeafSize,
                                                        _bboxLo.get(), _bboxHi.get());
            return services::Status();
        }

        _ballNodes.reset(maxNodes);
        DAAL_CHECK_MALLOC(_ballNodes.get());
        services::Status built;
        const services::Status metricStatus = hdbscan::internal::callWithLpDistance<FPType>(_metric, _degree, [&](const auto & dist) {
            built = hdbscan::internal::buildBallTree<FPType, cpu>(data, _pointIndices.get(), 0, nRows, _nCols, _ballNodes.get(), nextNode,
                                                                  maxLeafSize, dist);
            if (built) tightenRadii(data, nextNode, dist);
        });
        DAAL_CHECK_STATUS_VAR(metricStatus);
        return built;
    }

    /// Call `visit(j)` for every row `j` that may be within `eps` of `query`.
    ///
    /// @param[in] query Query row, length `nCols`
    /// @param[in] eps   Neighborhood radius as a distance, not in the powered form
    /// @param[in] visit Callable taking a row index
    template <typename Visit>
    void forEachCandidate(const FPType * query, FPType eps, const Visit & visit) const
    {
        if (_nRows == 0) return;
        // The bounds and the brute-force distance round differently; the margin keeps every true
        // neighbor and only adds candidates for the exact check.
        const FPType bound = eps + eps * treeRoundingMargin<FPType>;
        hdbscan::internal::callWithLpDistance<FPType>(_metric, _degree, [&](const auto & dist) {
            if (_search == NeighborhoodSearch::kdTree)
            {
                visitKd(query, bound, 0, dist, visit);
            }
            else
            {
                visitBall(query, bound, 0, dist, visit);
            }
        });
    }

    /// The rows the tree is built on, row-major.
    const FPType * data() const { return _data; }

private:
    /// Set each ball's radius to its largest direct distance from the center.
    ///
    /// `buildBallTree` takes the radius from block distances, which for euclidean come from the
    /// norm expansion and can round below the true distance.
    template <typename DistFunc>
    void tightenRadii(const FPType * data, DAAL_INT nodeCount, const DistFunc & dist)
    {
        daal::threader_for(static_cast<size_t>(nodeCount), 1, [&](size_t n) {
            hdbscan::internal::BallNode<FPType> & node = _ballNodes[n];
            const FPType * const center                = data + node.centerIdx * _nCols;
            FPType radius                              = FPType(0);
            for (DAAL_INT i = node.pointBegin; i < node.pointEnd; i++)
            {
                const FPType d = dist.template pointDist<cpu>(center, data + _pointIndices[i] * _nCols, _nCols);
                radius         = (d > radius) ? d : radius;
            }
            node.radius = radius;
        });
    }

    template <typename DistFunc, typename Visit>
    void visitKd(const FPType * query, FPType bound, DAAL_INT nodeIdx, const DistFunc & dist, const Visit & visit) const
    {
        const hdbscan::internal::KdNode<FPType> & node = _kdNodes[nodeIdx];
        const FPType lowerBound =
            dist.template bboxLowerBound<cpu>(query, _bboxLo.get() + nodeIdx * _nCols, _bboxHi.get() + nodeIdx * _nCols, _nCols);
        if (lowerBound > bound) return;
        if (node.splitDim < 0)
        {
            for (DAAL_INT i = node.pointBegin; i < node.pointEnd; i++) visit(static_cast<size_t>(_pointIndices[i]));
            return;
        }
        visitKd(query, bound, node.left, dist, visit);
        visitKd(query, bound, node.right, dist, visit);
    }

    template <typename DistFunc, typename Visit>
    void visitBall(const FPType * query, FPType bound, DAAL_INT nodeIdx, const DistFunc & dist, const Visit & visit) const
    {
        const hdbscan::internal::BallNode<FPType> & node = _ballNodes[nodeIdx];
        const FPType toCenter                            = dist.template pointDist<cpu>(query, _data + node.centerIdx * _nCols, _nCols);
        // Both distances round relative to their own size, which can exceed `eps` far from the data.
        if (toCenter - node.radius > bound + (toCenter + node.radius) * treeRoundingMargin<FPType>) return;
        if (node.left < 0)
        {
            for (DAAL_INT i = node.pointBegin; i < node.pointEnd; i++) visit(static_cast<size_t>(_pointIndices[i]));
            return;
        }
        visitBall(query, bound, node.left, dist, visit);
        visitBall(query, bound, node.right, dist, visit);
    }

    NeighborhoodSearch _search                         = NeighborhoodSearch::kdTree;
    algorithms::internal::PairwiseDistanceType _metric = algorithms::internal::PairwiseDistanceType::euclidean;
    double _degree                                     = 2.0;
    size_t _nRows                                      = 0;
    size_t _nCols                                      = 0;

    daal::internal::ReadRows<FPType, cpu> _rows;
    const FPType * _data = nullptr;
    services::internal::TArray<DAAL_INT, cpu> _pointIndices;
    services::internal::TArray<hdbscan::internal::KdNode<FPType>, cpu> _kdNodes;
    services::internal::TArray<FPType, cpu> _bboxLo;
    services::internal::TArray<FPType, cpu> _bboxHi;
    services::internal::TArray<hdbscan::internal::BallNode<FPType>, cpu> _ballNodes;
};

} // namespace internal
} // namespace dbscan
} // namespace algorithms
} // namespace daal

#endif
