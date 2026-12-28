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

#include <limits>
#include <vector>

#include "oneapi/dal/test/engine/common.hpp"
#include "src/algorithms/service_kernel_math.h"
#include "src/algorithms/hdbscan/hdbscan_tree_build.h"

namespace daal::algorithms::hdbscan::internal
{
static DAAL_INT ballTreeDepth(const std::vector<BallNode<double> > & nodes, DAAL_INT nodeIdx)
{
    const BallNode<double> & node = nodes[nodeIdx];
    if (node.left < 0) return 1;
    const DAAL_INT left  = ballTreeDepth(nodes, node.left);
    const DAAL_INT right = ballTreeDepth(nodes, node.right);
    return 1 + (left > right ? left : right);
}

TEST("ball tree stays logarithmically deep when the pivot split is uneven", "[unit]")
{
    // Splitting by the nearer pivot peels a single point off powers of two, and off the rows of
    // an identity matrix, whose Manhattan distances all tie.
    const DAAL_INT n    = 256;
    const bool identity = GENERATE(false, true);
    CAPTURE(identity);
    const size_t nCols = identity ? size_t(n) : 1;
    std::vector<double> data(n * nCols, 0.0);
    double power = 1.0;
    for (DAAL_INT i = 0; i < n; i++, power *= 2.0)
    {
        data[identity ? i * nCols + i : i] = identity ? 1.0 : power;
    }

    std::vector<DAAL_INT> pointIndices(n);
    for (DAAL_INT i = 0; i < n; i++) pointIndices[i] = i;
    std::vector<BallNode<double> > nodes(4 * n);
    DAAL_INT nextNode = 0;
    const services::Status status =
        buildBallTree<double, DAAL_BASE_CPU>(data.data(), pointIndices.data(), 0, n, nCols, nodes.data(), nextNode, 1, ManhattanDist<double> {});
    REQUIRE(status.ok());

    // A split leaves each side at least an eighth of the points, so the depth is at most
    // log(n) / log(8 / 7) + 1, about 43 here.
    REQUIRE(ballTreeDepth(nodes, 0) <= 44);
    std::vector<bool> seen(n, false);
    for (DAAL_INT i = 0; i < n; i++) seen[pointIndices[i]] = true;
    for (DAAL_INT i = 0; i < n; i++) REQUIRE(seen[i]);
}

TEST("ball tree split key stays ordered when both distances overflow", "[unit]")
{
    const double inf = std::numeric_limits<double>::infinity();
    REQUIRE(ballSplitKey<double, DAAL_BASE_CPU>(inf, inf) == 0.0);
    REQUIRE(ballSplitKey<double, DAAL_BASE_CPU>(inf, 1.0) == inf);
    REQUIRE(ballSplitKey<double, DAAL_BASE_CPU>(1.0, inf) == -inf);
    REQUIRE(ballSplitKey<double, DAAL_BASE_CPU>(1.0, 3.0) == -2.0);
}

TEST("ball tree median split orders points whose distances overflow", "[unit]")
{
    // Every distance from the center and the far pivot to the middle rows overflows, so their keys
    // would be inf - inf; the center must still go left of the far pivot.
    const double m     = 1.5e308;
    const DAAL_INT n   = 16;
    const size_t nCols = 2;
    std::vector<double> data(n * nCols);
    data[0] = m;
    data[1] = m;
    data[2] = -m;
    data[3] = -m;
    for (DAAL_INT i = 2; i < n; i++)
    {
        data[i * nCols]     = m;
        data[i * nCols + 1] = -m;
    }

    std::vector<DAAL_INT> pointIndices(n);
    for (DAAL_INT i = 0; i < n; i++) pointIndices[i] = i;
    std::vector<BallNode<double> > nodes(4 * n);
    DAAL_INT nextNode = 0;
    const services::Status status =
        buildBallTree<double, DAAL_BASE_CPU>(data.data(), pointIndices.data(), 0, n, nCols, nodes.data(), nextNode, 1, ManhattanDist<double> {});
    REQUIRE(status.ok());

    const DAAL_INT mid = nodes[nodes[0].left].pointEnd;
    REQUIRE(mid == n / 2);
    std::vector<DAAL_INT> position(n, -1);
    for (DAAL_INT i = 0; i < n; i++) position[pointIndices[i]] = i;
    for (DAAL_INT i = 0; i < n; i++) REQUIRE(position[i] >= 0);
    REQUIRE(position[1] < mid);
    REQUIRE(position[0] >= mid);
}

} // namespace daal::algorithms::hdbscan::internal
