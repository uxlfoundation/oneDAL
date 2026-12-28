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

} // namespace daal::algorithms::hdbscan::internal
