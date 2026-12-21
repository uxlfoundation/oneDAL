/* file: gbt_model.cpp */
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
//  Implementation of the class defining the gradient boosted trees model
//--
*/

#include <cstring>
#include "src/threading/threading.h"
#include "services/daal_defines.h"
#include "src/algorithms/dtrees/gbt/gbt_model_impl.h"

using namespace daal::data_management;
using namespace daal::services;

namespace daal
{
namespace algorithms
{
namespace gbt
{
namespace internal
{
typedef gbt::internal::ModelImpl::TreeType::NodeType::Leaf TLeaf;

int GbtDecisionTree::serializationTag()
{
    return _desc.tag();
}
int GbtDecisionTree::getSerializationTag() const
{
    return _desc.tag();
}
static data_management::SerializationIface * creatorGbtDecisionTree()
{
    return new GbtDecisionTree();
}
data_management::SerializationDesc GbtDecisionTree::_desc(creatorGbtDecisionTree, SERIALIZATION_GBT_DECISION_TREE_ID);

bool CompactTreePlan::pack(const GbtDecisionTree & tree, size_t idx, size_t depth, size_t dst, size_t limit, size_t & cursor)
{
    if (!idx || idx > tree.getNumberOfNodes() || depth > 64) return false;
    const float value = tree.getSplitPoints()[idx - 1];
    const size_t left = depth < tree.getNumDenseLayers() ? 2 * idx : tree.getLeftChildIndexes()[idx - 1];
    if (depth == size_t(tree.getMaxLvl()) || left == idx)
    {
        nodes[dst] = { 0, value };
        return true;
    }
    const size_t f     = tree.getFeatureIndexesForSplit()[idx - 1];
    const size_t child = cursor;
    if (f >= columns || !Node::canEncode(f, child - dst) || child + 2 > limit) return false;
    auto split = Node::split(f, child - dst, value);
    // The feature occupies bits 0..14. Bit 15 is the direction for missing input.
    if (tree.getDefaultLeftForSplit()[idx - 1] != 1) split.bits |= Node::missingRight;
    // Dense padding repeats a leaf across the last level. Fold the pair before
    // writing temporary nodes, retaining distinct signed zeros.
    if (depth + 1 == size_t(tree.getMaxLvl()))
    {
        if (!left || left >= tree.getNumberOfNodes() || depth >= 64) return false;
        const auto pair = tree.getSplitPoints() + left - 1;
        if (std::memcmp(pair, pair + 1, sizeof(float)) == 0)
        {
            nodes[dst] = { 0, pair[0] };
        }
        else
        {
            nodes[dst]       = split;
            nodes[child]     = { 0, pair[0] };
            nodes[child + 1] = { 0, pair[1] };
            cursor += 2;
        }
        return true;
    }
    cursor += 2;
    if (!pack(tree, left, depth + 1, child, limit, cursor) || !pack(tree, left + 1, depth + 1, child + 1, limit, cursor)) return false;
    if (!nodes[child].bits && !nodes[child + 1].bits && std::memcmp(&nodes[child].value, &nodes[child + 1].value, sizeof(float)) == 0)
    {
        nodes[dst] = nodes[child];
        cursor     = child;
    }
    else
        nodes[dst] = split;
    return true;
}

// Concurrent readers use the original tree tables until publication. Like the tables,
// the plan is invalidated only under exclusive access to the model.
const CompactTreePlan * ModelImpl::compactPlan(size_t columns) const
{
    auto ready = _compact.get([&]() -> std::unique_ptr<CompactTreePlan> {
        const size_t count = numberOfTrees();
        if (!count || count > INT32_MAX) return nullptr;
        constexpr size_t maxBlocks = 64;
        const size_t nBlocks       = count < 1024 ? 1 : std::min(maxBlocks, std::min(count / 128, size_t(daal::threader_get_threads_number())));
        if (!nBlocks) return nullptr;
        size_t offsets[maxBlocks + 1] = {};
        size_t sizes[maxBlocks]       = {};
        size_t capacity               = 0;
        size_t work                   = 0;
        // Reserve disjoint upper bounds. Packing can collapse equal leaves within a block.
        for (size_t b = 0; b < nBlocks; ++b)
        {
            for (size_t i = b * count / nBlocks; i < (b + 1) * count / nBlocks; ++i)
            {
                const auto tree = at(i);
                if (!tree || !tree->getNumberOfNodes() || tree->getNumberOfNodes() > INT32_MAX - capacity) return nullptr;
                capacity += tree->getNumberOfNodes();
                work += CompactTreePlan::treeWork(*tree);
            }
            offsets[b + 1] = capacity;
        }
        std::unique_ptr<CompactTreePlan> plan(new (std::nothrow) CompactTreePlan);
        if (!plan) return nullptr;
        plan->work    = work;
        plan->columns = columns;
        plan->count   = count;
        plan->nodes.reset(new (std::nothrow) CompactTreePlan::Node[capacity]);
        plan->roots.reset(new (std::nothrow) uint32_t[count]);
        if (!plan->nodes || !plan->roots) return nullptr;
        const auto packBlock = [&](size_t b, size_t) {
            size_t cursor      = offsets[b];
            const size_t limit = offsets[b + 1];
            for (size_t i = b * count / nBlocks; i < (b + 1) * count / nBlocks; ++i)
            {
                if (cursor >= limit) return;
                const size_t root = cursor++;
                plan->roots[i]    = root;
                if (!plan->pack(*at(i), 1, 0, root, limit, cursor)) return;
            }
            sizes[b] = cursor - offsets[b];
        };
        if (nBlocks == 1)
            packBlock(0, 0);
        else
            daal::static_threader_for(nBlocks, packBlock);
        for (size_t b = 0; b < nBlocks; ++b)
        {
            if (!sizes[b]) return nullptr;
            plan->used += sizes[b];
        }
        return plan;
    });
    return ready && ready->columns == columns ? ready : nullptr;
}

size_t ModelImpl::numberOfTrees() const
{
    return ImplType::size();
}

void ModelImpl::traverseDF(size_t iTree, algorithms::regression::TreeNodeVisitor & visitor) const
{
    if (iTree >= size()) return;

    const GbtDecisionTree & gbtTree = *at(iTree);

    const ModelFPType * splitPoints        = gbtTree.getSplitPoints();
    const FeatureIndexType * splitFeatures = gbtTree.getFeatureIndexesForSplit();

    auto onSplitNodeFunc = [&splitPoints, &splitFeatures, &visitor](size_t iRowInTable, size_t level) -> bool {
        return visitor.onSplitNode(level, splitFeatures[iRowInTable], splitPoints[iRowInTable]);
    };

    auto onLeafNodeFunc = [&splitPoints, &visitor](size_t iRowInTable, size_t level) -> bool {
        return visitor.onLeafNode(level, splitPoints[iRowInTable]);
    };

    traverseGbtDF(0, 0, gbtTree, onSplitNodeFunc, onLeafNodeFunc);
}

void ModelImpl::traverseBF(size_t iTree, algorithms::regression::TreeNodeVisitor & visitor) const
{
    if (iTree >= size()) return;

    const GbtDecisionTree & gbtTree = *at(iTree);

    const ModelFPType * splitPoints        = gbtTree.getSplitPoints();
    const FeatureIndexType * splitFeatures = gbtTree.getFeatureIndexesForSplit();

    auto onSplitNodeFunc = [&splitFeatures, &splitPoints, &visitor](size_t iRowInTable, size_t level) -> bool {
        return visitor.onSplitNode(level, splitFeatures[iRowInTable], splitPoints[iRowInTable]);
    };

    auto onLeafNodeFunc = [&splitPoints, &visitor](size_t iRowInTable, size_t level) -> bool {
        return visitor.onLeafNode(level, splitPoints[iRowInTable]);
    };

    NodeIdxArray aCur;  //nodes of current layer
    NodeIdxArray aNext; //nodes of next layer

    aCur.push_back(0);

    traverseGbtBF(0, aCur, aNext, gbtTree, onSplitNodeFunc, onLeafNodeFunc);
}

void ModelImpl::traverseBFS(size_t iTree, tree_utils::regression::TreeNodeVisitor & visitor) const
{
    if (iTree >= size()) return;

    const GbtDecisionTree & gbtTree = *at(iTree);

    const ModelFPType * splitPoints        = gbtTree.getSplitPoints();
    const FeatureIndexType * splitFeatures = gbtTree.getFeatureIndexesForSplit();
    const int * nodeSamplesCount           = getNodeSampleCount(iTree);
    const double * imp                     = getImpVals(iTree);

    auto onSplitNodeFunc = [&splitFeatures, &splitPoints, &nodeSamplesCount, &imp, &visitor](size_t iRowInTable, size_t level) -> bool {
        tree_utils::SplitNodeDescriptor descSplit;

        descSplit.impurity         = imp != nullptr ? imp[iRowInTable] : 0;
        descSplit.nNodeSampleCount = nodeSamplesCount != nullptr ? (size_t)(nodeSamplesCount[iRowInTable]) : 0;
        descSplit.featureIndex     = splitFeatures[iRowInTable];
        descSplit.featureValue     = splitPoints[iRowInTable];
        descSplit.level            = level;
        return visitor.onSplitNode(descSplit);
    };

    auto onLeafNodeFunc = [&splitPoints, &nodeSamplesCount, &imp, &visitor](size_t iRowInTable, size_t level) -> bool {
        tree_utils::regression::LeafNodeDescriptor descLeaf;

        descLeaf.impurity         = imp != nullptr ? imp[iRowInTable] : 0;
        descLeaf.nNodeSampleCount = nodeSamplesCount != nullptr ? (size_t)(nodeSamplesCount[iRowInTable]) : 0;
        descLeaf.level            = level;
        descLeaf.response         = splitPoints[iRowInTable];
        return visitor.onLeafNode(descLeaf);
    };

    NodeIdxArray aCur;  //nodes of current layer
    NodeIdxArray aNext; //nodes of next layer

    aCur.push_back(0);

    traverseGbtBF(0, aCur, aNext, gbtTree, onSplitNodeFunc, onLeafNodeFunc);
}

void ModelImpl::traverseDFS(size_t iTree, tree_utils::regression::TreeNodeVisitor & visitor) const
{
    if (iTree >= size()) return;

    const GbtDecisionTree & gbtTree = *at(iTree);

    const ModelFPType * splitPoints        = gbtTree.getSplitPoints();
    const FeatureIndexType * splitFeatures = gbtTree.getFeatureIndexesForSplit();
    const int * nodeSamplesCount           = getNodeSampleCount(iTree);
    const double * imp                     = getImpVals(iTree);

    auto onSplitNodeFunc = [&splitFeatures, &splitPoints, &nodeSamplesCount, &imp, &visitor](size_t iRowInTable, size_t level) -> bool {
        tree_utils::SplitNodeDescriptor descSplit;

        descSplit.impurity         = imp != nullptr ? imp[iRowInTable] : 0;
        descSplit.nNodeSampleCount = nodeSamplesCount != nullptr ? (size_t)(nodeSamplesCount[iRowInTable]) : 0;
        descSplit.featureIndex     = splitFeatures[iRowInTable];
        descSplit.featureValue     = splitPoints[iRowInTable];
        descSplit.level            = level;
        return visitor.onSplitNode(descSplit);
    };

    auto onLeafNodeFunc = [&splitPoints, &nodeSamplesCount, &imp, &visitor](size_t iRowInTable, size_t level) -> bool {
        tree_utils::regression::LeafNodeDescriptor descLeaf;

        descLeaf.impurity         = imp != nullptr ? imp[iRowInTable] : 0;
        descLeaf.nNodeSampleCount = nodeSamplesCount != nullptr ? (size_t)(nodeSamplesCount[iRowInTable]) : 0;
        descLeaf.level            = level;
        descLeaf.response         = splitPoints[iRowInTable];
        return visitor.onLeafNode(descLeaf);
    };

    traverseGbtDF(0, 0, gbtTree, onSplitNodeFunc, onLeafNodeFunc);
}

services::Status ModelImpl::treeToTable(TreeType & t, gbt::internal::GbtDecisionTree ** pTbl,
                                        services::SharedPtr<HomogenNumericTable<double> > & pTblImp,
                                        services::SharedPtr<HomogenNumericTable<int> > & pTblSmplCnt, size_t nFeat)
{
    return t.convertGbtTreeToTable(pTbl, pTblImp, pTblSmplCnt, nFeat);
}

void ModelImpl::add(gbt::internal::GbtDecisionTree * pTbl, services::SharedPtr<HomogenNumericTable<double> > pTblImp,
                    services::SharedPtr<HomogenNumericTable<int> > pTblSmplCnt)
{
    _compact.reset();
    DAAL_ASSERT(pTbl);
    DAAL_ASSERT(pTblImp);
    DAAL_ASSERT(pTblSmplCnt);

    _nTree.inc();

    _serializationData->push_back(SerializationIfacePtr(pTbl));
    _impurityTables->push_back(pTblImp);
    _nNodeSampleTables->push_back(pTblSmplCnt);
}

ModelImpl::~ModelImpl()
{
    destroy();
}

size_t ModelImpl::size() const
{
    return super::size();
}

bool ModelImpl::reserve(const size_t nTrees)
{
    _compact.reset();
    return super::reserve(nTrees);
}

bool ModelImpl::resize(const size_t nTrees)
{
    _compact.reset();
    return super::resize(nTrees);
}

void ModelImpl::clear()
{
    _compact.reset();
    super::clear();
}

void ModelImpl::destroy()
{
    _compact.reset();
    super::destroy();
}

bool ModelImpl::nodeIsLeaf(FeatureIndexType nodeIndex, const GbtDecisionTree & gbtTree)
{
    const FeatureIndexType * leftChildIndexes = gbtTree.getLeftChildIndexes();
    const ModelFPType * splitPoints           = gbtTree.getSplitPoints();
    FeatureIndexType leftId                   = leftChildIndexes[nodeIndex - 1];
    if (leftId == nodeIndex)
    {
        return true;
    }
    const FeatureIndexType * splitFeatures = gbtTree.getFeatureIndexesForSplit();
    return (splitPoints[leftId - 1] == splitPoints[nodeIndex - 1] && splitFeatures[leftId - 1] == splitFeatures[nodeIndex - 1]);
}

void ModelImpl::decisionTreeToGbtTree(const DecisionTreeTable & tree, GbtDecisionTree & newTree)
{
    const size_t nLvls        = newTree.getMaxLvl();
    const size_t nDenseLayers = newTree.getNumDenseLayers();

    using NodeType = const dtrees::internal::DecisionTreeNode *;
    services::Collection<NodeType> sonsArr(newTree.getNumberOfNodes() + 1);
    services::Collection<NodeType> parentsArr(newTree.getNumberOfNodes() + 1);
    NodeType arr = (const NodeType)tree.getArray();

    NodeType * sons    = sonsArr.data();
    NodeType * parents = parentsArr.data();

    ModelFPType * const splitPoints           = newTree.getSplitPoints();
    FeatureIndexType * const leftChildIndexes = newTree.getLeftChildIndexes();
    FeatureIndexType * const featureIndexes   = newTree.getFeatureIndexesForSplit();
    ModelFPType * const nodeCoverValues       = newTree.getNodeCoverValues();
    int * const defaultLeft                   = newTree.getDefaultLeftForSplit();

    for (size_t i = 0; i < newTree.getNumberOfNodes(); ++i)
    {
        sons[i]    = nullptr;
        parents[i] = nullptr;
    }

    size_t nParents             = 1;
    parents[0]                  = arr;
    FeatureIndexType idxInTable = 0;
    FeatureIndexType idxChild   = 2;

    for (size_t lvl = 0; lvl < nLvls + 1; ++lvl)
    {
        size_t nSons = 0;
        for (size_t iParent = 0; iParent < nParents; ++iParent)
        {
            const dtrees::internal::DecisionTreeNode * p = parents[iParent];

            if (p->isSplit())
            {
                sons[nSons++]               = arr + p->leftIndexOrClass;
                sons[nSons++]               = arr + p->leftIndexOrClass + 1;
                featureIndexes[idxInTable]  = p->featureIndex;
                nodeCoverValues[idxInTable] = p->cover;
                defaultLeft[idxInTable]     = p->defaultLeft;
                DAAL_ASSERT(featureIndexes[idxInTable] >= 0);
                splitPoints[idxInTable] = p->featureValueOrResponse;

                leftChildIndexes[idxInTable] = idxChild;
                idxChild += 2;
            }
            else
            {
                if (lvl < std::min(nDenseLayers, nLvls))
                {
                    sons[nSons++]                = p;
                    sons[nSons++]                = p;
                    featureIndexes[idxInTable]   = 0;
                    nodeCoverValues[idxInTable]  = p->cover;
                    defaultLeft[idxInTable]      = 0;
                    splitPoints[idxInTable]      = p->featureValueOrResponse;
                    leftChildIndexes[idxInTable] = idxChild;
                    featureIndexes[idxInTable]   = 0;
                    idxChild += 2;
                }
                else
                {
                    featureIndexes[idxInTable]   = 0;
                    nodeCoverValues[idxInTable]  = p->cover;
                    defaultLeft[idxInTable]      = 0;
                    splitPoints[idxInTable]      = p->featureValueOrResponse;
                    leftChildIndexes[idxInTable] = idxInTable + 1;
                }
            }
            idxInTable++;
        }
        swap(parents, sons);
        nParents = nSons;
    }
}

services::Status ModelImpl::convertDecisionTreesToGbtTrees(data_management::DataCollectionPtr & serializationData)
{
    services::Status s;
    const size_t size                          = serializationData->size();
    data_management::DataCollection * newTrees = new data_management::DataCollection();
    DAAL_CHECK_MALLOC(newTrees)
    for (size_t i = 0; i < size; ++i)
    {
        const DecisionTreeTable & tree = *(DecisionTreeTable *)(*(serializationData))[i].get();
        GbtDecisionTree * newTree      = allocateGbtTree(tree);
        decisionTreeToGbtTree(tree, *newTree);
        newTrees->push_back(SerializationIfacePtr(newTree));
    }
    serializationData.reset(newTrees);
    return s;
}

void ModelImpl::describe(const dtrees::internal::DecisionTreeNode * arr, size_t idx, TreeLayout & layout, size_t depth)
{
    layout.visit(depth);
    if (arr[idx].isSplit())
    {
        describe(arr, arr[idx].leftIndexOrClass, layout, depth + 1);
        describe(arr, arr[idx].leftIndexOrClass + 1, layout, depth + 1);
    }
}

const GbtDecisionTree * ModelImpl::at(const size_t idx) const
{
    auto * const rawTree = (*super::_serializationData)[idx].get();
    return static_cast<const GbtDecisionTree *>(rawTree);
}

} // namespace internal
} // namespace gbt
} // namespace algorithms
} // namespace daal
