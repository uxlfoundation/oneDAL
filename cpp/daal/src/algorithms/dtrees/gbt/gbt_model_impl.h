/* file: gbt_model_impl.h */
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

#ifndef __GBT_MODEL_IMPL__
#define __GBT_MODEL_IMPL__

#include "src/algorithms/dtrees/dtrees_model_impl.h"
#include "algorithms/regression/tree_traverse.h"
#include "algorithms/tree_utils/tree_utils_regression.h"
#include "src/algorithms/dtrees/dtrees_model_impl_common.h"
#include "src/services/service_arrays.h"
#include <atomic>

using namespace daal::data_management;

namespace daal
{
namespace algorithms
{
namespace gbt
{
namespace internal
{
typedef uint32_t FeatureIndexType;
typedef float ModelFPType;
typedef services::Collection<size_t> NodeIdxArray;

// The number of layers for which tree is stored in full binary format (by creating dummy nodes)
// This is required to maintain condition that children of node idx are located at nodes 2 * idx and 2 * idx + 1
// Nodes on deeper levels (if they exist) will be stored in sparse format
// TODO: add an option to control this parameter
constexpr size_t defaultNumDenseLayers = 10;

struct TreeLayout
{
    size_t depth                            = 0;
    size_t nodes                            = 0;
    size_t level[defaultNumDenseLayers + 1] = {};

    void visit(size_t d)
    {
        depth = std::max(depth, d);
        ++nodes;
        if (d <= defaultNumDenseLayers) ++level[d];
    }

    // Below half occupancy, store explicit children instead of duplicating the leaves.
    size_t denseLayers() const
    {
        constexpr size_t minDenseLayers = 6;
        size_t d                        = std::min(depth, defaultNumDenseLayers);
        while (d > minDenseLayers && level[d] < (size_t(1) << (d - 1))) --d;
        return d;
    }

    size_t storage(size_t dense) const
    {
        size_t count = nodes;
        for (size_t d = 0; d <= dense; ++d) count += (size_t(1) << d) - level[d];
        return count;
    }
};

template <typename T>
void swap(T & t1, T & t2)
{
    T tmp = t1;
    t1    = t2;
    t2    = tmp;
}

class GbtDecisionTree : public SerializationIface
{
public:
    DECLARE_SERIALIZABLE();
    using SplitPointType             = HomogenNumericTable<ModelFPType>;
    using NodeCoverType              = HomogenNumericTable<ModelFPType>;
    using FeatureIndexesForSplitType = HomogenNumericTable<FeatureIndexType>;
    using defaultLeftForSplitType    = HomogenNumericTable<int>;
    using leftChildIndexType         = HomogenNumericTable<FeatureIndexType>;

    GbtDecisionTree(const size_t nNodes, const size_t maxLvl, const size_t numDenseLayers)
        : _nNodes(nNodes),
          _maxLvl(maxLvl),
          _numDenseLayers(numDenseLayers),
          _splitPoints(SplitPointType::create(1, nNodes, NumericTableIface::doAllocate)),
          _featureIndexes(FeatureIndexesForSplitType::create(1, nNodes, NumericTableIface::doAllocate)),
          _nodeCoverValues(NodeCoverType::create(1, nNodes, NumericTableIface::doAllocate)),
          _defaultLeft(defaultLeftForSplitType::create(1, nNodes, NumericTableIface::doAllocate)),
          _leftChildIndexes(leftChildIndexType::create(1, nNodes, NumericTableIface::doAllocate)),
          nNodeSplitFeature(),
          CoverFeature(),
          GainFeature()
    {}

    // for serialization only
    GbtDecisionTree() : _nNodes(0), _maxLvl(0), _numDenseLayers(0) {}

    ModelFPType * getSplitPoints() { return _splitPoints->getArray(); }

    FeatureIndexType * getFeatureIndexesForSplit() { return _featureIndexes->getArray(); }

    FeatureIndexType * getLeftChildIndexes() { return _leftChildIndexes->getArray(); }

    int * getDefaultLeftForSplit() { return _defaultLeft->getArray(); }

    const ModelFPType * getSplitPoints() const { return _splitPoints->getArray(); }

    const FeatureIndexType * getFeatureIndexesForSplit() const { return _featureIndexes->getArray(); }

    const FeatureIndexType * getLeftChildIndexes() const { return _leftChildIndexes->getArray(); }

    ModelFPType * getNodeCoverValues() { return _nodeCoverValues->getArray(); }

    const ModelFPType * getNodeCoverValues() const { return _nodeCoverValues->getArray(); }

    const int * getDefaultLeftForSplit() const { return _defaultLeft->getArray(); }

    size_t getNumberOfNodes() const { return _nNodes; }

    size_t * getArrayNumSplitFeature() { return nNodeSplitFeature.data(); }

    const size_t * getArrayNumSplitFeature() const { return nNodeSplitFeature.data(); }

    size_t * getArrayCoverFeature() { return CoverFeature.data(); }

    const size_t * getArrayCoverFeature() const { return CoverFeature.data(); }

    services::Collection<size_t> getCoverFeature() { return CoverFeature; }

    const services::Collection<size_t> & getCoverFeature() const { return CoverFeature; }

    double * getArrayGainFeature() { return GainFeature.data(); }

    const double * getArrayGainFeature() const { return GainFeature.data(); }

    FeatureIndexType getMaxLvl() const { return _maxLvl; }

    size_t getNumDenseLayers() const { return _numDenseLayers; }

    // recursive build of tree (breadth-first)
    template <typename NodeType, typename NodeBase>
    static services::Status internalTreeToGbtDecisionTree(const NodeBase & root, const size_t nNodes, const size_t nLvls, const size_t nDenseLayers,
                                                          GbtDecisionTree * tree, double * impVals, int * nNodeSamplesVals, size_t countFeature)
    {
        using SplitType = const typename NodeType::Split *;
        services::Collection<SplitType> sonsArr(nNodes + 1);
        services::Collection<SplitType> parentsArr(nNodes + 1);

        SplitType * sons    = sonsArr.data();
        SplitType * parents = parentsArr.data();

        ModelFPType * const splitPoints           = tree->getSplitPoints();
        FeatureIndexType * const featureIndexes   = tree->getFeatureIndexesForSplit();
        FeatureIndexType * const leftChildIndexes = tree->getLeftChildIndexes();

        for (size_t i = 0; i < nNodes; ++i)
        {
            sons[i]    = nullptr;
            parents[i] = nullptr;
        }

        tree->nNodeSplitFeature.resize(countFeature);
        tree->CoverFeature.resize(countFeature);
        tree->GainFeature.resize(countFeature);

        for (size_t i = 0; i < countFeature; ++i)
        {
            tree->nNodeSplitFeature[i] = 0;
            tree->CoverFeature[i]      = 0;
            tree->GainFeature[i]       = 0;
        }

        size_t nParents           = 1;
        parents[0]                = NodeType::castSplit(&root);
        size_t idxInTable         = 0;
        FeatureIndexType idxChild = 2;
        for (size_t lvl = 0; lvl < nLvls + 1; ++lvl)
        {
            size_t nSons = 0;
            for (size_t iParent = 0; iParent < nParents; ++iParent)
            {
                const typename NodeType::Split * p = parents[iParent];
                if (p->isSplit())
                {
                    tree->nNodeSplitFeature[p->featureIdx] += 1;
                    tree->CoverFeature[p->featureIdx] += p->count;
                    tree->GainFeature[p->featureIdx] -= p->impurity - p->left()->impurity - p->right()->impurity;

                    sons[nSons++]              = NodeType::castSplit(p->left());
                    sons[nSons++]              = NodeType::castSplit(p->right());
                    featureIndexes[idxInTable] = p->featureIdx;

                    leftChildIndexes[idxInTable] = idxChild;
                    idxChild += 2;
                }
                else
                {
                    if (lvl < std::min(nDenseLayers, nLvls))
                    {
                        sons[nSons++]              = p;
                        sons[nSons++]              = p;
                        featureIndexes[idxInTable] = 0;

                        leftChildIndexes[idxInTable] = idxChild;
                        idxChild += 2;
                    }
                    else
                    {
                        featureIndexes[idxInTable]   = 0;
                        leftChildIndexes[idxInTable] = idxInTable + 1;
                    }
                }
                DAAL_ASSERT(featureIndexes[idxInTable] >= 0);
                nNodeSamplesVals[idxInTable]               = (int)p->count;
                impVals[idxInTable]                        = p->impurity;
                splitPoints[idxInTable]                    = p->featureValue;
                tree->getDefaultLeftForSplit()[idxInTable] = 0;
                idxInTable++;
            }

            swap(parents, sons);
            nParents = nSons;
        }
        return services::Status();
    }

protected:
    template <typename Archive, bool onDeserialize>
    services::Status serialImpl(Archive * arch)
    {
        int daalVersion = INTEL_DAAL_VERSION;
        if constexpr (onDeserialize)
        {
            daalVersion = COMPUTE_DAAL_VERSION(arch->getMajorVersion(), arch->getMinorVersion(), arch->getUpdateVersion());
        }

        arch->set(_nNodes);
        arch->set(_maxLvl);

        arch->setSharedPtrObj(_splitPoints);
        arch->setSharedPtrObj(_featureIndexes);
        arch->setSharedPtrObj(_nodeCoverValues);
        arch->setSharedPtrObj(_defaultLeft);
        arch->setSharedPtrObj(_leftChildIndexes);

        // Older archives do not store the number of dense layers, their trees were built with defaultNumDenseLayers
        if (daalVersion >= COMPUTE_DAAL_VERSION(2026, 3, 0))
            arch->set(_numDenseLayers);
        else
            _numDenseLayers = defaultNumDenseLayers;

        return services::Status();
    }

protected:
    // Total number of nodes in the tree
    size_t _nNodes;
    // The number of layers for which tree is stored in full binary format
    size_t _numDenseLayers;
    // The maximum depth of the tree
    FeatureIndexType _maxLvl;
    // Values of splits
    services::SharedPtr<SplitPointType> _splitPoints;
    // Indexes of features used for split
    services::SharedPtr<FeatureIndexesForSplitType> _featureIndexes;
    // Total number of samples (or sum of sample weights) that go through this node
    services::SharedPtr<NodeCoverType> _nodeCoverValues;
    // Stores info about where should we go to left or right child in case value is missing
    services::SharedPtr<defaultLeftForSplitType> _defaultLeft;
    // Idx of left child node, for leaves it's filled with idx of current node
    services::SharedPtr<leftChildIndexType> _leftChildIndexes;
    services::Collection<size_t> nNodeSplitFeature;
    services::Collection<size_t> CoverFeature;
    services::Collection<double> GainFeature;
};

template <typename TNodeType, typename TAllocator = dtrees::internal::ChunkAllocator<TNodeType> >
class GbtTreeImpl : public dtrees::internal::TreeImpl<TNodeType, TAllocator>
{
private:
    typedef dtrees::internal::TreeImpl<TNodeType, TAllocator> super;

public:
    typedef TAllocator Allocator;
    typedef TNodeType NodeType;

    services::Status convertGbtTreeToTable(GbtDecisionTree ** pTbl, services::SharedPtr<HomogenNumericTable<double> > & pTblImp,
                                           services::SharedPtr<HomogenNumericTable<int> > & pTblSmplCnt, size_t nFeature) const
    {
        TreeLayout layout;
        describe(*super::top(), layout, 0);
        const size_t nLvls        = layout.depth;
        const size_t nDenseLayers = layout.denseLayers();
        const size_t nNodes       = layout.storage(nDenseLayers);
        services::Status status;
        *pTbl       = new GbtDecisionTree(nNodes, nLvls, nDenseLayers);
        pTblImp     = HomogenNumericTable<double>::create(1, nNodes, NumericTable::doAllocate);
        pTblSmplCnt = HomogenNumericTable<int>::create(1, nNodes, NumericTable::doAllocate);

        if (!(*pTbl) || !pTblImp || !pTblSmplCnt)
        {
            status = services::Status(services::ErrorMemoryAllocationFailed);
        }

        if (super::top())
        {
            status |= GbtDecisionTree::internalTreeToGbtDecisionTree<TNodeType, typename TNodeType::Base>(
                *super::top(), nNodes, nLvls, nDenseLayers, *pTbl, pTblImp->getArray(), pTblSmplCnt->getArray(), nFeature);
        }

        return status;
    }

protected:
    void describe(const typename TNodeType::Base & node, TreeLayout & layout, size_t depth) const
    {
        layout.visit(depth);
        const auto p = TNodeType::castSplit(&node);
        if (p->isSplit())
        {
            describe(*p->left(), layout, depth + 1);
            describe(*p->right(), layout, depth + 1);
        }
    }
};

template <typename Allocator = dtrees::internal::ChunkAllocator<dtrees::internal::TreeNodeRegression<RegressionFPType> > >
using TreeImpRegression = GbtTreeImpl<dtrees::internal::TreeNodeRegression<RegressionFPType>, Allocator>;

template <typename Allocator = dtrees::internal::ChunkAllocator<dtrees::internal::TreeNodeClassification<ClassificationFPType> > >
using TreeImpClassification = GbtTreeImpl<dtrees::internal::TreeNodeClassification<ClassificationFPType>, Allocator>;

struct DecisionTreeNode
{
    size_t dimension;
    size_t leftIndexOrClass;
    double cutPointOrDependantVariable;
};

class DecisionTreeTable : public data_management::AOSNumericTable
{
public:
    DecisionTreeTable(size_t rowCount, services::Status & st) : data_management::AOSNumericTable(sizeof(DecisionTreeNode), 3, rowCount, st)
    {
        setFeature<size_t>(0, DAAL_STRUCT_MEMBER_OFFSET(DecisionTreeNode, dimension));
        setFeature<size_t>(1, DAAL_STRUCT_MEMBER_OFFSET(DecisionTreeNode, leftIndexOrClass));
        setFeature<double>(2, DAAL_STRUCT_MEMBER_OFFSET(DecisionTreeNode, cutPointOrDependantVariable));
        st |= allocateDataMemory();
    }
    DecisionTreeTable(services::Status & st) : DecisionTreeTable(0, st) {}
};

typedef services::SharedPtr<DecisionTreeTable> DecisionTreeTablePtr;
typedef services::SharedPtr<const DecisionTreeTable> DecisionTreeTableConstPtr;

struct CompactTreePlan
{
    using Node = dtrees::internal::CompactNode;
    // Packing writes each reachable node. Default-initialize to avoid zeroing capacity on the calling thread.
    struct NodeConstruction : services::internal::DoConstruct<Node, DAAL_BASE_CPU>
    {
        static void construct(Node * first, Node * last)
        {
            for (; first != last; ++first) ::new (static_cast<void *>(first)) Node;
        }
    };
    services::internal::TArray<Node, DAAL_BASE_CPU, NodeConstruction> nodes;
    services::internal::TArray<uint32_t, DAAL_BASE_CPU> roots;
    size_t count   = 0;
    size_t columns = 0;
    size_t used    = 0;
    size_t work    = 0;

    // Estimate traversal cost independently of the number of duplicated leaves.
    static size_t treeWork(const GbtDecisionTree & tree)
    {
        const size_t depth = std::min<size_t>(tree.getMaxLvl(), defaultNumDenseLayers);
        return std::max(tree.getNumberOfNodes(), (size_t(1) << (depth + 1)) - 1);
    }
    bool pack(const GbtDecisionTree & tree, size_t idx, size_t depth, size_t dst, size_t limit, size_t & cursor);
};

class ModelImpl : protected dtrees::internal::ModelImpl
{
public:
    const CompactTreePlan * compactPlan(size_t columns) const;

    bool useCompactBatch(size_t count) const
    {
        if (count < 1024 || count > INT32_MAX) return false;
        constexpr size_t minWork = (size_t(1) << 9) - 1;
        const auto plan          = _compact.peek();
        if (plan && plan->count == count) return plan->work / count >= minWork;
        size_t work = 0;
        for (size_t i = 0; i < count; ++i)
        {
            const auto tree = at(i);
            if (!tree) return false;
            work += CompactTreePlan::treeWork(*tree);
        }
        return work / count >= minWork;
    }

private:
    mutable dtrees::internal::PredictionCache<CompactTreePlan> _compact;

public:
    using ImplType = dtrees::internal::ModelImpl;
    using TreeType = gbt::internal::TreeImpRegression<>;
    using super    = dtrees::internal::ModelImpl;

    ModelImpl()                                    = default;
    ModelImpl(const ModelImpl & other)             = default;
    ModelImpl & operator=(const ModelImpl & other) = default;

    ~ModelImpl() override;
    size_t size() const;
    bool reserve(const size_t nTrees);
    bool resize(const size_t nTrees);
    void clear();

    const GbtDecisionTree * at(const size_t idx) const;

    static void decisionTreeToGbtTree(const DecisionTreeTable & tree, GbtDecisionTree & gbtTree);
    static services::Status convertDecisionTreesToGbtTrees(data_management::DataCollectionPtr & serializationData);

    // Methods common for regression or classification model, not virtual!!!
    size_t numberOfTrees() const;
    void traverseDF(size_t iTree, algorithms::regression::TreeNodeVisitor & visitor) const;
    void traverseBF(size_t iTree, algorithms::regression::TreeNodeVisitor & visitor) const;
    void add(gbt::internal::GbtDecisionTree * pTbl, services::SharedPtr<HomogenNumericTable<double> > pTblImp,
             services::SharedPtr<HomogenNumericTable<int> > pTblSmplCnt);
    void traverseDFS(size_t iTree, tree_utils::regression::TreeNodeVisitor & visitor) const;
    void traverseBFS(size_t iTree, tree_utils::regression::TreeNodeVisitor & visitor) const;
    static services::Status treeToTable(TreeType & t, gbt::internal::GbtDecisionTree ** pTbl,
                                        services::SharedPtr<HomogenNumericTable<double> > & pTblImp,
                                        services::SharedPtr<HomogenNumericTable<int> > & pTblSmplCnt, size_t nFeature);

    /**
     * \brief Return true if a node is leaf
     *
     * \param idx     1-based index to the node array
     * \param gbtTree tree containing nodes
     * \return true   if the node is a leaf, false otherwise
     */
    static bool nodeIsLeaf(FeatureIndexType idx, const GbtDecisionTree & gbtTree);

protected:
    static void describe(const dtrees::internal::DecisionTreeNode * arr, size_t idx, TreeLayout & layout, size_t depth);

    static GbtDecisionTree * allocateGbtTree(const DecisionTreeTable & tree)
    {
        const dtrees::internal::DecisionTreeNode * const arr = (const dtrees::internal::DecisionTreeNode *)tree.getArray();

        TreeLayout layout;
        describe(arr, 0, layout, 0);
        const size_t nLvls        = layout.depth;
        const size_t nDenseLayers = layout.denseLayers();
        const size_t nNodes       = layout.storage(nDenseLayers);

        // Check that number of nodes is not too big, so that we can store leftChildIdx in uint32_t format
        DAAL_ASSERT(nNodes + 1 < UINT32_MAX);
        return new GbtDecisionTree(nNodes, nLvls, nDenseLayers);
    }

    template <typename OnSplitFunctor, typename OnLeafFunctor>
    static void traverseGbtDF(size_t level, size_t iRowInTable, const GbtDecisionTree & gbtTree, OnSplitFunctor & visitSplit,
                              OnLeafFunctor & visitLeaf)
    {
        const size_t oneBasedNodeIndex            = iRowInTable + 1;
        const FeatureIndexType * leftChildIndexes = gbtTree.getLeftChildIndexes();
        if (!nodeIsLeaf(oneBasedNodeIndex, gbtTree))
        {
            if (!visitSplit(iRowInTable, level)) return; //do not continue traversing
            traverseGbtDF(level + 1, leftChildIndexes[iRowInTable] - 1, gbtTree, visitSplit, visitLeaf);
            traverseGbtDF(level + 1, leftChildIndexes[iRowInTable], gbtTree, visitSplit, visitLeaf);
        }
        else
        {
            if (!visitLeaf(iRowInTable, level)) return; //do not continue traversing
        }
    }
    template <typename OnSplitFunctor, typename OnLeafFunctor>
    static void traverseGbtBF(size_t level, NodeIdxArray & aCur, NodeIdxArray & aNext, const GbtDecisionTree & gbtTree, OnSplitFunctor & visitSplit,
                              OnLeafFunctor & visitLeaf)
    {
        const FeatureIndexType * leftChildIndexes = gbtTree.getLeftChildIndexes();
        for (size_t i = 0; i < aCur.size(); ++i)
        {
            for (size_t j = 0; j < (level ? 2 : 1); ++j)
            {
                const size_t iRowInTable       = aCur[i] + j;
                const size_t oneBasedNodeIndex = iRowInTable + 1;
                if (!nodeIsLeaf(oneBasedNodeIndex, gbtTree))
                {
                    if (!visitSplit(iRowInTable, level)) return; //do not continue traversing
                    aNext.push_back(leftChildIndexes[iRowInTable] - 1);
                }
                else
                {
                    if (!visitLeaf(iRowInTable, level)) return;
                }
            }
        }
        aCur.clear();
        if (!aNext.size()) return; //done
        traverseGbtBF(level + 1, aNext, aCur, gbtTree, visitSplit, visitLeaf);
    }

    void destroy();

    template <typename Archive, bool onDeserialize>
    services::Status serialImpl(Archive * arch, int daalVersion = INTEL_DAAL_VERSION)
    {
        if ((daalVersion >= COMPUTE_DAAL_VERSION(2019, 0, 0)))
        {
            arch->setSharedPtrObj(_serializationData);
            arch->setSharedPtrObj(_impurityTables);
            arch->setSharedPtrObj(_nNodeSampleTables);
        }
        else
        {
            arch->setSharedPtrObj(_serializationData);
            convertDecisionTreesToGbtTrees(_serializationData);
        }

        if (onDeserialize)
        {
            _compact.reset();
            _nTree.set(_serializationData->size());
        }

        return services::Status();
    }
};

} // namespace internal
} // namespace gbt
} // namespace algorithms
} // namespace daal

#endif
