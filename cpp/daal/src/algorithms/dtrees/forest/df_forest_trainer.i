/* file: df_forest_trainer.i */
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
//++
//  Implementation of trainForest (df_forest_trainer.h). Included by the
//  classification and regression training kernels.
//--
*/

#ifndef __DF_FOREST_TRAINER_I__
#define __DF_FOREST_TRAINER_I__

#include <limits>
#include <new>

#include "algorithms/engines/philox4x32x10/philox4x32x10.h"
#include "src/algorithms/dtrees/engine/node_rng.h"
#include "src/algorithms/dtrees/engine/block_array.h"
#include "src/algorithms/dtrees/engine/quantile_binner.h"
#include "src/algorithms/dtrees/engine/response_set.h"
#include "src/algorithms/dtrees/engine/tree_builder.h"
#include "src/algorithms/dtrees/forest/df_forest_trainer.h"
#include "src/algorithms/engines/engine_types_internal.h"
#include "src/algorithms/service_threading.h"
#include "src/data_management/service_numeric_table.h"
#include "src/externals/service_math.h"
#include "src/externals/service_rng.h"
#include "src/threading/threading.h"

namespace daal
{
namespace algorithms
{
namespace decision_forest
{
namespace training
{
namespace internal
{
namespace trainer
{
namespace eng = daal::algorithms::dtrees::engine::internal;
using services::internal::TArray;
using daal::internal::WriteOnlyRows;
using engines::internal::ParallelizationTechnique;

// Rows per block of the passes over the table rows: bootstrap draws and OOB evaluation. Fixed rather than
// passBlockRows, as MDA adds per-block sums in block order; so a tree with fewer OOB rows evaluates them serially,
// and finer blocks need small fixed summing units to keep MDA independent of the thread count.
constexpr size_t blockRows = eng::tableBlockRows;

// Classes a ClsCountRecord addresses (u16 class).
constexpr size_t maxClasses = size_t(1) << 16;

// Exclusive bound of the two 31-bit draws that make a tree's seed.
constexpr int seedDrawRange = 0x7fffffff;

// Node draws a thread takes from the node stream at a time, under its lock (ForestStreams::fillNodeDraws).
constexpr size_t nodeDrawBatch = 256;

template <CpuType cpu>
inline bool isPhilox(const engines::EnginePtr & e)
{
    using engines::philox4x32x10::Batch;
    using engines::philox4x32x10::defaultDense;
    return dynamic_cast<const Batch<float, defaultDense> *>(e.get()) || dynamic_cast<const Batch<double, defaultDense> *>(e.get());
}

/**
 *  \brief Engine streams of a fit
 *
 *  One stream per tree, of treeBudget draws (two for the seed, the bootstrap, the MDA permutations), then, for
 *  node draws not addressed by counter, one node stream that every thread reads in batches (fillNodeDraws). The
 *  node stream has no budget: it reads on past the tree streams for as long as the fit draws.
 *
 *  With skip-ahead and incremental, the tree streams are cut from one cursor, advanced by treeBudget in turn,
 *  rather than each skipped from the base: the same states, but backends that skip linearly (the ref RNG's
 *  std::discard) pay the tree region once instead of the sum of every stream's offset. The cursor is then the
 *  node stream.
 */
template <CpuType cpu>
class ForestStreams
{
public:
    services::Status init(const engines::EnginePtr & base, size_t nTrees, size_t treeBudget, bool nodeStream, bool incremental)
    {
        _base       = base;
        _nTrees     = nTrees;
        _nodeStream = nodeStream;
        auto impl   = dynamic_cast<engines::internal::BatchBaseImpl *>(base.get());
        DAAL_CHECK(impl, services::ErrorEngineNotSupported);
        // Every MKL and OpenRNG generator with leapfrog also has skip-ahead, so leapfrog is not offered.
        const ParallelizationTechnique order[] = { engines::internal::family, engines::internal::skipahead };
        bool supported                         = false;
        for (ParallelizationTechnique t : order)
        {
            if (!impl->hasSupport(t)) continue;
            _technique = t;
            supported  = true;
            break;
        }
        DAAL_CHECK(supported, services::ErrorEngineNotSupported);

        DAAL_OVERFLOW_CHECK_BY_MULTIPLICATION(size_t, nTrees, treeBudget);
        _treeRegion = nTrees * treeBudget;

        const size_t n = nTrees + (nodeStream ? 1 : 0);
        DAAL_CHECK_MALLOC(_engines.reset(n) && _states.reset(n));
        services::Status s;
        if (incremental && _technique == engines::internal::skipahead)
        {
            _cursor = base->clone();
            DAAL_CHECK_MALLOC(_cursor.get());
            for (size_t i = 0; i < nTrees; ++i)
            {
                _engines[i] = _cursor->clone();
                DAAL_CHECK_MALLOC(_engines[i].get());
                s = _cursor->skipAhead(treeBudget);
                DAAL_CHECK_STATUS_VAR(s);
            }
            if (nodeStream) _engines[nTrees] = _cursor;
        }
        else
        {
            engines::internal::Params<cpu> params(n);
            DAAL_CHECK_MALLOC(params.nSkip.get());
            for (size_t i = 0; i < n; ++i) params.nSkip[i] = i * treeBudget;
            // EnginesCollection has no DAAL_NEW_DELETE and legacy keeps it on the stack; nothrow lets a failure
            // reach DAAL_CHECK_MALLOC instead of throwing std::bad_alloc.
            _collection.reset(new (std::nothrow) engines::internal::EnginesCollection<cpu>(base, _technique, params, _engines, &s));
            DAAL_CHECK_MALLOC(_collection.get());
            DAAL_CHECK_STATUS_VAR(s);
        }
        for (size_t i = 0; i < n; ++i)
        {
            auto streamImpl = dynamic_cast<engines::internal::BatchBaseImpl *>(_engines[i].get());
            DAAL_CHECK(streamImpl, services::ErrorEngineNotSupported);
            _states[i] = streamImpl->getState();
        }
        return s;
    }

    void * tree(size_t i) const { return _states[i]; }

    /// The next n uniform doubles in [0, 1) of the node stream, from any thread.
    services::Status fillNodeDraws(size_t n, double * out)
    {
        DAAL_ASSERT(_nodeStream);
        AutoLock lock(_nodeMutex);
        daal::internal::RNGsInst<double, cpu> rng;
        DAAL_CHECK(!rng.uniform(n, out, _states[_nTrees], 0.0, 1.0), services::ErrorIncorrectErrorcodeFromGenerator);
        return services::Status();
    }

    /// The engine after the fit: past every stream's draws, so a later fit on it reads none of this fit's.
    engines::EnginePtr updated()
    {
        const size_t n = _nTrees + (_nodeStream ? 1 : 0);
        if (_technique == engines::internal::family)
        {
            TArray<size_t, cpu> unused(n);
            return _collection->getUpdatedEngine(_base, _engines, unused);
        }
        // The node stream reads on past the tree region; without it, the cursor stands at the region's end.
        if (_nodeStream) return _engines[_nTrees]->clone();
        if (_cursor) return _cursor->clone();
        engines::EnginePtr e = _base->clone();
        if (!e || !e->skipAhead(_treeRegion)) return engines::EnginePtr();
        return e;
    }

private:
    engines::EnginePtr _base;
    ParallelizationTechnique _technique = engines::internal::family;
    size_t _nTrees                      = 0;
    size_t _treeRegion                  = 0;
    bool _nodeStream                    = false;
    Mutex _nodeMutex;
    engines::EnginePtr _cursor; // the incremental setup's cursor
    TArray<engines::EnginePtr, cpu> _engines;
    TArray<void *, cpu> _states;
    services::SharedPtr<engines::internal::EnginesCollection<cpu> > _collection;
};

/// What the tree engine needs per tree and returns (dtrees/engine/tree_builder.h).
template <typename algorithmFPType, typename Record, CpuType cpu>
class ForestInputs : public eng::TreeInputs<Record, cpu>
{
public:
    struct Setup
    {
        const eng::ResponseSource<algorithmFPType, cpu> * src = nullptr;
        ForestStreams<cpu> * streams                          = nullptr;
        dtrees::internal::ModelImpl * model                   = nullptr;
        size_t nRows                                          = 0;
        size_t nFeatures                                      = 0;
        size_t nSamples                                       = 0; // bootstrap draws, or leading rows without bootstrap
        bool bootstrap                                        = true;
        uint64_t * oobBits                                    = nullptr; // per tree, a bit per row with no draw; null when not needed
        double * treeWeight                                   = nullptr; // per tree, the in-bag weight
        double * mdi                                          = nullptr; // per tree and feature; null when not needed
    };

    explicit ForestInputs(const Setup & setup)
        : _s(setup), _words((setup.nRows + 63) / 64), _nodeDraws([]() -> NodeDrawBatch * { return new NodeDrawBatch(); })
    {}
    ~ForestInputs()
    {
        _nodeDraws.reduce([](NodeDrawBatch * b) { delete b; });
    }

    services::Status prepareTree(size_t iTree, eng::ResponseSet<Record, cpu> & records, uint64_t & treeSeed) override
    {
        void * state = _s.streams->tree(iTree);
        daal::internal::RNGsInst<int, cpu> rng;
        int seed[2] = { 0, 0 };
        DAAL_CHECK(!rng.uniform(2, seed, state, 0, seedDrawRange), services::ErrorIncorrectErrorcodeFromGenerator);
        treeSeed = eng::mix64<cpu>((uint64_t(uint32_t(seed[0])) << 31) | uint64_t(uint32_t(seed[1])));

        TArray<uint16_t, cpu> counts(_s.nRows);
        DAAL_CHECK_MALLOC(counts.get());
        uint16_t * c = counts.get();
        if (_s.bootstrap)
        {
            for (size_t r = 0; r < _s.nRows; ++r) c[r] = 0;
            TArray<int, cpu> draws(blockRows);
            DAAL_CHECK_MALLOC(draws.get());
            for (size_t done = 0; done < _s.nSamples; done += blockRows)
            {
                const size_t m = _s.nSamples - done < blockRows ? _s.nSamples - done : blockRows;
                DAAL_CHECK(!rng.uniform(m, draws.get(), state, 0, int(_s.nRows)), services::ErrorIncorrectErrorcodeFromGenerator);
                for (size_t i = 0; i < m; ++i)
                {
                    uint16_t & v = c[size_t(draws[i])];
                    DAAL_CHECK(v < 0xffff, services::ErrorIncorrectParameter); // a row drawn 65535 times
                    ++v;
                }
            }
        }
        else
        {
            for (size_t r = 0; r < _s.nRows; ++r) c[r] = r < _s.nSamples ? 1 : 0;
        }
        if (_s.oobBits)
        {
            uint64_t * bits = _s.oobBits + iTree * _words;
            for (size_t i = 0; i < _words; ++i) bits[i] = 0;
            for (size_t r = 0; r < _s.nRows; ++r)
                if (!c[r]) bits[r >> 6] |= uint64_t(1) << (r & 63);
        }
        double total         = 0;
        services::Status s   = records.fill(c, *_s.src, total);
        _s.treeWeight[iTree] = total;
        return s;
    }

    services::Status emitTree(size_t iTree, eng::EmittedTree & tree) override
    {
        DAAL_CHECK_MALLOC(_s.model->setTree(iTree, tree.nodes, tree.impurity, tree.nodeSamples, tree.probabilities));
        if (!_s.mdi) return services::Status();
        // MDI of the documentation: each split's impurity decrease weighted by its share of the tree's weight.
        const double w = _s.treeWeight[iTree];
        double * dst   = _s.mdi + iTree * _s.nFeatures;
        for (size_t f = 0; f < _s.nFeatures; ++f) dst[f] = w > 0 ? tree.featureImportance[f] / w : 0;
        return services::Status();
    }

    /// The next node draw from the calling thread's batch, refilled from the node stream.
    services::Status nodeUniform(double & u) override
    {
        NodeDrawBatch * b = _nodeDraws.local();
        DAAL_CHECK_MALLOC(b);
        if (b->used == nodeDrawBatch)
        {
            const services::Status s = _s.streams->fillNodeDraws(nodeDrawBatch, b->values);
            DAAL_CHECK_STATUS_VAR(s);
            b->used = 0;
        }
        u = b->values[b->used++];
        return services::Status();
    }

private:
    struct NodeDrawBatch
    {
        DAAL_NEW_DELETE();
        double values[nodeDrawBatch];
        size_t used = nodeDrawBatch;
    };

    Setup _s;
    size_t _words;
    daal::tls<NodeDrawBatch *> _nodeDraws;
};

/// The leaf of a tree table that row x reaches, routing as the prediction kernels do; value(f) reads feature f.
template <CpuType cpu, typename Value>
size_t leafOf(const dtrees::internal::DecisionTreeNode * nodes, const bool * categorical, const Value & value)
{
    size_t r = 0;
    while (nodes[r].featureIndex >= 0)
    {
        const size_t f   = size_t(nodes[r].featureIndex);
        const double v   = value(f);
        const bool right = categorical[f] ? !(v == nodes[r].featureValueOrResponse) : v > nodes[r].featureValueOrResponse;
        r                = nodes[r].leftIndexOrClass + (right ? 1 : 0);
    }
    return r;
}

/// MDA_Scaled of one feature from its mean and sum of squared deviations over nTrees trees, as legacy: the mean
/// over its standard error, the mean when the variance is 0, and 0 for fewer than two trees.
template <CpuType cpu>
double scaledMda(double mean, double m2, size_t nTrees)
{
    if (nTrees < 2) return 0;
    const double se2 = m2 / double(nTrees) / double(nTrees);
    return se2 > 0 ? mean / daal::internal::MathInst<double, cpu>::sSqrt(se2) : mean;
}

/**
 *  \brief OOB error and MDA importance, after all trees are built, one tree at a time in tree order
 *
 *  Rows are evaluated in parallel within a tree, each row once per tree, and sums are taken over fixed blocks
 *  in block order, so the results do not depend on the thread count. MDA permutations continue each tree's
 *  stream after its bootstrap draws.
 */
template <typename algorithmFPType, CpuType cpu>
class OutOfBag
{
public:
    OutOfBag(const algorithmFPType * x, const eng::ResponseSource<algorithmFPType, cpu> & src, const bool * categorical, size_t nRows,
             size_t nFeatures, size_t nClasses)
        : _x(x), _src(src), _categorical(categorical), _nRows(nRows), _p(nFeatures), _nClasses(nClasses), _words((nRows + 63) / 64)
    {}

    services::Status allocate(bool predictions, bool mda)
    {
        _predictions = predictions;
        if (predictions)
        {
            if (_nClasses)
            {
                DAAL_CHECK_MALLOC(_votes.reset(_nRows * _nClasses));
            }
            else
            {
                DAAL_CHECK_MALLOC(_sums.reset(_nRows) && _counts.reset(_nRows));
            }
            for (size_t i = 0; i < _votes.size(); ++i) _votes[i] = 0;
            for (size_t i = 0; i < _sums.size(); ++i) _sums[i] = 0;
            for (size_t i = 0; i < _counts.size(); ++i) _counts[i] = 0;
        }
        if (mda) DAAL_CHECK_MALLOC(_mdaMean.reset(_p) && _mdaM2.reset(_p));
        for (size_t i = 0; i < _mdaMean.size(); ++i) _mdaMean[i] = _mdaM2[i] = 0;
        DAAL_CHECK_MALLOC(_rows.reset(_nRows));
        return services::Status();
    }

    services::Status addTree(const dtrees::internal::DecisionTreeNode * nodes, const uint64_t * oobBits, void * stream)
    {
        size_t n = 0;
        for (size_t r = 0; r < _nRows; ++r)
            if ((oobBits[r >> 6] >> (r & 63)) & 1) _rows[n++] = uint32_t(r);
        if (!n) return services::Status();
        const uint32_t * rows = _rows.get();
        const size_t nBlocks  = (n + blockRows - 1) / blockRows;
        auto rowValue         = [&](uint32_t row) { return [=](size_t f) { return double(_x[size_t(row) * _p + f]); }; };

        if (_predictions)
        {
            daal::threader_for(nBlocks, 1, [&](size_t b) {
                const size_t end = (b + 1) * blockRows < n ? (b + 1) * blockRows : n;
                for (size_t i = b * blockRows; i < end; ++i)
                {
                    const size_t leaf = leafOf<cpu>(nodes, _categorical, rowValue(rows[i]));
                    if (_nClasses)
                    {
                        _votes[size_t(rows[i]) * _nClasses + nodes[leaf].leftIndexOrClass] += 1;
                    }
                    else
                    {
                        _sums[rows[i]] += nodes[leaf].featureValueOrResponse;
                        _counts[rows[i]] += 1;
                    }
                }
            });
        }
        if (!_mdaMean.get()) return services::Status();

        // MDA: the increase of the tree's OOB error when feature j takes the values of a permutation of the OOB rows.
        TArray<double, cpu> partial(nBlocks);
        TArray<double, cpu> u(n);
        TArray<uint32_t, cpu> perm(n);
        DAAL_CHECK_MALLOC(partial.get() && u.get() && perm.get());
        auto meanError = [&](size_t permuted) {
            daal::threader_for(nBlocks, 1, [&](size_t b) {
                const size_t end = (b + 1) * blockRows < n ? (b + 1) * blockRows : n;
                double sum       = 0;
                for (size_t i = b * blockRows; i < end; ++i)
                {
                    const size_t row  = rows[i];
                    const size_t from = rows[perm[i]];
                    const size_t leaf = leafOf<cpu>(nodes, _categorical, [&](size_t f) { return double(_x[(f == permuted ? from : row) * _p + f]); });
                    sum += error(nodes[leaf], row);
                }
                partial[b] = sum;
            });
            double sum = 0;
            for (size_t b = 0; b < nBlocks; ++b) sum += partial[b];
            return sum / double(n);
        };
        for (size_t i = 0; i < n; ++i) perm[i] = uint32_t(i);
        const double base = meanError(_p); // no feature permuted
        ++_mdaTrees;
        daal::internal::RNGsInst<double, cpu> rng;
        for (size_t j = 0; j < _p; ++j)
        {
            // Fisher-Yates from n uniform draws: position i swaps with one of [0, i].
            DAAL_CHECK(!rng.uniform(n, u.get(), stream, 0.0, 1.0), services::ErrorIncorrectErrorcodeFromGenerator);
            for (size_t i = 0; i < n; ++i) perm[i] = uint32_t(i);
            for (size_t i = n - 1; i > 0; --i)
            {
                size_t k         = size_t(u[i] * double(i + 1));
                k                = k > i ? i : k;
                const uint32_t t = perm[i];
                perm[i]          = perm[k];
                perm[k]          = t;
            }
            const double diff  = meanError(j) - base;
            const double delta = diff - _mdaMean[j];
            _mdaMean[j] += delta / double(_mdaTrees);
            _mdaM2[j] += delta * (diff - _mdaMean[j]);
        }
        return services::Status();
    }

    /// OOB error tables, as legacy computes them: classification by majority vote over the trees whose OOB set
    /// holds the row, regression by the mean of their predictions.
    services::Status finish(const ForestResults & res) const
    {
        const size_t n = _nRows;
        WriteOnlyRows<algorithmFPType, cpu> err(res.oobError, 0, 1);
        WriteOnlyRows<algorithmFPType, cpu> perObs(res.oobErrorPerObservation, 0, n);
        WriteOnlyRows<algorithmFPType, cpu> accuracy(res.oobErrorAccuracy, 0, 1);
        WriteOnlyRows<algorithmFPType, cpu> r2(res.oobErrorR2, 0, 1);
        WriteOnlyRows<algorithmFPType, cpu> decision(res.oobErrorDecisionFunction, 0, n);
        WriteOnlyRows<algorithmFPType, cpu> prediction(res.oobErrorPrediction, 0, n);
        if (res.oobError) DAAL_CHECK_BLOCK_STATUS(err);
        if (res.oobErrorPerObservation) DAAL_CHECK_BLOCK_STATUS(perObs);
        if (res.oobErrorAccuracy) DAAL_CHECK_BLOCK_STATUS(accuracy);
        if (res.oobErrorR2) DAAL_CHECK_BLOCK_STATUS(r2);
        if (res.oobErrorDecisionFunction) DAAL_CHECK_BLOCK_STATUS(decision);
        if (res.oobErrorPrediction) DAAL_CHECK_BLOCK_STATUS(prediction);
        size_t nPredicted = 0;
        double sumError = 0, sumAllError = 0, yMean = 0, sumSquares = 0;
        if (!_nClasses)
        {
            const algorithmFPType * y = _src.responses();
            for (size_t i = 0; i < n; ++i) yMean += double(y[i]);
            yMean /= double(n);
            for (size_t i = 0; i < n; ++i) sumSquares += (double(y[i]) - yMean) * (double(y[i]) - yMean);
        }
        for (size_t i = 0; i < n; ++i)
        {
            if (_nClasses)
            {
                const uint32_t * v = _votes.get() + i * _nClasses;
                size_t best        = 0;
                uint32_t total     = v[0];
                for (size_t c = 1; c < _nClasses; ++c)
                {
                    total += v[c];
                    best = v[c] > v[best] ? c : best;
                }
                if (decision.get())
                    for (size_t c = 0; c < _nClasses; ++c)
                        decision.get()[i * _nClasses + c] = total ? algorithmFPType(double(v[c]) / double(total)) : 0;
                if (!total)
                {
                    if (perObs.get()) perObs.get()[i] = -1; // in no tree's OOB set
                    continue;
                }
                const bool wrong = best != _src.classes()[i];
                ++nPredicted;
                sumError += wrong;
                if (perObs.get()) perObs.get()[i] = algorithmFPType(wrong);
            }
            else
            {
                const double y = double(_src.responses()[i]);
                if (!_counts[i])
                {
                    // scikit-learn's oob_score_ scores a row without OOB predictions as predicting 0.
                    sumAllError += y * y;
                    if (perObs.get()) perObs.get()[i] = -1;
                    if (prediction.get()) prediction.get()[i] = 0;
                    continue;
                }
                const double mean = _sums[i] / double(_counts[i]);
                const double e    = (mean - y) * (mean - y);
                ++nPredicted;
                sumError += e;
                sumAllError += e;
                if (perObs.get()) perObs.get()[i] = algorithmFPType(e);
                if (prediction.get()) prediction.get()[i] = algorithmFPType(mean);
            }
        }
        if (err.get()) err.get()[0] = nPredicted ? algorithmFPType(sumError / double(nPredicted)) : 0;
        if (accuracy.get()) accuracy.get()[0] = nPredicted ? algorithmFPType(1 - sumError / double(nPredicted)) : 1;
        // As scikit-learn's oob_score_: r2_score over all rows; NaN for fewer than 2 rows, 1 for a zero error
        // and 0 for a zero denominator otherwise.
        if (r2.get())
            r2.get()[0] = n < 2            ? std::numeric_limits<algorithmFPType>::quiet_NaN() :
                          sumAllError == 0 ? algorithmFPType(1) :
                          sumSquares == 0  ? algorithmFPType(0) :
                                             algorithmFPType(1 - sumAllError / sumSquares);
        return services::Status();
    }

    /// MDA_Raw: the mean over the trees with OOB rows; MDA_Scaled: scaledMda over the same trees.
    void mda(bool scaled, algorithmFPType * out) const
    {
        for (size_t j = 0; j < _p; ++j) out[j] = algorithmFPType(scaled ? scaledMda<cpu>(_mdaMean[j], _mdaM2[j], _mdaTrees) : _mdaMean[j]);
    }

private:
    double error(const dtrees::internal::DecisionTreeNode & leaf, size_t row) const
    {
        if (_nClasses) return double(leaf.leftIndexOrClass != _src.classes()[row]);
        const double d = leaf.featureValueOrResponse - double(_src.responses()[row]);
        return d * d;
    }

    const algorithmFPType * _x;
    const eng::ResponseSource<algorithmFPType, cpu> & _src;
    const bool * _categorical;
    size_t _nRows;
    size_t _p;
    size_t _nClasses;
    size_t _words;
    bool _predictions = false;
    size_t _mdaTrees  = 0;
    TArray<uint32_t, cpu> _votes;
    TArray<double, cpu> _sums;
    TArray<uint32_t, cpu> _counts;
    TArray<double, cpu> _mdaMean;
    TArray<double, cpu> _mdaM2;
    TArray<uint32_t, cpu> _rows;
};

/// Features drawn per node when par.featuresPerNode is 0, as legacy: sqrt(p) for classification, p / 3 for regression.
template <CpuType cpu>
size_t defaultFeaturesPerNode(size_t p, bool classification)
{
    const size_t k = classification ? size_t(daal::internal::MathInst<double, cpu>::sSqrt(double(p))) : p / 3;
    return k < 1 ? 1 : k;
}

template <typename algorithmFPType, typename Record, CpuType cpu>
services::Status train(const eng::TreeData<algorithmFPType, cpu> & data, const eng::TreeParams & params, size_t nTrees,
                       const typename ForestInputs<algorithmFPType, Record, cpu>::Setup & setup)
{
    ForestInputs<algorithmFPType, Record, cpu> inputs(setup);
    return eng::trainTrees<algorithmFPType, Record, cpu>(data, params, nTrees, inputs);
}

/**
 *  \brief Where a fit on NUMA arenas bins, and which copy of the bins each arena's trees read
 *
 *  Binning runs in an arena on the caller's package and every other package gets one copy. Copies are filled in
 *  rounds in which each filled matrix is the source of at most one new copy, so no matrix is read by more than one
 *  other package at a time.
 */
template <CpuType cpu>
class BinPlacement
{
public:
    /// Reads each arena's package from inside it; home is the first arena on the caller's package, else arena 0.
    services::Status init(size_t nArenas)
    {
        _nArenas = nArenas;
        DAAL_CHECK_MALLOC(_package.reset(nArenas) && _source.reset(nArenas) && _reads.reset(nArenas));
        for (size_t a = 0; a < nArenas; ++a)
            daal::threader_execute_in_numa(int(a), [&]() { _package[a] = daal::services::internal::_internal_daal_GetCurrentPackageId(); });
        const unsigned caller = daal::services::internal::_internal_daal_GetCurrentPackageId();
        _home                 = 0;
        for (size_t a = nArenas; a-- > 0;)
            if (_package[a] == caller) _home = a;
        return services::Status();
    }

    size_t home() const { return _home; }

    /// Copies bins, filled in the home arena, to the first arena of each other package.
    services::Status distribute(const eng::BinMatrix<cpu> & bins)
    {
        TArray<size_t, cpu> targets(_nArenas);
        TArray<size_t, cpu> holders(_nArenas);
        DAAL_CHECK_MALLOC(targets.get() && holders.get() && _copies.reset(_nArenas));
        size_t nTargets = 0;
        for (size_t a = 0; a < _nArenas; ++a)
        {
            size_t first = a;
            for (size_t b = 0; b < a; ++b)
                if (_package[b] == _package[a])
                {
                    first = b;
                    break;
                }
            _source[a] = _package[a] == _package[_home] ? _home : first;
            if (_source[a] == a && a != _home) targets[nTargets++] = a;
        }
        auto matrix            = [&](size_t a) -> const eng::BinMatrix<cpu> & { return a == _home ? bins : _copies[a]; };
        const size_t blockRows = eng::passBlockRows<cpu>(bins.nRows(), threader_get_threads_number(), 1, bins.rowStride(), bins.rowStride());
        SafeStatus safeStat;
        size_t nHolders = 1;
        holders[0]      = _home;
        for (size_t next = 0; next < nTargets;)
        {
            const size_t k = nHolders < nTargets - next ? nHolders : nTargets - next;
            daal::threader_for(k, 1, [&](size_t j) {
                const size_t dst = targets[next + j];
                daal::threader_execute_in_numa(int(dst), [&]() { safeStat |= _copies[dst].copyFrom(matrix(holders[j]), blockRows); });
            });
            for (size_t j = 0; j < k; ++j) holders[nHolders++] = targets[next + j];
            next += k;
        }
        for (size_t a = 0; a < _nArenas; ++a) _reads[a] = &matrix(_source[a]);
        services::Status s = safeStat.detach();
        _distributed       = s.ok();
        return s;
    }

    /// Per arena, the matrix its trees read; nullptr until distribute succeeds.
    const eng::BinMatrix<cpu> * const * reads() const { return _distributed ? _reads.get() : nullptr; }

private:
    size_t _nArenas   = 0;
    size_t _home      = 0;
    bool _distributed = false;
    TArray<unsigned, cpu> _package;
    TArray<size_t, cpu> _source;
    TArray<const eng::BinMatrix<cpu> *, cpu> _reads;
    TArray<eng::BinMatrix<cpu>, cpu> _copies;
};
} // namespace trainer

template <typename algorithmFPType, CpuType cpu>
services::Status trainForest(const data_management::NumericTable & x, const data_management::NumericTable & y,
                             const data_management::NumericTable * w, const Parameter & par, size_t nClasses, bool hist,
                             const decision_forest::internal::EngineHyperparameters & hp, dtrees::internal::ModelImpl & model, ForestResults & res)
{
    namespace eng = daal::algorithms::dtrees::engine::internal;
    using trainer::TArray;
    using trainer::WriteOnlyRows;
    const size_t nRows  = x.getNumberOfRows();
    const size_t p      = x.getNumberOfColumns();
    const size_t nTrees = par.nTrees;
    DAAL_CHECK(nRows && p && nTrees, services::ErrorIncorrectParameter);
    DAAL_CHECK(nClasses <= trainer::maxClasses, services::ErrorIncorrectNumberOfClasses);
    DAAL_CHECK(par.engine, services::ErrorEngineNotSupported);
    DAAL_CHECK_MALLOC(model.resize(nTrees));
    DAAL_OVERFLOW_CHECK_BY_MULTIPLICATION(size_t, nRows, p);
    DAAL_OVERFLOW_CHECK_BY_MULTIPLICATION(size_t, nRows * p, sizeof(algorithmFPType));
    // Bootstrap draws may exceed the rows (fraction above 1); without bootstrap a tree takes at most every row.
    size_t nSamples = size_t(par.observationsPerTreeFraction * double(nRows));
    DAAL_CHECK(nSamples >= 1, services::ErrorIncorrectParameter);
    if (!par.bootstrap && nSamples > nRows) nSamples = nRows;
    const size_t k           = par.featuresPerNode ? par.featuresPerNode : trainer::defaultFeaturesPerNode<cpu>(p, nClasses > 0);
    const size_t minLeafRows = par.minObservationsInLeafNode > 1 ? par.minObservationsInLeafNode : 1;

    // X row-major, responses and normalized weights, feature types.
    eng::BlockArray<algorithmFPType, cpu> xr;
    services::Status s = eng::copyTableRows<algorithmFPType, cpu>(x, xr);
    DAAL_CHECK_STATUS_VAR(s);
    eng::ResponseSource<algorithmFPType, cpu> src;
    s = src.build(y, w, nClasses > 0);
    DAAL_CHECK_STATUS_VAR(s);
    if (nClasses)
        for (size_t i = 0; i < nRows; ++i) DAAL_CHECK(src.classes()[i] < nClasses, services::ErrorIncorrectClassLabels);
    TArray<bool, cpu> categorical(p);
    DAAL_CHECK_MALLOC(categorical.get());
    for (size_t f = 0; f < p; ++f) categorical[f] = x.getFeatureType(f) == data_management::features::DAAL_CATEGORICAL;

    // The binning sample reads the engine first; the streams are derived from it as the sample left it.
    engines::EnginePtr base = par.engine->clone();
    auto baseImpl           = dynamic_cast<engines::internal::BatchBaseImpl *>(base.get());
    DAAL_CHECK(baseImpl, services::ErrorEngineNotSupported);
    // With NUMA arenas the fit bins on the caller's package and gives every other package a copy (BinPlacement).
    eng::ExecutorParams arenas;
    arenas.nTrees        = nTrees;
    arenas.treesInFlight = size_t(hp.treesInFlight);
    arenas.numaNodes     = numaNodesForFit<cpu>(threader_get_threads_number(), nTrees);
    const size_t nArenas = eng::arenaCount(arenas);
    trainer::BinPlacement<cpu> placement;
    if (nArenas > 1)
    {
        s = placement.init(nArenas);
        DAAL_CHECK_STATUS_VAR(s);
    }
    eng::BinMatrix<cpu> bins;
    bool binned = false;
    if (hist)
    {
        eng::BinningParams bp;
        bp.maxBins    = par.maxBins;
        bp.minBinSize = par.minBinSize;
        bp.strategy   = par.binningStrategy;
        auto bin      = [&]() { s = eng::QuantileBinner<algorithmFPType, cpu>::build(x, bp, baseImpl->getState(), bins, binned); };
        if (nArenas > 1)
            daal::threader_execute_in_numa(int(placement.home()), bin);
        else
            bin();
        DAAL_CHECK_STATUS_VAR(s);
        if (binned && nArenas > 1)
        {
            s = placement.distribute(bins);
            DAAL_CHECK_STATUS_VAR(s);
        }
    }

    // Node draws follow what the engine's skips cost: philox addressed by counter needs skips past 2^64, which the
    // probe tries. A backend that cannot take them (the reference RNG's discard) gets the skip-light path, streams.
    eng::CounterRng<cpu> probe;
    const bool counter      = trainer::isPhilox<cpu>(par.engine) && probe.init(1).ok();
    const bool mda          = par.varImportance == MDA_Raw || par.varImportance == MDA_Scaled;
    const bool mdi          = par.varImportance == MDI;
    const uint64_t oobFlags = computeOutOfBagError | computeOutOfBagErrorPerObservation | computeOutOfBagErrorAccuracy | computeOutOfBagErrorR2
                              | computeOutOfBagErrorDecisionFunction | computeOutOfBagErrorPrediction;
    const bool predictions = (par.resultsToCompute & oobFlags) != 0;

    // A tree stream's budget, in engine elements, counting two per uniform double: its seed, bootstrap and MDA draws.
    // Node draws not addressed by counter read the node stream, which needs no budget.
    DAAL_OVERFLOW_CHECK_BY_MULTIPLICATION(size_t, 2 * p, nRows);
    const size_t mdaDraws = mda ? 2 * p * nRows : 0;
    size_t treeBudget     = 2 + (par.bootstrap ? nSamples : 0);
    DAAL_OVERFLOW_CHECK_BY_ADDING(size_t, treeBudget, mdaDraws);
    treeBudget += mdaDraws;
    trainer::ForestStreams<cpu> streams;
    // Philox fits keep the per-stream skips from the base; the others cut their streams from a cursor and read
    // their node draws from the node stream.
    s = streams.init(base, nTrees, treeBudget, !counter, !counter);
    DAAL_CHECK_STATUS_VAR(s);

    // Thresholds as legacy: weights are the normalized user weights over all rows, or 1 per row.
    double totalWeight = double(nRows);
    if (src.weighted())
    {
        totalWeight = 0;
        for (size_t i = 0; i < nRows; ++i) totalWeight += double(src.weights()[i]);
    }
    const double eps = services::internal::EpsilonVal<double>::get();
    eng::TreeParams tp;
    tp.nClasses            = nClasses;
    tp.featuresPerNode     = k;
    tp.maxDepth            = par.maxTreeDepth;
    tp.maxLeafNodes        = par.maxLeafNodes;
    tp.minLeafRecords      = minLeafRows;
    tp.minSplitRecords     = par.minObservationsInSplitNode > 2 ? par.minObservationsInSplitNode : 2;
    tp.minSplitRecords     = tp.minSplitRecords > 2 * tp.minLeafRecords ? tp.minSplitRecords : 2 * tp.minLeafRecords;
    tp.minLeafWeight       = par.minWeightFractionInLeafNode * totalWeight;
    tp.minWeightedDecrease = par.minImpurityDecreaseInSplitNode * totalWeight - eps * totalWeight;
    tp.impurityThreshold   = par.impurityThreshold > eps ? par.impurityThreshold : eps;
    tp.randomSplitter      = par.splitter == decision_forest::training::random;
    tp.counterDraws        = counter;
    tp.treesInFlight       = size_t(hp.treesInFlight);
    tp.numaNodes           = arenas.numaNodes;
    tp.denseThreshold      = hp.denseThreshold;
    tp.maxBins             = par.maxBins;
    tp.chunkRows           = size_t(hp.chunkRows);
    tp.maxChunks           = size_t(hp.maxChunks);
    tp.passBytes           = size_t(hp.passBytes);
    static_assert(decision_forest::internal::EngineHyperparameters().passBytes == static_cast<DAAL_INT64>(eng::passPlaneBytes),
                  "the passBytes default is the engine's passPlaneBytes");

    eng::TreeData<algorithmFPType, cpu> data;
    data.x           = &xr;
    data.responses   = &src;
    data.categorical = categorical.get();
    data.bins        = binned ? &bins : nullptr;
    data.binCopies   = placement.reads();
    data.nBinCopies  = data.binCopies ? nArenas : 0;
    data.nRows       = nRows;
    data.nFeatures   = p;

    const size_t words = (nRows + 63) / 64;
    TArray<uint64_t, cpu> oobBits;
    TArray<double, cpu> treeWeight(nTrees);
    TArray<double, cpu> mdiPerTree;
    DAAL_CHECK_MALLOC(treeWeight.get());
    if (predictions || mda) DAAL_CHECK_MALLOC(oobBits.reset(nTrees * words));
    if (mdi && res.varImportance) DAAL_CHECK_MALLOC(mdiPerTree.reset(nTrees * p));

    // The tree engine, by record layout.
    if (nClasses)
    {
        if (src.weighted())
        {
            using Inputs = trainer::ForestInputs<algorithmFPType, eng::ClsWeightRecord<algorithmFPType>, cpu>;
            typename Inputs::Setup setup { &src,          &streams,      &model,           nRows,           p, nSamples,
                                           par.bootstrap, oobBits.get(), treeWeight.get(), mdiPerTree.get() };
            s = trainer::train<algorithmFPType, eng::ClsWeightRecord<algorithmFPType>, cpu>(data, tp, nTrees, setup);
        }
        else
        {
            using Inputs = trainer::ForestInputs<algorithmFPType, eng::ClsCountRecord, cpu>;
            typename Inputs::Setup setup { &src,          &streams,      &model,           nRows,           p, nSamples,
                                           par.bootstrap, oobBits.get(), treeWeight.get(), mdiPerTree.get() };
            s = trainer::train<algorithmFPType, eng::ClsCountRecord, cpu>(data, tp, nTrees, setup);
        }
    }
    else
    {
        if (src.weighted())
        {
            using Inputs = trainer::ForestInputs<algorithmFPType, eng::RegWeightRecord<algorithmFPType>, cpu>;
            typename Inputs::Setup setup { &src,          &streams,      &model,           nRows,           p, nSamples,
                                           par.bootstrap, oobBits.get(), treeWeight.get(), mdiPerTree.get() };
            s = trainer::train<algorithmFPType, eng::RegWeightRecord<algorithmFPType>, cpu>(data, tp, nTrees, setup);
        }
        else
        {
            using Inputs = trainer::ForestInputs<algorithmFPType, eng::RegCountRecord<algorithmFPType>, cpu>;
            typename Inputs::Setup setup { &src,          &streams,      &model,           nRows,           p, nSamples,
                                           par.bootstrap, oobBits.get(), treeWeight.get(), mdiPerTree.get() };
            s = trainer::train<algorithmFPType, eng::RegCountRecord<algorithmFPType>, cpu>(data, tp, nTrees, setup);
        }
    }
    DAAL_CHECK_STATUS_VAR(s);
    DAAL_CHECK(model.size() == nTrees, services::ErrorMemoryAllocationFailed);

    // OOB error and MDA, in tree order.
    if (predictions || mda)
    {
        const eng::BlockArray<algorithmFPType, cpu> & xc = xr;
        trainer::OutOfBag<algorithmFPType, cpu> oob(xc.data(), src, categorical.get(), nRows, p, nClasses);
        DAAL_CHECK_STATUS_VAR(oob.allocate(predictions, mda && res.varImportance));
        for (size_t t = 0; t < nTrees; ++t)
        {
            const auto * nodes = static_cast<const dtrees::internal::DecisionTreeNode *>(model.at(t)->getArray());
            s                  = oob.addTree(nodes, oobBits.get() + t * words, streams.tree(t));
            DAAL_CHECK_STATUS_VAR(s);
        }
        if (predictions) DAAL_CHECK_STATUS_VAR(oob.finish(res));
        if (mda && res.varImportance)
        {
            WriteOnlyRows<algorithmFPType, cpu> out(res.varImportance, 0, 1);
            DAAL_CHECK_BLOCK_STATUS(out);
            oob.mda(par.varImportance == MDA_Scaled, out.get());
        }
    }
    if (mdi && res.varImportance)
    {
        // The mean over trees, summed in tree order.
        WriteOnlyRows<algorithmFPType, cpu> out(res.varImportance, 0, 1);
        DAAL_CHECK_BLOCK_STATUS(out);
        for (size_t f = 0; f < p; ++f)
        {
            double sum = 0;
            for (size_t t = 0; t < nTrees; ++t) sum += mdiPerTree[t * p + f];
            out.get()[f] = algorithmFPType(sum / double(nTrees));
        }
    }

    res.updatedEngine = streams.updated();
    DAAL_CHECK(res.updatedEngine, services::ErrorEngineNotSupported);
    return s;
}

} // namespace internal
} // namespace training
} // namespace decision_forest
} // namespace algorithms
} // namespace daal

#endif
