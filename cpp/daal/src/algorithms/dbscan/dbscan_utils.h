/* file: dbscan_utils.h */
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
//  Common functions for DBSCAN
//--
*/

#ifndef __DBSCAN_IMPL_I__
#define __DBSCAN_IMPL_I__

#include "algorithms/dbscan/dbscan_types.h"

#include "src/threading/threading.h"
#include "services/daal_defines.h"
#include "services/error_handling.h"
#include "src/externals/service_memory.h"
#include "src/data_management/service_numeric_table.h"
#include "src/externals/service_math.h"
#include "src/algorithms/service_kernel_math.h"
#include "src/algorithms/service_error_handling.h"
#include "src/algorithms/service_sort.h"
#include "src/algorithms/dbscan/dbscan_tree_neighborhood.h"

#include <atomic>
#include <new>

using namespace daal::internal;
using namespace daal::algorithms::internal;

namespace daal
{
namespace algorithms
{
namespace dbscan
{
namespace internal
{
#define __DBSCAN_DEFAULT_QUEUE_SIZE        32
#define __DBSCAN_DEFAULT_VECTOR_SIZE       32
#define __DBSCAN_DEFAULT_NEIGHBORHOOD_SIZE 64

template <typename T, CpuType cpu>
class Queue
{
    static const size_t defaultSize = __DBSCAN_DEFAULT_QUEUE_SIZE;

public:
    Queue() : _data(nullptr), _head(0), _tail(0), _capacity(0) {}

    ~Queue() { clear(); }

    Queue(const Queue &)             = delete;
    Queue & operator=(const Queue &) = delete;

    void clear()
    {
        if (_data)
        {
            daal::services::internal::service_free<T, cpu>(_data);
            _data = nullptr;
        }
    }

    void reset() { _head = _tail = 0; }

    services::Status push(const T & value)
    {
        if (_tail >= _capacity)
        {
            services::Status status = grow();
            DAAL_CHECK_STATUS_VAR(status)
        }

        _data[_tail] = value;
        _tail++;

        return services::Status();
    }

    T pop()
    {
        if (_head < _tail)
        {
            const T value = _data[_head];
            _head++;
            return value;
        }

        return (T)0;
    }

    bool empty() const { return (_head == _tail); }
    size_t head() const { return _head; }
    size_t tail() const { return _tail; }

    T * getInternalPtr(size_t ind)
    {
        if (ind >= _tail)
        {
            return nullptr;
        }

        return &_data[ind];
    }

private:
    services::Status grow()
    {
        int result               = 0;
        const size_t newCapacity = (_capacity == 0 ? defaultSize : _capacity * 2);

        T * const newData = daal::services::internal::service_malloc<T, cpu>(newCapacity);
        DAAL_CHECK_MALLOC(newData);
        _capacity = newCapacity;

        if (_data != nullptr)
        {
            result = services::internal::daal_memcpy_s(newData, _tail * sizeof(T), _data, _tail * sizeof(T));
            daal::services::internal::service_free<T, cpu>(_data);
            _data = nullptr;
        }

        _data = newData;
        return (!result) ? services::Status() : services::Status(services::ErrorMemoryCopyFailedInternal);
    }

    T * _data;
    size_t _head;
    size_t _tail;
    size_t _capacity;
};

template <typename T, CpuType cpu>
class Vector
{
    static const size_t defaultSize = __DBSCAN_DEFAULT_VECTOR_SIZE;

public:
    DAAL_NEW_DELETE();

    Vector() : _data(nullptr), _size(0), _capacity(0) {}

    ~Vector() { clear(); }

    Vector(const Vector &)             = delete;
    Vector & operator=(const Vector &) = delete;

    void clear()
    {
        if (_data)
        {
            services::daal_free(_data);
            _data = nullptr;
        }
    }

    void reset() { _size = 0; }

    services::Status push_back(const T & value)
    {
        if (_size >= _capacity)
        {
            services::Status status = grow();
            DAAL_CHECK_STATUS_VAR(status);
        }

        _data[_size] = value;
        _size++;

        return services::Status();
    }

    inline T & operator[](size_t index) { return _data[index]; }

    size_t size() const { return _size; }

    T * ptr() { return _data; }

private:
    services::Status grow()
    {
        int result               = 0;
        const size_t newCapacity = (_capacity == 0 ? defaultSize : _capacity * 2);
        T * const newData        = static_cast<T *>(services::internal::service_calloc<T, cpu>(newCapacity * sizeof(T)));
        DAAL_CHECK_MALLOC(newData);
        _capacity = newCapacity;

        if (_data != nullptr)
        {
            result = services::internal::daal_memcpy_s(newData, _size * sizeof(T), _data, _size * sizeof(T));
            services::daal_free(_data);
        }

        _data = newData;
        return (!result) ? services::Status() : services::Status(services::ErrorMemoryCopyFailedInternal);
    }

    T * _data;
    size_t _size;
    size_t _capacity;
};

template <typename FPType, CpuType cpu>
class Neighborhood
{
    static const size_t defaultSize = __DBSCAN_DEFAULT_NEIGHBORHOOD_SIZE;

public:
    DAAL_NEW_DELETE();

    Neighborhood() : _values(nullptr), _capacity(0), _size(0), _weight(0) {}

    Neighborhood(const Neighborhood &)             = delete;
    Neighborhood & operator=(const Neighborhood &) = delete;

    ~Neighborhood() { clear(); }

    void clear()
    {
        if (_values)
        {
            daal::services::internal::service_scalable_free<size_t, cpu>(_values);
            _values = nullptr;
        }
        _capacity = _size = 0;
        _weight           = 0;
    }

    void reset()
    {
        _size   = 0;
        _weight = 0;
    }

    inline int add(const size_t & value, FPType w)
    {
        if (_size >= _capacity)
        {
            auto res = grow(_size + 1);
            if (res)
            {
                return res;
            }
        }

        _values[_size] = value;
        _size++;
        _weight += w;

        return 0;
    }

    int allocateNewEntries(size_t size)
    {
        const size_t requiredSize = _size + size;
        return (_capacity < requiredSize) ? grow(requiredSize) : 0;
    }

    // allocateNewEntries() should be called
    void fastAdd(const size_t & value, FPType w)
    {
        _values[_size] = value;
        _size++;
        _weight += w;
    }

    void addWeight(FPType w) { _weight += w; }

    /// Sort the entries from `begin` on and add their weights to `weightBefore` in that order,
    /// as brute force adds them; rounding makes a weight sum depend on the order of its terms.
    void sortAndReweigh(size_t begin, FPType weightBefore, const FPType * weights)
    {
        if (_size - begin < 2) return;
        daal::algorithms::internal::qSort<size_t, cpu>(_size - begin, _values + begin);
        FPType sum = weightBefore;
        for (size_t k = begin; k < _size; k++) sum += weights[_values[k]];
        _weight = sum;
    }

    size_t get(size_t id) const { return _values[id]; }

    const size_t * values() const { return _values; }

    size_t size() const { return _size; }

    FPType weight() const { return _weight; }

    size_t capacity() const { return _capacity; }

private:
    // Doubles the capacity, or takes minCapacity if that is larger. Returns nonzero
    // on failure and then leaves the neighborhood unchanged.
    int grow(size_t minCapacity)
    {
        const size_t doubled     = (_capacity == 0 ? defaultSize : _capacity * 2);
        const size_t newCapacity = services::internal::max<cpu, size_t>(doubled, minCapacity);
        size_t * const newValues = daal::services::internal::service_scalable_malloc<size_t, cpu>(newCapacity);

        if (!newValues)
        {
            return 1;
        }
        _capacity = newCapacity;

        int result = 0;
        if (_values != nullptr)
        {
            result = services::internal::daal_memcpy_s(newValues, _size * sizeof(size_t), _values, _size * sizeof(size_t));
            daal::services::internal::service_scalable_free<size_t, cpu>(_values);
            _values = nullptr;
        }
        _values = newValues;

        return !!result;
    }

    size_t * _values;

    size_t _capacity;
    size_t _size;

    FPType _weight;
};

/// Array of `n` atomics that threads can update concurrently.
template <typename T, CpuType cpu>
class AtomicArray
{
public:
    AtomicArray() = default;
    ~AtomicArray()
    {
        if (_data) daal::services::internal::service_free<std::atomic<T>, cpu>(_data);
    }
    AtomicArray(const AtomicArray &)             = delete;
    AtomicArray & operator=(const AtomicArray &) = delete;

    services::Status init(size_t n, T value)
    {
        DAAL_OVERFLOW_CHECK_BY_MULTIPLICATION(size_t, n, sizeof(std::atomic<T>));
        _data = daal::services::internal::service_malloc<std::atomic<T>, cpu>(n);
        DAAL_CHECK_MALLOC(_data);
        for (size_t i = 0; i < n; i++) new (_data + i) std::atomic<T>(value);
        return services::Status();
    }

    std::atomic<T> & operator[](size_t i) { return _data[i]; }

private:
    std::atomic<T> * _data = nullptr;
};

/// Union-find over rows that threads can join concurrently. The root of a set is its smallest row,
/// so numbering the roots in row order numbers the sets by their first row.
template <CpuType cpu>
class ConcurrentUnionFind
{
public:
    services::Status init(size_t n)
    {
        DAAL_CHECK_STATUS_VAR(_parent.init(n, 0));
        for (size_t i = 0; i < n; i++) _parent[i].store(i, std::memory_order_relaxed);
        return services::Status();
    }

    size_t find(size_t x)
    {
        size_t p = _parent[x].load(std::memory_order_relaxed);
        while (p != x)
        {
            // A row that is not a root never becomes one, so halving its path only writes an ancestor.
            const size_t gp = _parent[p].load(std::memory_order_relaxed);
            if (gp != p) _parent[x].store(gp, std::memory_order_relaxed);
            x = gp;
            p = _parent[x].load(std::memory_order_relaxed);
        }
        return x;
    }

    void unite(size_t a, size_t b)
    {
        while (true)
        {
            a = find(a);
            b = find(b);
            if (a == b) return;
            if (a < b)
            {
                const size_t t = a;
                a              = b;
                b              = t;
            }
            size_t expected = a;
            if (_parent[a].compare_exchange_strong(expected, b)) return;
        }
    }

    /// Point every row of the first `n` straight at its root; not safe concurrently with `unite`.
    void flatten(size_t n)
    {
        for (size_t i = 0; i < n; i++)
        {
            const size_t p = _parent[i].load(std::memory_order_relaxed);
            _parent[i].store(_parent[p].load(std::memory_order_relaxed), std::memory_order_relaxed);
        }
    }

private:
    AtomicArray<size_t, cpu> _parent;
};

template <typename FPType, CpuType cpu>
struct TlsNTask
{
    TlsNTask(size_t n) { neighs = new Neighborhood<FPType, cpu>[n]; }

    ~TlsNTask()
    {
        if (neighs)
        {
            delete[] neighs;
            neighs = nullptr;
        }
    }

    static TlsNTask * create(size_t n)
    {
        TlsNTask<FPType, cpu> * result = new TlsNTask<FPType, cpu>(n);
        if (!result)
        {
            return nullptr;
        }
        if (!result->neighs)
        {
            delete result;
            result = nullptr;
            return nullptr;
        }
        return result;
    }

    Neighborhood<FPType, cpu> * neighs;
};

template <typename FPType, CpuType cpu>
struct NTask
{
    NTask(size_t _n)
    {
        n        = _n;
        tlsNTask = new daal::tls<TlsNTask<FPType, cpu> *>([=]() -> TlsNTask<FPType, cpu> * { return TlsNTask<FPType, cpu>::create(n); });
    }

    ~NTask()
    {
        if (tlsNTask)
        {
            tlsNTask->reduce([=](TlsNTask<FPType, cpu> * tt) -> void {
                delete tt;
                tt = nullptr;
            });
            delete tlsNTask;
        }
    }

    static services::SharedPtr<NTask<FPType, cpu> > create(size_t n)
    {
        services::SharedPtr<NTask<FPType, cpu> > result(new NTask<FPType, cpu>(n));
        if (result.get() && (!result->tlsNTask))
        {
            result.reset();
        }
        return result;
    }

    size_t n;
    daal::tls<TlsNTask<FPType, cpu> *> * tlsNTask;
};

/// Maps `eps` to the space the distances are compared in: squared for Euclidean, raised to `p`
/// for Minkowski, unchanged for the metrics that take no root.
///
/// @param[in] metric Distance metric
/// @param[in] eps    Neighborhood radius in the units of `metric`
/// @param[in] p      Minkowski degree; ignored by the other metrics
/// @return The threshold the unrooted distances are compared against
template <typename FPType, CpuType cpu>
inline FPType poweredEpsilon(PairwiseDistanceType metric, FPType eps, FPType p)
{
    switch (metric)
    {
    case PairwiseDistanceType::euclidean: return eps * eps;
    case PairwiseDistanceType::minkowski: return MathInst<FPType, cpu>::sPowx(eps, p);
    default: return eps;
    }
}

/// Distance between `a` and `b` in the form `poweredEpsilon` is compared with: squared for
/// euclidean, raised to `p` for minkowski, the distance itself otherwise. Not for cosine.
/// Minkowski uses `scratch`, of at least `dim` values.
template <typename FPType, CpuType cpu>
inline FPType poweredDistance(PairwiseDistanceType metric, FPType p, const FPType * a, const FPType * b, size_t dim, FPType * scratch)
{
    FPType acc = FPType(0);
    switch (metric)
    {
    case PairwiseDistanceType::euclidean:
        PRAGMA_OMP_SIMD_ARGS(reduction(+ : acc))
        for (size_t k = 0; k < dim; k++) acc += (a[k] - b[k]) * (a[k] - b[k]);
        return acc;
    case PairwiseDistanceType::manhattan:
        PRAGMA_OMP_SIMD_ARGS(reduction(+ : acc))
        for (size_t k = 0; k < dim; k++) acc += (a[k] > b[k]) ? a[k] - b[k] : b[k] - a[k];
        return acc;
    case PairwiseDistanceType::chebyshev:
        PRAGMA_OMP_SIMD_ARGS(reduction(max : acc))
        for (size_t k = 0; k < dim; k++)
        {
            const FPType d = (a[k] > b[k]) ? a[k] - b[k] : b[k] - a[k];
            acc            = (d > acc) ? d : acc;
        }
        return acc;
    default:
        PRAGMA_OMP_SIMD
        for (size_t k = 0; k < dim; k++) scratch[k] = (a[k] > b[k]) ? a[k] - b[k] : b[k] - a[k];
        MathInst<FPType, cpu>::vPowx(dim, scratch, p, scratch);
        PRAGMA_OMP_SIMD_ARGS(reduction(+ : acc))
        for (size_t k = 0; k < dim; k++) acc += scratch[k];
        return acc;
    }
}

template <Method, typename FPType, CpuType cpu>
class NeighborhoodEngine
{
public:
    NeighborhoodEngine(const NumericTable * inTable, const NumericTable * outTable, const NumericTable * weights, FPType eps, FPType p,
                       PairwiseDistanceType metric = PairwiseDistanceType::euclidean);

    services::Status queryFull(Neighborhood<FPType, cpu> * neighs, bool doReset = false);

    services::Status query(size_t * indices, size_t n, Neighborhood<FPType, cpu> * neighs, bool doReset = false);
};

template <typename FPType, CpuType cpu>
class NeighborhoodEngine<defaultDense, FPType, cpu>
{
    DAAL_NEW_DELETE();

public:
    NeighborhoodEngine(const NumericTable * inTable, const NumericTable * outTable, const NumericTable * weights, FPType eps, FPType p,
                       PairwiseDistanceType metric = PairwiseDistanceType::euclidean, NeighborhoodSearch search = NeighborhoodSearch::bruteForce,
                       size_t leafSize = 30)
        : _inTable(inTable), _outTable(outTable), _weights(weights), _eps(eps), _p(p), _metric(metric), _search(search), _leafSize(leafSize)
    {
        // Brute force compares the powered distances, so an underflowed or overflowed powered epsilon
        // decides pairs that the tree bounds and the Minkowski shortcuts would decide otherwise.
        const FPType epsP = poweredEpsilon<FPType, cpu>(_metric, _eps, _p);
        if (!(epsP >= services::internal::MinVal<FPType>::get() && epsP <= services::internal::MaxVal<FPType>::get()))
        {
            _search = NeighborhoodSearch::bruteForce;
        }
    }

    ~NeighborhoodEngine() {}

    NeighborhoodEngine(const NeighborhoodEngine &)             = delete;
    NeighborhoodEngine & operator=(const NeighborhoodEngine &) = delete;

    size_t getIndex(size_t * idx, FPType * array, size_t size, FPType cmp)
    {
        size_t count = 0;

        for (size_t i = 0; i < size; ++i)
        {
            if (array[i] <= cmp)
            {
                idx[count++] = i;
            }
        }
        return count;
    }

    services::Status queryFull(Neighborhood<FPType, cpu> * neighs, bool doReset = false)
    {
        DAAL_CHECK_STATUS_VAR(prepareTree());
        if (_search != NeighborhoodSearch::bruteForce) return queryTree(nullptr, _inTable->getNumberOfRows(), neighs, doReset);
        services::SharedPtr<PairwiseDistances<FPType, cpu> > metric(createPairwiseDistances<FPType, cpu>(*_inTable, *_outTable, _metric, (double)_p));
        DAAL_CHECK_MALLOC(metric.get());
        return queryFullImpl(*metric, neighs, doReset);
    }

    /// Pass the neighbors `offset + idx[k]` of each row `i` with `beginRow(i)` to `visit`, maybe in several
    /// calls from one thread; `w[idx[k]]` is a weight, 1 when `w` is null, and `visit` is false on failure.
    template <typename Visitor>
    services::Status visitAll(Visitor & visitor)
    {
        DAAL_CHECK_STATUS_VAR(prepareTree());
        if (_search != NeighborhoodSearch::bruteForce) return visitTree(visitor);
        services::SharedPtr<PairwiseDistances<FPType, cpu> > metric(createPairwiseDistances<FPType, cpu>(*_inTable, *_outTable, _metric, (double)_p));
        DAAL_CHECK_MALLOC(metric.get());
        return visitBruteForce(*metric, visitor);
    }

    services::Status query(size_t * indices, size_t n, Neighborhood<FPType, cpu> * neighs, bool doReset = false)
    {
        DAAL_CHECK_STATUS_VAR(prepareTree());
        if (_search != NeighborhoodSearch::bruteForce) return queryTree(indices, n, neighs, doReset);
        // The same engine as `queryFull`, so both paths share `poweredEpsilon`.
        services::SharedPtr<PairwiseDistances<FPType, cpu> > metric(createPairwiseDistances<FPType, cpu>(*_inTable, *_outTable, _metric, (double)_p));
        DAAL_CHECK_MALLOC(metric.get());
        return queryImpl([&](const FPType * a, const FPType * b, size_t dim) { return metric->computeDistance(a, b, dim); }, indices, n, neighs,
                         doReset);
    }

private:
    /// Whether `b` is within epsilon of `a`, decided as brute force does. For Minkowski, the
    /// L_inf and L_1 distances bound it on both sides, so the powers are taken only between them.
    bool isNeighbor(const FPType * a, const FPType * b, size_t dim, FPType epsP, FPType * scratch) const
    {
        if (_metric == PairwiseDistanceType::minkowski)
        {
            FPType maxDiff = FPType(0);
            FPType sumDiff = FPType(0);
            PRAGMA_OMP_SIMD_ARGS(reduction(max : maxDiff) reduction(+ : sumDiff))
            for (size_t k = 0; k < dim; k++)
            {
                const FPType d = (a[k] > b[k]) ? a[k] - b[k] : b[k] - a[k];
                maxDiff        = (d > maxDiff) ? d : maxDiff;
                sumDiff += d;
            }
            // The margins leave the cases rounding could decide to the exact check.
            if (maxDiff > _eps + _eps * treeRoundingMargin<FPType>) return false;
            if (sumDiff + sumDiff * treeRoundingMargin<FPType> <= _eps) return true;
        }
        return poweredDistance<FPType, cpu>(_metric, _p, a, b, dim, scratch) <= epsP;
    }

    /// Build the tree on the first query. Non-finite data go to brute force, which leaves such rows out of the neighborhoods.
    services::Status prepareTree()
    {
        if (_search == NeighborhoodSearch::bruteForce || _treeBuilt) return services::Status();
        bool finite = true;
        DAAL_CHECK_STATUS_VAR(_tree.build(_outTable, _search, _metric, (double)_p, _leafSize, finite));
        _treeBuilt = true;
        if (!finite) _search = NeighborhoodSearch::bruteForce;
        return services::Status();
    }

    /// Call `rowFn(i, row, weights, neighbors)` for the rows `indices`, or the first `n` rows; `neighbors(add)`
    /// calls `add(j)` for each tree candidate `j` within the powered epsilon. `rowFn` is false on failure.
    template <typename RowFn>
    services::Status forEachTreeRow(const size_t * indices, size_t n, const RowFn & rowFn)
    {
        if (_outTable->getNumberOfRows() == 0 || n == 0) return services::Status();

        const size_t dim     = _inTable->getNumberOfColumns();
        const size_t outDim  = _outTable->getNumberOfColumns();
        const bool sameTable = (_inTable == _outTable);
        DAAL_ASSERT(outDim >= dim);

        ReadRows<FPType, cpu> inRows;
        const FPType * inData = _tree.data();
        if (!sameTable)
        {
            inRows.set(const_cast<NumericTable *>(_inTable), 0, _inTable->getNumberOfRows());
            DAAL_CHECK_BLOCK_STATUS(inRows);
            inData = inRows.get();
        }
        ReadRows<FPType, cpu> weightsRows;
        if (_weights)
        {
            weightsRows.set(const_cast<NumericTable *>(_weights), 0, _outTable->getNumberOfRows());
            DAAL_CHECK_BLOCK_STATUS(weightsRows);
        }
        const FPType * const weights = weightsRows.get();
        const FPType * const outData = _tree.data();
        const FPType epsP            = poweredEpsilon<FPType, cpu>(_metric, _eps, _p);

        const auto processRow = [&](size_t i, FPType * scratch) {
            const size_t row              = indices ? indices[i] : i;
            const FPType * const queryRow = inData + row * dim;
            const auto neighbors          = [&](const auto & add) {
                _tree.forEachCandidate(queryRow, _eps, [&](size_t j) {
                    // A row is always in its own neighborhood, as in brute force.
                    if ((sameTable && j == row) || isNeighbor(queryRow, outData + j * outDim, dim, epsP, scratch)) add(j);
                });
            };
            return rowFn(i, row, weights, neighbors);
        };

        // The memory-saving mode asks for one row at a time; a parallel loop costs more than it.
        if (n < _serialQueryCount)
        {
            if (_scratch.size() < dim) DAAL_CHECK_MALLOC(_scratch.reset(dim));
            for (size_t i = 0; i < n; i++) DAAL_CHECK_MALLOC(processRow(i, _scratch.get()));
            return services::Status();
        }
        TlsMem<FPType, cpu> tlsScratch(dim);
        SafeStatus safeStat;
        daal::threader_for(n, 1, [&](size_t i) {
            FPType * const scratch = tlsScratch.local();
            DAAL_CHECK_MALLOC_THR(scratch);
            if (!processRow(i, scratch)) safeStat.add(services::ErrorMemoryAllocationFailed);
        });
        return safeStat.detach();
    }

    services::Status queryTree(const size_t * indices, size_t n, Neighborhood<FPType, cpu> * neighs, bool doReset)
    {
        return forEachTreeRow(indices, n, [&](size_t i, size_t, const FPType * weights, const auto & neighbors) {
            Neighborhood<FPType, cpu> & neigh = neighs[i];
            if (doReset) neigh.reset();
            const size_t begin        = neigh.size();
            const FPType weightBefore = neigh.weight();
            bool failed               = false;
            neighbors([&](size_t j) { failed |= (neigh.add(j, weights ? weights[j] : FPType(1)) != 0); });
            // The tree visits the rows out of input order, so the weights are summed again in it.
            if (weights && !failed) neigh.sortAndReweigh(begin, weightBefore, weights);
            return !failed;
        });
    }

    /// `visitAll` through the tree: each row's neighbors go to the visitor in one call, from a per-thread
    /// list, sorted into input order when `Visitor::ordered` so weight sums round as in brute force.
    template <typename Visitor>
    services::Status visitTree(Visitor & visitor)
    {
        daal::tls<Neighborhood<FPType, cpu> *> tlsNeigh([]() { return new Neighborhood<FPType, cpu>; });
        const services::Status s =
            forEachTreeRow(nullptr, _inTable->getNumberOfRows(), [&](size_t, size_t row, const FPType * weights, const auto & neighbors) {
                if (!visitor.beginRow(row)) return true;
                Neighborhood<FPType, cpu> * const neigh = tlsNeigh.local();
                if (!neigh) return false;
                neigh->reset();
                bool failed = false;
                neighbors([&](size_t j) { failed |= (neigh->add(j, FPType(0)) != 0); });
                if (failed) return false;
                if (weights && Visitor::ordered) neigh->sortAndReweigh(0, FPType(0), weights);
                return visitor.visit(row, neigh->values(), neigh->size(), 0, weights);
            });
        tlsNeigh.reduce([](Neighborhood<FPType, cpu> * neigh) { delete neigh; });
        return s;
    }

    /// Stores the neighbors in `neighs`.
    struct StoreVisitor
    {
        static const bool ordered = true;
        Neighborhood<FPType, cpu> * neighs;
        bool doReset;

        bool beginRow(size_t i)
        {
            if (doReset) neighs[i].reset();
            return true;
        }

        bool visit(size_t i, const size_t * idx, size_t count, size_t offset, const FPType * w)
        {
            if (neighs[i].allocateNewEntries(count)) return false;
            for (size_t k = 0; k < count; k++) neighs[i].fastAdd(idx[k] + offset, w[idx[k]]);
            return true;
        }
    };

    services::Status queryFullImpl(PairwiseDistances<FPType, cpu> & metric, Neighborhood<FPType, cpu> * neighs, bool doReset)
    {
        StoreVisitor visitor { neighs, doReset };
        return visitBruteForce(metric, visitor);
    }

    /// `visitAll` by brute force: a row's neighbors go to the visitor one block of 128 output rows
    /// at a time, in input order, with `w` the weights of that block.
    template <typename Visitor>
    services::Status visitBruteForce(PairwiseDistances<FPType, cpu> & metric, Visitor & visitor)
    {
        SafeStatus safeStat;

        const size_t inRows  = _inTable->getNumberOfRows();
        const size_t outRows = _outTable->getNumberOfRows();

        if (outRows == 0)
        {
            return services::Status();
        }

        const size_t dim    = _inTable->getNumberOfColumns();
        const size_t outDim = _outTable->getNumberOfColumns();
        DAAL_ASSERT(outDim >= dim);

        DAAL_CHECK_STATUS_VAR(metric.init());

        const FPType epsP    = poweredEpsilon<FPType, cpu>(_metric, _eps, _p);
        const bool sameTable = (_inTable == _outTable);

        const size_t inBlockSize = _bruteInBlockSize;
        const size_t nInBlocks   = inRows / inBlockSize + (inRows % inBlockSize > 0);

        const size_t outBlockSize = 128;
        const size_t nOutBlocks   = outRows / outBlockSize + (outRows % outBlockSize > 0);

        TlsMem<FPType, cpu> tls(inBlockSize * outBlockSize);
        TlsMem<size_t, cpu> tlsIdx(outBlockSize);

        TArray<FPType, cpu> onesWeightsArray(outBlockSize);
        FPType * onesWeights = onesWeightsArray.get();
        DAAL_CHECK_MALLOC(onesWeights);
        daal::services::internal::service_memset_seq<FPType, cpu>(onesWeights, FPType(1), outBlockSize);

        daal::threader_for(nInBlocks, 1, [&](size_t inBlock) {
            size_t i1    = inBlock * inBlockSize;
            size_t i2    = (inBlock + 1 == nInBlocks ? inRows : i1 + inBlockSize);
            size_t iSize = i2 - i1;

            bool active[_bruteInBlockSize];
            bool anyActive = false;
            for (size_t i = 0; i < iSize; i++)
            {
                active[i] = visitor.beginRow(i + i1);
                anyActive |= active[i];
            }
            if (!anyActive) return;

            ReadRows<FPType, cpu> inDataRows(const_cast<NumericTable *>(_inTable), i1, i2 - i1);
            DAAL_CHECK_BLOCK_STATUS_THR(inDataRows);
            const FPType * const inData = inDataRows.get();

            FPType * local = tls.local();

            DAAL_CHECK_MALLOC_THR(local);

            size_t * idx = tlsIdx.local();
            DAAL_CHECK_MALLOC_THR(idx);

            for (size_t outBlock = 0; outBlock < nOutBlocks; outBlock++)
            {
                size_t j1    = outBlock * outBlockSize;
                size_t j2    = (outBlock + 1 == nOutBlocks ? outRows : j1 + outBlockSize);
                size_t jSize = j2 - j1;

                ReadRows<FPType, cpu> outDataRows(const_cast<NumericTable *>(_outTable), j1, j2 - j1);
                DAAL_CHECK_BLOCK_STATUS_THR(outDataRows);
                const FPType * const outData = outDataRows.get();

                ReadRows<FPType, cpu> weightsRows;
                if (_weights)
                {
                    weightsRows.set(const_cast<NumericTable *>(_weights), j1, j2 - j1);
                    DAAL_CHECK_BLOCK_STATUS_THR(weightsRows);
                }
                const FPType * const weights = weightsRows.get() ? weightsRows.get() : onesWeights;

                metric.computeBatch(inData, outData, i1, iSize, j1, jSize, local);
                if (sameTable)
                {
                    // A row is always in its own neighborhood.
                    const size_t kStart = services::internal::max<cpu, size_t>(i1, j1);
                    const size_t kEnd   = services::internal::min<cpu, size_t>(i2, j2);
                    for (size_t k = kStart; k < kEnd; k++) local[(k - i1) * jSize + (k - j1)] = FPType(0);
                }

                for (size_t i = 0; i < iSize; i++)
                {
                    if (!active[i]) continue;
                    const size_t indexes = getIndex(idx, local + i * jSize, jSize, epsP);
                    DAAL_CHECK_MALLOC_THR(visitor.visit(i + i1, idx, indexes, j1, weights));
                }
            }
        });

        return safeStat.detach();
    }

    template <typename Distance>
    services::Status queryImpl(Distance dist, size_t * indices, size_t n, Neighborhood<FPType, cpu> * neighs, bool doReset)
    {
        SafeStatus safeStat;
        services::Status s;

        const size_t outRows = _outTable->getNumberOfRows();

        if (outRows == 0)
        {
            return s;
        }

        const size_t dim    = _inTable->getNumberOfColumns();
        const size_t outDim = _outTable->getNumberOfColumns();
        DAAL_ASSERT(outDim >= dim);

        services::SharedPtr<NTask<FPType, cpu> > nTask = NTask<FPType, cpu>::create(n);
        DAAL_CHECK_MALLOC(nTask.get());

        TArray<ReadRows<FPType, cpu>, cpu> queryRows(n);
        DAAL_CHECK_MALLOC(queryRows.get());

        for (size_t i = 0; i < n; i++)
        {
            queryRows[i].set(const_cast<NumericTable *>(_inTable), indices[i], 1);
            DAAL_CHECK_BLOCK_STATUS(queryRows[i]);
        }

        if (doReset)
        {
            for (size_t i = 0; i < n; i++)
            {
                neighs[i].reset();
            }
        }

        const FPType epsP    = poweredEpsilon<FPType, cpu>(_metric, _eps, _p);
        const bool sameTable = (_inTable == _outTable);

        size_t outBlockSize = 256;
        size_t nOutBlocks   = outRows / outBlockSize + (outRows % outBlockSize > 0);

        daal::threader_for(nOutBlocks, 1, [&](size_t outBlock) {
            TlsNTask<FPType, cpu> * tlsNTask = nTask->tlsNTask->local();
            DAAL_CHECK_MALLOC_THR(tlsNTask);

            Neighborhood<FPType, cpu> * localNeighs = tlsNTask->neighs;
            DAAL_CHECK_MALLOC_THR(localNeighs);

            size_t j1    = outBlock * outBlockSize;
            size_t j2    = (outBlock + 1 == nOutBlocks ? outRows : j1 + outBlockSize);
            size_t jSize = j2 - j1;

            ReadRows<FPType, cpu> outDataRows(const_cast<NumericTable *>(_outTable), j1, j2 - j1);
            DAAL_CHECK_BLOCK_STATUS_THR(outDataRows);
            const FPType * const outData = outDataRows.get();

            ReadRows<FPType, cpu> weightsRows;
            if (_weights)
            {
                weightsRows.set(const_cast<NumericTable *>(_weights), j1, j2 - j1);
                DAAL_CHECK_BLOCK_STATUS_THR(weightsRows);
            }
            const FPType * const weights = weightsRows.get();

            for (size_t i = 0; i < n; i++)
            {
                for (size_t j = 0; j < jSize; j++)
                {
                    // A row is always in its own neighborhood, as in `queryFull`.
                    if ((sameTable && indices[i] == j + j1) || dist(queryRows[i].get(), &outData[j * outDim], dim) <= epsP)
                    {
                        DAAL_CHECK_MALLOC_THR(!localNeighs[i].add(j + j1, (weights ? weights[j] : (FPType)1.0)));
                    }
                }
            }
        });

        s = safeStat.detach();
        DAAL_CHECK_STATUS_VAR(s);

        nTask->tlsNTask->reduce([&](TlsNTask<FPType, cpu> * tt) -> void {
            Neighborhood<FPType, cpu> * localNeighs = tt->neighs;
            if (localNeighs)
            {
                for (size_t i = 0; i < n; i++)
                {
                    const size_t localSize = localNeighs[i].size();
                    if (neighs[i].allocateNewEntries(localSize))
                    {
                        s |= services::Status(services::ErrorMemoryAllocationFailed);
                        return;
                    }
                    for (size_t j = 0; j < localSize; j++)
                    {
                        neighs[i].fastAdd(localNeighs[i].get(j), 0);
                    }
                    neighs[i].addWeight(localNeighs[i].weight());
                }
            }
        });

        return s;
    }

    const NumericTable * _inTable;
    const NumericTable * _outTable;
    const NumericTable * _weights;

    FPType _eps;
    FPType _p;
    PairwiseDistanceType _metric;
    NeighborhoodSearch _search;
    size_t _leafSize;
    TreeNeighborhoodIndex<FPType, cpu> _tree;
    bool _treeBuilt = false;
    TArray<FPType, cpu> _scratch;
    static const size_t _serialQueryCount = 64;
    static const size_t _bruteInBlockSize = 128;
};

template <typename FPType, CpuType cpu>
FPType findKthStatistic(FPType * values, size_t nElements, size_t k)
{
    if (nElements == 0)
    {
        return (FPType)0;
    }

    if (k >= nElements)
    {
        k = nElements - 1;
    }

    size_t l = 0;
    size_t r = nElements - 1;
    while (l < r)
    {
        FPType med = values[k];
        int i      = l;
        int j      = r;
        while (i <= j)
        {
            while (values[i] < med)
            {
                i++;
            }
            while (med < values[j])
            {
                j--;
            }
            if (i <= j)
            {
                daal::services::internal::swap<cpu, FPType>(values[i], values[j]);
                i++;
                j--;
            }
        }
        if (j < k)
        {
            l = i;
        }
        if (k < i)
        {
            r = j;
        }
    }

    return values[k];
}

} // namespace internal
} // namespace dbscan
} // namespace algorithms
} // namespace daal

#endif
