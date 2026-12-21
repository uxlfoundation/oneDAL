/* file: service_kernel_math.h */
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
//  Implementation of math functions.
//--
*/

#ifndef __SERVICE_KERNEL_MATH_H__
#define __SERVICE_KERNEL_MATH_H__

#include <type_traits>

#include "services/daal_defines.h"
#include "services/env_detect.h"
#include "src/algorithms/service_error_handling.h"
#include "data_management/data/data_dictionary.h"
#include "data_management/features/defines.h"
#include "services/error_handling.h"
#include "src/data_management/service_numeric_table.h"
#include "src/services/service_data_utils.h"
#include "src/services/service_allocators.h"
#include "src/services/service_arrays.h"
#include "src/services/service_utils.h"
#include "src/services/service_defines.h"
#include "src/threading/threading.h"
#include "src/externals/service_blas.h"
#include "src/algorithms/service_adaptive_bf16.h"
#include "src/externals/service_dispatch.h"
#include "src/externals/service_lapack.h"
#include "src/externals/service_memory.h"
#include "src/externals/service_math.h"
#include "src/services/service_profiler.h"

#if defined(DAAL_INTEL_CPP_COMPILER)
    #include "immintrin.h"
#endif

namespace daal
{
namespace algorithms
{
namespace internal
{
using namespace daal::internal;
using namespace daal::services;

template <typename FPType, CpuType cpu>
FPType distancePow2(const FPType * a, const FPType * b, size_t dim)
{
    FPType sum = 0.0;

    for (size_t i = 0; i < dim; i++)
    {
        sum += (b[i] - a[i]) * (b[i] - a[i]);
    }

    return sum;
}

template <typename FPType, CpuType cpu>
FPType distancePow(const FPType * a, const FPType * b, size_t dim, FPType p)
{
    FPType sum = 0.0;

    for (size_t i = 0; i < dim; i++)
    {
        sum += daal::internal::MathInst<FPType, cpu>::sPowx(b[i] - a[i], p);
    }

    return sum;
}

template <typename FPType, CpuType cpu>
FPType distance(const FPType * a, const FPType * b, size_t dim, FPType p)
{
    FPType sum = 0.0;

    for (size_t i = 0; i < dim; i++)
    {
        sum += daal::internal::MathInst<FPType, cpu>::sPowx(b[i] - a[i], p);
    }

    return daal::internal::MathInst<FPType, cpu>::sPowx(sum, (FPType)1.0 / p);
}

enum class PairwiseDistanceType
{
    minkowski,
    euclidean,
    chebyshev,
    cosine,
    manhattan,
};

template <typename FPType, CpuType cpu>
class PairwiseDistances
{
public:
    virtual ~PairwiseDistances() {};

    virtual services::Status init() = 0;

    virtual PairwiseDistanceType getType() = 0;

    virtual services::Status computeBatch(const FPType * const a, const FPType * const b, size_t aOffset, size_t aSize, size_t bOffset, size_t bSize,
                                          FPType * const res) = 0;

    virtual services::Status finalize(const size_t n, FPType * a) = 0;

    /// Distance of two rows in the same form as `computeBatch` writes it. Does not need `init`.
    virtual FPType computeDistance(const FPType * x, const FPType * y, size_t n) const = 0;
};

// ---------------------------------------------------------------------------
// BF16GemmDispatcher
//
// Encapsulates the decision of whether to use AMX-BF16 for a float32 GEMM,
// and performs the conversion + dispatch when eligible.
//
// Design principles:
//  - Hardware capability and the stored precision hint are checked at runtime,
//    so daal_set_float32_matmul_precision() affects subsequent GEMM calls.
//  - Matrix-size threshold (kMinDim) is owned by the dispatcher, not the caller.
//  - Primary template handles all non-float types with zero overhead.
// ---------------------------------------------------------------------------

#if !defined(DAAL_REF) && defined(__AVX512F__)

/// Minimum GEMM dimension for which AMX-BF16 is profitable.
/// BF16 conversion overhead outweighs the GEMM benefit for small tiles.
static constexpr DAAL_INT kBF16MinDim = 64;

inline bool allow_bf16_gemm(DAAL_INT m, DAAL_INT n, DAAL_INT k)
{
    if (!daal_allow_amx_bf16_matmul())
    {
        return false;
    }

    // require_bf16 is an explicit opt-in for experiments/frontends: use BF16
    // for supported operations on supported hardware, without the performance
    // heuristic. allow_bf16 keeps the conservative threshold.
    if (daal_require_amx_bf16_matmul())
    {
        return true;
    }

    return m >= kBF16MinDim && n >= kBF16MinDim && k >= kBF16MinDim;
}

inline void convert_f32_buffer_to_bf16_rne(const float * src, size_t count, MKL_BF16 * dst)
{
    PRAGMA_OMP_SIMD
    for (size_t i = 0; i < count; ++i)
    {
        dst[i] = roundToBF16(src[i]);
    }
}

/// Primary template: use standard BLAS for all non-float types.
template <typename FPType, CpuType cpu>
struct BF16GemmDispatcher
{
    static void compute(const FPType * a, const FPType * b, DAAL_INT m, DAAL_INT n, DAAL_INT k, FPType * out, void * = nullptr)
    {
        const char transa = 't', transb = 'n';
        const FPType alpha = FPType(1), beta = FPType(0);
        BlasInst<FPType, cpu>::xxgemm(&transa, &transb, &m, &n, &k, &alpha, b, &k, a, &k, &beta, out, &m);
    }
};

template <CpuType cpu>
struct BF16GemmDispatcher<float, cpu>
{
    static void compute(const float * a, const float * b, DAAL_INT m, DAAL_INT n, DAAL_INT k, float * out, MKL_BF16 * b16 = nullptr)
    {
        if (allow_bf16_gemm(m, n, k))
        {
            const size_t szA = static_cast<size_t>(n) * static_cast<size_t>(k);
            const size_t szB = static_cast<size_t>(m) * static_cast<size_t>(k);

            daal::services::internal::TArray<MKL_BF16, cpu> a16(szA);
            if (!a16.get())
            {
                computeFallback(a, b, m, n, k, out);
                return;
            }
            convert_f32_buffer_to_bf16_rne(a, szA, a16.get());

            daal::services::internal::TArray<MKL_BF16, cpu> localB16;
            MKL_BF16 * b16Buffer = b16;
            if (!b16Buffer)
            {
                localB16.reset(szB);
                if (!localB16.get())
                {
                    computeFallback(a, b, m, n, k, out);
                    return;
                }
                b16Buffer = localB16.get();
                convert_f32_buffer_to_bf16_rne(b, szB, b16Buffer);
            }

            // The caller holds thread-local distance buffers. Do not run another block while waiting in MKL.
            daal::threader_isolate([&]() {
                const int previous = mkl_set_num_threads_local(1);
                cblas_gemm_bf16bf16f32(CblasRowMajor, CblasNoTrans, CblasTrans, n, m, k, 1.0f, a16.get(), k, b16Buffer, k, 0.0f, out, m);
                mkl_set_num_threads_local(previous);
            });
            return;
        }

        computeFallback(a, b, m, n, k, out);
    }

private:
    static void computeFallback(const float * a, const float * b, DAAL_INT m, DAAL_INT n, DAAL_INT k, float * out)
    {
        const char transa = 't', transb = 'n';
        const float alpha = 1.0f, beta = 0.0f;
        BlasInst<float, cpu>::xxgemm(&transa, &transb, &m, &n, &k, &alpha, b, &k, a, &k, &beta, out, &m);
    }
};

#endif // !defined(DAAL_REF) && defined(__AVX512F__)

// compute: sum(A^2, 2) + sum(B^2, 2) -2*A*B'
template <typename FPType, CpuType cpu>
class EuclideanDistances : public PairwiseDistances<FPType, cpu>
{
public:
    EuclideanDistances(const NumericTable & a, const NumericTable & b, bool squared = true, bool isSqrtNorm = false, FPType cancellationTolerance = 0)
        : _a(a), _b(b), _squared(squared), _isSqrtNorm(isSqrtNorm), _cancellationTolerance(cancellationTolerance)
    {}

    bool prepareSelfDistances(FPType radiusSquared, const AdaptiveGemmParameters & params)
    {
#if !defined(DAAL_REF) && defined(__AVX512F__)
        if constexpr (std::is_same_v<FPType, float> && cpu == avx512)
        {
            const size_t n = _a.getNumberOfRows(), k = _a.getNumberOfColumns();
            AdaptiveBF16Budget budget;
            if (&_a != &_b || !useAdaptiveBF16(n, n, k, params) || !budget.take(n, k) || !_left.prepare(_a, false)) return false;
            _rhs           = &_left;
            _radiusSquared = radiusSquared;
            return true;
        }
#else
        (void)radiusSquared;
        (void)params;
#endif
        return false;
    }

    bool prepareKnn(services::SharedPtr<AdaptiveBF16Cache> * cache, size_t neighbors, const AdaptiveGemmParameters & params = {}, size_t reserved = 0)
    {
#if !defined(DAAL_REF) && defined(__AVX512F__)
        if constexpr (std::is_same_v<FPType, float> && cpu == avx512)
        {
            if (!cache || daal_get_float32_matmul_precision() != Float32MatmulPrecision::adaptive_bf16 || !daal_has_amx_bf16()) return false;
            const size_t m = _a.getNumberOfRows(), n = _b.getNumberOfRows(), k = _a.getNumberOfColumns();
            const size_t threads = _daal_threader_get_max_threads();
            if (k != _b.getNumberOfColumns() || !useAdaptiveKnn(m, n, k, neighbors, threads, cache->get(), false, params)) return false;
            if (reserved > adaptiveBF16BudgetBytes) return false;
            AdaptiveBF16Budget budget(adaptiveBF16BudgetBytes - reserved);
            if (!budget.take(m, k)) return false;
            const bool snapshot = budget.take(n, k, true);
            if (!snapshot && (cache->get() || !budget.take(n, k))) return false;
            ReadRows<float, cpu> block(const_cast<NumericTable &>(_b), 0, n);
            if (!block.status().ok() || !block.get()) return false;
            const bool cached = cache->get() && (*cache)->matches(block.get(), n * k);
            const bool one    = params.maxProducts == 1;
            const bool a = _left.needsSplit(_a), b = _left.needsSplit(block.get(), n * k);
            if ((!one && a && b) || !useAdaptiveKnn(m, n, k, neighbors, threads, cached, !one && (a || b), params)) return false;
            if (!_left.prepare(_a, true, one)) return false;
            if (!snapshot)
            {
                // Large batches can still pack the training operand without retaining a copy between calls.
                if (!_right.prepare(block.get(), n * k, !_left.hasResidual(), one)) return false;
            }
            else if (!cached)
            {
                if (cache->get() && !budget.take(n, k, true))
                {
                    // Signal a confirmed mismatch so the next inference can budget just one snapshot.
                    cache->reset();
                    return false;
                }
                services::SharedPtr<AdaptiveBF16Cache> next(new AdaptiveBF16Cache());
                if (!next.get() || !next->prepare(block.get(), n * k, !_left.hasResidual(), one)) return false;
                *cache = next;
            }
            const auto & right = snapshot ? (*cache)->operand : _right;
            const bool split   = _left.hasResidual() || right.hasResidual();
            if ((_left.hasResidual() && right.hasResidual()) || !useAdaptiveKnn(m, n, k, neighbors, threads, cached, split, params)) return false;
            _rhs   = &right;
            _error = _left.distanceError(right, k);
            return true;
        }
#else
        (void)cache;
        (void)neighbors;
        (void)reserved;
        (void)params;
#endif
        return false;
    }

    ~EuclideanDistances() override {}

    PairwiseDistanceType getType() override { return PairwiseDistanceType::euclidean; }

    services::Status init() override
    {
        services::Status s;

        normBufferA.reset(_a.getNumberOfRows());
        DAAL_CHECK_MALLOC(normBufferA.get());
        s |= computeNorm(_a, normBufferA.get());

        if (&_a != &_b)
        {
            normBufferB.reset(_b.getNumberOfRows());
            DAAL_CHECK_MALLOC(normBufferB.get());
            s |= computeNorm(_b, normBufferB.get());
        }

        return s;
    }

    services::Status computeBatch(const FPType * const a, const FPType * const b, size_t aOffset, size_t aSize, size_t bOffset, size_t bSize,
                                  FPType * const res) override
    {
        const size_t nRowsA = aSize;
        const size_t nColsA = _a.getNumberOfColumns();
        const size_t nRowsB = bSize;

        const size_t nRowsC = nRowsA;
        const size_t nColsC = nRowsB;

        computeABt(a, b, nRowsA, nColsA, nRowsB, res, aOffset, bOffset);

        const FPType * const aa = normBufferA.get() + aOffset;
        const FPType * const bb = (&_a == &_b) ? normBufferA.get() + bOffset : normBufferB.get() + bOffset;

#if !defined(DAAL_REF) && defined(__AVX512F__)
        if (_rhs && _rhs != &_left)
        {
            // Only the kNN filter consumes these lower bounds. It computes actual distances before heap insertion.
            for (size_t i = 0; i < nRowsC; ++i)
            {
                PRAGMA_OMP_SIMD
                for (size_t j = 0; j < nColsC; ++j)
                {
                    res[i * nColsC + j] = (aa[i] + bb[j]) * (1 - _error) - 2 * res[i * nColsC + j];
                }
            }
            return services::Status();
        }
#endif
        for (size_t i = 0; i < nRowsC; i++)
        {
            PRAGMA_OMP_SIMD
            PRAGMA_VECTOR_ALWAYS
            for (size_t j = 0; j < nColsC; j++)
            {
                res[i * nColsC + j] = aa[i] + bb[j] - 2 * res[i * nColsC + j];
            }
        }

#if !defined(DAAL_REF) && defined(__AVX512F__)
        if (_rhs == &_left)
        {
            // Near zero or the DBSCAN boundary, subtraction of norms can obscure the decision.
            const FPType boundary  = _radiusSquared >= 0 ? _radiusSquared : FPType(0);
            const FPType tolerance = (nColsA + 8) * std::numeric_limits<FPType>::epsilon() * 4;
            for (size_t i = 0; i < nRowsC; ++i)
            {
                for (size_t j = 0; j < nColsC; ++j)
                {
                    FPType & d         = res[i * nColsC + j];
                    const FPType delta = _radiusSquared >= 0 ? std::abs(d - boundary) : d;
                    if (delta <= tolerance * (aa[i] + bb[j] + boundary)) d = distancePow2<FPType, cpu>(a + i * nColsA, b + j * nColsA, nColsA);
                }
            }
        }
#endif
        // Large common offsets can hide distinct points in the subtraction of squared norms.
        if (_cancellationTolerance > 0)
        {
            for (size_t i = 0; i < nRowsC; ++i)
            {
                for (size_t j = 0; j < nColsC; ++j)
                {
                    FPType & d = res[i * nColsC + j];
                    if (d <= _cancellationTolerance * (aa[i] + bb[j]))
                    {
                        d = distancePow2<FPType, cpu>(a + i * nColsA, b + j * nColsA, nColsA);
                    }
                }
            }
        }

        if (!_squared)
        {
            daal::internal::MathInst<FPType, cpu> math;
            daal::services::internal::TArray<FPType, cpu> tmpArr(nRowsC * nColsC);
            FPType * tmp = tmpArr.get();
            math.vSqrt(nRowsC * nColsC, res, tmp);

            services::internal::daal_memcpy_s(res, nRowsC * nColsC * sizeof(FPType), tmp, nRowsC * nColsC * sizeof(FPType));
        }

        return services::Status();
    }

    FPType computeDistance(const FPType * x, const FPType * y, const size_t n) const override
    {
        const FPType d = distancePow2<FPType, cpu>(x, y, n);
        return _squared ? d : MathInst<FPType, cpu>::sSqrt(d);
    }

    services::Status finalize(const size_t n, FPType * a) override
    {
        const size_t blockSize = 512;
        const size_t nBlocks   = n / blockSize + !!(n % blockSize);

        auto finalizeBlock = [=](size_t iBlock) {
            const size_t begin = iBlock * blockSize;
            const size_t end   = services::internal::min<cpu, size_t>(begin + blockSize, n);
            const size_t count = end - begin;

            for (size_t i = begin; i < end; ++i)
            {
                a[i] = services::internal::max<cpu, FPType>(FPType(0), a[i]);
            }
            MathInst<FPType, cpu>::vSqrt(count, a + begin, a + begin);
        };

        // One task per 32k entries. Inside a parallel region `threader_for_optional` runs serially,
        // so a caller's thread-local buffers stay valid.
        const size_t blocksPerTask = 64;
        const size_t nTasks        = nBlocks / blocksPerTask + !!(nBlocks % blocksPerTask);
        if (nTasks < 2)
        {
            for (size_t iBlock = 0; iBlock < nBlocks; ++iBlock)
            {
                finalizeBlock(iBlock);
            }
            return services::Status();
        }

        daal::threader_for_optional(static_cast<int64_t>(nTasks), 1, [&](int64_t iTask) {
            const size_t firstBlock = static_cast<size_t>(iTask) * blocksPerTask;
            const size_t lastBlock  = services::internal::min<cpu, size_t>(firstBlock + blocksPerTask, nBlocks);
            for (size_t iBlock = firstBlock; iBlock < lastBlock; ++iBlock)
            {
                finalizeBlock(iBlock);
            }
        });
        return services::Status();
    }

    services::Status computeBatch(size_t aOffset, size_t aSize, size_t bOffset, size_t bSize, FPType * const res)
    {
        ReadRows<FPType, cpu> aDataRows(const_cast<NumericTable *>(&_a), aOffset, aSize);
        DAAL_CHECK_BLOCK_STATUS(aDataRows);
        const FPType * const aData = aDataRows.get();

        ReadRows<FPType, cpu> bDataRows(const_cast<NumericTable *>(&_b), bOffset, bSize);
        DAAL_CHECK_BLOCK_STATUS(bDataRows);
        const FPType * const bData = bDataRows.get();

        return computeBatch(aData, bData, aOffset, aSize, bOffset, bSize, res);
    }

    services::Status computeFull(FPType * const res, size_t blockSize = 256)
    {
        SafeStatus safeStat;

        const size_t nRowsA  = _a.getNumberOfRows();
        const size_t nRowsB  = _b.getNumberOfRows();
        const size_t nBlocks = nRowsA / blockSize + (nRowsA % blockSize > 0);

        daal::threader_for(nBlocks, 1, [&](size_t iBlock) {
            const size_t i1    = iBlock * blockSize;
            const size_t i2    = (iBlock + 1 == nBlocks ? nRowsA : i1 + blockSize);
            const size_t iSize = i2 - i1;

            DAAL_CHECK_STATUS_THR(computeBatch(i1, iSize, 0, nRowsB, res + i1 * nRowsB));
        });

        return safeStat.detach();
    }

protected:
    services::Status computeNorm(const NumericTable & ntData, FPType * const res)
    {
        const size_t nRows = ntData.getNumberOfRows();
        const size_t nCols = ntData.getNumberOfColumns();

        const size_t blockSize = 512;
        const size_t nBlocks   = nRows / blockSize + !!(nRows % blockSize);

        SafeStatus safeStat;

        daal::threader_for(nBlocks, 1, [&](size_t iBlock) {
            size_t begin = iBlock * blockSize;
            size_t end   = services::internal::min<cpu, size_t>(begin + blockSize, nRows);

            ReadRows<FPType, cpu> dataRows(const_cast<NumericTable &>(ntData), begin, end - begin);
            DAAL_CHECK_BLOCK_STATUS_THR(dataRows);
            const FPType * const data = dataRows.get();

            FPType * r = res + begin;

            for (size_t i = 0; i < end - begin; i++)
            {
                FPType sum = FPType(0);
                PRAGMA_OMP_SIMD_ARGS(reduction(+ : sum))
                for (size_t j = 0; j < nCols; j++)
                {
                    sum += data[i * nCols + j] * data[i * nCols + j];
                }
                r[i] = sum;
            }

            if (_isSqrtNorm)
            {
                MathInst<FPType, cpu>::vSqrt(end - begin, r, r);
            }
        });

        return safeStat.detach();
    }

    void computeABt(const FPType * const a, const FPType * const b, const size_t nRowsA, const size_t nColsA, const size_t nRowsB, FPType * const out,
                    size_t aOffset = 0, size_t bOffset = 0)
    {
#if !defined(DAAL_REF) && defined(__AVX512F__)
        if constexpr (std::is_same_v<FPType, float> && cpu == avx512)
        {
            if (_rhs)
            {
                _left.multiply(*_rhs, aOffset, bOffset, nRowsA, nRowsB, nColsA, 1.f, 0.f, out);
                return;
            }
        }
        BF16GemmDispatcher<FPType, cpu>::compute(a, b, static_cast<DAAL_INT>(nRowsB), static_cast<DAAL_INT>(nRowsA), static_cast<DAAL_INT>(nColsA),
                                                 out);
#else
        (void)aOffset;
        (void)bOffset;
        const char transa = 't', transb = 'n';
        const DAAL_INT m = nRowsB, n = nRowsA, k = nColsA;
        const FPType alpha = FPType(1), beta = FPType(0);
        BlasInst<FPType, cpu>::xxgemm(&transa, &transb, &m, &n, &k, &alpha, b, &k, a, &k, &beta, out, &m);
#endif
    }

    const NumericTable & _a;
    const NumericTable & _b;
    const bool _squared;
    const bool _isSqrtNorm;
    const FPType _cancellationTolerance;

#if !defined(DAAL_REF) && defined(__AVX512F__)
    AdaptiveBF16Operand<cpu> _left, _right;
    const AdaptiveBF16Operand<cpu> * _rhs = nullptr;
    FPType _radiusSquared                 = FPType(-1);
    FPType _error                         = 0;
#endif
    TArray<FPType, cpu> normBufferA;
    TArray<FPType, cpu> normBufferB;
};

// compute: A*B' / (sum(A^2, 2) * sum(B^2, 2))
template <typename FPType, CpuType cpu>
class CosineDistances : public EuclideanDistances<FPType, cpu>
{
private:
    using super = EuclideanDistances<FPType, cpu>;

public:
    CosineDistances(const NumericTable & a, const NumericTable & b) : super(a, b, true, true) {}

    ~CosineDistances() override {}

    PairwiseDistanceType getType() override { return PairwiseDistanceType::cosine; }

    services::Status finalize(const size_t n, FPType * a) override { return services::Status(); }

    FPType computeDistance(const FPType * x, const FPType * y, const size_t n) const override
    {
        FPType dot, norm;
        dotAndNorm(x, y, n, dot, norm);
        return (norm > FPType(0)) ? FPType(1) - dot / norm : FPType(1);
    }

    // output:  Row-major matrix of size { aSize x bSize }
    services::Status computeBatch(const FPType * const a, const FPType * const b, size_t aOffset, size_t aSize, size_t bOffset, size_t bSize,
                                  FPType * const res) override
    {
        const size_t nRowsA = aSize;
        const size_t nColsA = super::_a.getNumberOfColumns();
        const size_t nRowsB = bSize;

        const size_t nRowsC = nRowsA;
        const size_t nColsC = nRowsB;

        super::computeABt(a, b, nRowsA, nColsA, nRowsB, res);

        const FPType * const aa = super::normBufferA.get() + aOffset;
        const FPType * const bb = (&(super::_a) == &(super::_b)) ? super::normBufferA.get() + bOffset : super::normBufferB.get() + bOffset;

        for (size_t i = 0; i < nRowsC; i++)
        {
            PRAGMA_OMP_SIMD
            PRAGMA_VECTOR_ALWAYS
            for (size_t j = 0; j < nColsC; j++)
            {
                res[i * nColsC + j] = FPType(1) - (res[i * nColsC + j] / (aa[i] * bb[j]));
            }
        }
        return services::Status();
    }

protected:
    /// `dot` is x.y and `norm` is |x||y|.
    static void dotAndNorm(const FPType * x, const FPType * y, const size_t n, FPType & dot, FPType & norm)
    {
        FPType xy = FPType(0);
        FPType xx = FPType(0);
        FPType yy = FPType(0);
        PRAGMA_OMP_SIMD_ARGS(reduction(+ : xy, xx, yy))
        for (size_t i = 0; i < n; ++i)
        {
            xy += x[i] * y[i];
            xx += x[i] * x[i];
            yy += y[i] * y[i];
        }
        dot  = xy;
        norm = MathInst<FPType, cpu>::sSqrt(xx) * MathInst<FPType, cpu>::sSqrt(yy);
    }
};

/// `CosineDistances` with scikit-learn's value for zero rows: distance 1 from every other row.
template <typename FPType, CpuType cpu>
class ZeroRowCosineDistances : public CosineDistances<FPType, cpu>
{
    using super = CosineDistances<FPType, cpu>;

public:
    ZeroRowCosineDistances(const NumericTable & a, const NumericTable & b) : super(a, b) {}

    ~ZeroRowCosineDistances() override {}

    services::Status computeBatch(const FPType * const a, const FPType * const b, size_t aOffset, size_t aSize, size_t bOffset, size_t bSize,
                                  FPType * const res) override
    {
        services::Status s = super::computeBatch(a, b, aOffset, aSize, bOffset, bSize, res);
        // `init` stores the row norms. A norm is exactly zero only for a row without a direction,
        // and any other row has a well-defined cosine, so there is no tolerance.
        const FPType * const aNorms = this->normBufferA.get() + aOffset;
        const FPType * const bNorms = (&this->_a == &this->_b) ? this->normBufferA.get() + bOffset : this->normBufferB.get() + bOffset;
        for (size_t i = 0; i < aSize; i++)
        {
            if (aNorms[i] == FPType(0)) services::internal::service_memset_seq<FPType, cpu>(res + i * bSize, FPType(1), bSize);
        }
        for (size_t j = 0; j < bSize; j++)
        {
            if (bNorms[j] != FPType(0)) continue;
            for (size_t i = 0; i < aSize; i++) res[i * bSize + j] = FPType(1);
        }
        return s;
    }
};

template <typename FPType, CpuType cpu>
class MinkowskiDistances : public PairwiseDistances<FPType, cpu>
{
public:
    MinkowskiDistances(const NumericTable & a, const NumericTable & b, const bool powered = true, const double p = 2.0)
        : _a(a), _b(b), _powered(powered), _p(p)
    {}

    ~MinkowskiDistances() override {}

    PairwiseDistanceType getType() override { return PairwiseDistanceType::minkowski; }

    services::Status init() override
    {
        services::Status s;
        return s;
    }

    services::Status computeBatch(const FPType * const a, const FPType * const b, size_t aOffset, size_t aSize, size_t bOffset, size_t bSize,
                                  FPType * const res) override
    {
        return computeBatchImpl(a, b, aOffset, aSize, bOffset, bSize, res);
    }

    services::Status finalize(const size_t n, FPType * a) override
    {
        if (_p != 1.0)
        {
            daal::internal::MathInst<FPType, cpu> math;
            math.vPowx(n, a, 1.0 / _p, a);
        }
        return services::Status();
    }

    FPType computeDistance(const FPType * x, const FPType * y, const size_t n) const override;

protected:
    services::Status computeBatchImpl(const FPType * const a, const FPType * const b, size_t aOffset, size_t aSize, size_t bOffset, size_t bSize,
                                      FPType * const res)
    {
        daal::internal::MathInst<FPType, cpu> math;

        const size_t nDims = _a.getNumberOfColumns();
        const size_t nX    = aSize;
        const size_t nY    = bSize;

        if (_p == 1.0 || nDims == 0)
        {
            for (size_t ix = 0; ix < nX; ++ix)
            {
                for (size_t iy = 0; iy < nY; ++iy)
                {
                    res[ix * nY + iy] = MinkowskiDistances<FPType, cpu>::computeDistance(a + ix * nDims, b + iy * nDims, nDims);
                }
            }
            return services::Status();
        }

        // One vPowx call per chunk of values: a call per coordinate costs far more than the power itself.
        // The chunk stays small because longer vectors make VML start its own threads inside this parallel region.
        constexpr size_t chunkSize = 32;
        FPType buf[chunkSize];
        const FPType p      = static_cast<FPType>(_p);
        const FPType rootOf = static_cast<FPType>(1.0 / _p);

        for (size_t ix = 0; ix < nX; ++ix)
        {
            const FPType * const x = a + ix * nDims;
            if (nDims <= chunkSize)
            {
                const size_t pairsPerChunk = chunkSize / nDims;
                for (size_t iy0 = 0; iy0 < nY; iy0 += pairsPerChunk)
                {
                    const size_t nPairs = services::internal::min<cpu, size_t>(pairsPerChunk, nY - iy0);
                    for (size_t k = 0; k < nPairs; ++k)
                    {
                        const FPType * const y = b + (iy0 + k) * nDims;
                        for (size_t i = 0; i < nDims; ++i) buf[k * nDims + i] = math.sFabs(x[i] - y[i]);
                    }
                    math.vPowx(nPairs * nDims, buf, p, buf);
                    for (size_t k = 0; k < nPairs; ++k)
                    {
                        FPType d = 0;
                        PRAGMA_OMP_SIMD_ARGS(reduction(+ : d))
                        for (size_t i = 0; i < nDims; ++i) d += buf[k * nDims + i];
                        res[ix * nY + iy0 + k] = _powered ? d : math.sPowx(d, rootOf);
                    }
                }
            }
            else
            {
                for (size_t iy = 0; iy < nY; ++iy)
                {
                    const FPType * const y = b + iy * nDims;
                    FPType d               = 0;
                    for (size_t i0 = 0; i0 < nDims; i0 += chunkSize)
                    {
                        const size_t n = services::internal::min<cpu, size_t>(chunkSize, nDims - i0);
                        for (size_t i = 0; i < n; ++i) buf[i] = math.sFabs(x[i0 + i] - y[i0 + i]);
                        math.vPowx(n, buf, p, buf);
                        PRAGMA_OMP_SIMD_ARGS(reduction(+ : d))
                        for (size_t i = 0; i < n; ++i) d += buf[i];
                    }
                    res[ix * nY + iy] = _powered ? d : math.sPowx(d, rootOf);
                }
            }
        }

        return services::Status();
    }

private:
    const NumericTable & _a;
    const NumericTable & _b;
    const double _p;
    const bool _powered;
};

template <typename FPType, CpuType cpu>
inline FPType MinkowskiDistances<FPType, cpu>::computeDistance(const FPType * x, const FPType * y, const size_t n) const
{
    daal::internal::MathInst<FPType, cpu> math;

    FPType d = 0;

    if (_p == 1.0)
    {
        for (size_t i = 0; i < n; ++i)
        {
            d += math.sFabs(x[i] - y[i]);
        }

        return d;
    }
    else
    {
        for (size_t i = 0; i < n; ++i)
        {
            d += math.sPowx(math.sFabs(x[i] - y[i]), _p);
        }

        if (!_powered) return math.sPowx(d, 1.0 / _p);

        return d;
    }
}

template <typename FPType, CpuType cpu>
class ChebyshevDistances : public PairwiseDistances<FPType, cpu>
{
public:
    ChebyshevDistances(const NumericTable & a, const NumericTable & b) : _a(a), _b(b) {}

    ~ChebyshevDistances() override {}

    PairwiseDistanceType getType() override { return PairwiseDistanceType::chebyshev; }

    services::Status init() override
    {
        services::Status s;
        return s;
    }

    services::Status computeBatch(const FPType * const a, const FPType * const b, size_t aOffset, size_t aSize, size_t bOffset, size_t bSize,
                                  FPType * const res) override
    {
        computeBatchImpl(a, b, aOffset, aSize, bOffset, bSize, res);

        return services::Status();
    }

    services::Status finalize(const size_t n, FPType * a) override { return services::Status(); }

    FPType computeDistance(const FPType * x, const FPType * y, const size_t n) const override
    {
        daal::internal::MathInst<FPType, cpu> math;

        FPType d = 0;

        for (size_t i = 0; i < n; ++i)
        {
            if (math.sFabs(x[i] - y[i]) > d)
            {
                d = math.sFabs(x[i] - y[i]);
            }
        }

        return d;
    }

protected:
    services::Status computeBatchImpl(const FPType * const a, const FPType * const b, size_t aOffset, size_t aSize, size_t bOffset, size_t bSize,
                                      FPType * const res)
    {
        daal::internal::MathInst<FPType, cpu> math;

        const size_t nDims = _a.getNumberOfColumns();
        const size_t nX    = aSize;
        const size_t nY    = bSize;

        const FPType * x = a;
        DAAL_CHECK_MALLOC(x);

        const FPType * y = b;
        DAAL_CHECK_MALLOC(y);

        for (size_t ix = 0; ix < nX; ++ix)
        {
            for (size_t iy = 0; iy < nY; ++iy)
            {
                res[ix * nY + iy] = ChebyshevDistances<FPType, cpu>::computeDistance(x + ix * nDims, y + iy * nDims, nDims);
            }
        }

        return services::Status();
    }

private:
    const NumericTable & _a;
    const NumericTable & _b;
};

#if defined(__AVX512F__) && defined(DAAL_INTEL_CPP_COMPILER)

template <>
inline float MinkowskiDistances<float, avx512>::computeDistance(const float * x, const float * y, const size_t n) const
{
    daal::internal::MathInst<float, avx512> math;

    const size_t vecSize = 16;
    float d              = 0.0;
    const size_t nBlocks = n / vecSize;

    if (_p == 1.0)
    {
        size_t i = 0;
        for (; i < nBlocks; ++i)
        {
            const __m512 xi = _mm512_loadu_ps(x + i * vecSize);
            const __m512 yi = _mm512_loadu_ps(y + i * vecSize);
            d += _mm512_reduce_add_ps(_mm512_abs_ps(_mm512_sub_ps(xi, yi)));
        }

        for (i *= vecSize; i < n; ++i)
        {
            d += math.sFabs(x[i] - y[i]);
        }

        return d;
    }
    else
    {
        float * tmp = new float[vecSize];
        size_t i    = 0;
        for (; i < nBlocks; ++i)
        {
            const __m512 xi = _mm512_loadu_ps(x + i * vecSize);
            const __m512 yi = _mm512_loadu_ps(y + i * vecSize);
            _mm512_storeu_ps(tmp, _mm512_abs_ps(_mm512_sub_ps(xi, yi)));
            math.vPowx(vecSize, tmp, _p, tmp);
            d += _mm512_reduce_add_ps(_mm512_loadu_ps(tmp));
        }

        delete[] tmp;

        for (i *= vecSize; i < n; ++i)
        {
            d += math.sPowx(math.sFabs(x[i] - y[i]), _p);
        }

        if (!_powered) return math.sPowx(d, 1.0 / _p);

        return d;
    }
}

template <>
inline double MinkowskiDistances<double, avx512>::computeDistance(const double * x, const double * y, const size_t n) const
{
    daal::internal::MathInst<double, avx512> math;

    const size_t vecSize = 8;
    double d             = 0.0;
    const size_t nBlocks = n / vecSize;

    if (_p == 1.0)
    {
        size_t i = 0;
        for (; i < nBlocks; ++i)
        {
            const __m512d xi = _mm512_loadu_pd(x + i * vecSize);
            const __m512d yi = _mm512_loadu_pd(y + i * vecSize);
            d += _mm512_reduce_add_pd(_mm512_abs_pd(_mm512_sub_pd(xi, yi)));
        }

        for (i *= vecSize; i < n; ++i)
        {
            d += math.sFabs(x[i] - y[i]);
        }

        return d;
    }
    else
    {
        double * tmp = new double[vecSize];
        size_t i     = 0;
        for (; i < nBlocks; ++i)
        {
            const __m512d xi = _mm512_loadu_pd(x + i * vecSize);
            const __m512d yi = _mm512_loadu_pd(y + i * vecSize);
            _mm512_storeu_pd(tmp, _mm512_abs_pd(_mm512_sub_pd(xi, yi)));
            math.vPowx(vecSize, tmp, _p, tmp);
            d += _mm512_reduce_add_pd(_mm512_loadu_pd(tmp));
        }

        delete[] tmp;

        for (i *= vecSize; i < n; ++i)
        {
            d += math.sPowx(math.sFabs(x[i] - y[i]), _p);
        }

        if (!_powered) return math.sPowx(d, 1.0 / _p);

        return d;
    }
}

#endif

/// Create the pairwise distances of `type` between the rows of `a` and the rows of `b`.
///
/// Before `finalize` the Euclidean distances are squared and the Minkowski ones are raised to `p`;
/// `finalize` takes the roots. Manhattan is Minkowski of degree 1. Cosine puts a zero row at
/// distance 1 from every other row, as scikit-learn does.
///
/// @param[in] a               Rows the distances are taken from
/// @param[in] b               Rows the distances are taken to
/// @param[in] type            Distance metric
/// @param[in] minkowskiDegree Exponent `p` of the Minkowski distance; ignored by the other metrics
/// @return The distances, not yet initialized; `nullptr` if the allocation failed
template <typename FPType, CpuType cpu>
PairwiseDistances<FPType, cpu> * createPairwiseDistances(const NumericTable & a, const NumericTable & b, PairwiseDistanceType type,
                                                         double minkowskiDegree)
{
    switch (type)
    {
    case PairwiseDistanceType::cosine: return new ZeroRowCosineDistances<FPType, cpu>(a, b);
    case PairwiseDistanceType::manhattan: return new MinkowskiDistances<FPType, cpu>(a, b, true, 1.0);
    case PairwiseDistanceType::minkowski: return new MinkowskiDistances<FPType, cpu>(a, b, true, minkowskiDegree);
    case PairwiseDistanceType::chebyshev: return new ChebyshevDistances<FPType, cpu>(a, b);
    case PairwiseDistanceType::euclidean:
    default: return new EuclideanDistances<FPType, cpu>(a, b, true);
    }
}

template <typename FPType, CpuType cpu>
bool solveEquationsSystemWithCholesky(FPType * a, FPType * b, size_t n, size_t nX, bool sequential)
{
    DAAL_PROFILER_TASK_WITH_ARGS(solveEquationsSystemWithCholesky, n, nX);
    /* POTRF and POTRS parameters */
    char uplo     = 'U';
    DAAL_INT info = 0;

    /* Perform L*L' factorization of A */
    if (sequential)
    {
        LapackInst<FPType, cpu>::xxpotrf(&uplo, (DAAL_INT *)&n, a, (DAAL_INT *)&n, &info);
    }
    else
    {
        LapackInst<FPType, cpu>::xpotrf(&uplo, (DAAL_INT *)&n, a, (DAAL_INT *)&n, &info);
    }
    if (info != 0) return false;

    /* Note: there can be cases in which the matrix is singular / rank-deficient, but due to numerical
    inaccuracies, Cholesky still succeeds. In such cases, it might produce a solution successfully, but
    it will not be the minimum-norm solution, and might be prone towards having too large numbers. Thus
    it's preferrable to fall back to a different type of solver that can work correctly with those.
    Note that the thresholds chosen there are just a guess and not based on any properties of floating
    points or academic research. */
    const FPType threshold_chol_diag = 1e-6;
    for (size_t ix = 0; ix < n; ix++)
    {
        if (a[ix * (n + 1)] < threshold_chol_diag) return false;
    }

    /* Solve L*L' * x = b */
    if (sequential)
    {
        LapackInst<FPType, cpu>::xxpotrs(&uplo, (DAAL_INT *)&n, (DAAL_INT *)&nX, a, (DAAL_INT *)&n, b, (DAAL_INT *)&n, &info);
    }
    else
    {
        LapackInst<FPType, cpu>::xpotrs(&uplo, (DAAL_INT *)&n, (DAAL_INT *)&nX, a, (DAAL_INT *)&n, b, (DAAL_INT *)&n, &info);
    }
    return (info == 0);
}

template <typename FPType, CpuType cpu>
bool solveEquationsSystemWithSpectralDecomposition(FPType * a, FPType * b, size_t n, size_t nX, bool sequential, FPType cutoffFactor = FPType(1))
{
    DAAL_PROFILER_TASK_WITH_ARGS(solveEquationsSystemWithSpectralDecomposition, n, nX);
    /* Storage for the eigenvalues.
    Note: this allocates more size than they might require when nX > 1, because the same
    buffer will get reused later on and needs the extra size. Those additional entries
    will not be filled with eigenvalues. */
    TArrayScalable<FPType, cpu> eigenvalues(n * nX);
    DAAL_CHECK_MALLOC(eigenvalues.get());

    TArrayScalable<FPType, cpu> eigenvectors(n * n);
    DAAL_CHECK_MALLOC(eigenvectors.get());

    TArrayScalable<DAAL_INT, cpu> buffer_isuppz(2 * n);
    DAAL_CHECK_MALLOC(buffer_isuppz.get());

    /* SYEV parameters */
    const char jobz  = 'V';
    const char range = 'A';
    const char uplo  = 'U';
    FPType zero      = 0;
    DAAL_INT info;
    DAAL_INT num_eigenvalues;

    /* Query the procedure for size of required buffer */
    DAAL_INT lwork_query_indicator = -1;
    FPType buffer_size_work        = 0;
    DAAL_INT buffer_size_iwork     = 0;
    if (sequential)
    {
        LapackInst<FPType, cpu>::xxsyevr(&jobz, &range, &uplo, (DAAL_INT *)&n, a, (DAAL_INT *)&n, nullptr, nullptr, nullptr, nullptr, &zero,
                                         &num_eigenvalues, eigenvalues.get(), eigenvectors.get(), (DAAL_INT *)&n, buffer_isuppz.get(),
                                         &buffer_size_work, &lwork_query_indicator, &buffer_size_iwork, &lwork_query_indicator, &info);
    }

    else
    {
        LapackInst<FPType, cpu>::xsyevr(&jobz, &range, &uplo, (DAAL_INT *)&n, a, (DAAL_INT *)&n, nullptr, nullptr, nullptr, nullptr, &zero,
                                        &num_eigenvalues, eigenvalues.get(), eigenvectors.get(), (DAAL_INT *)&n, buffer_isuppz.get(),
                                        &buffer_size_work, &lwork_query_indicator, &buffer_size_iwork, &lwork_query_indicator, &info);
    }

    if (info) return false;

    /* Check that buffer sizes will not overflow when passed to LAPACK */
    if (static_cast<size_t>(buffer_size_work) > std::numeric_limits<DAAL_INT>::max()) return false;
    if (buffer_size_iwork < 0) return false;

    /* Allocate work buffers as needed */
    DAAL_INT work_buffer_size = static_cast<DAAL_INT>(buffer_size_work);
    TArrayScalable<FPType, cpu> work_buffer(work_buffer_size);
    DAAL_CHECK_MALLOC(work_buffer.get());
    TArrayScalable<DAAL_INT, cpu> iwork_buffer(buffer_size_iwork);
    DAAL_CHECK_MALLOC(iwork_buffer.get());

    /* Perform Q*diag(l)*Q' factorization of A */
    if (sequential)
    {
        LapackInst<FPType, cpu>::xxsyevr(&jobz, &range, &uplo, (DAAL_INT *)&n, a, (DAAL_INT *)&n, nullptr, nullptr, nullptr, nullptr, &zero,
                                         &num_eigenvalues, eigenvalues.get(), eigenvectors.get(), (DAAL_INT *)&n, buffer_isuppz.get(),
                                         work_buffer.get(), &work_buffer_size, iwork_buffer.get(), &buffer_size_iwork, &info);
    }
    else
    {
        LapackInst<FPType, cpu>::xsyevr(&jobz, &range, &uplo, (DAAL_INT *)&n, a, (DAAL_INT *)&n, nullptr, nullptr, nullptr, nullptr, &zero,
                                        &num_eigenvalues, eigenvalues.get(), eigenvectors.get(), (DAAL_INT *)&n, buffer_isuppz.get(),
                                        work_buffer.get(), &work_buffer_size, iwork_buffer.get(), &buffer_size_iwork, &info);
    }
    if (info) return false;

    /* Errors in symmetric eigenproblems are bounded by the following formula:
    | lambda_i - lambda_i^true | <= p(n) * eps * | max_j { lambda_j } |,
    where p(n) is a moderately growing polynomial depending on the matrix size n;
    eps is the machine precision.

    https://netlib.org/lapack/lug_old/node85.html

    Note: these are hard-coded versions of machine epsilon for single and double precision. They aren't obtained through
    'std::numeric_limits' in order to avoid potential template instantiation errors with some types. */
    const FPType eps = std::is_same<FPType, float>::value ? 1.1920929e-07 : 2.220446049250313e-16;
    if (eigenvalues[n - 1] <= eps) return false;
    /* Discard components with eigenvalues below the threshold */
    const double component_threshold = cutoffFactor * eps * eigenvalues[n - 1];
    DAAL_INT num_discarded;
    for (num_discarded = 0; num_discarded < static_cast<DAAL_INT>(n) - 1; num_discarded++)
    {
        if (eigenvalues[num_discarded] > component_threshold) break;
    }

    /* Create the square root of the inverse: Qis = Q * diag(1 / sqrt(l)) */
    DAAL_INT num_taken = static_cast<DAAL_INT>(n) - num_discarded;
    daal::internal::MathInst<FPType, cpu>::vSqrt(num_taken, eigenvalues.get() + num_discarded, eigenvalues.get() + num_discarded);
    DAAL_INT one = 1;
    for (size_t col = num_discarded; col < n; col++)
    {
        const FPType scale = eigenvalues[col];
        if (sequential)
        {
            LapackInst<FPType, cpu>::xxrscl((DAAL_INT *)&n, &scale, eigenvectors.get() + col * n, &one);
        }

        else
        {
            LapackInst<FPType, cpu>::xrscl((DAAL_INT *)&n, &scale, eigenvectors.get() + col * n, &one);
        }
    }

    /* Now calculate the actual solution: Qis * Qis' * B */
    char trans_yes                   = 'T';
    char trans_no                    = 'N';
    FPType one_fp                    = 1;
    const size_t eigenvectors_offset = static_cast<size_t>(num_discarded) * n;
    if (sequential)
    {
        if (nX == 1)
        {
            BlasInst<FPType, cpu>::xxgemv(&trans_yes, (DAAL_INT *)&n, &num_taken, &one_fp, eigenvectors.get() + eigenvectors_offset, (DAAL_INT *)&n,
                                          b, &one, &zero, eigenvalues.get(), &one);
            BlasInst<FPType, cpu>::xxgemv(&trans_no, (DAAL_INT *)&n, &num_taken, &one_fp, eigenvectors.get() + eigenvectors_offset, (DAAL_INT *)&n,
                                          eigenvalues.get(), &one, &zero, b, &one);
        }

        else
        {
            BlasInst<FPType, cpu>::xxgemm(&trans_yes, &trans_no, &num_taken, (DAAL_INT *)&nX, (DAAL_INT *)&n, &one_fp,
                                          eigenvectors.get() + eigenvectors_offset, (DAAL_INT *)&n, b, (DAAL_INT *)&n, &zero, eigenvalues.get(),
                                          &num_taken);
            BlasInst<FPType, cpu>::xxgemm(&trans_no, &trans_no, (DAAL_INT *)&n, (DAAL_INT *)&nX, &num_taken, &one_fp,
                                          eigenvectors.get() + eigenvectors_offset, (DAAL_INT *)&n, eigenvalues.get(), &num_taken, &zero, b,
                                          (DAAL_INT *)&n);
        }
    }

    else
    {
        if (nX == 1)
        {
            BlasInst<FPType, cpu>::xgemv(&trans_yes, (DAAL_INT *)&n, &num_taken, &one_fp, eigenvectors.get() + eigenvectors_offset, (DAAL_INT *)&n, b,
                                         &one, &zero, eigenvalues.get(), &one);
            BlasInst<FPType, cpu>::xgemv(&trans_no, (DAAL_INT *)&n, &num_taken, &one_fp, eigenvectors.get() + eigenvectors_offset, (DAAL_INT *)&n,
                                         eigenvalues.get(), &one, &zero, b, &one);
        }

        else
        {
            BlasInst<FPType, cpu>::xgemm(&trans_yes, &trans_no, &num_taken, (DAAL_INT *)&nX, (DAAL_INT *)&n, &one_fp,
                                         eigenvectors.get() + eigenvectors_offset, (DAAL_INT *)&n, b, (DAAL_INT *)&n, &zero, eigenvalues.get(),
                                         &num_taken);
            BlasInst<FPType, cpu>::xxgemm(&trans_no, &trans_no, (DAAL_INT *)&n, (DAAL_INT *)&nX, &num_taken, &one_fp,
                                          eigenvectors.get() + eigenvectors_offset, (DAAL_INT *)&n, eigenvalues.get(), &num_taken, &zero, b,
                                          (DAAL_INT *)&n);
        }
    }

    return true;
}

/* cutoffFactor scales the relative threshold below which eigenvalues are discarded in the spectral decomposition fallback */
template <typename FPType, CpuType cpu>
bool solveSymmetricEquationsSystem(FPType * a, FPType * b, size_t n, size_t nX, bool sequential, FPType cutoffFactor = FPType(1),
                                   bool skipCholesky = false)
{
    DAAL_PROFILER_TASK_WITH_ARGS(solveSymmetricEquationsSystem, n, nX);
    /* Copy data for fallback from Cholesky to spectral decomposition */
    TArrayScalable<FPType, cpu> aCopy;
    TArrayScalable<FPType, cpu> bCopy;
    {
        DAAL_PROFILER_TASK(solveSymmetricEquationsSystem.allocateCopies);
        aCopy.reset(n * n);
        bCopy.reset(n * nX);
    }
    DAAL_CHECK_MALLOC(aCopy.get());
    DAAL_CHECK_MALLOC(bCopy.get());

    int copy_status = 0;
    {
        DAAL_PROFILER_TASK(solveSymmetricEquationsSystem.copyInput);
        copy_status = services::internal::daal_memcpy_s(aCopy.get(), n * n * sizeof(FPType), a, n * n * sizeof(FPType));
        copy_status += services::internal::daal_memcpy_s(bCopy.get(), n * nX * sizeof(FPType), b, n * nX * sizeof(FPType));
    }

    if (copy_status != 0) return false;

    /* Try to solve with Cholesky factorization */
    bool choleskyStatus = false;
    if (!skipCholesky)
    {
        DAAL_PROFILER_TASK(solveSymmetricEquationsSystem.cholesky);
        choleskyStatus = solveEquationsSystemWithCholesky<FPType, cpu>(a, b, n, nX, sequential);
    }
    if (!choleskyStatus)
    {
        /* Fall back to spectral decomposition */
        bool status = false;
        {
            DAAL_PROFILER_TASK(solveSymmetricEquationsSystem.spectralDecomposition);
            status = solveEquationsSystemWithSpectralDecomposition<FPType, cpu>(aCopy.get(), bCopy.get(), n, nX, sequential, cutoffFactor);
        }
        if (status)
        {
            DAAL_PROFILER_TASK(solveSymmetricEquationsSystem.copyResult);
            status = status && (services::internal::daal_memcpy_s(b, n * nX * sizeof(FPType), bCopy.get(), n * nX * sizeof(FPType)) == 0);
        }
        return status;
    }
    return true;
}
} // namespace internal
} // namespace algorithms
} // namespace daal

#endif
