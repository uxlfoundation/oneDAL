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

#ifndef __SERVICE_ADAPTIVE_BF16_H__
#define __SERVICE_ADAPTIVE_BF16_H__

#include "services/daal_defines.h"
#include "src/algorithms/service_gemm_parameters.h"
namespace daal::internal
{
class AdaptiveBF16Cache;
inline constexpr size_t adaptiveBF16BudgetBytes = 256 * 1024 * 1024;
} // namespace daal::internal
#if !defined(DAAL_REF) && defined(TARGET_X86_64)
    #include <cmath>
    #include <cstring>
    #include <limits>
    #include <type_traits>
    #include "data_management/data/homogen_numeric_table.h"
    #include "src/data_management/service_numeric_table.h"
    #include "src/externals/service_blas.h"
    #include "src/threading/threading.h"

namespace daal
{
namespace internal
{
inline MKL_BF16 roundToBF16(float value)
{
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    return static_cast<MKL_BF16>((bits + 0x7FFFU + ((bits >> 16) & 1U)) >> 16);
}

// Bound the prepared operands of one operation, including the optional training copy.
class AdaptiveBF16Budget
{
public:
    static constexpr size_t chunk = 32768;
    explicit AdaptiveBF16Budget(size_t bytes = adaptiveBF16BudgetBytes) : remaining(bytes) {}

    bool take(size_t rows, size_t features, bool snapshot = false)
    {
        const size_t bytes = 2 * sizeof(MKL_BF16) + (snapshot ? sizeof(float) : 0);
        if (!rows || !features || rows > remaining / bytes / features) return false;
        const size_t count  = rows * features;
        const size_t blocks = 1 + (count - 1) / chunk;
        if (blocks > (remaining - count * bytes) / sizeof(unsigned)) return false;
        remaining -= count * bytes + blocks * sizeof(unsigned);
        return true;
    }

private:
    size_t remaining;
};

inline bool useAdaptiveKnn(size_t queries, size_t rows, size_t features, size_t neighbors, size_t threads, bool cached, bool split,
                           const AdaptiveGemmParameters & params = {})
{
    const size_t tile = params.queryBlock;
    if (rows < params.minColumns || features < 64 || features > 16384 || neighbors > rows / 32) return false;
    // A cold call pays for packing both operands. A second GEMM doubles the minimum batch.
    if (queries < (cached ? params.warmQueries : params.coldQueries) * (split ? 2u : 1u)) return false;
    // Nested train-block parallelism replicates the exact heaps and their initial refinements.
    const size_t outer = 1 + (queries - 1) / tile;
    // Keep the prepared path when a partial wave still covers at least half the workers.
    const size_t required = params.compactKnnTiles() && !split ? threads - threads / 2 : threads;
    return outer >= required;
}

template <CpuType cpu>
class AdaptiveBF16Operand
{
public:
    bool hasResidual() const { return _split; }
    bool rounded() const { return _rounded; }

    // Relative bound on the L2 norm of the discarded residual after one or two RNE conversions.
    float residualRatio() const
    {
        if (!_rounded) return _scale == 1.f ? 0.f : 4 * std::numeric_limits<float>::epsilon();
        return _split ? 1.f / 65536 : 1.f / 256;
    }

    float distanceError(const AdaptiveBF16Operand & b, size_t features) const
    {
        // Bound the dot error by (x+y+xy)*||a||*||b|| and allow for FP32 norms, GEMM and subtraction.
        const float x = residualRatio(), y = b.residualRatio();
        return x + y + x * y + 4 * (features + 8) * std::numeric_limits<float>::epsilon();
    }

    // A prefix can reject a one-component representation. Acceptance still scans every element.
    static bool needsSplit(const float * src, size_t count)
    {
        const unsigned flags = classify(src, services::internal::min<cpu, size_t>(count, 128));
        return (flags & needsResidual) && (flags & offGrid);
    }

    static bool needsSplit(const NumericTable & table)
    {
        ReadRows<float, cpu> row(const_cast<NumericTable &>(table), 0, 1);
        return !row.status().ok() || !row.get() || needsSplit(row.get(), table.getNumberOfColumns());
    }

    bool prepare(const NumericTable & table, bool allowResidual = true, bool roundOnly = false)
    {
        const size_t rows = table.getNumberOfRows();
        const size_t cols = table.getNumberOfColumns();
        if (!cols || rows > SIZE_MAX / sizeof(float) / cols) return false;
        ReadRows<float, cpu> block(const_cast<NumericTable &>(table), 0, rows);
        return block.status().ok() && prepare(block.get(), rows * cols, allowResidual, roundOnly);
    }

    bool prepare(const float * src, size_t count, bool allowResidual = true, bool roundOnly = false)
    {
        if (!src || !count || count > SIZE_MAX / sizeof(float)) return false;
        if (_hi.size() != count && !_hi.reset(count)) return false;
        constexpr size_t chunk = AdaptiveBF16Budget::chunk;
        const size_t blocks    = 1 + (count - 1) / chunk;
        if (_flags.size() != blocks && !_flags.reset(blocks)) return false;

        const unsigned prefix = classify(src, services::internal::min<cpu, size_t>(count, 128));
        // A mixed prefix fixes the representation. Validate the remaining magnitudes while packing.
        if (allowResidual && !roundOnly && (prefix & needsResidual) && (prefix & offGrid))
        {
            if (_lo.size() != count && !_lo.reset(count)) return false;
            _scale   = 1.f;
            _rounded = _split = true;
            threader_for_optional(blocks, 1, [&](size_t block) {
                const size_t begin = block * chunk;
                const size_t end   = services::internal::min<cpu, size_t>(begin + chunk, count);
                unsigned bad       = 0;
                PRAGMA_OMP_SIMD_ARGS(reduction(| : bad))
                for (size_t i = begin; i < end; ++i)
                {
                    uint32_t bits;
                    std::memcpy(&bits, src + i, sizeof(bits));
                    const bool invalid = invalidMagnitude(bits & 0x7fffffffU);
                    bad |= invalid;
                    const float value = invalid ? 0.f : src[i];
                    const auto hi     = roundToBF16(value);
                    bits              = uint32_t(hi) << 16;
                    float high;
                    std::memcpy(&high, &bits, sizeof(high));
                    _hi[i] = hi;
                    _lo[i] = roundToBF16(value - high);
                }
                _flags[block] = bad;
            });
            for (size_t i = 0; i < blocks; ++i)
                if (_flags[i]) return false;
            return true;
        }

        // Predict the scale only for packing. The full scan decides whether the packed values are usable.
        const bool packBytes = (prefix & needsResidual) && !(prefix & offGrid);
        threader_for_optional(blocks, 1, [&](size_t block) {
            const size_t begin = block * chunk;
            const size_t end   = services::internal::min<cpu, size_t>(begin + chunk, count);
            _flags[block]      = packBytes ? classify<true>(src + begin, end - begin, _hi.get() + begin) :
                                             classify<false>(src + begin, end - begin, _hi.get() + begin);
        });
        unsigned flags = 0;
        for (size_t i = 0; i < blocks; i++) flags |= _flags[i];
        if (flags & invalid) return false;
        _scale   = (flags & needsResidual) && !(flags & offGrid) ? byteScale : 1.f;
        _rounded = (flags & needsResidual) && (flags & offGrid);
        _split   = _rounded && !roundOnly;
        if (_split && !allowResidual) return false;
        const bool repack = packBytes != (_scale == byteScale);
        if (!repack && !_split) return true;
        if (_split && _lo.size() != count && !_lo.reset(count)) return false;
        threader_for_optional(blocks, 1, [&](size_t block) {
            const size_t begin = block * chunk;
            const size_t end   = services::internal::min<cpu, size_t>(begin + chunk, count);
            if (repack)
                for (size_t i = begin; i < end; i++) _hi[i] = roundToBF16(src[i] * _scale);
            if (_split)
            {
                for (size_t i = begin; i < end; i++)
                {
                    const uint32_t bits = uint32_t(_hi[i]) << 16;
                    float high;
                    std::memcpy(&high, &bits, sizeof(high));
                    _lo[i] = roundToBF16(src[i] - high);
                }
            }
        });
        return true;
    }

    // Row-major C = alpha * A * B^T + beta * C. Accumulate corrections first.
    void multiply(const AdaptiveBF16Operand & b, size_t rowA, size_t rowB, MKL_INT m, MKL_INT n, MKL_INT k, float alpha, float beta, float * out,
                  MKL_INT stride = 0) const
    {
        alpha /= _scale * b._scale;
        const int previous = mkl_set_num_threads_local(1);
        auto add           = [&](const MKL_BF16 * x, const MKL_BF16 * y) {
            cblas_gemm_bf16bf16f32(CblasRowMajor, CblasNoTrans, CblasTrans, m, n, k, alpha, x + rowA * k, k, y + rowB * k, k, beta, out,
                                   stride ? stride : n);
            beta = 1.f;
        };
        // The product of the two residuals is second order and intentionally omitted.
        daal::threader_isolate([&]() {
            if (_split) add(_lo.get(), b._hi.get());
            if (b._split) add(_hi.get(), b._lo.get());
            add(_hi.get(), b._hi.get());
        });
        mkl_set_num_threads_local(previous);
    }

private:
    static constexpr float byteScale = 255.f;
    enum : unsigned
    {
        invalid       = 1,
        needsResidual = 2,
        offGrid       = 4
    };
    static bool invalidMagnitude(uint32_t magnitude) { return (magnitude && magnitude < 0x26800000U) || magnitude >= 0x59800000U; }
    template <bool packBytes = false>
    static unsigned classify(const float * src, size_t count, MKL_BF16 * dst = nullptr)
    {
        unsigned flags = 0;
        PRAGMA_OMP_SIMD_ARGS(reduction(| : flags))
        for (size_t i = 0; i < count; i++)
        {
            uint32_t bits;
            std::memcpy(&bits, src + i, sizeof(bits));
            const uint32_t magnitude = bits & 0x7fffffffU;
            // Restrict nonzero magnitudes to [2^-50, 2^52) to keep squared norms normal for d <= 16384.
            flags |= invalidMagnitude(magnitude) ? invalid : 0;
            flags |= (bits & 0xffffU) ? needsResidual : 0;
            // A normalized byte can be recovered without a second component.
            const float scaled = magnitude <= 0x3f800000U ? src[i] * byteScale : -1.f;
            if (dst) dst[i] = roundToBF16(packBytes ? scaled : src[i]);
            // Division by 255 may be compiled as multiplication by a rounded reciprocal.
            const float error = std::abs(scaled - std::floor(scaled + 0.5f));
            flags |= (scaled < 0 || error > scaled * std::numeric_limits<float>::epsilon()) ? offGrid : 0;
        }
        return flags;
    }

    TArray<unsigned, cpu> _flags;
    TArray<MKL_BF16, cpu> _hi, _lo;
    float _scale  = 1.f;
    bool _split   = false;
    bool _rounded = false;
};

// A wrapped training table may change between inferences without changing its address.
class AdaptiveBF16Cache
{
public:
    DAAL_NEW_DELETE();
    bool matches(const float * values, size_t count) const
    {
        return _original.size() == count && std::memcmp(values, _original.get(), count * sizeof(float)) == 0;
    }

    bool prepare(const float * values, size_t count, bool allowResidual, bool roundOnly = false)
    {
        if (!operand.prepare(values, count, allowResidual, roundOnly) || !_original.reset(count)) return false;
        std::memcpy(_original.get(), values, count * sizeof(float));
        return true;
    }

    AdaptiveBF16Operand<avx512> operand;

private:
    TArray<float, avx512> _original;
};

inline bool useAdaptiveBF16(size_t rows, size_t columns, size_t features, const AdaptiveGemmParameters & params)
{
    constexpr size_t minFeatures = 64;
    return daal_get_float32_matmul_precision() == Float32MatmulPrecision::adaptive_bf16 && rows >= params.minRows && columns >= params.minColumns
           && features >= minFeatures && columns <= size_t((std::numeric_limits<MKL_INT>::max)()) && features <= 16384 && daal_has_amx_bf16();
}

template <CpuType cpu>
struct AdaptiveKernelProduct
{
    AdaptiveBF16Operand<cpu> left, right;
    bool ready  = false;
    bool shared = false;

    const AdaptiveBF16Operand<cpu> & rhs() const { return shared ? left : right; }

    void prepare(const NumericTable & a, const NumericTable & b, AdaptiveWorkload op, const AdaptiveGemmParameters & params)
    {
        const size_t m = a.getNumberOfRows(), n = b.getNumberOfRows(), k = a.getNumberOfColumns();
        ready = shared = false;
        if (!useAdaptiveBF16(m, n, k, params) || k != b.getNumberOfColumns()) return;
        // Share only within this call, while both tables own the same contiguous FP32 storage.
        if (m == n && a.getDataLayout() == NumericTableIface::aos && b.getDataLayout() == NumericTableIface::aos)
        {
            using Table    = data_management::HomogenNumericTable<float>;
            const auto * x = dynamic_cast<const Table *>(&a);
            const auto * y = dynamic_cast<const Table *>(&b);
            shared         = x && y && x->getArray() && x->getArray() == y->getArray();
        }
        AdaptiveBF16Budget budget;
        if (!budget.take(m, k) || (!shared && !budget.take(n, k))) return;
        // Only linear products can use the two first-order corrections together.
        const bool linear = op == AdaptiveWorkload::linear && params.maxProducts >= 2;
        const bool three  = linear && params.maxProducts == 3;
        if (shared)
        {
            if (!three && left.needsSplit(a)) return;
            ready = left.prepare(a, three);
            return;
        }
        if (left.needsSplit(a) && (!linear || (!three && right.needsSplit(b)))) return;
        ready = left.prepare(a, linear) && right.prepare(b, linear && (three || !left.hasResidual()));
    }
};
} // namespace internal
} // namespace daal
#endif
#endif
