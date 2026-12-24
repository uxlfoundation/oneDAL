/* file: low_order_moments_csr_impl.i */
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
//  Low order moments of CSR data, computed from the non-zero values only
//--
*/

#ifndef __LOW_ORDER_MOMENTS_CSR_IMPL_I__
#define __LOW_ORDER_MOMENTS_CSR_IMPL_I__

#include "src/algorithms/low_order_moments/low_order_moments_kernel.h"
#include "src/algorithms/service_error_handling.h"
#include "src/data_management/service_numeric_table.h"
#include "src/externals/service_math.h"
#include "src/externals/service_memory.h"
#include "src/services/service_arrays.h"
#include "src/services/service_data_utils.h"
#include "src/services/service_environment.h"
#include "src/services/service_utils.h"
#include "src/threading/threading.h"

namespace daal
{
namespace algorithms
{
namespace low_order_moments
{
namespace internal
{
namespace csr
{
using namespace daal::internal;
using namespace daal::services;
using namespace daal::services::internal;

// Task sizes: smaller tasks cost more to dispatch than the work they carry.
/// Columns merged per task; at namespace scope, as MSVC needs for an array size in a lambda.
constexpr size_t columnsPerTask       = 256;
constexpr size_t valuesPerColumn      = 64;              ///< Min values per column of a chunk
constexpr size_t minValuesPerChunk    = size_t(1) << 15; ///< Min values of a chunk
constexpr size_t minValuesPerTile     = size_t(1) << 16; ///< Min values of a tile
constexpr size_t threadsPerTiledChunk = 4;               ///< Min threads per chunk to tile

// Fixed limits, so that the chunks and the result do not depend on the machine.
constexpr size_t maxChunks     = 1024; ///< Max row chunks; enough to occupy any thread count
constexpr size_t maxTiles      = 4096; ///< Max tiles of a chunk
constexpr size_t maxTileRanges = 4096; ///< Max ranges of columns that the tiles are balanced on

// Scratch memory of the tiles.
constexpr size_t passValuesOfAllChunks = size_t(1) << 22; ///< Values a pass copies over all chunks
constexpr size_t tileSampleValues      = size_t(1) << 16; ///< Indices sampled to balance tiles

// Cache.
constexpr size_t cacheLineBytes          = 64;   ///< No DAAL getter; 64 on supported CPUs
constexpr size_t defaultSortedSlabValues = 2048; ///< Slab if the L1 size is unknown

/// Per-feature moments of a set of rows, in double whatever the table type, as
/// scikit-learn's mean_variance_axis accumulates them.
template <CpuType cpu>
struct Moments
{
    Status init(size_t nFeatures)
    {
        sum.reset(nFeatures);
        sumSq.reset(nFeatures);
        sumSqCen.reset(nFeatures);
        mean.reset(nFeatures);
        min.reset(nFeatures);
        max.reset(nFeatures);
        DAAL_CHECK_MALLOC(sum.get() && sumSq.get() && sumSqCen.get() && mean.get() && min.get() && max.get());
        return Status();
    }

    size_t nRows = 0;
    TArray<double, cpu> sum;
    TArray<double, cpu> sumSq;
    TArray<double, cpu> sumSqCen;
    TArray<double, cpu> mean;
    TArray<double, cpu> min;
    TArray<double, cpu> max;
};

/// Running moments of one column inside a chunk, packed into one cache line so that a
/// stored value updates a single line.
enum ColumnSlot
{
    slotCount = 0,
    slotMean,
    slotM2,
    slotMin,
    slotMax,
    slotsPerColumn = 8
};

/// Splits the rows into chunks with their own accumulators. The count does not depend on the
/// number of threads, and the chunks are merged in order, so the result is the same bit for bit.
///
/// @param[in]  nRows      Number of rows
/// @param[in]  nFeatures  Number of columns
/// @param[in]  nnz        Number of stored values
/// @return     Number of rows per chunk
template <CpuType cpu>
inline size_t rowsPerChunk(size_t nRows, size_t nFeatures, size_t nnz)
{
    // A chunk initializes and merges slotsPerColumn values per column, which valuesPerColumn
    // stored values per column keep under a few percent of its work.
    const size_t byColumns = valuesPerColumn * nFeatures;
    const size_t perChunk  = byColumns > minValuesPerChunk ? byColumns : minValuesPerChunk;
    size_t nChunks         = nnz / perChunk;
    nChunks                = nChunks < 1 ? 1 : nChunks;
    nChunks                = nChunks > maxChunks ? maxChunks : nChunks;
    nChunks                = nChunks > nRows ? nRows : nChunks;
    return (nRows + nChunks - 1) / nChunks;
}

/// Stored values that accumulateRows checks and adds at a time: their column indices and values
/// take half of the L1 cache, which leaves the other half to the moments they update.
template <typename algorithmFPType, CpuType cpu>
inline size_t sortedSlabValues()
{
    return getNumElementsFitInL1Cache(2 * (sizeof(size_t) + sizeof(algorithmFPType)), defaultSortedSlabValues);
}

/// Number of column tiles that fastCSR runs in parallel inside each chunk, so that chunks and
/// tiles together occupy the threads. The chunks are split when they leave most threads idle.
/// The split keeps the order of the updates of every column, so it does not change the result.
///
/// @param[in]  nFeatures  Number of columns
/// @param[in]  nnz        Number of stored values
/// @param[in]  nChunks    Number of row chunks
/// @param[in]  nThreads   Number of threads
/// @return     Number of tiles; 1 when the chunks are not split
template <CpuType cpu>
inline size_t tileCount(size_t nFeatures, size_t nnz, size_t nChunks, size_t nThreads)
{
    // The tiles keep 32-bit column indices.
    if (nChunks * threadsPerTiledChunk > nThreads || nFeatures > size_t(MaxVal<uint32_t>::get())) return 1;
    size_t nTiles         = (nThreads + nChunks - 1) / nChunks;
    const size_t byValues = nnz / (minValuesPerTile * nChunks);
    nTiles                = nTiles > byValues ? byValues : nTiles;
    nTiles                = nTiles > nFeatures ? nFeatures : nTiles;
    nTiles                = nTiles > maxTiles ? maxTiles : nTiles;
    return nTiles < 1 ? 1 : nTiles;
}

/// Stored values of a chunk that a pass of the fastCSR tiles copies, so that the copies of all
/// chunks take the same memory whatever the table.
template <CpuType cpu>
inline size_t tilePassValues(size_t nChunks)
{
    return passValuesOfAllChunks / nChunks;
}

/// Split of the columns into tiles that hold about the same number of stored values each,
/// balanced on a sample of the rows.
template <CpuType cpu>
struct ColumnTiles
{
    /// Counts the columns in at most maxTileRanges ranges of 2^shift columns; a tile is a run of
    /// ranges, and there are `nTilesWanted` tiles or one per range if there are fewer ranges.
    Status init(size_t nColumns, size_t nTilesWanted)
    {
        nFeatures = nColumns;
        shift     = 0;
        while (((nFeatures - 1) >> shift) >= maxTileRanges) shift++;
        nRanges = ((nFeatures - 1) >> shift) + 1;
        nTiles  = nTilesWanted < nRanges ? nTilesWanted : nRanges;
        counts.reset(nRanges);
        tileOfRange.reset(nRanges);
        firstColumn.reset(nTiles + 1);
        DAAL_CHECK_MALLOC(counts.get() && tileOfRange.get() && firstColumn.get());
        // One value each, so that the ranges the sample misses are spread over the tiles too.
        service_memset_seq<size_t, cpu>(counts.get(), size_t(1), nRanges);
        return Status();
    }

    /// Adds the one-based column indices `cols` to the sample.
    void sample(const size_t * cols, size_t n)
    {
        for (size_t k = 0; k < n; k++) counts[(cols[k] - 1) >> shift]++;
    }

    /// Splits the columns into the tiles on the sampled values.
    void balance()
    {
        size_t total = 0;
        for (size_t r = 0; r < nRanges; r++) total += counts[r];
        size_t t = 0, seen = 0;
        firstColumn[0] = 0;
        for (size_t r = 0; r < nRanges; r++)
        {
            tileOfRange[r] = uint16_t(t);
            seen += counts[r];
            const size_t rangesLeft = nRanges - r - 1;
            const size_t tilesLeft  = nTiles - t - 1;
            // A tile ends at its share of the values, or when each range left has to start a tile.
            if (tilesLeft > 0 && (seen * nTiles >= total * (t + 1) || rangesLeft == tilesLeft))
            {
                firstColumn[++t] = (r + 1) << shift;
            }
        }
        firstColumn[nTiles] = nFeatures;
    }

    /// Tile of the one-based column index `col`.
    size_t of(size_t col) const { return tileOfRange[(col - 1) >> shift]; }

    size_t nFeatures = 0;
    size_t nRanges   = 0;
    size_t nTiles    = 0;
    size_t shift     = 0;
    TArray<size_t, cpu> counts;        ///< Sampled values of each range
    TArray<uint16_t, cpu> tileOfRange; ///< Tile of each range
    TArray<size_t, cpu> firstColumn;   ///< First zero-based column of each tile, nTiles + 1 values
};

/// The tiles and, for each chunk, the state and the buffers of its pass of the fastCSR tiles.
template <typename algorithmFPType, CpuType cpu>
struct TileWorkspace
{
    /// Allocates the buffers; false when one of them fails, and the chunks then go by rows.
    bool init(size_t nFeatures, size_t nChunks, size_t nTiles)
    {
        nPieces    = nTiles;
        passValues = tilePassValues<cpu>(nChunks);
        if (!tiles.init(nFeatures, nTiles).ok()) return false;
        // Whole cache lines, so that the pieces do not share the lines of their counters.
        constexpr size_t line = cacheLineBytes / sizeof(uint32_t);
        stride                = (nTiles + 1 + line - 1) / line * line;
        values.reset(nChunks * passValues);
        cols.reset(nChunks * passValues);
        tileStart.reset(nChunks * nPieces * stride);
        cursor.reset(nChunks * nPieces * stride);
        pieceSorted.reset(nChunks * nPieces);
        rowBegin.reset(nChunks);
        rowEnd.reset(nChunks);
        sorted.reset(nChunks);
        return values.get() && cols.get() && tileStart.get() && cursor.get() && pieceSorted.get() && rowBegin.get() && rowEnd.get() && sorted.get();
    }

    ColumnTiles<cpu> tiles;
    size_t nPieces    = 0;                       ///< Row pieces of a chunk that a pass groups in parallel
    size_t passValues = 0;                       ///< Values of a chunk that a pass copies at most
    size_t stride     = 0;                       ///< Entries of `tileStart` and `cursor` per piece
    TArrayScalable<algorithmFPType, cpu> values; ///< Values of the pass of each chunk, grouped by piece and tile
    TArrayScalable<uint32_t, cpu> cols;          ///< Their one-based column indices
    TArrayScalable<uint32_t, cpu> tileStart;     ///< First value of each tile of each piece, nTiles + 1 per piece
    TArrayScalable<uint32_t, cpu> cursor;        ///< Scratch of groupByTile
    TArray<bool, cpu> pieceSorted;               ///< Whether the rows of each piece are strictly sorted
    TArray<size_t, cpu> rowBegin;                ///< First row of the pass of each chunk
    TArray<size_t, cpu> rowEnd;                  ///< Row past the last one of the pass of each chunk
    TArray<bool, cpu> sorted;                    ///< Whether the pass of each chunk goes by tiles
};

/// True when the column indices strictly increase inside every row, so that no row repeats a column.
///
/// @param[in]  cols        One-based column indices of the stored values of the rows
/// @param[in]  rowOffsets  Offsets of the rows, rows + 1 values
/// @param[in]  rows        Number of rows
template <CpuType cpu>
inline bool strictlySortedRows(const size_t * const cols, const size_t * const rowOffsets, const size_t rows)
{
    const size_t n = rowOffsets[rows] - rowOffsets[0];
    if (n < 2) return true;
    size_t descents = 0;
    PRAGMA_OMP_SIMD_ARGS(reduction(+ : descents))
    for (size_t k = 0; k < n - 1; k++)
    {
        descents += size_t(cols[k] >= cols[k + 1]);
    }
    // The last value of a row may be followed by a smaller index: that one starts the next row.
    size_t atRowEnds = 0;
    for (size_t r = 0; r < rows; r++)
    {
        const size_t begin = rowOffsets[r] - rowOffsets[0];
        const size_t end   = rowOffsets[r + 1] - rowOffsets[0];
        atRowEnds += size_t(end > begin && end < n && cols[end - 1] >= cols[end]);
    }
    return descents == atRowEnds;
}

/// Copies stored values and their column indices grouped by tile, in their order inside a tile.
///
/// @param[in]  tiles      Split of the columns
/// @param[in]  values     Stored values
/// @param[in]  cols       One-based column indices of the stored values
/// @param[in]  n          Number of stored values
/// @param[in]  first      Position of the first copied value in the output
/// @param[out] outValues  Values grouped by tile, starting at `first`
/// @param[out] outCols    Their column indices
/// @param[out] tileStart  Position of the first value of each tile in the output, nTiles + 1 values
/// @param[out] cursor     Scratch, nTiles values
template <typename algorithmFPType, CpuType cpu>
inline void groupByTile(const ColumnTiles<cpu> & tiles, const algorithmFPType * const values, const size_t * const cols, const size_t n,
                        const size_t first, algorithmFPType * const outValues, uint32_t * const outCols, uint32_t * const tileStart,
                        uint32_t * const cursor)
{
    const size_t nTiles = tiles.nTiles;
    for (size_t t = 0; t < nTiles; t++) cursor[t] = 0;
    for (size_t k = 0; k < n; k++) cursor[tiles.of(cols[k])]++;
    uint32_t position = uint32_t(first);
    for (size_t t = 0; t < nTiles; t++)
    {
        tileStart[t] = position;
        position += cursor[t];
        cursor[t] = tileStart[t];
    }
    tileStart[nTiles] = position;
    for (size_t k = 0; k < n; k++)
    {
        const uint32_t at = cursor[tiles.of(cols[k])]++;
        outCols[at]       = uint32_t(cols[k]);
        outValues[at]     = values[k];
    }
}

/// Merges the moments (cB, meanB, m2B) into (cA, meanA, m2A), Chan et al.; either side may be empty.
template <CpuType cpu>
inline void mergeMoments(double & cA, double & meanA, double & m2A, double cB, double meanB, double m2B)
{
    const double c     = cA + cB;
    const double inv   = c > 0.0 ? 1.0 / c : 0.0;
    const double delta = meanB - meanA;
    meanA += delta * (cB * inv);
    // A select, not a reordered product: an empty side must not give inf * 0 under the fast FP model.
    const double weight = cA * cB * inv;
    m2A += m2B + (weight > 0.0 ? delta * delta * weight : 0.0);
    cA = c;
}

/// No row has touched the column yet in the per-column scratch of an unsorted row.
constexpr size_t noRow = ~size_t(0);

/// Precomputed column sums of `sumCSR`, read from the table's basic statistics.
template <typename algorithmFPType, CpuType cpu>
Status readUserSums(NumericTable * dataTable, size_t nFeatures, TArray<algorithmFPType, cpu> & sums)
{
    NumericTable * const sumsTable = dataTable->basicStatistics.get(NumericTable::sum).get();
    if (!sumsTable) return Status(ErrorPrecomputedSumNotAvailable);
    ReadRows<algorithmFPType, cpu> rows(sumsTable, 0, 1);
    DAAL_CHECK_BLOCK_STATUS(rows);
    sums.reset(nFeatures);
    DAAL_CHECK_MALLOC(sums.get());
    const algorithmFPType * const src = rows.get();
    PRAGMA_OMP_SIMD
    for (size_t j = 0; j < nFeatures; j++)
    {
        sums[j] = src[j];
    }
    return Status();
}

/* One copy of the kernels per value of Parameter::estimatesToCompute, as for the dense methods */

namespace estimates_all
{
#define _MIN_ENABLE_
#define _MAX_ENABLE_
#define _SUM_ENABLE_
#define _SUM2_ENABLE_
#define _SUM2C_ENABLE_
#define _MEAN_ENABLE_
#define _SORM_ENABLE_
#define _VARC_ENABLE_
#define _STDEV_ENABLE_
#define _VART_ENABLE_

#include "src/algorithms/low_order_moments/low_order_moments_estimates_csr.i"

} // namespace estimates_all

namespace estimates_minmax
{
#define _MIN_ENABLE_
#define _MAX_ENABLE_
#undef _SUM_ENABLE_
#undef _SUM2_ENABLE_
#undef _SUM2C_ENABLE_
#undef _MEAN_ENABLE_
#undef _SORM_ENABLE_
#undef _VARC_ENABLE_
#undef _STDEV_ENABLE_
#undef _VART_ENABLE_

#include "src/algorithms/low_order_moments/low_order_moments_estimates_csr.i"

} // namespace estimates_minmax

namespace estimates_meanvariance
{
#undef _MIN_ENABLE_
#undef _MAX_ENABLE_
#undef _SUM_ENABLE_
#undef _SUM2_ENABLE_
#undef _SUM2C_ENABLE_
#define _MEAN_ENABLE_
#undef _SORM_ENABLE_
#define _VARC_ENABLE_
#undef _STDEV_ENABLE_
#undef _VART_ENABLE_

#include "src/algorithms/low_order_moments/low_order_moments_estimates_csr.i"

} // namespace estimates_meanvariance

} // namespace csr
} // namespace internal
} // namespace low_order_moments
} // namespace algorithms
} // namespace daal

#endif
