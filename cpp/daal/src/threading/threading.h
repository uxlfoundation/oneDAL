/* file: threading.h */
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
//  Declaration of threading layer functions.
//--
*/

#ifndef __THREADING_H__
#define __THREADING_H__

#include <stdint.h>
#include "services/daal_defines.h"
#include "src/services/service_unique_ptr.h"

namespace daal
{
template <typename FPType, typename IndexType = size_t>
struct IdxValType
{
    FPType key;
    IndexType index;

    bool operator<(const IdxValType & o) const { return o.key == key ? index < o.index : key < o.key; }
    bool operator>(const IdxValType & o) const { return o.key == key ? index > o.index : key > o.key; }
    bool operator<=(const IdxValType & o) const { return key < o.key || (key == o.key && index == o.index); }
};

typedef void (*functype)(int64_t i, const void * a);
typedef void (*functype_void)(const void * a);
typedef void (*functype_int64ptr)(const int64_t * i, const void * a);
typedef void (*functype_static)(int64_t i, size_t tid, const void * a);
typedef void (*functype2)(int64_t first, int64_t last, const void * a);
typedef void * (*tls_functype)(const void * a);
typedef void (*tls_reduce_functype)(void * p, const void * a);
typedef void (*functype_break)(int64_t i, bool & needBreak, const void * a);
typedef void (*functype_isolate)(const void * a);

typedef void (*functype_int32)(int i, const void * a);
typedef void (*functype2_int32)(int first, int last, const void * a);
typedef void (*functype_break_int32)(int i, bool & needBreak, const void * a);

typedef int64_t (*loop_functype_int32_int64)(int32_t start_idx_reduce, int32_t end_idx_reduce, int64_t value_for_reduce, const void * a);
typedef int64_t (*loop_functype_int32ptr_int64)(const int32_t * start_idx_reduce, const int32_t * end_idx_reduce, int64_t value_for_reduce,
                                                const void * a);
typedef int64_t (*reduction_functype_int64)(int64_t a, int64_t b, const void * reduction);

class task;

/// Interface for the parallel reduction operation
class Reducer
{
public:
    /// Constructs a thread-local partial result and initializes it with identity value.
    /// Must be able to run concurrently with `update` and `join` methods.
    ///
    /// @return Pointer to the constructed thread-local partial result.
    virtual internal::UniquePtr<Reducer, DAAL_BASE_CPU> create() const = 0;

    /// Update partial result with the data from the sub-range [begin, end).
    ///
    /// @param begin Starting iteration of the sub-range.
    /// @param end   The iteration after the last one in the sub-range.
    virtual void update(size_t begin, size_t end) = 0;

    /// Merge the partial result with the data from another thread.
    ///
    /// @param other Pointer to the other thread's partial result.
    virtual void join(Reducer * other) = 0;

    virtual ~Reducer() {}
};

typedef internal::UniquePtr<Reducer, DAAL_BASE_CPU> ReducerUniquePtr;
} // namespace daal

extern "C"
{
    DAAL_EXPORT int _daal_threader_get_max_threads();
    DAAL_EXPORT int _daal_threader_get_current_thread_index();

    DAAL_EXPORT void _daal_threader_for(int64_t n, int64_t grain_size, const void * a, daal::functype func);
    DAAL_EXPORT void _daal_threader_for_simple(int64_t n, int64_t grain_size, const void * a, daal::functype func);
    DAAL_EXPORT void _daal_threader_for_int64ptr(const int64_t * begin, const int64_t * end, const void * a, daal::functype_int64ptr func);
    DAAL_EXPORT void _daal_static_threader_for(int64_t n, const void * a, daal::functype_static func);
    DAAL_EXPORT void _daal_threader_for_blocked(int64_t n, int64_t grain_size, const void * a, daal::functype2 func);
    DAAL_EXPORT void _daal_threader_for_optional(int64_t n, int64_t grain_size, const void * a, daal::functype func);
    DAAL_EXPORT void _daal_threader_for_break(int64_t n, int64_t grain_size, const void * a, daal::functype_break func);

    DAAL_EXPORT void _daal_threader_for_int32(int n, int grain_size, const void * a, daal::functype_int32 func);
    DAAL_EXPORT void _daal_threader_for_simple_int32(int n, int grain_size, const void * a, daal::functype_int32 func);
    DAAL_EXPORT void _daal_threader_for_blocked_int32(int n, int grain_size, const void * a, daal::functype2_int32 func);
    DAAL_EXPORT void _daal_threader_for_optional_int32(int n, int grain_size, const void * a, daal::functype_int32 func);
    DAAL_EXPORT void _daal_threader_for_break_int32(int n, int grain_size, const void * a, daal::functype_break_int32 func);

    DAAL_EXPORT void _daal_threader_isolate(const void * a, daal::functype_isolate func);

    DAAL_EXPORT void _daal_threader_reduce(const size_t n, const size_t grainSize, daal::Reducer & reducer);

    DAAL_EXPORT void _daal_static_threader_reduce(const size_t n, const size_t grainSize, daal::Reducer & reducer);
    DAAL_EXPORT int64_t _daal_parallel_reduce_int32_int64(int32_t n, int64_t init, const void * a, daal::loop_functype_int32_int64 loop_func,
                                                          const void * b, daal::reduction_functype_int64 reduction_func);
    DAAL_EXPORT int64_t _daal_parallel_reduce_int32_int64_simple(int32_t n, int64_t init, const void * a, daal::loop_functype_int32_int64 loop_func,
                                                                 const void * b, daal::reduction_functype_int64 reduction_func);
    DAAL_EXPORT int64_t _daal_parallel_reduce_int32ptr_int64_simple(const int32_t * begin, const int32_t * end, int64_t init, const void * a,
                                                                    daal::loop_functype_int32ptr_int64 loop_func, const void * b,
                                                                    daal::reduction_functype_int64 reduction_func);

    DAAL_EXPORT void * _daal_get_tls_ptr(void * a, daal::tls_functype func);
    DAAL_EXPORT void * _daal_get_tls_local(void * tlsPtr);
    DAAL_EXPORT void _daal_reduce_tls(void * tlsPtr, void * a, daal::tls_reduce_functype func);
    DAAL_EXPORT void _daal_parallel_reduce_tls(void * tlsPtr, void * a, daal::tls_reduce_functype func);
    DAAL_EXPORT void _daal_del_tls_ptr(void * tlsPtr);

    DAAL_EXPORT void * _daal_get_ls_ptr(void * a, daal::tls_functype func);
    DAAL_EXPORT void * _daal_get_ls_local(void * lsPtr);
    DAAL_EXPORT void _daal_release_ls_local(void * lsPtr, void * p);
    DAAL_EXPORT void _daal_reduce_ls(void * lsPtr, void * a, daal::tls_reduce_functype func);
    DAAL_EXPORT void _daal_del_ls_ptr(void * lsPtr);

    DAAL_EXPORT void * _daal_new_mutex();
    DAAL_EXPORT void _daal_lock_mutex(void * mutexPtr);
    DAAL_EXPORT void _daal_unlock_mutex(void * mutexPtr);
    DAAL_EXPORT void _daal_del_mutex(void * mutexPtr);
    DAAL_EXPORT bool _daal_is_in_parallel();

    DAAL_EXPORT void * _daal_new_task_group();
    DAAL_EXPORT void _daal_del_task_group(void * taskGroupPtr);
    DAAL_EXPORT void _daal_run_task_group(void * taskGroupPtr, daal::task * t);
    DAAL_EXPORT void _daal_wait_task_group(void * taskGroupPtr);

    DAAL_EXPORT int _daal_threader_numa_count(int policy);
    DAAL_EXPORT void _daal_threader_execute_in_numa(int node, const void * a, daal::functype_void func, int policy);

    DAAL_EXPORT void _daal_tbb_task_scheduler_free(void *& globalControl);
    DAAL_EXPORT void _daal_tbb_task_scheduler_handle_free(void *& schedulerHandle);
    DAAL_EXPORT size_t _setNumberOfThreads(const size_t numThreads, void ** globalControl);
    DAAL_EXPORT size_t _setSchedulerHandle(void ** schedulerHandle);

    DAAL_EXPORT void * _daal_threader_env();

    DAAL_EXPORT void * _threaded_scalable_malloc(const size_t size, const size_t alignment);
    DAAL_EXPORT void _threaded_scalable_free(void * ptr);

#define DAAL_PARALLEL_SORT_DECL(TYPE, NAMESUFFIX) DAAL_EXPORT void _daal_parallel_sort_##NAMESUFFIX(TYPE * begin_ptr, TYPE * end_ptr);
    DAAL_PARALLEL_SORT_DECL(int, int32)
    DAAL_PARALLEL_SORT_DECL(size_t, uint64)
    DAAL_PARALLEL_SORT_DECL(float, fp32)
    DAAL_PARALLEL_SORT_DECL(double, fp64)
#undef DAAL_PARALLEL_SORT_DECL

#define DAAL_PARALLEL_PAIR_SORT_DECL(FPTYPE, INDEXTYPE, NAMESUFFIX)                                         \
    DAAL_EXPORT void _daal_parallel_sort_pair_##NAMESUFFIX(daal::IdxValType<FPTYPE, INDEXTYPE> * begin_ptr, \
                                                           daal::IdxValType<FPTYPE, INDEXTYPE> * end_ptr);
    DAAL_PARALLEL_PAIR_SORT_DECL(int, size_t, int32_uint64)
    DAAL_PARALLEL_PAIR_SORT_DECL(float, size_t, fp32_uint64)
    DAAL_PARALLEL_PAIR_SORT_DECL(double, size_t, fp64_uint64)
#undef DAAL_PARALLEL_PAIR_SORT_DECL

#define DAAL_PARALLEL_PAIR_SORT_BY_KEY_DECL(FPTYPE, INDEXTYPE, NAMESUFFIX)                                         \
    DAAL_EXPORT void _daal_parallel_sort_pair_by_key_##NAMESUFFIX(daal::IdxValType<FPTYPE, INDEXTYPE> * begin_ptr, \
                                                                  daal::IdxValType<FPTYPE, INDEXTYPE> * end_ptr);
    DAAL_PARALLEL_PAIR_SORT_BY_KEY_DECL(float, int, fp32_int32)
    DAAL_PARALLEL_PAIR_SORT_BY_KEY_DECL(double, int, fp64_int32)
#undef DAAL_PARALLEL_PAIR_SORT_BY_KEY_DECL

#define DAAL_PARALLEL_INDEX_SORT_DECL(DATATYPE, INDEXTYPE, NAMESUFFIX) \
    DAAL_EXPORT void _daal_parallel_index_sort_##NAMESUFFIX(size_t n, DATATYPE * data_ptr, INDEXTYPE * index_ptr);
    DAAL_PARALLEL_INDEX_SORT_DECL(float, int, fp32_int32)
    DAAL_PARALLEL_INDEX_SORT_DECL(double, int, fp64_int32)
    DAAL_PARALLEL_INDEX_SORT_DECL(size_t, float, uint64_fp32)
    DAAL_PARALLEL_INDEX_SORT_DECL(size_t, double, uint64_fp64)
    DAAL_PARALLEL_INDEX_SORT_DECL(uint32_t, uint32_t, uint32_uint32)
#undef DAAL_PARALLEL_INDEX_SORT_DECL

#define DAAL_PARALLEL_INDEX2_SORT_DECL(DATATYPE, INDEXTYPE1, INDEXTYPE2, NAMESUFFIX) \
    DAAL_EXPORT void _daal_parallel_index_sort_##NAMESUFFIX(size_t n, DATATYPE * data_ptr, INDEXTYPE1 * index1_ptr, INDEXTYPE2 * index2_ptr);
    DAAL_PARALLEL_INDEX2_SORT_DECL(size_t, float, size_t, uint64_fp32_uint64)
    DAAL_PARALLEL_INDEX2_SORT_DECL(size_t, double, size_t, uint64_fp64_uint64)
#undef DAAL_PARALLEL_INDEX2_SORT_DECL
} // extern "C"

namespace daal
{
template <typename DataType>
inline void parallel_sort(DataType * beginPtr, DataType * endPtr)
{}

template <>
inline void parallel_sort<int>(int * beginPtr, int * endPtr)
{
    _daal_parallel_sort_int32(beginPtr, endPtr);
}

template <>
inline void parallel_sort<size_t>(size_t * beginPtr, size_t * endPtr)
{
    _daal_parallel_sort_uint64(beginPtr, endPtr);
}

template <>
inline void parallel_sort<float>(float * beginPtr, float * endPtr)
{
    _daal_parallel_sort_fp32(beginPtr, endPtr);
}

template <>
inline void parallel_sort<double>(double * beginPtr, double * endPtr)
{
    _daal_parallel_sort_fp64(beginPtr, endPtr);
}

template <typename FPType, typename IndexType>
void parallel_sort(daal::IdxValType<FPType, IndexType> * beginPtr, daal::IdxValType<FPType, IndexType> * endPtr);

template <>
inline void parallel_sort<int, size_t>(daal::IdxValType<int, size_t> * beginPtr, daal::IdxValType<int, size_t> * endPtr)
{
    _daal_parallel_sort_pair_int32_uint64(beginPtr, endPtr);
}

template <>
inline void parallel_sort<float, size_t>(daal::IdxValType<float, size_t> * beginPtr, daal::IdxValType<float, size_t> * endPtr)
{
    _daal_parallel_sort_pair_fp32_uint64(beginPtr, endPtr);
}

template <>
inline void parallel_sort<double, size_t>(daal::IdxValType<double, size_t> * beginPtr, daal::IdxValType<double, size_t> * endPtr)
{
    _daal_parallel_sort_pair_fp64_uint64(beginPtr, endPtr);
}

// Sorts by key only; the order of elements with equal keys is unspecified.
template <typename FPType, typename IndexType>
void parallel_sort_by_key(daal::IdxValType<FPType, IndexType> * beginPtr, daal::IdxValType<FPType, IndexType> * endPtr);

template <>
inline void parallel_sort_by_key<float, int>(daal::IdxValType<float, int> * beginPtr, daal::IdxValType<float, int> * endPtr)
{
    _daal_parallel_sort_pair_by_key_fp32_int32(beginPtr, endPtr);
}

template <>
inline void parallel_sort_by_key<double, int>(daal::IdxValType<double, int> * beginPtr, daal::IdxValType<double, int> * endPtr)
{
    _daal_parallel_sort_pair_by_key_fp64_int32(beginPtr, endPtr);
}

// Sorts dataPtr[0..n) in place and permutes indexPtr the same way.
template <typename DataType, typename IndexType>
void parallel_index_sort(size_t n, DataType * dataPtr, IndexType * indexPtr);

template <>
inline void parallel_index_sort<float, int>(size_t n, float * dataPtr, int * indexPtr)
{
    _daal_parallel_index_sort_fp32_int32(n, dataPtr, indexPtr);
}

template <>
inline void parallel_index_sort<double, int>(size_t n, double * dataPtr, int * indexPtr)
{
    _daal_parallel_index_sort_fp64_int32(n, dataPtr, indexPtr);
}

template <>
inline void parallel_index_sort<size_t, float>(size_t n, size_t * dataPtr, float * indexPtr)
{
    _daal_parallel_index_sort_uint64_fp32(n, dataPtr, indexPtr);
}

template <>
inline void parallel_index_sort<size_t, double>(size_t n, size_t * dataPtr, double * indexPtr)
{
    _daal_parallel_index_sort_uint64_fp64(n, dataPtr, indexPtr);
}

template <>
inline void parallel_index_sort<uint32_t, uint32_t>(size_t n, uint32_t * dataPtr, uint32_t * indexPtr)
{
    _daal_parallel_index_sort_uint32_uint32(n, dataPtr, indexPtr);
}

// Sorts dataPtr[0..n) in place and permutes indexPtr1 and indexPtr2 the same way.
template <typename DataType, typename IndexType1, typename IndexType2>
void parallel_index_sort(size_t n, DataType * dataPtr, IndexType1 * indexPtr1, IndexType2 * indexPtr2);

template <>
inline void parallel_index_sort<size_t, float, size_t>(size_t n, size_t * dataPtr, float * indexPtr1, size_t * indexPtr2)
{
    _daal_parallel_index_sort_uint64_fp32_uint64(n, dataPtr, indexPtr1, indexPtr2);
}

template <>
inline void parallel_index_sort<size_t, double, size_t>(size_t n, size_t * dataPtr, double * indexPtr1, size_t * indexPtr2)
{
    _daal_parallel_index_sort_uint64_fp64_uint64(n, dataPtr, indexPtr1, indexPtr2);
}

inline int threader_get_max_threads_number()
{
    return _daal_threader_get_max_threads();
}

inline int threader_get_max_current_thread_index()
{
    return _daal_threader_get_current_thread_index();
}

inline void * threaded_scalable_malloc(const size_t size, const size_t alignment)
{
    return _threaded_scalable_malloc(size, alignment);
}

inline void threaded_scalable_free(void * ptr)
{
    _threaded_scalable_free(ptr);
}

class ThreaderEnvironment
{
public:
    ThreaderEnvironment() : _numberOfThreads(_daal_threader_get_max_threads()) {}
    size_t getNumberOfThreads() const { return _numberOfThreads; }
    void setNumberOfThreads(size_t value) { _numberOfThreads = value; }

private:
    size_t _numberOfThreads;
};

inline ThreaderEnvironment * threader_env()
{
    return static_cast<ThreaderEnvironment *>(_daal_threader_env());
}

inline size_t threader_get_threads_number()
{
    return threader_env()->getNumberOfThreads();
}

inline size_t setSchedulerHandle(void ** schedulerHandle)
{
    return _setSchedulerHandle(schedulerHandle);
}

inline size_t setNumberOfThreads(const size_t numThreads, void ** globalControl)
{
    return _setNumberOfThreads(numThreads, globalControl);
}

template <typename F>
inline void threader_func(int64_t i, const void * a)
{
    const F & func = *static_cast<const F *>(a);
    func(i);
}

template <typename F>
inline void static_threader_func(int64_t i, size_t tid, const void * a)
{
    const F & func = *static_cast<const F *>(a);
    func(i, tid);
}

template <typename F>
inline void threader_func_int64ptr(const int64_t * i, const void * a)
{
    const F & func = *static_cast<const F *>(a);
    func(i);
}

template <typename F>
inline void threader_func_b(int64_t first, int64_t last, const void * a)
{
    const F & func = *static_cast<const F *>(a);
    func(first, last);
}

template <typename F>
inline void threader_func_break(int64_t i, bool & needBreak, const void * a)
{
    const F & func = *static_cast<const F *>(a);
    func(i, needBreak);
}

template <typename F>
inline void threader_func_int32(int i, const void * a)
{
    const F & func = *static_cast<const F *>(a);
    func(i);
}

template <typename F>
inline void threader_func_b_int32(int first, int last, const void * a)
{
    const F & func = *static_cast<const F *>(a);
    func(first, last);
}

template <typename F>
inline void threader_func_break_int32(int i, bool & needBreak, const void * a)
{
    const F & func = *static_cast<const F *>(a);
    func(i, needBreak);
}

/// Pass a function to be executed in a for loop to the threading layer.
/// The maximal number of iterations in the loop is `2^63 - 1 (INT64_MAX)`.
/// The default scheduling of the threading layer is used to assign
/// the iterations of the loop to threads.
/// Data dependencies between the iterations are allowed, but may requre the use
/// of synchronization primitives.
///
/// The second parameter used to be documented as reserved and was ignored: the chunk size
/// was hardcoded to 1. It is now the grain size handed to the threading backend, so
/// `grain_size == 1` reproduces the previous behaviour exactly and is the right value
/// whenever a single iteration already carries enough work to amortize a task dispatch.
/// Raise it only for loops whose body is a handful of instructions, where the dispatch
/// cost would otherwise dominate.
///
/// @tparam F   Callable object of type `[/* captures */](int64_t i) -> void`,
///             where `i` is the loop's iteration index, `0 <= i < n`.
///
/// @param[in] n          Number of iterations in the for loop.
/// @param[in] grain_size Minimum number of iterations the threading backend assigns to a
///                       single thread. Must be at least 1.
/// @param[in] func       Callable object that defines the loop body.
template <typename F>
inline void threader_for(int64_t n, int64_t grain_size, const F & func)
{
    const void * a = static_cast<const void *>(&func);

    _daal_threader_for(n, grain_size, a, threader_func<F>);
}

/// Pass a function to be executed in a for loop to the threading layer.
/// The maximal number of iterations in the loop is `2^63 - 1 (INT64_MAX)`.
///
/// The specifics of this loop comparing to `threader_for` is that the iteration space
/// of the loop is always chunked with chunk size `grain_size`, with no further splitting
/// or merging by the backend's heuristics.
/// With `grain_size == 1` this means the threading layer tries to assign consecutive
/// iterations to different threads, if possible.
/// In case of oneTBB threading backend this means that `simple_partitioner`
/// (https://uxlfoundation.github.io/oneTBB/main/tbb_userguide/Partitioner_Summary.html)
/// is used to produce iteration to threads mappings.
///
/// Data dependencies between the iterations are allowed, but may requre the use
/// of synchronization primitives.
///
/// @tparam F   Callable object of type `[/* captures */](int64_t i) -> void`,
///             where `i` is the loop's iteration index, `0 <= i < n`.
///
/// @param[in] n          Number of iterations in the for loop.
/// @param[in] grain_size Number of iterations in a chunk. Must be at least 1.
/// @param[in] func       Callable object that defines iteration's body.
template <typename F>
inline void threader_for_simple(int64_t n, int64_t grain_size, const F & func)
{
    const void * a = static_cast<const void *>(&func);

    _daal_threader_for_simple(n, grain_size, a, threader_func<F>);
}

/// Pass a function to be executed in a for loop over a range of int64_t pointers
/// to the threading layer.
///
/// The iteration space of the loop is defined by the half-open range
/// `[begin, end)`. Each iteration corresponds to a single pointer value
/// within this range.
///
/// The specifics of this loop comparing to `threader_for` and
/// `threader_for_simple` is that the iteration variable is not an index,
/// but a pointer to `int64_t`. The threading layer always chunks the iteration
/// space with chunk size 1, so each pointer in the range represents an
/// independent iteration unit.
///
/// Data dependencies between the iterations are allowed, but may require
/// the use of synchronization primitives.
///
/// @tparam F   Callable object of type
///             `[/* captures */](const int64_t * i) -> void`,
///             where `i` iterates over all values in `[begin, end)`.
///
/// @param[in] begin    Pointer to the first element of the iteration range.
/// @param[in] end      Pointer past the last element of the iteration range.
/// @param[in] func     Callable object that defines iteration's body.
template <typename F>
inline void threader_for_int64ptr(const int64_t * begin, const int64_t * end, const F & func)
{
    const void * a = static_cast<const void *>(&func);

    _daal_threader_for_int64ptr(begin, end, a, threader_func_int64ptr<F>);
}

/// Execute the for loop defined by the input parameters in parallel.
/// The maximal number of iterations in the loop is `2^63 - 1 (INT64_MAX)`.
///
/// The work is scheduled statically across threads.
/// This means that the work is always scheduled in the same way across the threads:
/// each thread processes the same set of iterations on each invocation of this loop.
///
/// It is recommended to use this parallel loop if each iteration of the loop
/// performs equal amount of work.
///
/// Let `t` be the number of threads available to oneDAL. The number of iterations
/// processed by each threads (except maybe the last one) is computed as:
/// `nI = (n + t - 1) / t`
///
/// Here is how the work is split across the threads:
/// The 1st thread executes iterations `0, ..., nI - 1`;
/// the 2nd thread executes iterations `nI, ..., 2 * nI - 1`;
/// ...
/// the `t`-th thread executes iterations `(t - 1) * nI, ..., n - 1`.
///
/// @tparam F   Callable object of type `[/* captures */](int64_t i, size_t tid) -> void`,
///             where
///                 `i` is the loop's iteration index, `0 <= i < n`;
///                 `tid` is the index of the thread, `0 <= tid < t`.
///
/// @param[in] n        Number of iterations in the for loop.
/// @param[in] func     Callable object that defines iteration's body.
template <typename F>
inline void static_threader_for(int64_t n, const F & func)
{
    const void * a = static_cast<const void *>(&func);

    _daal_static_threader_for(n, a, static_threader_func<F>);
}

/// Pass a function to be executed in a for loop to the threading layer.
/// The maximal number of iterations in the loop is `2^63 - 1 (INT64_MAX)`.
/// The default scheduling of the threading layer is used to assign
/// the iterations of the loop to threads.
///
/// @tparam F   Callable object of type `[/* captures */](int64_t beginRange, int64_t endRange) -> void`
///             where
///                 `beginRange` is the starting index of the loop iterations block to be
///                                processed by a thread, `0 <= beginRange < n`;
///                 `endRange`   is the index after the end of the loop's iterations block to be
///                                processed by a thread, `beginRange < endRange <= n`;
///
/// @param[in] n          Number of iterations in the for loop.
/// @param[in] grain_size Minimum number of iterations the threading backend assigns to a
///                       single thread. Must be at least 1.
/// @param[in] func       Callable object that processes the block of loop's iterations
///                       `[beginRange, endRange)`.
template <typename F>
inline void threader_for_blocked(int64_t n, int64_t grain_size, const F & func)
{
    const void * a = static_cast<const void *>(&func);

    _daal_threader_for_blocked(n, grain_size, a, threader_func_b<F>);
}

/// Pass a function to be executed in a for loop to the threading layer,
/// with optional parallelization.
///
/// The maximal number of iterations in the loop is `2^63 - 1 (INT64_MAX)`.
/// The default scheduling of the threading layer is used to assign
/// the iterations of the loop to threads.
///
/// The specifics of this loop comparing to `threader_for` is that
/// the threading layer avoids creating nested parallel regions.
/// If the call is made from within an already running parallel region,
/// the loop is executed sequentially in the current thread.
/// Otherwise, the loop may be executed in parallel according to
/// the threading backend policy.
///
/// This behavior allows safe usage of this function inside code that
/// may already be running under a parallel context, preventing
/// oversubscription and excessive thread creation.
///
/// @tparam F   Callable object of type `[/* captures */](int64_t i) -> void`,
///             where `i` is the loop's iteration index, `0 <= i < n`.
///
/// @param[in] n          Number of iterations in the for loop.
/// @param[in] grain_size Minimum number of iterations per chunk for the threading backend.
/// @param[in] func       Callable object that defines iteration's body.
template <typename F>
inline void threader_for_optional(int64_t n, int64_t grain_size, const F & func)
{
    const void * a = static_cast<const void *>(&func);

    _daal_threader_for_optional(n, grain_size, a, threader_func<F>);
}

/// Pass a function to be executed in a for loop to the threading layer,
/// with support for early termination ("break").
///
/// The maximal number of iterations in the loop is `2^63 - 1 (INT64_MAX)`.
/// The iteration space is `[0, n)`, chunked with chunk size `grain_size`.
/// Keep `grain_size` small: cancellation is only observed between chunks, so a large
/// chunk delays the break by up to that many iterations.
///
/// The specifics of this loop comparing to `threader_for` is that the
/// callable object may request early termination of the loop.
/// If any iteration sets the `needBreak` flag to `true`, the threading
/// layer attempts to cancel remaining iterations.
///
/// In case of oneTBB threading backend this is implemented using
/// `tbb::task_group_context::cancel_group_execution()`. Already running
/// iterations may still complete, but no new iterations will be started
/// after the cancellation request.
///
/// In the single-threaded case, the loop is stopped immediately,
/// behaving like a regular `break` statement.
///
/// @tparam F   Callable object of type
///             `[/* captures */](int64_t i, bool & needBreak) -> void`,
///             where:
///                 `i` is the loop's iteration index, `0 <= i < n`;
///                 `needBreak` may be set to `true` to request early exit.
///
/// @param[in] n          Number of iterations in the for loop.
/// @param[in] grain_size Number of iterations in a chunk. Must be at least 1.
/// @param[in] func       Callable object that defines iteration's body
///                       and may request loop termination.
template <typename F>
inline void threader_for_break(int64_t n, int64_t grain_size, const F & func)
{
    const void * a = static_cast<const void *>(&func);

    _daal_threader_for_break(n, grain_size, a, threader_func_break<F>);
}

/// 32-bit index variants of the loops above.
///
/// The `int64_t` loops are the default and cover every iteration space oneDAL builds, so
/// these are not needed to make a loop work -- a callable taking `int` binds to the 64-bit
/// entry points unchanged. What they give is a narrower induction variable: the whole
/// `tbb::blocked_range` and the loop counter stay 32-bit, which is worth something in loops
/// whose body is a few instructions over an index that is provably below `INT32_MAX` and
/// where the compiler would otherwise carry a 64-bit counter through the vectorized form.
///
/// Prefer the `int64_t` loops. Reach for these only with a measurement in hand, and only
/// where the iteration count is bounded by construction -- an `n` that can exceed
/// `INT32_MAX` silently overflows here.

/// 32-bit index variant of `threader_for`.
///
/// @tparam F   Callable object of type `[/* captures */](int i) -> void`,
///             where `i` is the loop's iteration index, `0 <= i < n`.
///
/// @param[in] n          Number of iterations in the for loop, at most `2^31 - 1 (INT32_MAX)`.
/// @param[in] grain_size Minimum number of iterations the threading backend assigns to a
///                       single thread. Must be at least 1.
/// @param[in] func       Callable object that defines the loop body.
template <typename F>
inline void threader_for_int32(int n, int grain_size, const F & func)
{
    const void * a = static_cast<const void *>(&func);

    _daal_threader_for_int32(n, grain_size, a, threader_func_int32<F>);
}

/// 32-bit index variant of `threader_for_simple`.
///
/// @tparam F   Callable object of type `[/* captures */](int i) -> void`,
///             where `i` is the loop's iteration index, `0 <= i < n`.
///
/// @param[in] n          Number of iterations in the for loop, at most `2^31 - 1 (INT32_MAX)`.
/// @param[in] grain_size Number of iterations in a chunk. Must be at least 1.
/// @param[in] func       Callable object that defines iteration's body.
template <typename F>
inline void threader_for_simple_int32(int n, int grain_size, const F & func)
{
    const void * a = static_cast<const void *>(&func);

    _daal_threader_for_simple_int32(n, grain_size, a, threader_func_int32<F>);
}

/// 32-bit index variant of `threader_for_blocked`.
///
/// @tparam F   Callable object of type `[/* captures */](int beginRange, int endRange) -> void`,
///             where the block to process is `[beginRange, endRange)`.
///
/// @param[in] n          Number of iterations in the for loop, at most `2^31 - 1 (INT32_MAX)`.
/// @param[in] grain_size Minimum number of iterations the threading backend assigns to a
///                       single thread. Must be at least 1.
/// @param[in] func       Callable object that processes the block of loop's iterations
///                       `[beginRange, endRange)`.
template <typename F>
inline void threader_for_blocked_int32(int n, int grain_size, const F & func)
{
    const void * a = static_cast<const void *>(&func);

    _daal_threader_for_blocked_int32(n, grain_size, a, threader_func_b_int32<F>);
}

/// 32-bit index variant of `threader_for_optional`.
///
/// @tparam F   Callable object of type `[/* captures */](int i) -> void`,
///             where `i` is the loop's iteration index, `0 <= i < n`.
///
/// @param[in] n          Number of iterations in the for loop, at most `2^31 - 1 (INT32_MAX)`.
/// @param[in] grain_size Minimum number of iterations the threading backend assigns to a
///                       single thread. Must be at least 1.
/// @param[in] func       Callable object that defines iteration's body.
template <typename F>
inline void threader_for_optional_int32(int n, int grain_size, const F & func)
{
    const void * a = static_cast<const void *>(&func);

    _daal_threader_for_optional_int32(n, grain_size, a, threader_func_int32<F>);
}

/// 32-bit index variant of `threader_for_break`.
///
/// @tparam F   Callable object of type `[/* captures */](int i, bool & needBreak) -> void`,
///             where `i` is the loop's iteration index and `needBreak` may be set to `true`
///             to request early exit.
///
/// @param[in] n          Number of iterations in the for loop, at most `2^31 - 1 (INT32_MAX)`.
/// @param[in] grain_size Number of iterations in a chunk. Must be at least 1.
/// @param[in] func       Callable object that defines iteration's body
///                       and may request loop termination.
template <typename F>
inline void threader_for_break_int32(int n, int grain_size, const F & func)
{
    const void * a = static_cast<const void *>(&func);

    _daal_threader_for_break_int32(n, grain_size, a, threader_func_break_int32<F>);
}

template <typename F>
inline void threader_func_void(const void * a)
{
    const F & func = *static_cast<const F *>(a);
    func();
}

/// How the threading layer places the thread count set by `setNumberOfThreads` on the NUMA nodes.
enum class NumaPolicy : int
{
    /// Fill the physical cores of node 0, then node 1, and so on; hyperthreads only once every core is busy
    /// (`numa_arena_spill_share`). Suits work that shares one copy of its data.
    spill = 0,
    /// Every node in proportion to its concurrency (`numa_arena_share`). Suits work that keeps a copy of its data
    /// on each node, so that every node's cache and memory bandwidth serve it.
    spread = 1
};

/// Threads of the arena of NUMA node `node`: `nThreads`, capped at the nodes' total concurrency, split in
/// proportion to each node's concurrency so that the arenas add up to it. Every node gets at least one thread when
/// there are as many threads as nodes; with fewer, some nodes get none, and no node more than its concurrency.
///
/// @param[in] cumulative Prefix sums of the default concurrency of the `nNodes` nodes, each at least 1:
///                       `nNodes + 1` entries, `cumulative[0] == 0`.
inline size_t numa_arena_share(const size_t * cumulative, size_t nNodes, size_t node, size_t nThreads)
{
    const size_t total   = cumulative[nNodes];
    const size_t before  = cumulative[node];
    const size_t own     = cumulative[node + 1] - before;
    const size_t threads = nThreads < total ? nThreads : total;
    // Cumulative rounding: node i gets round(c_0..i) - round(c_0..i-1), so the shares sum to the target.
    if (threads < nNodes) return (before + own) * threads / total - before * threads / total;
    // One thread each, and the rest in proportion to the concurrency beyond one.
    const size_t extra  = threads - nNodes;
    const size_t weight = total - nNodes;
    if (!weight) return 1;
    const size_t beyond = before - node;
    return 1 + (beyond + own - 1) * extra / weight - beyond * extra / weight;
}

/// Threads of the arena of NUMA node `node` under `NumaPolicy::spill`: `nThreads`, capped at the nodes' total
/// concurrency, fill the physical cores node by node in index order. Beyond the cores, the rest is split in
/// proportion to each node's concurrency beyond its cores, so a node gets hyperthreads only once all cores are busy.
///
/// @param[in] cumulative Prefix sums of the default concurrency of the `nNodes` nodes, each at least 1:
///                       `nNodes + 1` entries, `cumulative[0] == 0`.
/// @param[in] cores      Prefix sums of the physical cores of the nodes, each at least 1 and at most the node's
///                       concurrency: `nNodes + 1` entries, `cores[0] == 0`.
inline size_t numa_arena_spill_share(const size_t * cumulative, const size_t * cores, size_t nNodes, size_t node, size_t nThreads)
{
    const size_t total       = cumulative[nNodes];
    const size_t allCores    = cores[nNodes];
    const size_t threads     = nThreads < total ? nThreads : total;
    const size_t coresBefore = cores[node];
    const size_t ownCores    = cores[node + 1] - coresBefore;
    if (threads <= allCores)
    {
        const size_t left = threads > coresBefore ? threads - coresBefore : 0;
        return left < ownCores ? left : ownCores;
    }
    // Cumulative rounding as in numa_arena_share, over the hyperthreads beyond the cores.
    const size_t extra       = threads - allCores;
    const size_t spare       = total - allCores;
    const size_t spareBefore = cumulative[node] - coresBefore;
    const size_t ownSpare    = cumulative[node + 1] - cores[node + 1] - spareBefore;
    return ownCores + (spareBefore + ownSpare) * extra / spare - spareBefore * extra / spare;
}

/// Number of NUMA nodes the threading layer runs work on under `policy`, at least 1.
/// With `NumaPolicy::spread` it is every node; with `NumaPolicy::spill`, the nodes that get threads at the thread
/// count set by `setNumberOfThreads`, nodes `[0, threader_numa_count(NumaPolicy::spill))`.
/// It is 1 on a single-node host, when the threading backend cannot detect the topology
/// (oneTBB without `tbbbind`), with a oneTBB runtime before 2023.2, and on a thread pinned by `enableThreadPinning`.
inline int threader_numa_count(NumaPolicy policy = NumaPolicy::spill)
{
    return _daal_threader_numa_count(static_cast<int>(policy));
}

/// Run `func` in the arena bound to NUMA node `node` and wait for it to finish.
/// Parallel constructs called from `func` (`threader_for`, `threader_reduce`, `task_group`, ...)
/// stay in that arena, so they run on the node's cores. With one node, or a `node` outside
/// `[0, threader_numa_count())`, `func` runs in the calling thread's arena. That includes a
/// thread pinned by `enableThreadPinning`, which keeps its CPU.
///
/// Each arena's concurrency is the node's share of the thread count set by `setNumberOfThreads` under `policy`
/// (`numa_arena_spill_share` or `numa_arena_share`); `threader_get_max_threads_number()` returns it inside
/// `func`. A node whose share is 0 has no arena, and `func` runs in the calling thread's arena. Each policy has
/// its own arenas, so callers using different policies do not resize each other's.
///
/// Thread indices are arena-relative: threads of different arenas share the indices
/// `[0, threader_get_max_threads_number())`. A `static_tls` used from more than one arena
/// therefore races; code run through this function uses `tls`, or a `static_tls`
/// constructed inside the arena that uses it.
///
/// With a oneTBB runtime before 2023.2 there are no arenas: those versions write out of bounds when a worker
/// whose slot index exceeds the arena's size is the first to enter it (oneTBB #2121).
///
/// @tparam F   Callable object of type `[/* captures */]() -> void`.
///
/// @param[in] node   Index of the NUMA node, `0 <= node < threader_numa_count(policy)`.
/// @param[in] func   Callable object to run.
/// @param[in] policy Placement of the thread count on the nodes.
template <typename F>
inline void threader_execute_in_numa(int node, const F & func, NumaPolicy policy = NumaPolicy::spill)
{
    const void * a = static_cast<const void *>(&func);

    _daal_threader_execute_in_numa(node, a, threader_func_void<F>, static_cast<int>(policy));
}

template <typename callableType>
inline void * tls_func(const void * a)
{
    const callableType & func = *static_cast<const callableType *>(a);
    return func();
}

template <typename F, typename callableType>
inline void tls_reduce_func(void * v, const void * a)
{
    const callableType & func = *static_cast<const callableType *>(a);
    func((F)v);
}

struct tlsBase
{
    virtual ~tlsBase() {}
};

class tls_deleter : public tlsBase
{
public:
    virtual ~tls_deleter() {}
    virtual void del(void * a) = 0;
};

template <typename callableType>
class tls_deleter_ : public tls_deleter
{
public:
    virtual ~tls_deleter_() {}
    virtual void del(void * a) { delete static_cast<callableType *>(a); }
};

/// Thread-local storage (TLS).
/// Can change its local variable after a nested parallel constructs.
/// @note Thread-local storage in nested parallel regions is, in general, not thread local.
/// The use of nested parallelism should be avoided if possible, otherwise extra care
/// must be taken with thread-local values.
///
/// @tparam F  Type of the data located in the storage
template <typename F>
class tls : public tlsBase
{
public:
    /// Initialize thread-local storage
    ///
    /// @tparam callableType  Callable object of type `[/* captures */]() -> F`
    ///
    /// @param func Callable object that initializes a thread-local storage
    template <typename callableType>
    explicit tls(const callableType & func)
    {
        callableType * localfunc = new callableType(func);
        d                        = new tls_deleter_<callableType>();

        //const void* ac = static_cast<const void*>(&func);
        const void * ac = static_cast<const void *>(localfunc);
        void * a        = const_cast<void *>(ac);
        voidLambda      = a;

        tlsPtr = _daal_get_tls_ptr(a, tls_func<callableType>);
    }

    /// Destroys the memory associated with a thread-local storage
    ///
    /// @note TLS does not release the memory allocated by a callable object
    ///       provided to the constructor.
    ///       Developers are responsible for deletion of that memory.
    virtual ~tls()
    {
        d->del(voidLambda);
        delete d;
        _daal_del_tls_ptr(tlsPtr);
    }

    /// Access a local data of a thread by value
    ///
    /// @return When first invoked by a thread, a callable object provided to the constructor is
    ///         called to initialize the local data of the thread and return it.
    ///         All the following invocations just return the same thread-local data.
    F local()
    {
        void * pf = _daal_get_tls_local(tlsPtr);
        return (static_cast<F>(pf));
    }

    /// Sequential reduction.
    ///
    /// @tparam callableType  Callable object of type `[/* captures */](F) -> void`
    ///
    /// @param func Callable object that is applied to each element of thread-local
    ///             storage sequentially.
    template <typename callableType>
    void reduce(const callableType & func)
    {
        const void * ac = static_cast<const void *>(&func);
        void * a        = const_cast<void *>(ac);
        _daal_reduce_tls(tlsPtr, a, tls_reduce_func<F, callableType>);
    }

    /// Parallel reduction.
    ///
    /// @tparam callableType  Callable object of type `[/* captures */](F) -> void`
    ///
    /// @param func     Callable object that is applied to each element of thread-local
    ///                 storage in parallel.
    template <typename callableType>
    void parallel_reduce(const callableType & func)
    {
        const void * ac = static_cast<const void *>(&func);
        void * a        = const_cast<void *>(ac);
        _daal_parallel_reduce_tls(tlsPtr, a, tls_reduce_func<F, callableType>);
    }

private:
    void * tlsPtr;
    void * voidLambda;
    tls_deleter * d;
};

template <typename F, typename callableType>
inline void * creater_func(const void * a)
{
    const callableType & func = *static_cast<const callableType *>(a);
    return func();
}

class static_tls_deleter
{
public:
    virtual ~static_tls_deleter() {}
    virtual void del(void * a) = 0;
};

template <typename callableType>
class static_tls_deleter_ : public static_tls_deleter
{
public:
    virtual ~static_tls_deleter_() {}
    virtual void del(void * a) { delete static_cast<callableType *>(a); }
};

/// Thread-local storage (TLS) for the case of static parallel work scheduling.
///
/// @tparam F  Type of the data located in the storage
template <typename F>
class static_tls
{
public:
    /// Initialize thread-local storage.
    ///
    /// @tparam callableType  Callable object of type `[/* captures */]() -> F`
    ///
    /// @param func Callable object that initializes a thread-local storage
    template <typename callableType>
    explicit static_tls(const callableType & func)
    {
        _nThreads = threader_get_max_threads_number();

        _storage = new F[_nThreads];

        if (!_storage)
        {
            return;
        }

        for (size_t i = 0; i < _nThreads; ++i)
        {
            _storage[i] = nullptr;
        }

        callableType * locall = new callableType(func);
        _deleter              = new static_tls_deleter_<callableType>();
        if (!locall || !_deleter)
        {
            return;
        }

        const void * ac = static_cast<const void *>(locall);
        void * a        = const_cast<void *>(ac);
        _creater        = a;

        _creater_func = creater_func<F, callableType>;
    }

    /// Destroys the memory associated with a thread-local storage.
    ///
    /// @note Static TLS does not release the memory allocated by a callable object
    ///       provided to the constructor.
    ///       Developers are responsible for deletion of that memory.
    virtual ~static_tls()
    {
        if (_deleter)
        {
            _deleter->del(_creater);
        }
        delete _deleter;
        delete[] _storage;
    }

    /// Access a local data of a specified thread by value.
    ///
    /// @param tid  Index of the thread.
    ///
    /// @return When first invoked by a thread, a callable object provided to the constructor is
    ///         called to initialize the local data of the thread and return it.
    ///         All the following invocations just return the same thread-local data.
    F local(size_t tid)
    {
        if (_storage && tid < _nThreads)
        {
            if (!_storage[tid])
            {
                _storage[tid] = static_cast<F>(_creater_func(_creater));
            }

            return _storage[tid];
        }
        else
        {
            return nullptr;
        }
    }

    /// Sequential reduction.
    ///
    /// @tparam callableType  Callable object of type `[/* captures */](F) -> void`
    ///
    /// @param func Callable object that is applied to each element of thread-local
    ///             storage sequentially.
    template <typename callableType>
    void reduce(const callableType & func)
    {
        if (_storage)
        {
            for (size_t i = 0; i < _nThreads; ++i)
            {
                if (_storage[i]) func(_storage[i]);
            }
        }
    }

    /// Full number of threads.
    ///
    /// @return Total number of threads available to oneDAL.
    size_t nthreads() const { return _nThreads; }

private:
    F * _storage                     = nullptr;
    size_t _nThreads                 = 0;
    void * _creater                  = nullptr;
    daal::tls_functype _creater_func = nullptr;
    static_tls_deleter * _deleter    = nullptr;
};

/// Local storage (LS) for the data of a thread.
/// Does not change its local variable after nested parallel constructs,
/// but can have performance penalties compared to thread-local storage type `daal::tls`.
/// Can be safely used in case of nested parallel regions.
///
/// @tparam F  Type of the data located in the storage
template <typename F>
class ls : public tlsBase
{
public:
    /// Initialize local storage.
    ///
    /// @tparam callableType  Callable object of type `[/* captures */]() -> F`
    ///
    /// @param func     Callable object that initializes local storage
    /// @param isTls    if `true`, then local storage is a thread-local storage (`daal::tls`)
    ///                 and might have problems in case of nested parallel regions.
    template <typename callableType>
    explicit ls(const callableType & func, const bool isTls = false)
    {
        _isTls                   = isTls;
        callableType * localfunc = new callableType(func);
        d                        = new tls_deleter_<callableType>();

        //const void* ac = static_cast<const void*>(&func);
        const void * ac = static_cast<const void *>(localfunc);
        void * a        = const_cast<void *>(ac);
        voidLambda      = a;

        lsPtr = _isTls ? _daal_get_tls_ptr(a, tls_func<callableType>) : _daal_get_ls_ptr(a, tls_func<callableType>);
    }

    /// Destroys the memory associated with local storage.
    ///
    /// @note `ls` does not release the memory allocated by a callable object
    ///       provided to the constructor.
    ///       Developers are responsible for deletion of that memory.
    virtual ~ls()
    {
        d->del(voidLambda);
        delete d;
        _isTls ? _daal_del_tls_ptr(lsPtr) : _daal_del_ls_ptr(lsPtr);
    }

    /// Access the local data of a thread by value.
    ///
    /// @return When first invoked by a thread, a callable object provided to the constructor is
    ///         called to initialize the local data of the thread and return it.
    ///         All the following invocations just return the same thread-local data.
    F local()
    {
        void * pf = _isTls ? _daal_get_tls_local(lsPtr) : _daal_get_ls_local(lsPtr);
        return (static_cast<F>(pf));
    }

    void release(F p)
    {
        if (!_isTls) _daal_release_ls_local(lsPtr, p);
    }

    /// Sequential reduction.
    ///
    /// @tparam callableType  Callable object of type `[/* captures */](F) -> void`
    ///
    /// @param func Callable object that is applied to each element of thread-local
    ///             storage sequentially.
    template <typename callableType>
    void reduce(const callableType & func)
    {
        const void * ac = static_cast<const void *>(&func);
        void * a        = const_cast<void *>(ac);
        _isTls ? _daal_reduce_tls(lsPtr, a, tls_reduce_func<F, callableType>) : _daal_reduce_ls(lsPtr, a, tls_reduce_func<F, callableType>);
    }

private:
    void * lsPtr;
    void * voidLambda;
    tls_deleter * d;
    bool _isTls;
};

template <typename F>
class ls_release
{
public:
    ls_release(ls<F *> & t, F * p) : _t(t), _p(p) {}
    ~ls_release() { _t.release(_p); }

private:
    ls<F *> & _t;
    F * _p;
};
#define DAAL_LS_RELEASE(T, t, p) ls_release<T> __auto_release(t, p);

class DAAL_EXPORT task
{
public:
    virtual void run()     = 0;
    virtual void destroy() = 0;

protected:
    task() {}
    virtual ~task() {}
};

inline bool is_in_parallel()
{
    return _daal_is_in_parallel();
}

template <typename F>
inline void threader_isolate_func(const void * a)
{
    const F & func = *static_cast<const F *>(a);
    func();
}

/// Executes `func` in an isolated region of the current task arena: while waiting
/// inside `func`, the calling thread does not pick up outer-level tasks.
///
/// @tparam F   Callable object of type `[/* captures */]() -> void`
template <typename F>
inline void threader_isolate(const F & func)
{
    _daal_threader_isolate(static_cast<const void *>(&func), threader_isolate_func<F>);
}

template <typename Func>
void conditional_threader_for(const bool inParallel, const size_t n, Func func)
{
    if (inParallel)
    {
        // Grain size 1, not `n`: the second argument used to be an ignored thread-count request,
        // and passing `n` for it now would hand `blocked_range` a grain size as large as the whole
        // space, collapsing the loop into a single chunk that defeats `inParallel`.
        threader_for(n, 1, [&](size_t i) { func(i); });
    }
    else
    {
        for (size_t i = 0; i < n; ++i)
        {
            func(i);
        }
    }
}

template <typename Func>
void conditional_static_threader_for(const bool inParallel, const size_t n, Func func)
{
    if (inParallel)
    {
        static_threader_for(n, [&](size_t i, size_t tid) { func(i, tid); });
    }
    else
    {
        for (size_t i = 0; i < n; ++i)
        {
            func(i, 0);
        }
    }
}

/// Pass an object that implments `daal::Reducer` interface to be used in a reduction loop
/// in the threading layer.
/// The default scheduling of the threading layer is used to assign
/// the iterations of the reduction loop to threads.
/// Data dependencies between the iterations are allowed, but may requre the use
/// of synchronization primitives.
///
/// @tparam ReducerType     A subtype of `daal::Reducer`.
///
/// @param[in] n         Number of iterations in the reduction loop.
/// @param[in] grainSize A minimum threshold for parallelization.
///                      The number of iterations assigned to each thread is at least `grainSize / 2`.
/// @param[in] reducer   Callable object that defines the loop body.
template <typename ReducerType>
void threader_reduce(const size_t n, const size_t grainSize, ReducerType & reducer)
{
    _daal_threader_reduce(n, grainSize, reducer);
}

/// Pass an object that implments `daal::Reducer` interface to be used in a reduction loop
/// in the threading layer.
/// The default scheduling of the threading layer is used to assign
/// the iterations of the reduction loop to threads.
/// Data dependencies between the iterations are allowed, but may requre the use
/// of synchronization primitives.
///
/// @tparam ReducerType     A subtype of `daal::Reducer`.
///
/// @param[in] n         Number of iterations in the reduction loop.
/// @param[in] grainSize A minimum threshold for parallelization.
///                      The number of iterations assigned to each thread is at least `grainSize / 2`.
/// @param[in] reducer   Callable object that defines the loop body.
template <typename ReducerType>
void static_threader_reduce(const size_t n, const size_t grainSize, ReducerType & reducer)
{
    _daal_static_threader_reduce(n, grainSize, reducer);
}

} // namespace daal

#endif
