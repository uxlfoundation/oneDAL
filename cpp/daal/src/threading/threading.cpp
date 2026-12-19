/* file: threading.cpp */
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
//  Implementation of threading layer functions.
//--
*/

#include "src/threading/threading.h"
#include "src/threading/zip_iterator.h"
#include "services/daal_memory.h"
#include "src/threading/service_thread_pinner.h"

#define TBB_PREVIEW_GLOBAL_CONTROL 1
#define TBB_PREVIEW_TASK_ARENA     1

#include <algorithm> // std::min, std::sort
#include <memory>    // std::shared_ptr
#include <new>       // std::bad_alloc
#include <vector>
#include <cstddef>
#include <cstdio>   // std::sscanf
#include <stdlib.h> // malloc and free
#include <tbb/tbb.h>
#include <tbb/spin_mutex.h>
#include <tbb/scalable_allocator.h>
#include <tbb/global_control.h>
#include <tbb/info.h>
#include <tbb/task_arena.h>
#include "services/daal_atomic_int.h"

#if defined(TBB_INTERFACE_VERSION) && TBB_INTERFACE_VERSION >= 12002
    #include <tbb/task.h>
#endif

#ifdef USE_STD_ALLOC
    #include <cstdlib>
#endif

#if defined(_WIN32) || defined(_WIN64)
    #ifndef NOMINMAX
        #define NOMINMAX
    #endif
    #include <windows.h>
#endif

DAAL_EXPORT void * _threaded_scalable_malloc(const size_t size, const size_t alignment)
{
#ifndef USE_STD_ALLOC
    return scalable_aligned_malloc(size, alignment);
#else
    if (size < alignment) size = alignment;
    const size_t mod = size % alignment;
    if (mod) size += alignment - mod;
    return std::aligned_alloc(alignment, size);
#endif
}

DAAL_EXPORT void _threaded_scalable_free(void * ptr)
{
#ifndef USE_STD_ALLOC
    scalable_aligned_free(ptr);
#else
    std::free(ptr);
#endif
}

DAAL_EXPORT void _daal_tbb_task_scheduler_free(void *& globalControl)
{
    if (globalControl)
    {
        delete reinterpret_cast<tbb::global_control *>(globalControl);
        globalControl = nullptr;
    }
}

DAAL_EXPORT void _daal_tbb_task_scheduler_handle_free(void *& schedulerHandle)
{
    // Note: TBB 13 deletes task_scheduler_handle itself during the destruction of thread context

    // #if defined(TARGET_X86_64)
    //     if (schedulerHandle)
    //     {
    //         delete reinterpret_cast<tbb::task_scheduler_handle *>(schedulerHandle);
    //         schedulerHandle = nullptr;
    //     }
    // #endif
}

DAAL_EXPORT size_t _setSchedulerHandle(void ** schedulerHandle)
{
#if defined(TARGET_X86_64)
    #if (TBB_INTERFACE_VERSION < 12120)
    schedulerHandle = nullptr;
    #else
    *schedulerHandle = reinterpret_cast<void *>(new tbb::task_scheduler_handle(tbb::attach {}));
    #endif
    // It is necessary for initializing tbb in cases where DAAL does not use it.
    tbb::task_arena {}.initialize();
#endif
    return 0;
}

DAAL_EXPORT size_t _setNumberOfThreads(const size_t numThreads, void ** globalControl)
{
    static tbb::spin_mutex mt;
    tbb::spin_mutex::scoped_lock lock(mt);
    if (numThreads != 0)
    {
        _daal_tbb_task_scheduler_free(*globalControl);
        *globalControl = reinterpret_cast<void *>(new tbb::global_control(tbb::global_control::max_allowed_parallelism, numThreads));
        daal::threader_env()->setNumberOfThreads(numThreads);
        return numThreads;
    }
    daal::threader_env()->setNumberOfThreads(1);
    return 1;
}

DAAL_EXPORT void _daal_threader_for(int64_t n, int64_t grain_size, const void * a, daal::functype func)
{
    if (daal::threader_env()->getNumberOfThreads() > 1)
    {
        tbb::parallel_for(tbb::blocked_range<int64_t>(0, n, grain_size), [&](tbb::blocked_range<int64_t> r) {
            int64_t i;
            for (i = r.begin(); i < r.end(); i++)
            {
                func(i, a);
            }
        });
    }
    else
    {
        int64_t i;
        for (i = 0; i < n; i++)
        {
            func(i, a);
        }
    }
}

DAAL_EXPORT void _daal_threader_for_simple(int64_t n, int64_t grain_size, const void * a, daal::functype func)
{
    if (daal::threader_env()->getNumberOfThreads() > 1)
    {
        tbb::parallel_for(
            tbb::blocked_range<int64_t>(0, n, grain_size),
            [&](tbb::blocked_range<int64_t> r) {
                int64_t i;
                for (i = r.begin(); i < r.end(); i++)
                {
                    func(i, a);
                }
            },
            tbb::simple_partitioner {});
    }
    else
    {
        int64_t i;
        for (i = 0; i < n; i++)
        {
            func(i, a);
        }
    }
}

DAAL_EXPORT void _daal_threader_for_int32(int n, int grain_size, const void * a, daal::functype_int32 func)
{
    if (daal::threader_env()->getNumberOfThreads() > 1)
    {
        tbb::parallel_for(tbb::blocked_range<int>(0, n, grain_size), [&](tbb::blocked_range<int> r) {
            for (int i = r.begin(); i < r.end(); i++)
            {
                func(i, a);
            }
        });
    }
    else
    {
        for (int i = 0; i < n; i++)
        {
            func(i, a);
        }
    }
}

DAAL_EXPORT void _daal_threader_for_simple_int32(int n, int grain_size, const void * a, daal::functype_int32 func)
{
    if (daal::threader_env()->getNumberOfThreads() > 1)
    {
        tbb::parallel_for(
            tbb::blocked_range<int>(0, n, grain_size),
            [&](tbb::blocked_range<int> r) {
                for (int i = r.begin(); i < r.end(); i++)
                {
                    func(i, a);
                }
            },
            tbb::simple_partitioner {});
    }
    else
    {
        for (int i = 0; i < n; i++)
        {
            func(i, a);
        }
    }
}

DAAL_EXPORT void _daal_threader_for_int64ptr(const int64_t * begin, const int64_t * end, const void * a, daal::functype_int64ptr func)
{
    if (daal::threader_env()->getNumberOfThreads() > 1)
    {
        tbb::parallel_for(tbb::blocked_range<const int64_t *>(begin, end, 1), [&](tbb::blocked_range<const int64_t *> r) {
            const int64_t * i;
            for (i = r.begin(); i != r.end(); i++)
            {
                func(i, a);
            }
        });
    }
    else
    {
        const int64_t * i;
        for (i = begin; i != end; ++i)
        {
            func(i, a);
        }
    }
}

DAAL_EXPORT int64_t _daal_parallel_reduce_int32_int64(int32_t n, int64_t init, const void * a, daal::loop_functype_int32_int64 loop_func,
                                                      const void * b, daal::reduction_functype_int64 reduction_func)
{
    if (daal::threader_env()->getNumberOfThreads() > 1)
    {
        return tbb::parallel_reduce(
            tbb::blocked_range<int32_t>(0, n), init,
            [&](const tbb::blocked_range<int32_t> & r, int64_t value_for_reduce) { return loop_func(r.begin(), r.end(), value_for_reduce, a); },
            [&](int64_t x, int64_t y) { return reduction_func(x, y, b); }, tbb::auto_partitioner {});
    }
    else
    {
        int64_t value_for_reduce = init;
        return loop_func(0, n, value_for_reduce, a);
    }
}

DAAL_EXPORT int64_t _daal_parallel_reduce_int32_int64_simple(int32_t n, int64_t init, const void * a, daal::loop_functype_int32_int64 loop_func,
                                                             const void * b, daal::reduction_functype_int64 reduction_func)
{
    if (daal::threader_env()->getNumberOfThreads() > 1)
    {
        return tbb::parallel_reduce(
            tbb::blocked_range<int32_t>(0, n), init,
            [&](const tbb::blocked_range<int32_t> & r, int64_t value_for_reduce) { return loop_func(r.begin(), r.end(), value_for_reduce, a); },
            [&](int64_t x, int64_t y) { return reduction_func(x, y, b); }, tbb::simple_partitioner {});
    }
    else
    {
        int64_t value_for_reduce = init;
        return loop_func(0, n, value_for_reduce, a);
    }
}

DAAL_EXPORT int64_t _daal_parallel_reduce_int32ptr_int64_simple(const int32_t * begin, const int32_t * end, int64_t init, const void * a,
                                                                daal::loop_functype_int32ptr_int64 loop_func, const void * b,
                                                                daal::reduction_functype_int64 reduction_func)
{
    if (daal::threader_env()->getNumberOfThreads() > 1)
    {
        return tbb::parallel_reduce(
            tbb::blocked_range<const int32_t *>(begin, end), init,
            [&](const tbb::blocked_range<const int32_t *> & r, int64_t value_for_reduce) {
                return loop_func(r.begin(), r.end(), value_for_reduce, a);
            },
            [&](int64_t x, int64_t y) { return reduction_func(x, y, b); }, tbb::simple_partitioner {});
    }
    else
    {
        int64_t value_for_reduce = init;
        return loop_func(begin, end, value_for_reduce, a);
    }
}

DAAL_EXPORT void _daal_static_threader_for(int64_t n, const void * a, daal::functype_static func)
{
    const int64_t nthreads = std::min(daal::threader_env()->getNumberOfThreads(), static_cast<size_t>(_daal_threader_get_max_threads()));
    if (nthreads > 1)
    {
        const int64_t nblocks_per_thread = n / nthreads + !!(n % nthreads);

        tbb::parallel_for(
            tbb::blocked_range<int64_t>(0, nthreads, 1),
            [&](tbb::blocked_range<int64_t> r) {
                const int64_t tid   = r.begin();
                const int64_t begin = tid * nblocks_per_thread;
                const int64_t end   = n < begin + nblocks_per_thread ? n : begin + nblocks_per_thread;

                for (int64_t i = begin; i < end; ++i)
                {
                    func(i, tid, a);
                }
            },
            tbb::static_partitioner());
    }
    else
    {
        for (int64_t i = 0; i < n; i++)
        {
            func(i, 0, a);
        }
    }
}

// Below this size std::sort beats tbb::parallel_sort.
constexpr std::int64_t parallelSortMinSize = 4096;

// tbb::parallel_sort is used only for large arrays outside parallel regions.
// Inside a parallel region it gains nothing and its overhead makes it slower than std::sort.
inline bool useParallelSort(std::int64_t n)
{
    return n >= parallelSortMinSize && daal::threader_env()->getNumberOfThreads() > 1 && !_daal_is_in_parallel();
}

template <typename F, typename Compare = std::less<F> >
DAAL_EXPORT void _daal_parallel_sort_template(F * begin_p, F * end_p, Compare comp = Compare())
{
    if (useParallelSort(end_p - begin_p))
    {
        // Isolated so that the calling thread does not pick up unrelated outer tasks while it waits.
        tbb::this_task_arena::isolate([&]() { tbb::parallel_sort(begin_p, end_p, comp); });
    }
    else
    {
        std::sort(begin_p, end_p, comp);
    }
}

#define DAAL_PARALLEL_SORT_IMPL(TYPE, NAMESUFFIX)                                   \
    DAAL_EXPORT void _daal_parallel_sort_##NAMESUFFIX(TYPE * begin_p, TYPE * end_p) \
    {                                                                               \
        _daal_parallel_sort_template<TYPE>(begin_p, end_p);                         \
    }

DAAL_PARALLEL_SORT_IMPL(int, int32)
DAAL_PARALLEL_SORT_IMPL(size_t, uint64)
DAAL_PARALLEL_SORT_IMPL(float, fp32)
DAAL_PARALLEL_SORT_IMPL(double, fp64)

#undef DAAL_PARALLEL_SORT_IMPL

#define DAAL_PARALLEL_PAIR_SORT_IMPL(FPTYPE, INDEXTYPE, NAMESUFFIX)                                       \
    DAAL_EXPORT void _daal_parallel_sort_pair_##NAMESUFFIX(daal::IdxValType<FPTYPE, INDEXTYPE> * begin_p, \
                                                           daal::IdxValType<FPTYPE, INDEXTYPE> * end_p)   \
    {                                                                                                     \
        _daal_parallel_sort_template(begin_p, end_p);                                                     \
    }

DAAL_PARALLEL_PAIR_SORT_IMPL(int, size_t, int32_uint64)
DAAL_PARALLEL_PAIR_SORT_IMPL(float, size_t, fp32_uint64)
DAAL_PARALLEL_PAIR_SORT_IMPL(double, size_t, fp64_uint64)

#undef DAAL_PARALLEL_PAIR_SORT_IMPL

#define DAAL_PARALLEL_PAIR_SORT_BY_KEY_IMPL(FPTYPE, INDEXTYPE, NAMESUFFIX)                                          \
    DAAL_EXPORT void _daal_parallel_sort_pair_by_key_##NAMESUFFIX(daal::IdxValType<FPTYPE, INDEXTYPE> * begin_p,    \
                                                                  daal::IdxValType<FPTYPE, INDEXTYPE> * end_p)      \
    {                                                                                                               \
        _daal_parallel_sort_template(begin_p, end_p, [](const auto & a, const auto & b) { return a.key < b.key; }); \
    }

DAAL_PARALLEL_PAIR_SORT_BY_KEY_IMPL(float, int, fp32_int32)
DAAL_PARALLEL_PAIR_SORT_BY_KEY_IMPL(double, int, fp64_int32)

#undef DAAL_PARALLEL_PAIR_SORT_BY_KEY_IMPL

// Sorts data[0..n) and permutes every index array the same way.
template <typename F, typename... I>
void parallelIndexSort(size_t n, F * data, I *... index)
{
    const ZipIterator<F, I...> first(data, index...);
    const ZipIterator<F, I...> last = first + n;
    if (useParallelSort(n))
    {
        // Isolated for the same reason as in _daal_parallel_sort_template.
        tbb::this_task_arena::isolate([&]() { tbb::parallel_sort(first, last, ZipKeyLess()); });
    }
    else
    {
        std::sort(first, last, ZipKeyLess());
    }
}

#define DAAL_PARALLEL_INDEX_SORT_IMPL(DATATYPE, INDEXTYPE, NAMESUFFIX)                                    \
    DAAL_EXPORT void _daal_parallel_index_sort_##NAMESUFFIX(size_t n, DATATYPE * data, INDEXTYPE * index) \
    {                                                                                                     \
        parallelIndexSort(n, data, index);                                                                \
    }

DAAL_PARALLEL_INDEX_SORT_IMPL(float, int, fp32_int32)
DAAL_PARALLEL_INDEX_SORT_IMPL(double, int, fp64_int32)
DAAL_PARALLEL_INDEX_SORT_IMPL(size_t, float, uint64_fp32)
DAAL_PARALLEL_INDEX_SORT_IMPL(size_t, double, uint64_fp64)
DAAL_PARALLEL_INDEX_SORT_IMPL(uint32_t, uint32_t, uint32_uint32)

#undef DAAL_PARALLEL_INDEX_SORT_IMPL

#define DAAL_PARALLEL_INDEX2_SORT_IMPL(DATATYPE, INDEXTYPE1, INDEXTYPE2, NAMESUFFIX)                                             \
    DAAL_EXPORT void _daal_parallel_index_sort_##NAMESUFFIX(size_t n, DATATYPE * data, INDEXTYPE1 * index1, INDEXTYPE2 * index2) \
    {                                                                                                                            \
        parallelIndexSort(n, data, index1, index2);                                                                              \
    }

DAAL_PARALLEL_INDEX2_SORT_IMPL(size_t, float, size_t, uint64_fp32_uint64)
DAAL_PARALLEL_INDEX2_SORT_IMPL(size_t, double, size_t, uint64_fp64_uint64)

#undef DAAL_PARALLEL_INDEX2_SORT_IMPL

DAAL_EXPORT void _daal_threader_for_blocked(int64_t n, int64_t grain_size, const void * a, daal::functype2 func)
{
    if (daal::threader_env()->getNumberOfThreads() > 1)
    {
        tbb::parallel_for(tbb::blocked_range<int64_t>(0, n, grain_size), [&](tbb::blocked_range<int64_t> r) { func(r.begin(), r.end(), a); });
    }
    else
    {
        func(0, n, a);
    }
}

DAAL_EXPORT void _daal_threader_for_blocked_int32(int n, int grain_size, const void * a, daal::functype2_int32 func)
{
    if (daal::threader_env()->getNumberOfThreads() > 1)
    {
        tbb::parallel_for(tbb::blocked_range<int>(0, n, grain_size), [&](tbb::blocked_range<int> r) { func(r.begin(), r.end(), a); });
    }
    else
    {
        func(0, n, a);
    }
}

DAAL_EXPORT void _daal_threader_for_optional(int64_t n, int64_t grain_size, const void * a, daal::functype func)
{
    if (daal::threader_env()->getNumberOfThreads() > 1)
    {
        if (_daal_is_in_parallel())
        {
            int64_t i;
            for (i = 0; i < n; i++)
            {
                func(i, a);
            }
        }
        else
        {
            _daal_threader_for(n, grain_size, a, func);
        }
    }
    else
    {
        _daal_threader_for(n, grain_size, a, func);
    }
}

DAAL_EXPORT void _daal_threader_for_optional_int32(int n, int grain_size, const void * a, daal::functype_int32 func)
{
    if (daal::threader_env()->getNumberOfThreads() > 1)
    {
        if (_daal_is_in_parallel())
        {
            for (int i = 0; i < n; i++)
            {
                func(i, a);
            }
        }
        else
        {
            _daal_threader_for_int32(n, grain_size, a, func);
        }
    }
    else
    {
        _daal_threader_for_int32(n, grain_size, a, func);
    }
}

DAAL_EXPORT void _daal_threader_for_break(int64_t n, int64_t grain_size, const void * a, daal::functype_break func)
{
    if (daal::threader_env()->getNumberOfThreads() > 1)
    {
        tbb::task_group_context context;
        tbb::parallel_for(
            tbb::blocked_range<int64_t>(0, n, grain_size),
            [&](tbb::blocked_range<int64_t> r) {
                int64_t i;
                for (i = r.begin(); i < r.end(); ++i)
                {
                    bool needBreak = false;
                    func(i, needBreak, a);
                    if (needBreak) context.cancel_group_execution();
                }
            },
            context);
    }
    else
    {
        int64_t i;
        for (i = 0; i < n; ++i)
        {
            bool needBreak = false;
            func(i, needBreak, a);
            if (needBreak) break;
        }
    }
}

DAAL_EXPORT void _daal_threader_for_break_int32(int n, int grain_size, const void * a, daal::functype_break_int32 func)
{
    if (daal::threader_env()->getNumberOfThreads() > 1)
    {
        tbb::task_group_context context;
        tbb::parallel_for(
            tbb::blocked_range<int>(0, n, grain_size),
            [&](tbb::blocked_range<int> r) {
                for (int i = r.begin(); i < r.end(); ++i)
                {
                    bool needBreak = false;
                    func(i, needBreak, a);
                    if (needBreak) context.cancel_group_execution();
                }
            },
            context);
    }
    else
    {
        for (int i = 0; i < n; ++i)
        {
            bool needBreak = false;
            func(i, needBreak, a);
            if (needBreak) break;
        }
    }
}

DAAL_EXPORT int _daal_threader_get_max_threads()
{
    return tbb::this_task_arena::max_concurrency();
}

DAAL_EXPORT int _daal_threader_get_current_thread_index()
{
    return tbb::this_task_arena::current_thread_index();
}

DAAL_EXPORT void * _daal_get_tls_ptr(void * a, daal::tls_functype func)
{
    tbb::enumerable_thread_specific<void *> * p = new tbb::enumerable_thread_specific<void *>([=]() -> void * { return func(a); });
    return (void *)p;
}

DAAL_EXPORT void _daal_del_tls_ptr(void * tlsPtr)
{
    tbb::enumerable_thread_specific<void *> * p = static_cast<tbb::enumerable_thread_specific<void *> *>(tlsPtr);
    delete p;
}

DAAL_EXPORT void * _daal_get_tls_local(void * tlsPtr)
{
    tbb::enumerable_thread_specific<void *> * p = static_cast<tbb::enumerable_thread_specific<void *> *>(tlsPtr);
    return p->local();
}

DAAL_EXPORT void _daal_reduce_tls(void * tlsPtr, void * a, daal::tls_reduce_functype func)
{
    tbb::enumerable_thread_specific<void *> * p = static_cast<tbb::enumerable_thread_specific<void *> *>(tlsPtr);

    for (auto it = p->begin(); it != p->end(); ++it)
    {
        func((*it), a);
    }
}

DAAL_EXPORT void _daal_parallel_reduce_tls(void * tlsPtr, void * a, daal::tls_reduce_functype func)
{
    size_t n                                    = 0;
    tbb::enumerable_thread_specific<void *> * p = static_cast<tbb::enumerable_thread_specific<void *> *>(tlsPtr);

    for (auto it = p->begin(); it != p->end(); ++it, ++n);
    if (n)
    {
        typedef void * mptr;
        mptr * aDataPtr = (mptr *)(::malloc(sizeof(mptr) * n));
        if (aDataPtr)
        {
            size_t i = 0;
            for (auto it = p->begin(); it != p->end(); ++it) aDataPtr[i++] = *it;
            tbb::parallel_for(tbb::blocked_range<size_t>(0, n, 1), [&](tbb::blocked_range<size_t> r) {
                for (size_t i = r.begin(); i < r.end(); i++) func(aDataPtr[i], a);
            });
            ::free(aDataPtr);
        }
    }
}

DAAL_EXPORT void * _daal_new_mutex()
{
    return new tbb::spin_mutex();
}

DAAL_EXPORT void _daal_lock_mutex(void * mutexPtr)
{
    static_cast<tbb::spin_mutex *>(mutexPtr)->lock();
}

DAAL_EXPORT void _daal_unlock_mutex(void * mutexPtr)
{
    static_cast<tbb::spin_mutex *>(mutexPtr)->unlock();
}

DAAL_EXPORT void _daal_del_mutex(void * mutexPtr)
{
    delete static_cast<tbb::spin_mutex *>(mutexPtr);
}

DAAL_EXPORT bool _daal_is_in_parallel()
{
#if defined(TBB_INTERFACE_VERSION) && TBB_INTERFACE_VERSION >= 12002
    return tbb::task::current_context() != nullptr;
#else
    return tbb::task::self().state() == tbb::task::executing;
#endif
}

DAAL_EXPORT void _daal_threader_isolate(const void * a, daal::functype_isolate func)
{
    tbb::this_task_arena::isolate([&]() { func(a); });
}

DAAL_EXPORT void * _daal_threader_env()
{
    static daal::ThreaderEnvironment env;
    return &env;
}

template <typename T, typename Key, typename Pred>
//Returns an index of the first element in the range[ar, ar + n) that is not less than(i.e.greater or equal to) value.
size_t lower_bound(size_t n, const T * ar, const Key & value)
{
    const T * first = ar;
    while (n > 0)
    {
        auto it   = first;
        auto step = (n >> 1);
        it += step;
        if (Pred::less(*it, value))
        {
            first = ++it;
            n -= step + 1;
        }
        else
            n = step;
    }
    return first - ar;
}

class SimpleAllocator
{
public:
    static void * alloc(size_t n) { return ::malloc(n); }
    static void free(void * p) { ::free(p); }
};

template <class T, class Allocator>
class Collection
{
public:
    /**
    *  Default constructor. Sets the size and capacity to 0.
    */
    Collection() : _array(NULL), _size(0), _capacity(0) {}

    /**
    *  Destructor
    */
    virtual ~Collection()
    {
        for (size_t i = 0; i < _capacity; i++) _array[i].~T();
        Allocator::free(_array);
    }

    /**
    *  Element access
    *  \param[in] index Index of an accessed element
    *  \return    Reference to the element
    */
    T & operator[](size_t index) { return _array[index]; }

    /**
    *  Const element access
    *  \param[in] index Index of an accessed element
    *  \return    Reference to the element
    */
    const T & operator[](size_t index) const { return _array[index]; }

    /**
    *  Size of a collection
    *  \return Size of the collection
    */
    size_t size() const { return _size; }

    /**
    *  Changes the size of a storage
    *  \param[in] newCapacity Size of a new storage.
    */
    bool resize(size_t newCapacity)
    {
        if (newCapacity <= _capacity)
        {
            return true;
        }
        T * newArray = (T *)Allocator::alloc(sizeof(T) * newCapacity);
        if (!newArray)
        {
            return false;
        }
        for (size_t i = 0; i < newCapacity; i++)
        {
            T * elementMemory = &(newArray[i]);
            ::new (elementMemory) T;
        }

        size_t minSize = newCapacity < _size ? newCapacity : _size;
        for (size_t i = 0; i < minSize; i++) newArray[i] = _array[i];

        for (size_t i = 0; i < _capacity; i++) _array[i].~T();

        Allocator::free(_array);
        _array    = newArray;
        _capacity = newCapacity;
        return true;
    }

    /**
    *  Clears a collection: removes an array, sets the size and capacity to 0
    */
    void clear()
    {
        for (size_t i = 0; i < _capacity; i++) _array[i].~T();

        Allocator::free(_array);
        _array    = NULL;
        _size     = 0;
        _capacity = 0;
    }

    /**
    *  Insert an element into a position
    *  \param[in] pos Position to set
    *  \param[in] x   Element to set
    */
    bool insert(const size_t pos, const T & x)
    {
        if (pos > this->size()) return true;

        size_t newSize = 1 + this->size();
        if (newSize > _capacity)
        {
            if (!_resize()) return false;
        }

        size_t tail = _size - pos;
        for (size_t i = 0; i < tail; i++) _array[_size - i] = _array[_size - 1 - i];
        _array[pos] = x;
        _size       = newSize;
        return true;
    }

    /**
    *  Erase an element from a position
    *  \param[in] pos Position to erase
    */
    void erase(size_t pos)
    {
        if (pos >= this->size()) return;
        _size--;
        for (size_t i = 0; i < _size - pos; i++) _array[pos + i] = _array[pos + 1 + i];
    }

private:
    static const size_t _default_capacity = 16;
    bool _resize()
    {
        size_t newCapacity = 2 * _capacity;
        if (_capacity == 0) newCapacity = _default_capacity;
        return resize(newCapacity);
    }

protected:
    T * _array;
    size_t _size;
    size_t _capacity;
};

#if _WIN32 || _WIN64
typedef DWORD ThreadId;
ThreadId getCurrentThreadId()
{
    return ::GetCurrentThreadId();
}
#else
typedef pthread_t ThreadId;
ThreadId getCurrentThreadId()
{
    return pthread_self();
}
#endif // _WIN32||_WIN64

class LocalStorage
{
public:
    LocalStorage(void * a, daal::tls_functype func) : _a(a), _func(func) {}
    LocalStorage(const LocalStorage & o)             = delete;
    LocalStorage & operator=(const LocalStorage & o) = delete;

    void * get()
    {
        auto tid = getCurrentThreadId();
        {
            tbb::spin_mutex::scoped_lock lock(_mt);
            size_t i;
            if (findFree(tid, i))
            {
                void * res = _free[i].value;
                addUsed(_free[i]);
                _free.erase(i);
                return res;
            }
        }
        Pair p(tid, _func(_a));
        if (p.value)
        {
            tbb::spin_mutex::scoped_lock lock(_mt);
            addUsed(p);
        }
        return p.value;
    }

    void release(void * data)
    {
        tbb::spin_mutex::scoped_lock lock(_mt);
        size_t i = findUsed(data);
        addFree(_used[i]);
        _used.erase(i);
    }

    void reduce(void * a, daal::tls_reduce_functype func)
    {
        tbb::spin_mutex::scoped_lock lock(_mt);
        for (size_t i = 0; i < _free.size(); ++i) func(_free[i].value, a);
        for (size_t i = 0; i < _used.size(); ++i) func(_used[i].value, a);
        _free.clear();
        _used.clear();
    }

private:
    struct Pair
    {
        Pair() : tid(0), value(NULL) {}
        Pair(const ThreadId & id, void * v) : tid(id), value(v) {}
        Pair(const Pair & o) : tid(o.tid), value(o.value) {}
        Pair & operator=(const Pair & o)
        {
            tid   = o.tid;
            value = o.value;
            return *this;
        }

        ThreadId tid;
        void * value;
    };
    struct CompareByTid
    {
        static bool less(const Pair & p, const ThreadId & tid) { return p.tid < tid; }
    };
    struct CompareByValue
    {
        static bool less(const Pair & p, const void * val) { return p.value < val; }
    };

    bool findFree(const ThreadId & tid, size_t & i) const
    {
        if (!_free.size()) return false;
        i = lower_bound<Pair, ThreadId, CompareByTid>(_free.size(), &_free[0], tid);
        if (i == _free.size()) --i;
        return true;
    }

    size_t findUsed(void * data) const
    {
        size_t i = lower_bound<Pair, void *, CompareByValue>(_used.size(), &_used[0], data);
        //DAAL_ASSERT(i < _used.size());
        return i;
    }

    void addFree(const Pair & p)
    {
        size_t i = lower_bound<Pair, ThreadId, CompareByTid>(_free.size(), &_free[0], p.tid);
        _free.insert(i, p);
    }

    void addUsed(const Pair & p)
    {
        size_t i = lower_bound<Pair, void *, CompareByValue>(_used.size(), &_used[0], p.value);
        _used.insert(i, p);
    }

private:
    void * _a;
    daal::tls_functype _func;
    Collection<Pair, SimpleAllocator> _free; //sorted by tid
    Collection<Pair, SimpleAllocator> _used; //sorted by value
    tbb::spin_mutex _mt;
};

DAAL_EXPORT void * _daal_get_ls_ptr(void * a, daal::tls_functype func)
{
    return new LocalStorage(a, func);
}

DAAL_EXPORT void * _daal_get_ls_local(void * lsPtr)
{
    return ((LocalStorage *)lsPtr)->get();
}

DAAL_EXPORT void _daal_reduce_ls(void * lsPtr, void * a, daal::tls_reduce_functype func)
{
    ((LocalStorage *)lsPtr)->reduce(a, func);
}

DAAL_EXPORT void _daal_del_ls_ptr(void * lsPtr)
{
    delete ((LocalStorage *)lsPtr);
}

DAAL_EXPORT void _daal_release_ls_local(void * lsPtr, void * p)
{
    ((LocalStorage *)lsPtr)->release(p);
}

DAAL_EXPORT void * _daal_new_task_group()
{
    return new tbb::task_group();
}

DAAL_EXPORT void _daal_del_task_group(void * taskGroupPtr)
{
    delete (tbb::task_group *)taskGroupPtr;
}

DAAL_EXPORT void _daal_run_task_group(void * taskGroupPtr, daal::task * t)
{
    struct shared_task
    {
        typedef daal::services::Atomic<int> RefCounterType;

        shared_task(daal::task & t) : _t(t), _nRefs(nullptr)
        {
            _nRefs = new RefCounterType;
            (*_nRefs).set(1);
        }

        shared_task(const shared_task & o) : _t(o._t), _nRefs(o._nRefs) { (*_nRefs).inc(); }

        ~shared_task()
        {
            if (_nRefs && !(*_nRefs).dec())
            {
                _t.destroy();
                delete _nRefs;
            }
        }

        void operator()() const { _t.run(); }

        daal::task & _t;
        RefCounterType * _nRefs;

    private:
        shared_task & operator=(const shared_task &);
    };
    tbb::task_group * group = (tbb::task_group *)taskGroupPtr;
    group->run(shared_task(*t));
}

DAAL_EXPORT void _daal_wait_task_group(void * taskGroupPtr)
{
    ((tbb::task_group *)taskGroupPtr)->wait();
}

namespace
{
/// oneTBB before 2023.2 writes out of bounds in NUMA-constrained arenas (oneTBB #2121); checks the loaded runtime,
/// which can be older than the headers oneDAL was built with.
bool runtimeSupportsNumaArenas()
{
    int major = 0, minor = 0;
    const char * v = TBB_runtime_version();
    if (!v || std::sscanf(v, "%d.%d", &major, &minor) < 1) return false;
    return major > 2023 || (major == 2023 && minor >= 2);
}

/// One arena per NUMA node and policy. The arenas are sized from the thread count set by
/// `setNumberOfThreads` and replaced when it changes; a caller still executing in a replaced
/// arena keeps it alive through its `std::shared_ptr`. Each arena is initialized when it is built; there are
/// none with a oneTBB runtime before 2023.2 (see `threader_execute_in_numa`).
class NumaArenas
{
public:
    // Not `services::SharedPtr`: its `DAAL_NEW_DELETE` calls `daal_calloc`/`daal_free` from onedal_core,
    // which onedal_thread.dll cannot link against on Windows because the core delay-loads it.
    using ArenaPtr = std::shared_ptr<tbb::task_arena>;

    static NumaArenas & instance()
    {
        static NumaArenas arenas;
        return arenas;
    }

    /// Every node with `spread`; with `spill`, the nodes that get threads, which come first.
    int arenaCount(daal::NumaPolicy policy)
    {
        if (_nodes.empty() || policy == daal::NumaPolicy::spread) return static_cast<int>(_nodes.size());
        tbb::spin_mutex::scoped_lock lock(_mutex);
        return refresh(policy).used;
    }

    ArenaPtr arena(int node, daal::NumaPolicy policy)
    {
        tbb::spin_mutex::scoped_lock lock(_mutex);
        return refresh(policy).arenas[node];
    }

private:
    struct ArenaSet
    {
        std::vector<ArenaPtr> arenas;
        size_t nThreads = 0;
        int used        = 0;
    };

    // With one node, including the `{-1}` oneTBB returns without `tbbbind`, there are no
    // arenas: `arenaCount()` is 0 and work runs in the caller's arena. Same if an allocation fails.
    NumaArenas()
    {
        if (!runtimeSupportsNumaArenas()) return;
        const auto nodes = tbb::info::numa_nodes();
        const size_t n   = nodes.size();
        if (n < 2) return;
        try
        {
            for (ArenaSet & set : _sets) set.arenas.resize(n);
            _cumulative.resize(n + 1);
            _cores.resize(n + 1);
            _nodes.assign(nodes.begin(), nodes.end());
        }
        catch (const std::bad_alloc &)
        {
            _nodes.clear();
            return;
        }
        _cumulative[0] = 0;
        _cores[0]      = 0;
        for (size_t i = 0; i < n; ++i)
        {
            const size_t concurrency = static_cast<size_t>(tbb::info::default_concurrency(_nodes[i]));
            const size_t cores       = static_cast<size_t>(
                tbb::info::default_concurrency(tbb::task_arena::constraints {}.set_numa_id(_nodes[i]).set_max_threads_per_core(1)));
            _cumulative[i + 1] = _cumulative[i] + concurrency;
            _cores[i + 1]      = _cores[i] + std::max<size_t>(1, std::min(cores, concurrency));
        }
    }

    size_t share(daal::NumaPolicy policy, size_t node, size_t nThreads) const
    {
        return policy == daal::NumaPolicy::spread ? daal::numa_arena_share(_cumulative.data(), _nodes.size(), node, nThreads) :
                                                    daal::numa_arena_spill_share(_cumulative.data(), _cores.data(), _nodes.size(), node, nThreads);
    }

    ArenaSet & refresh(daal::NumaPolicy policy)
    {
        ArenaSet & set        = _sets[policy == daal::NumaPolicy::spread ? 1 : 0];
        const size_t nThreads = daal::threader_env()->getNumberOfThreads();
        if (nThreads != set.nThreads) rebuild(set, policy, nThreads);
        return set;
    }

    // A node without an arena (share 0, or a failed allocation) runs its work in the caller's arena.
    void rebuild(ArenaSet & set, daal::NumaPolicy policy, size_t nThreads)
    {
        set.used = 0;
        for (size_t i = 0; i < _nodes.size(); ++i)
        {
            const int threads = static_cast<int>(share(policy, i, nThreads));
            set.arenas[i]     = ArenaPtr();
            if (!threads) continue;
            set.used = static_cast<int>(i) + 1;
            try
            {
                // oneTBB allocates the arena lazily; initializing here keeps a failed allocation out of `execute`.
                ArenaPtr arena =
                    std::make_shared<tbb::task_arena>(tbb::task_arena::constraints {}.set_numa_id(_nodes[i]).set_max_concurrency(threads));
                arena->initialize();
                set.arenas[i] = std::move(arena);
            }
            catch (const std::bad_alloc &)
            {}
        }
        set.nThreads = nThreads;
    }

    std::vector<tbb::numa_node_id> _nodes;
    std::vector<size_t> _cumulative;
    std::vector<size_t> _cores;
    ArenaSet _sets[2]; // indexed by `NumaPolicy`
    tbb::spin_mutex _mutex;
};

/// A thread pinned by `enableThreadPinning` keeps its CPU, so it sees a single node.
bool isThreadPinned()
{
#if !(defined DAAL_THREAD_PINNING_DISABLED)
    return daal::services::internal::is_thread_pinned();
#else
    return false;
#endif
}
} // namespace

DAAL_EXPORT int _daal_threader_numa_count(int policy)
{
    if (isThreadPinned()) return 1;
    return std::max(1, NumaArenas::instance().arenaCount(static_cast<daal::NumaPolicy>(policy)));
}

DAAL_EXPORT void _daal_threader_execute_in_numa(int node, const void * a, daal::functype_void func, int policy)
{
    // A pinned thread runs inline before `instance()`, so it never builds the NUMA topology.
    if (isThreadPinned() || node < 0)
    {
        func(a);
        return;
    }
    const daal::NumaPolicy numaPolicy = static_cast<daal::NumaPolicy>(policy);
    NumaArenas & arenas               = NumaArenas::instance();
    const NumaArenas::ArenaPtr arena  = node < arenas.arenaCount(daal::NumaPolicy::spread) ? arenas.arena(node, numaPolicy) : NumaArenas::ArenaPtr();
    if (arena)
    {
        arena->execute([&]() { func(a); });
    }
    else
    {
        func(a);
    }
}

/// Class to manage the lifetime of the daal::Reducer object.
/// It uses a unique_ptr with default_deleter or empty deleter to ensure that the
/// destructor of the daal::Reducer object is called when needed.
class ReducerManagingPtr : public daal::internal::UniquePtr<daal::Reducer, DAAL_BASE_CPU, std::function<void(daal::Reducer *)> >
{
public:
    using UniquePtr::UniquePtr;

    /// Deprecate the constructors that do not provide a custom deleter.
    /// This is to prevent the use of default_deleter, which may not be appropriate for daal::Reducer.
    ReducerManagingPtr(daal::Reducer *) = delete;
    ReducerManagingPtr()                = delete;
    ReducerManagingPtr(std::nullptr_t)  = delete;
};

/// The class implements the body of the parallel reduce algorithm in compliance with
/// oneTBB ParallelReduceBody requirements:
/// https://oneapi-spec.uxlfoundation.org/specifications/oneapi/latest/elements/onetbb/source/named_requirements/algorithms/par_reduce_body
///
/// The class uses pimpl idiom to hide the implementation details of the reducer.
class ReductionBody
{
    using EmptyDeleterT = daal::services::internal::EmptyDeleter<daal::Reducer, DAAL_BASE_CPU>;

public:
    /// Constructs the body of the parallel reduce algorithm from the given reducer.
    ///
    /// @param reducer Pointer to the reducer object.
    explicit ReductionBody(daal::Reducer & reducer) : _reducer(&reducer, EmptyDeleterT {}) {}

    /// Splitting constructor.
    /// Constructs the partial result initialized to identity value from the given partial result.
    /// Must be able to run concurrently with `operator()` and `join()` methods.
    ///
    /// @param other The body to split.
    /// @param split Split object.
    ReductionBody(ReductionBody & other, tbb::split) : _reducer(other._reducer->create()) {}

    /// Accumulate the partial results for a sub-range
    ///
    /// @param r The sub-range to process.
    void operator()(const tbb::blocked_range<size_t> & r)
    {
        if (_reducer) _reducer->update(r.begin(), r.end());
    }

    /// Merge the partial results. The partial result from the given object is merged into this partial result.
    ///
    /// @param other The body to merge.
    void join(ReductionBody & other)
    {
        if (_reducer) _reducer->join(other._reducer.get());
    }

private:
    ReducerManagingPtr _reducer; // Pointer to the implementation
};

DAAL_EXPORT void _daal_threader_reduce(const size_t n, const size_t grainSize, daal::Reducer & reducer)
{
    if (daal::threader_env()->getNumberOfThreads() > 1)
    {
        ReductionBody body(reducer);
        tbb::parallel_reduce(tbb::blocked_range<size_t>(size_t { 0 }, n, grainSize), body);
    }
    else
    {
        // If the number of threads is 1, we can use the reducer directly
        // without creating a new instance.
        reducer.update(0, n);
    }
}

DAAL_EXPORT void _daal_static_threader_reduce(const size_t n, const size_t grainSize, daal::Reducer & reducer)
{
    if (daal::threader_env()->getNumberOfThreads() > 1)
    {
        ReductionBody body(reducer);
        tbb::parallel_deterministic_reduce(tbb::blocked_range<size_t>(size_t { 0 }, n, grainSize), body, tbb::static_partitioner());
    }
    else
    {
        // If the number of threads is 1, we can use the reducer directly
        // without creating a new instance.
        reducer.update(0, n);
    }
}

namespace daal
{}
