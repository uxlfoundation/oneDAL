/* file: service_profiler.h */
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
//  Profiler for time measurement of kernels
//--
*/
#pragma once

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>
#include "services/daal_defines.h"
#include "services/library_version_info.h"

#ifdef _WIN32
    #define PRETTY_FUNCTION __FUNCSIG__
#else
    #define PRETTY_FUNCTION __PRETTY_FUNCTION__
#endif

#define __SERVICE_PROFILER_H__

// Some Windows builds compile DAAL without /EHsc, where a try block does not compile.
#if defined(__cpp_exceptions) || defined(_CPPUNWIND)
    #define DAAL_PROFILER_EXCEPTIONS_ENABLED
#endif

#if defined(__GNUC__) || defined(__clang__)
    #define DAAL_PROFILER_UNLIKELY(x) __builtin_expect(!!(x), 0)
#else
    #define DAAL_PROFILER_UNLIKELY(x) (x)
#endif

#define DAAL_PROFILER_CONCAT2(x, y) x##y
#define DAAL_PROFILER_CONCAT(x, y)  DAAL_PROFILER_CONCAT2(x, y)
#define DAAL_PROFILER_UNIQUE_ID     __LINE__

#define DAAL_PROFILER_STRINGIFY2(x) #x
#define DAAL_PROFILER_STRINGIFY(x)  DAAL_PROFILER_STRINGIFY2(x)

#define DAAL_PROFILER_MACRO_1(name)                       daal::internal::profiler::start_task(#name)
#define DAAL_PROFILER_MACRO_2(name, queue)                daal::internal::profiler::start_task(#name)
#define DAAL_PROFILER_GET_MACRO(arg_1, arg_2, MACRO, ...) MACRO

// Logger output: each call site once (its first runs at level 5), as one flushed write, so an
// undrained stderr pipe does not fill up and the line is out before a crash.
#define DAAL_PROFILER_LOG(...)                                                                                      \
    do                                                                                                              \
    {                                                                                                               \
        if (daal::internal::profiler_claim_log_site(__FILE__ ":" DAAL_PROFILER_STRINGIFY(__LINE__)))                \
        {                                                                                                           \
            std::ostringstream profiler_log_line_;                                                                  \
            profiler_log_line_ << "-----------------------------------------------------------------------------\n" \
                               << "File: " << __FILE__ << ", Line: " << __LINE__ << '\n';                           \
            if (daal::internal::is_full_trace_enabled()) profiler_log_line_ << PRETTY_FUNCTION << '\n';             \
            profiler_log_line_ << __VA_ARGS__;                                                                      \
            const std::string profiler_log_text_ = profiler_log_line_.str();                                        \
            daal::internal::profiler_log(profiler_log_text_.data(), profiler_log_text_.size());                     \
        }                                                                                                           \
    } while (0)

// ARGS LOGGING
#define DAAL_PROFILER_LOG_ARGS(task_name, ...)                                                                                                    \
    DAAL_PROFILER_LOG("Profiler task_name: " << #task_name << " Printed args: " << daal::internal::profiler_named_args(#__VA_ARGS__, __VA_ARGS__) \
                                             << '\n')

#define DAAL_PROFILER_TASK_WITH_ARGS(task_name, ...)                                                                                          \
    daal::internal::profiler_task DAAL_PROFILER_CONCAT(__profiler_task__, DAAL_PROFILER_UNIQUE_ID) = [&]() -> daal::internal::profiler_task { \
        if (DAAL_PROFILER_UNLIKELY(daal::internal::is_profiler_enabled()))                                                                    \
        {                                                                                                                                     \
            if (daal::internal::is_logger_enabled())                                                                                          \
            {                                                                                                                                 \
                DAAL_PROFILER_LOG_ARGS(task_name, __VA_ARGS__);                                                                               \
            }                                                                                                                                 \
            return daal::internal::profiler::start_task(#task_name);                                                                          \
        }                                                                                                                                     \
        return daal::internal::profiler::start_task(nullptr);                                                                                 \
    }()

#define DAAL_PROFILER_TASK(...)                                                                                                               \
    daal::internal::profiler_task DAAL_PROFILER_CONCAT(__profiler_task__, DAAL_PROFILER_UNIQUE_ID) = [&]() -> daal::internal::profiler_task { \
        if (DAAL_PROFILER_UNLIKELY(daal::internal::is_profiler_enabled()))                                                                    \
        {                                                                                                                                     \
            if (daal::internal::is_logger_enabled())                                                                                          \
            {                                                                                                                                 \
                DAAL_PROFILER_LOG("Profiler task_name: " << #__VA_ARGS__ << '\n');                                                            \
            }                                                                                                                                 \
            return DAAL_PROFILER_GET_MACRO(__VA_ARGS__, DAAL_PROFILER_MACRO_2, DAAL_PROFILER_MACRO_1, FICTIVE)(__VA_ARGS__);                  \
        }                                                                                                                                     \
        return daal::internal::profiler::start_task(nullptr);                                                                                 \
    }()

#define DAAL_PROFILER_THREADING_TASK(task_name)                                                                                               \
    daal::internal::profiler_task DAAL_PROFILER_CONCAT(__profiler_task__, DAAL_PROFILER_UNIQUE_ID) = [&]() -> daal::internal::profiler_task { \
        if (DAAL_PROFILER_UNLIKELY(daal::internal::is_profiler_enabled()))                                                                    \
        {                                                                                                                                     \
            return daal::internal::profiler::start_threading_task(#task_name);                                                                \
        }                                                                                                                                     \
        return daal::internal::profiler::start_task(nullptr);                                                                                 \
    }()

#define DAAL_PROFILER_SERVICE_TASK(...)                                                                                                       \
    daal::internal::profiler_task DAAL_PROFILER_CONCAT(__profiler_task__, DAAL_PROFILER_UNIQUE_ID) = [&]() -> daal::internal::profiler_task { \
        if (DAAL_PROFILER_UNLIKELY(daal::internal::is_service_debug_enabled()))                                                               \
        {                                                                                                                                     \
            if (daal::internal::is_logger_enabled())                                                                                          \
            {                                                                                                                                 \
                DAAL_PROFILER_LOG("Profiler task_name: " << #__VA_ARGS__ << '\n');                                                            \
            }                                                                                                                                 \
            return DAAL_PROFILER_GET_MACRO(__VA_ARGS__, DAAL_PROFILER_MACRO_2, DAAL_PROFILER_MACRO_1, FICTIVE)(__VA_ARGS__);                  \
        }                                                                                                                                     \
        return daal::internal::profiler::start_task(nullptr);                                                                                 \
    }()

// The values of ONEDAL_VERBOSE, by what the run is for; each level adds to the one below it from 2 on.
inline static constexpr int PROFILER_MODE_OFF     = 0;
inline static constexpr int PROFILER_MODE_DEBUG   = 1; // call sites as they are reached, open tasks on a crash
inline static constexpr int PROFILER_MODE_TIME    = 2; // task tree with times
inline static constexpr int PROFILER_MODE_MEMORY  = 3; // and allocations, frees and copies
inline static constexpr int PROFILER_MODE_SERVICE = 4; // and service tasks
inline static constexpr int PROFILER_MODE_ALL     = 5; // and level 1, with every task and copy traced as it runs

namespace daal
{
struct profiler_region_hooks;

namespace internal
{

/// The mode ONEDAL_VERBOSE asks for, read once per process, so every library and translation unit
/// gets the same answer even if the variable changes later.
DAAL_EXPORT int profiler_read_verbose_mode();

// Every translation unit keeps the mode in a constant-initialized atomic after its first profiled
// call, so a task that is off costs one relaxed load and a compare.
inline static int daal_verbose_mode()
{
    static std::atomic<int> cached { -1 };
    int mode = cached.load(std::memory_order_relaxed);
    if (DAAL_PROFILER_UNLIKELY(mode < 0))
    {
        mode = profiler_read_verbose_mode();
        cached.store(mode, std::memory_order_relaxed);
    }
    return mode;
}

inline void profiler_write_named_args(std::ostream & /*out*/, const char * /*names*/) {}

template <typename T, typename... Rest>
inline void profiler_write_named_args(std::ostream & out, const char * names, const T & value, Rest &&... rest)
{
    while (*names == ' ') ++names;
    const char * comma = strchr(names, ',');
    out.write(names, comma ? comma - names : static_cast<std::streamsize>(strlen(names)));
    out << ": " << value << "; ";
    if (comma) profiler_write_named_args(out, comma + 1, std::forward<Rest>(rest)...);
}

/// Formats `values...` as "name: value; " pairs, the names taken from the stringized argument list.
template <typename... Args>
inline std::string profiler_named_args(const char * names, Args &&... values)
{
    std::ostringstream out;
    profiler_write_named_args(out, names, std::forward<Args>(values)...);
    return out.str();
}

/// Whether service tasks are recorded.
inline static bool is_service_debug_enabled()
{
    return daal_verbose_mode() >= PROFILER_MODE_SERVICE;
}

/// Whether the first runs of every call site, task and copy are written, with signatures.
inline static bool is_full_trace_enabled()
{
    return daal_verbose_mode() == PROFILER_MODE_ALL;
}

/// Whether call sites are written as they are first reached.
inline static bool is_logger_enabled()
{
    const int value = daal_verbose_mode();
    return value == PROFILER_MODE_DEBUG || value == PROFILER_MODE_ALL;
}

/// Whether task times and copies are written as they happen.
inline static bool is_tracer_enabled()
{
    return is_full_trace_enabled();
}

/// Whether a fatal signal writes the tasks open on every thread.
inline static bool is_crash_report_enabled()
{
    return is_logger_enabled();
}

inline static bool is_profiler_enabled()
{
    return daal_verbose_mode() != PROFILER_MODE_OFF;
}

/// Whether the task tree is reported at exit.
inline static bool is_analyzer_enabled()
{
    return daal_verbose_mode() >= PROFILER_MODE_TIME;
}

/// Whether allocations and frees are recorded.
inline static bool is_memory_tracking_enabled()
{
    return daal_verbose_mode() >= PROFILER_MODE_MEMORY;
}

/// Where a recorded block lives. Host covers USM host memory too.
enum class profiler_memory_kind : int
{
    host   = 0,
    device = 1
};

/// Whether copies between host and device are recorded: together with allocations.
inline static bool is_transfer_tracking_enabled()
{
    return is_memory_tracking_enabled();
}

/// Direction of a recorded copy. Host covers USM host memory and memory USM does not know;
/// device covers USM shared memory, as for allocations.
enum class profiler_transfer_kind : int
{
    host_to_device   = 0,
    device_to_host   = 1,
    device_to_device = 2
};

/// Records a copy, charged like an allocation to the innermost task open on the calling thread.
/// The tracer prints it at once with the task's call path; the analyzer adds it to the task's row.
///
/// @param[in] size  Number of bytes copied
/// @param[in] kind  Direction of the copy
DAAL_EXPORT void profiler_record_transfer(std::size_t size, profiler_transfer_kind kind);

/// Records a block oneDAL allocated, charged to the innermost task open on the calling thread or,
/// in a chunk of a parallel region with no task open, to the task that started the region.
///
/// @param[in] ptr   Address of the block; nullptr is ignored
/// @param[in] size  Size of the block in bytes
/// @param[in] kind  Where the block lives
DAAL_EXPORT void profiler_record_alloc(const void * ptr, std::size_t size, profiler_memory_kind kind);

/// Records that a block is freed, charged to the task open on the calling thread. Called before the
/// block is released, so an address the allocator hands out again is not erased afterwards.
/// Addresses never recorded are ignored.
///
/// @param[in] ptr  Address of the block
DAAL_EXPORT void profiler_record_free(const void * ptr);

/// The task name of a kernel type, kept for the life of the process: its algorithm, its own name
/// and the last scope of each template argument, followed by `suffix`.
///
/// @param[in] type    The type name, as the compiler spells it
/// @param[in] length  Length of `type`
/// @param[in] suffix  Appended to the name
///
/// @return The same address for the same type and suffix
DAAL_EXPORT const char * profiler_kernel_task_name(const char * type, std::size_t length, const char * suffix);

/// Whether a call site is to be logged now: the first time `site` is seen, or on its first runs
/// at level 5.
///
/// @param[in] site  Key of the call site, such as "file:line"
DAAL_EXPORT bool profiler_claim_log_site(const char * site);

/// Writes `text` to stderr in one piece, so lines from different threads do not interleave.
///
/// @param[in] text    Whole lines
/// @param[in] length  Number of characters in `text`
DAAL_EXPORT void profiler_log(const char * text, std::size_t length);

/// Opens a task on the calling thread, under the task the thread is in or, on a thread running
/// a chunk of a parallel region, under the task that started the region.
///
/// @param[in] task_name  Name of the task; a string literal, kept by address
/// @param[in] threading  Whether the task is the body of a parallel region
/// @param[in] on_queue   Whether the task waits for a SYCL queue at both ends, so its time is the device's
///
/// @return The stack depth to pass to profiler_end_task()
DAAL_EXPORT int profiler_begin_task(const char * task_name, bool threading, bool on_queue = false);

/// Closes the task opened at `depth` on the calling thread, and any task still open above it.
///
/// @param[in] depth  Value returned by profiler_begin_task()
DAAL_EXPORT void profiler_end_task(int depth);

/// One task of the merged task tree, with the figures of every thread that ran it.
struct profiler_report_row
{
    std::string name;
    std::int64_t parent; // index of the parent row, -1 for a top-level task
    std::int64_t depth;
    bool parallel;                        // ran inside a parallel region
    std::uint64_t count;                  // number of runs
    std::uint64_t time_ns;                // wall time; for a parallel task, the busiest thread's time
    std::uint64_t self_ns;                // wall time not spent in child tasks
    std::uint64_t max_ns;                 // longest run
    std::uint64_t threads;                // number of threads that ran the task
    bool on_queue                = false; // timed on a SYCL queue
    std::uint64_t min_ns         = 0;     // shortest run
    std::uint64_t all_threads_ns = 0;     // wall time summed over the threads that ran the task
    std::uint64_t min_thread_ns  = 0;     // time of the thread that spent the least in the task
    // Recorded allocations of the task and its children, by profiler_memory_kind.
    std::uint64_t alloc_bytes[2] = {};
    std::uint64_t alloc_count[2] = {};
    std::uint64_t peak_bytes[2]  = {}; // live memory above the start of the task; sequential tasks only
    std::uint64_t held_bytes[2]  = {}; // allocated by the task and not freed when the report is built
    std::uint64_t freed_bytes[2] = {}; // recorded blocks the task and its children freed
    std::uint64_t freed_count[2] = {};
    // Recorded copies of the task and its children, by profiler_transfer_kind.
    std::uint64_t transfer_bytes[3] = {};
    std::uint64_t transfer_count[3] = {};
};

/// Returns the merged task tree recorded so far, parents before children. Open tasks are skipped.
/// Other threads may record tasks meanwhile.
DAAL_EXPORT std::vector<profiler_report_row> profiler_report();

/// Writes the analyzer report for everything recorded so far.
DAAL_EXPORT void profiler_print_report(std::ostream & out);

/// Drops everything recorded so far. No task may be open on any thread.
DAAL_EXPORT void profiler_reset();

/// The callbacks the threading layer calls around every chunk of a parallel region.
DAAL_EXPORT const daal::profiler_region_hooks & profiler_threading_hooks();

/// Writes the version lines when the profiler is on, arranges for the analyzer report at exit and,
/// at levels 1 and 5, installs the handler that writes the open tasks on a fatal signal.
DAAL_EXPORT void print_header();

class profiler_task
{
public:
    profiler_task() = default;
    explicit profiler_task(int depth) : depth_(depth) {}
    inline ~profiler_task();

    profiler_task(const profiler_task &)             = delete;
    profiler_task & operator=(const profiler_task &) = delete;

    profiler_task(profiler_task && other) noexcept : depth_(other.depth_) { other.depth_ = -1; }

    profiler_task & operator=(profiler_task && other) noexcept
    {
        if (this != &other)
        {
            depth_       = other.depth_;
            other.depth_ = -1;
        }
        return *this;
    }

private:
    int depth_ = -1;
};

class profiler
{
public:
    /// Starts a profiling task. Invoked by the DAAL_PROFILER_TASK macro.
    ///
    /// @param[in] task_name  The name of the task, or nullptr for a task that records nothing
    ///
    /// @return An object that ends the task when destroyed
    inline static profiler_task start_task(const char * task_name)
    {
        if (!task_name) return profiler_task();
        return profiler_task(profiler_begin_task(task_name, false));
    }

    /// Starts a task timed on a SYCL queue, which the caller waits for at both ends.
    ///
    /// @param[in] task_name  The name of the task, or nullptr for a task that records nothing
    inline static profiler_task start_queue_task(const char * task_name)
    {
        if (!task_name) return profiler_task();
        return profiler_task(profiler_begin_task(task_name, false, true));
    }

    /// Starts a task that is the body of a parallel region. Invoked by DAAL_PROFILER_THREADING_TASK.
    ///
    /// @param[in] task_name  The name of the task, or nullptr for a task that records nothing
    inline static profiler_task start_threading_task(const char * task_name)
    {
        if (!task_name) return profiler_task();
        return profiler_task(profiler_begin_task(task_name, true));
    }
};

inline profiler_task::~profiler_task()
{
    if (depth_ >= 0)
    {
#ifdef DAAL_PROFILER_EXCEPTIONS_ENABLED
        try
        {
#endif
            profiler_end_task(depth_);
#ifdef DAAL_PROFILER_EXCEPTIONS_ENABLED
        }
        catch (std::exception & e)
        {
            std::cerr << "DAAL KERNEL_PROFILER: unexpected error while ending a task: " << e.what() << std::endl;
        }
        catch (...)
        {
            std::cerr << "DAAL KERNEL_PROFILER: unexpected error while ending a task" << std::endl;
        }
#endif
    }
}

} // namespace internal
} // namespace daal

extern "C"
{
    /// Writes the analyzer report for everything recorded so far, for callers without C++ linkage
    /// such as Python through ctypes.
    ///
    /// @param[in] path   File to append the report to, or nullptr for stderr
    /// @param[in] clear  If not 0, everything recorded so far is dropped afterwards; no task may be
    ///                   open on any thread then
    /// @return 0, or -1 when the file cannot be written, in which case nothing is dropped
    DAAL_EXPORT int _onedal_profiler_report(const char * path, int clear);
}
