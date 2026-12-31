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

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#ifdef __linux__
#include <fcntl.h>
#include <signal.h>
#include <spawn.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

#include "oneapi/dal/test/engine/common.hpp"
#include "oneapi/dal/detail/memory.hpp"
#include "oneapi/dal/detail/profiler.hpp"
#include "src/threading/threading.h"

namespace oneapi::dal::test {

namespace prof = daal::internal;
namespace te = dal::test::engine;

using rows_t = std::vector<prof::profiler_report_row>;

// The threading layer reports its chunks once the hooks are attached, which the profiler does on
// its first task when ONEDAL_VERBOSE is set. The tests attach them regardless of the environment.
static void start_recording() {
    static const bool attached = [] {
        _daal_threader_set_profiler_hooks(&prof::profiler_threading_hooks());
        return true;
    }();
    (void)attached;
    prof::profiler_reset();
}

/// Index of the row named `name` under the row `parent`, or -1.
static std::int64_t find_row(const rows_t& rows, const std::string& name, std::int64_t parent) {
    for (std::size_t i = 0; i < rows.size(); ++i) {
        if (rows[i].name == name && rows[i].parent == parent) {
            return static_cast<std::int64_t>(i);
        }
    }
    return -1;
}

/// The start of a report row.
static std::string row_start(const std::string& name) {
    return "|-- " + name + " time: ";
}

/// With one thread the threading layer runs its loops inline and no task is parallel.
static bool single_threaded() {
    return daal::threader_get_threads_number() < 2;
}

static void busy_wait(std::chrono::microseconds length) {
    const auto end = std::chrono::steady_clock::now() + length;
    while (std::chrono::steady_clock::now() < end) {
    }
}

TEST("profiler merges repeated siblings and splits self time from child time") {
    start_recording();
    {
        auto outer = prof::profiler::start_task("outer");
        busy_wait(std::chrono::microseconds(300));
        for (int i = 0; i < 3; ++i) {
            auto inner = prof::profiler::start_task("inner");
            busy_wait(std::chrono::microseconds(100));
        }
    }
    const rows_t rows = prof::profiler_report();
    REQUIRE(rows.size() == 2);
    const auto outer = find_row(rows, "outer", -1);
    const auto inner = find_row(rows, "inner", outer);
    REQUIRE(outer >= 0);
    REQUIRE(inner >= 0);
    REQUIRE(rows[outer].count == 1);
    REQUIRE(rows[inner].count == 3);
    REQUIRE(rows[inner].depth == 1);
    REQUIRE_FALSE(rows[outer].parallel);
    REQUIRE(rows[inner].time_ns >= 300'000);
    REQUIRE(rows[inner].max_ns >= 100'000);
    REQUIRE(rows[inner].max_ns <= rows[inner].time_ns);
    REQUIRE(rows[inner].min_ns >= 100'000);
    REQUIRE(rows[inner].min_ns <= rows[inner].max_ns);
    REQUIRE(rows[inner].all_threads_ns == rows[inner].time_ns);
    REQUIRE(rows[outer].time_ns >= rows[inner].time_ns + 300'000);
    REQUIRE(rows[outer].self_ns + rows[inner].time_ns == rows[outer].time_ns);
    REQUIRE(rows[inner].self_ns == rows[inner].time_ns);
    // A row with several runs prints its fastest and slowest one; a single run has neither.
    std::ostringstream out;
    prof::profiler_print_report(out);
    const std::string text = out.str();
    REQUIRE(text.find("3 times in a sequential region, per run min ") != std::string::npos);
    REQUIRE(text.find("1 times in a sequential region\n") != std::string::npos);
}

TEST("profiler attaches the tasks of a parallel loop to the task that started it") {
    SKIP_IF(single_threaded());
    start_recording();
    constexpr std::int64_t n = 64;
    std::atomic<int> runs{ 0 };
    {
        auto outer = prof::profiler::start_task("outer");
        daal::threader_for(n, 1, [&](std::int64_t) {
            auto body = prof::profiler::start_task("body");
            busy_wait(std::chrono::microseconds(50));
            runs.fetch_add(1);
        });
    }
    REQUIRE(runs.load() == n);
    const rows_t rows = prof::profiler_report();
    REQUIRE(rows.size() == 2);
    const auto outer = find_row(rows, "outer", -1);
    const auto body = find_row(rows, "body", outer);
    REQUIRE(outer >= 0);
    REQUIRE(body >= 0);
    REQUIRE(rows[body].parallel);
    REQUIRE_FALSE(rows[outer].parallel);
    REQUIRE(rows[body].count == n);
    REQUIRE(rows[body].threads >= 1);
    REQUIRE(rows[body].threads <= static_cast<std::uint64_t>(daal::threader_get_threads_number()));
    // The busiest thread's time, so the row fits in the task that started the loop.
    REQUIRE(rows[body].time_ns <= rows[outer].time_ns);
    REQUIRE(rows[body].time_ns >= 50'000);
}

TEST("profiler keeps a nested parallel loop inside the task that started it") {
    SKIP_IF(single_threaded());
    start_recording();
    {
        auto outer = prof::profiler::start_task("outer");
        daal::threader_for(8, 1, [&](std::int64_t) {
            auto first = prof::profiler::start_task("first");
            daal::threader_for(8, 1, [&](std::int64_t) {
                auto second = prof::profiler::start_task("second");
                busy_wait(std::chrono::microseconds(20));
            });
        });
    }
    const rows_t rows = prof::profiler_report();
    REQUIRE(rows.size() == 3);
    const auto outer = find_row(rows, "outer", -1);
    const auto first = find_row(rows, "first", outer);
    const auto second = find_row(rows, "second", first);
    REQUIRE(outer >= 0);
    REQUIRE(first >= 0);
    REQUIRE(second >= 0);
    REQUIRE(rows[first].parallel);
    REQUIRE(rows[second].parallel);
    REQUIRE(rows[first].count == 8);
    REQUIRE(rows[second].count == 64);
    REQUIRE(rows[second].time_ns <= rows[first].time_ns);
    REQUIRE(rows[first].time_ns <= rows[outer].time_ns);
}

TEST("profiler takes a chunk run while the thread waited in another task out of that task") {
    SKIP_IF(single_threaded());
    start_recording();
    const auto& hooks = prof::profiler_threading_hooks();
    const void* region = nullptr;
    {
        auto started = prof::profiler::start_task("started");
        busy_wait(std::chrono::microseconds(500));
        region = hooks.capture();
    }
    {
        auto waiting = prof::profiler::start_task("waiting");
        // A chunk of the region started from `started`, as the threading layer hands it to a
        // thread that waits inside `waiting`.
        hooks.enter(region);
        {
            auto chunk = prof::profiler::start_task("chunk");
            busy_wait(std::chrono::microseconds(400));
        }
        hooks.leave();
        busy_wait(std::chrono::microseconds(100));
    }
    const rows_t rows = prof::profiler_report();
    REQUIRE(rows.size() == 3);
    const auto started = find_row(rows, "started", -1);
    const auto waiting = find_row(rows, "waiting", -1);
    REQUIRE(started >= 0);
    REQUIRE(waiting >= 0);
    const auto chunk = find_row(rows, "chunk", started);
    REQUIRE(chunk >= 0);
    REQUIRE(rows[chunk].parallel);
    REQUIRE(rows[chunk].time_ns >= 400'000);
    REQUIRE(rows[waiting].time_ns >= 100'000);
    REQUIRE(rows[waiting].time_ns < 400'000);
}

TEST("profiler keeps the tasks of independent calling threads apart") {
    start_recording();
    std::atomic<int> arrived{ 0 };
    auto call = [&](const char* outer_name, const char* inner_name) {
        auto outer = prof::profiler::start_task(outer_name);
        // Both outer tasks are open at the same time before either inner task starts.
        arrived.fetch_add(1);
        while (arrived.load() < 2) {
        }
        auto inner = prof::profiler::start_task(inner_name);
        busy_wait(std::chrono::microseconds(100));
    };
    std::thread a(call, "a_outer", "a_inner");
    std::thread b(call, "b_outer", "b_inner");
    a.join();
    b.join();
    const rows_t rows = prof::profiler_report();
    REQUIRE(rows.size() == 4);
    const auto a_outer = find_row(rows, "a_outer", -1);
    const auto b_outer = find_row(rows, "b_outer", -1);
    REQUIRE(a_outer >= 0);
    REQUIRE(b_outer >= 0);
    REQUIRE(find_row(rows, "a_inner", a_outer) >= 0);
    REQUIRE(find_row(rows, "b_inner", b_outer) >= 0);
    for (const auto& row : rows) {
        REQUIRE_FALSE(row.parallel);
        REQUIRE(row.count == 1);
    }
}

TEST("profiler closes tasks left open above the one being closed") {
    start_recording();
    {
        auto outer = prof::profiler::start_task("outer");
        auto inner = prof::profiler::start_task("inner");
        {
            // Ends `outer` while `inner` is still open, as moving a task out of its scope can.
            auto moved = std::move(outer);
        }
        auto after = prof::profiler::start_task("after");
    }
    const rows_t rows = prof::profiler_report();
    REQUIRE(rows.size() == 3);
    const auto outer = find_row(rows, "outer", -1);
    REQUIRE(outer >= 0);
    REQUIRE(find_row(rows, "inner", outer) >= 0);
    REQUIRE(find_row(rows, "after", -1) >= 0);
    for (const auto& row : rows) {
        REQUIRE(row.count == 1);
    }
}

TEST("profiler logs a call site once") {
    SKIP_IF(prof::is_full_trace_enabled());
    REQUIRE(prof::profiler_claim_log_site("profiler.cpp:once"));
    REQUIRE_FALSE(prof::profiler_claim_log_site("profiler.cpp:once"));
    REQUIRE(prof::profiler_claim_log_site("profiler.cpp:twice"));
}

TEST("profiler report can be requested through the C entry point and cleared") {
    start_recording();
    {
        auto task = prof::profiler::start_task("requested");
        busy_wait(std::chrono::microseconds(10));
    }
    const std::string path = "profiler_report_test.txt";
    std::remove(path.c_str());
    _onedal_profiler_report(path.c_str(), 1);
    std::ifstream file(path);
    REQUIRE(file.is_open());
    const std::string text((std::istreambuf_iterator<char>(file)),
                           std::istreambuf_iterator<char>());
    file.close();
    std::remove(path.c_str());
    REQUIRE(text.find("Algorithm tree analyzer") != std::string::npos);
    REQUIRE(text.find(row_start("requested")) != std::string::npos);
    REQUIRE(text.find("1 times in a sequential region") != std::string::npos);
    REQUIRE(prof::profiler_report().empty());
}

TEST("profiler keeps the recording when the report file cannot be written") {
    start_recording();
    {
        auto task = prof::profiler::start_task("kept");
    }
    REQUIRE(_onedal_profiler_report("profiler_no_such_dir/report.txt", 1) == -1);
    const rows_t rows = prof::profiler_report();
    REQUIRE(find_row(rows, "kept", -1) >= 0);
}

TEST("profiler report can be built while another thread adds tasks") {
    start_recording();
    // Distinct names make the worker add a node on every task, which grows its node list.
    constexpr int task_count = 4000;
    static std::vector<std::string> names = [] {
        std::vector<std::string> result(task_count);
        for (int i = 0; i < task_count; ++i) {
            result[i] = "concurrent_" + std::to_string(i);
        }
        return result;
    }();
    std::atomic<bool> started{ false };
    std::atomic<bool> done{ false };
    std::thread worker([&] {
        while (!started.load()) {
        }
        for (int i = 0; i < task_count; ++i) {
            auto task = prof::profiler::start_task(names[i].c_str());
        }
        done.store(true);
    });
    std::size_t max_rows = 0;
    started.store(true);
    while (!done.load()) {
        max_rows = std::max(max_rows, prof::profiler_report().size());
    }
    worker.join();
    REQUIRE(max_rows <= static_cast<std::size_t>(task_count));
    REQUIRE(prof::profiler_report().size() == static_cast<std::size_t>(task_count));
}

TEST("profiler prints parallel rows with their thread count") {
    SKIP_IF(single_threaded());
    start_recording();
    {
        auto outer = prof::profiler::start_task("outer");
        daal::threader_for(16, 1, [&](std::int64_t) {
            auto body = prof::profiler::start_task("body");
            busy_wait(std::chrono::microseconds(20));
        });
    }
    std::ostringstream out;
    prof::profiler_print_report(out);
    const std::string text = out.str();
    REQUIRE(text.find(row_start("outer")) != std::string::npos);
    REQUIRE(text.find("|  " + row_start("body")) != std::string::npos);
    REQUIRE(text.find("16 times in a parallel region on ") != std::string::npos);
    REQUIRE(text.find(" over all threads") != std::string::npos);
    REQUIRE(text.find("DAAL KERNEL_PROFILER: kernels total time ") != std::string::npos);
    // A parallel row is its busiest thread; the sum over the threads is all 16 bodies.
    const rows_t rows = prof::profiler_report();
    const auto body = find_row(rows, "body", find_row(rows, "outer", -1));
    REQUIRE(body >= 0);
    REQUIRE(rows[body].all_threads_ns >= rows[body].time_ns);
    REQUIRE(rows[body].all_threads_ns >= 16 * 20'000);
    REQUIRE(rows[body].min_thread_ns <= rows[body].time_ns);
    REQUIRE(rows[body].min_thread_ns > 0);
    // Level 5 also prints the least busy thread's time.
    const bool per_thread = prof::is_full_trace_enabled() && rows[body].threads > 1;
    REQUIRE((text.find(", per thread min ") != std::string::npos) == per_thread);
}

#ifdef ONEDAL_DATA_PARALLEL
TEST("profiler task given a queue covers the device work submitted inside it") {
    start_recording();
    auto& queue = te::test_queue_provider::get_instance().get_global_queue();
    sycl::event event;
    {
        auto task = detail::queue_sync_guard::make(queue, "device_task", true);
        event = queue.submit([&](sycl::handler& cgh) {
            cgh.parallel_for(sycl::range<1>(1 << 16), [=](sycl::id<1> idx) {
                volatile float sink = static_cast<float>(idx[0]);
                for (int i = 0; i < 64; ++i) {
                    sink = sink * 1.0001f + 1.0f;
                }
            });
        });
    }
    REQUIRE(event.get_info<sycl::info::event::command_execution_status>() ==
            sycl::info::event_command_status::complete);
    const rows_t rows = prof::profiler_report();
    REQUIRE(rows.size() == 1);
    REQUIRE(rows[0].name == "device_task");
    REQUIRE(rows[0].count == 1);
    REQUIRE(rows[0].time_ns > 0);
    REQUIRE(rows[0].on_queue);
}
#endif

TEST("profiler labels a task timed on a SYCL queue apart from host tasks") {
    start_recording();
    {
        auto host = prof::profiler::start_task("host_task");
        auto queued = prof::profiler::start_queue_task("queue_task");
    }
    const rows_t rows = prof::profiler_report();
    const auto host = find_row(rows, "host_task", -1);
    const auto queued = find_row(rows, "queue_task", host);
    REQUIRE(host >= 0);
    REQUIRE(queued >= 0);
    REQUIRE_FALSE(rows[host].on_queue);
    REQUIRE(rows[queued].on_queue);
    REQUIRE_FALSE(rows[queued].parallel);
    std::ostringstream out;
    prof::profiler_print_report(out);
    const std::string text = out.str();
    REQUIRE(text.find(row_start("host_task")) != std::string::npos);
    REQUIRE(text.find("1 times in a sequential region") != std::string::npos);
    REQUIRE(text.find("1 times on a SYCL queue") != std::string::npos);
}

constexpr int host_memory = static_cast<int>(prof::profiler_memory_kind::host);
constexpr int device_memory = static_cast<int>(prof::profiler_memory_kind::device);

TEST("profiler charges recorded blocks to the open task and keeps the peak of a sequential task") {
    start_recording();
    // Only the addresses are recorded, so any distinct objects stand for the blocks.
    char first = 0, second = 0, third = 0;
    {
        auto outer = prof::profiler::start_task("outer");
        prof::profiler_record_alloc(&first, 1000, prof::profiler_memory_kind::host);
        {
            auto inner = prof::profiler::start_task("inner");
            prof::profiler_record_alloc(&second, 4000, prof::profiler_memory_kind::host);
            prof::profiler_record_free(&second);
            prof::profiler_record_alloc(&third, 500, prof::profiler_memory_kind::device);
        }
        prof::profiler_record_free(&first);
    }
    const rows_t rows = prof::profiler_report();
    const auto outer = find_row(rows, "outer", -1);
    const auto inner = find_row(rows, "inner", outer);
    REQUIRE(outer >= 0);
    REQUIRE(inner >= 0);
    // A row covers its children.
    REQUIRE(rows[outer].alloc_bytes[host_memory] == 5000);
    REQUIRE(rows[outer].alloc_count[host_memory] == 2);
    REQUIRE(rows[outer].alloc_bytes[device_memory] == 500);
    REQUIRE(rows[inner].alloc_bytes[host_memory] == 4000);
    REQUIRE(rows[inner].alloc_count[host_memory] == 1);
    // `first` and `second` were live together; `inner` started after `first`.
    REQUIRE(rows[outer].peak_bytes[host_memory] == 5000);
    REQUIRE(rows[inner].peak_bytes[host_memory] == 4000);
    REQUIRE(rows[inner].peak_bytes[device_memory] == 500);
    // A free is charged to the task that frees, which covers its children too.
    REQUIRE(rows[inner].freed_bytes[host_memory] == 4000);
    REQUIRE(rows[inner].freed_count[host_memory] == 1);
    REQUIRE(rows[outer].freed_bytes[host_memory] == 5000);
    REQUIRE(rows[outer].freed_count[host_memory] == 2);
    REQUIRE(rows[outer].freed_bytes[device_memory] == 0);
    // `third` is still allocated, by `inner`.
    REQUIRE(rows[inner].held_bytes[device_memory] == 500);
    REQUIRE(rows[outer].held_bytes[device_memory] == 500);
    REQUIRE(rows[outer].held_bytes[host_memory] == 0);
    prof::profiler_record_free(&third);
    REQUIRE(prof::profiler_report()[static_cast<std::size_t>(inner)].held_bytes[device_memory] ==
            0);
}

TEST(
    "profiler charges a block allocated in a chunk with no task open to the task that started the region") {
    start_recording();
    constexpr std::int64_t n = 64;
    std::vector<char> blocks(n);
    {
        auto outer = prof::profiler::start_task("outer");
        daal::threader_for(n, 1, [&](std::int64_t i) {
            prof::profiler_record_alloc(&blocks[i], 100, prof::profiler_memory_kind::host);
        });
        daal::threader_for(n, 1, [&](std::int64_t i) {
            prof::profiler_record_free(&blocks[i]);
        });
    }
    const rows_t rows = prof::profiler_report();
    REQUIRE(rows.size() == 1);
    REQUIRE(rows[0].alloc_bytes[host_memory] == 100 * n);
    REQUIRE(rows[0].alloc_count[host_memory] == n);
    REQUIRE(rows[0].peak_bytes[host_memory] <= 100 * n);
    REQUIRE(rows[0].held_bytes[host_memory] == 0);
}

TEST(
    "profiler counts the blocks of a parallel region in the peak and returns to the level before it") {
    start_recording();
    constexpr std::int64_t n = 64;
    constexpr std::size_t large = 1 << 20;
    std::vector<char> blocks(n);
    char after = 0;
    {
        auto outer = prof::profiler::start_task("outer");
        daal::threader_for(n, 1, [&](std::int64_t i) {
            prof::profiler_record_alloc(&blocks[i], large, prof::profiler_memory_kind::host);
        });
        // Freed on other threads than the ones that allocated.
        daal::threader_for(n, 1, [&](std::int64_t i) {
            prof::profiler_record_free(&blocks[n - 1 - i]);
        });
    }
    {
        auto later = prof::profiler::start_task("later");
        prof::profiler_record_alloc(&after, 1000, prof::profiler_memory_kind::host);
        prof::profiler_record_free(&after);
    }
    const rows_t rows = prof::profiler_report();
    const auto outer = find_row(rows, "outer", -1);
    const auto later = find_row(rows, "later", -1);
    REQUIRE(outer >= 0);
    REQUIRE(later >= 0);
    REQUIRE(rows[outer].alloc_bytes[host_memory] == large * n);
    REQUIRE(rows[outer].peak_bytes[host_memory] == large * n);
    REQUIRE(rows[outer].held_bytes[host_memory] == 0);
    // Nothing of the region is left in the live count the next task starts from.
    REQUIRE(rows[later].peak_bytes[host_memory] == 1000);
}

TEST("profiler ignores a free of a block it never recorded") {
    start_recording();
    char block = 0, other = 0;
    {
        auto outer = prof::profiler::start_task("outer");
        prof::profiler_record_alloc(&block, 64, prof::profiler_memory_kind::host);
        prof::profiler_record_free(&other);
    }
    const rows_t rows = prof::profiler_report();
    REQUIRE(rows.size() == 1);
    REQUIRE(rows[0].held_bytes[host_memory] == 64);
    prof::profiler_record_free(&block);
}

TEST("profiler replaces a block whose address is recorded again without a free") {
    start_recording();
    char block = 0;
    {
        auto outer = prof::profiler::start_task("outer");
        prof::profiler_record_alloc(&block, 64, prof::profiler_memory_kind::host);
        prof::profiler_record_alloc(&block, 64, prof::profiler_memory_kind::host);
    }
    const rows_t rows = prof::profiler_report();
    REQUIRE(rows.size() == 1);
    REQUIRE(rows[0].peak_bytes[host_memory] == 64);
    REQUIRE(rows[0].held_bytes[host_memory] == 64);
    prof::profiler_record_free(&block);
}

TEST("profiler keeps every recorded block through frees in any order") {
    start_recording();
    // Enough addresses, 16 bytes apart, to crowd and grow the tables that hold the blocks.
    constexpr std::size_t n = 200000;
    std::vector<char> addresses(n * 16);
    const auto address = [&](std::size_t i) {
        return &addresses[i * 16];
    };
    // A permutation of the blocks: a step coprime to their number.
    const auto shuffled = [&](std::size_t i) {
        return (i * 7919) % n;
    };
    std::uint64_t held = 0;
    {
        auto outer = prof::profiler::start_task("outer");
        for (std::size_t i = 0; i < n; ++i) {
            prof::profiler_record_alloc(address(i), i + 1, prof::profiler_memory_kind::host);
            held += i + 1;
        }
    }
    REQUIRE(prof::profiler_report()[0].held_bytes[host_memory] == held);
    // Every block has its own size, so the bytes still held tell whether the right ones are gone.
    for (std::size_t i = 0; i < n / 2; ++i) {
        prof::profiler_record_free(address(shuffled(i)));
        held -= shuffled(i) + 1;
    }
    REQUIRE(prof::profiler_report()[0].held_bytes[host_memory] == held);
    for (std::size_t i = n / 2; i < n; ++i) {
        prof::profiler_record_free(address(shuffled(i)));
    }
    const rows_t rows = prof::profiler_report();
    REQUIRE(rows[0].held_bytes[host_memory] == 0);
    REQUIRE(rows[0].alloc_count[host_memory] == n);
}

constexpr int host_to_device = static_cast<int>(prof::profiler_transfer_kind::host_to_device);
constexpr int device_to_host = static_cast<int>(prof::profiler_transfer_kind::device_to_host);
constexpr int device_to_device = static_cast<int>(prof::profiler_transfer_kind::device_to_device);

TEST("profiler charges recorded copies to the open task by direction") {
    start_recording();
    constexpr std::int64_t n = 64;
    prof::profiler_record_transfer(7, prof::profiler_transfer_kind::host_to_device);
    {
        auto outer = prof::profiler::start_task("outer");
        prof::profiler_record_transfer(1000, prof::profiler_transfer_kind::host_to_device);
        {
            auto inner = prof::profiler::start_task("inner");
            prof::profiler_record_transfer(3000, prof::profiler_transfer_kind::host_to_device);
            prof::profiler_record_transfer(40, prof::profiler_transfer_kind::device_to_host);
        }
        // A chunk with no task open charges the task that started the region.
        daal::threader_for(n, 1, [&](std::int64_t) {
            prof::profiler_record_transfer(10, prof::profiler_transfer_kind::device_to_device);
        });
    }
    const rows_t rows = prof::profiler_report();
    const auto outer = find_row(rows, "outer", -1);
    const auto inner = find_row(rows, "inner", outer);
    REQUIRE(rows.size() == 2);
    REQUIRE(outer >= 0);
    REQUIRE(inner >= 0);
    // A row covers its children; the copy made outside any task is on no row.
    REQUIRE(rows[outer].transfer_bytes[host_to_device] == 4000);
    REQUIRE(rows[outer].transfer_count[host_to_device] == 2);
    REQUIRE(rows[outer].transfer_bytes[device_to_host] == 40);
    REQUIRE(rows[outer].transfer_count[device_to_host] == 1);
    REQUIRE(rows[outer].transfer_bytes[device_to_device] == 10 * n);
    REQUIRE(rows[outer].transfer_count[device_to_device] == n);
    REQUIRE(rows[inner].transfer_bytes[host_to_device] == 3000);
    REQUIRE(rows[inner].transfer_count[host_to_device] == 1);
    REQUIRE(rows[inner].transfer_count[device_to_host] == 1);
    REQUIRE(rows[inner].transfer_count[device_to_device] == 0);
    std::ostringstream out;
    prof::profiler_print_report(out);
    const std::string text = out.str();
    REQUIRE(text.find(", host to device 3.91KB in 2 copies, device to host 40B in 1 copy, "
                      "device to device 640B in 64 copies\n") != std::string::npos);
    REQUIRE(text.find(", host to device 2.93KB in 1 copy, device to host 40B in 1 copy\n") !=
            std::string::npos);
}

#ifdef ONEDAL_DATA_PARALLEL
TEST("profiler takes the direction of a copy from the USM types of its pointers") {
    start_recording();
    auto& queue = te::test_queue_provider::get_instance().get_global_queue();
    constexpr std::int64_t n = 256;
    constexpr std::size_t bytes = n * sizeof(float);
    std::vector<float> host(n, 1.0f), host_back(n);
    float* device = sycl::malloc_device<float>(n, queue);
    float* shared = sycl::malloc_shared<float>(n, queue);
    float* usm_host = sycl::malloc_host<float>(n, queue);
    REQUIRE(device);
    REQUIRE(shared);
    REQUIRE(usm_host);
    {
        auto task = prof::profiler::start_task("copies");
        detail::profiler_record_copy(queue, device, host.data(), bytes);
        detail::profiler_record_copy(queue, device, usm_host, bytes);
        detail::profiler_record_copy(queue, host_back.data(), device, bytes);
        // Into shared memory the data leaves the device; out of it the copy stays there.
        detail::profiler_record_copy(queue, shared, device, bytes);
        detail::profiler_record_copy(queue, device, shared, bytes);
        // Neither side is device memory.
        detail::profiler_record_copy(queue, host_back.data(), usm_host, bytes);
    }
    sycl::free(device, queue);
    sycl::free(shared, queue);
    sycl::free(usm_host, queue);
    const rows_t rows = prof::profiler_report();
    REQUIRE(rows.size() == 1);
    REQUIRE(rows[0].transfer_count[host_to_device] == 2);
    REQUIRE(rows[0].transfer_bytes[host_to_device] == 2 * bytes);
    REQUIRE(rows[0].transfer_count[device_to_host] == 2);
    REQUIRE(rows[0].transfer_bytes[device_to_host] == 2 * bytes);
    REQUIRE(rows[0].transfer_count[device_to_device] == 1);
    REQUIRE(rows[0].transfer_bytes[device_to_device] == bytes);
}

TEST("profiler records the copies of the memcpy helpers only when it is on") {
    start_recording();
    auto& queue = te::test_queue_provider::get_instance().get_global_queue();
    const detail::data_parallel_policy policy{ queue };
    constexpr std::int64_t n = 256;
    constexpr std::size_t bytes = n * sizeof(float);
    std::vector<float> host(n, 2.0f), host_back(n, 0.0f);
    float* device = sycl::malloc_device<float>(n, queue);
    float* other = sycl::malloc_device<float>(n, queue);
    REQUIRE(device);
    REQUIRE(other);
    {
        auto task = prof::profiler::start_task("copies");
        detail::memcpy_host2usm(policy, device, host.data(), bytes);
        detail::memcpy(policy, other, device, bytes);
        detail::memcpy_usm2host(policy, host_back.data(), other, bytes);
    }
    sycl::free(device, queue);
    sycl::free(other, queue);
    REQUIRE(host_back == host);
    const rows_t rows = prof::profiler_report();
    REQUIRE(rows.size() == 1);
    // ONEDAL_VERBOSE decides, as for the library; with it unset nothing is recorded.
    const std::uint64_t expected = prof::is_transfer_tracking_enabled() ? 1 : 0;
    for (int k : { host_to_device, device_to_host, device_to_device }) {
        REQUIRE(rows[0].transfer_count[k] == expected);
        REQUIRE(rows[0].transfer_bytes[k] == expected * bytes);
    }
}
#endif

static void run_child_tasks() {
    ONEDAL_PROFILER_TASK(child_top);
    ONEDAL_PROFILER_TASK(child_nested);
    DAAL_PROFILER_SERVICE_TASK(child_service);
    // As the library's allocators do, a block is recorded only when memory tracking is on.
    static char block = 0;
    if (prof::is_memory_tracking_enabled()) {
        prof::profiler_record_alloc(&block, 64, prof::profiler_memory_kind::host);
        prof::profiler_record_free(&block);
    }
}

// Run only by the test below, in a child process that has the profiler on.
TEST("profiler child process repeats one top-level task", "[.profiler_child]") {
    for (int run = 0; run < 1000; ++run) {
        run_child_tasks();
        prof::profiler_record_transfer(64, prof::profiler_transfer_kind::host_to_device);
    }
    // A new thread records into its own tree; its runs count toward the same limits.
    for (int started = 0; started < 32; ++started) {
        std::thread([] {
            for (int run = 0; run < 20; ++run) {
                run_child_tasks();
            }
        }).join();
    }
}

#ifdef __linux__
// Run only by the crash test below: dies of SIGSEGV with tasks open on two threads.
TEST("profiler child process crashes inside a task", "[.profiler_crash]") {
    const rlimit no_core{ 0, 0 };
    setrlimit(RLIMIT_CORE, &no_core);
    std::atomic<bool> worker_ready{ false };
    std::thread([&] {
        ONEDAL_PROFILER_TASK(crash_worker);
        worker_ready = true;
        for (;;) {
            std::this_thread::sleep_for(std::chrono::seconds(1));
        }
    }).detach();
    while (!worker_ready) {
        std::this_thread::yield();
    }
    ONEDAL_PROFILER_TASK(crash_outer);
    ONEDAL_PROFILER_TASK(crash_inner);
    // A real fault, as a raised signal is one a GPU driver's handler lets the process survive.
    volatile int* volatile nowhere = nullptr;
    *nowhere = 1;
}

struct child_result {
    std::string text; // what the child wrote to stderr
    int status = -1; // as waitpid() returns it
};

/// Runs the hidden tests matching `filter` of this binary in a child process with ONEDAL_VERBOSE
/// set to `level`, started without a shell.
static child_result run_child(const std::string& filter, int level) {
    std::vector<std::string> variables;
    for (char** variable = environ; *variable; ++variable) {
        if (std::string(*variable).rfind("ONEDAL_VERBOSE=", 0) != 0) {
            variables.emplace_back(*variable);
        }
    }
    variables.push_back("ONEDAL_VERBOSE=" + std::to_string(level));
    std::vector<char*> envp;
    for (std::string& variable : variables) {
        envp.push_back(variable.data());
    }
    envp.push_back(nullptr);
    std::string program = std::filesystem::read_symlink("/proc/self/exe").string();
    std::string test_filter = filter;
    char* const argv[] = { program.data(), test_filter.data(), nullptr };

    int ends[2];
    REQUIRE(pipe(ends) == 0);
    posix_spawn_file_actions_t actions;
    REQUIRE(posix_spawn_file_actions_init(&actions) == 0);
    posix_spawn_file_actions_addopen(&actions, STDOUT_FILENO, "/dev/null", O_WRONLY, 0);
    posix_spawn_file_actions_adddup2(&actions, ends[1], STDERR_FILENO);
    posix_spawn_file_actions_addclose(&actions, ends[0]);
    posix_spawn_file_actions_addclose(&actions, ends[1]);
    pid_t child = -1;
    const int spawned = posix_spawn(&child, program.c_str(), &actions, nullptr, argv, envp.data());
    posix_spawn_file_actions_destroy(&actions);
    REQUIRE(spawned == 0);
    close(ends[1]);
    child_result result;
    FILE* const stream = fdopen(ends[0], "r");
    REQUIRE(stream != nullptr);
    char buffer[4096];
    for (std::size_t got; (got = std::fread(buffer, 1, sizeof(buffer), stream)) > 0;) {
        result.text.append(buffer, got);
    }
    std::fclose(stream);
    REQUIRE(waitpid(child, &result.status, 0) == child);
    return result;
}

static std::size_t count(const std::string& text, const std::string& what) {
    std::size_t found = 0;
    for (auto at = text.find(what); at != std::string::npos; at = text.find(what, at + 1)) {
        ++found;
    }
    return found;
}
#endif

// The mode is read once when the library loads, so the levels are tried in child processes.
TEST("profiler output does not grow with the number of runs") {
#ifdef __linux__
    const auto child_stderr = [](int level) {
        const child_result result = run_child("[.profiler_child]", level);
        REQUIRE(WIFEXITED(result.status));
        REQUIRE(WEXITSTATUS(result.status) == 0);
        return result.text;
    };

    // Level 1 writes each call site once as it is reached, and no report.
    const std::string debug = child_stderr(1);
    REQUIRE(count(debug, "Profiler task_name: child_top") == 1);
    REQUIRE(count(debug, "Profiler task_name: child_nested") == 1);
    REQUIRE(count(debug, "child_service") == 0);
    REQUIRE(count(debug, "\nchild_top ") == 0);
    REQUIRE(count(debug, "copy host to device") == 0);
    REQUIRE(count(debug, "Algorithm tree analyzer") == 0);

    // Levels 2 to 4 print only the report, each adding to the one before.
    const std::string time = child_stderr(2);
    REQUIRE(count(time, "Profiler task_name:") == 0);
    REQUIRE(count(time, "|-- child_top time: ") == 1);
    REQUIRE(count(time, "1640 times") == 2);
    REQUIRE(count(time, "child_service") == 0);
    REQUIRE(count(time, "DAAL KERNEL_PROFILER: kernels total time ") == 1);
    REQUIRE(count(time, " memory ") == 0);
    REQUIRE(count(time, " freed ") == 0);
    REQUIRE(count(time, "DAAL KERNEL_PROFILER: copies ") == 0);

    const std::string memory = child_stderr(3);
    REQUIRE(count(memory, "Profiler task_name:") == 0);
    REQUIRE(count(memory, "|-- child_top time: ") == 1);
    REQUIRE(count(memory, "child_service") == 0);
    REQUIRE(count(memory, "host memory 102.50KB in 1640 blocks") == 2);
    REQUIRE(count(memory, "host freed 102.50KB in 1640 blocks") == 2);
    REQUIRE(count(memory, "DAAL KERNEL_PROFILER: memory peak ") == 1);
    REQUIRE(count(memory, "copies host to device 62.50KB in 1000 copies") == 1);
    REQUIRE(count(memory, "copy host to device") == 0);

    const std::string service = child_stderr(4);
    REQUIRE(count(service, "Profiler task_name:") == 0);
    REQUIRE(count(service, "-- child_service time: ") == 1);
    REQUIRE(count(service, "host freed 102.50KB in 1640 blocks") == 3);
    REQUIRE(count(service, "DAAL KERNEL_PROFILER: copies ") == 1);

    // Level 5 writes the first 16 runs of every site, task and copy, and the report.
    const std::string all = child_stderr(5);
    REQUIRE(count(all, "Profiler task_name: child_nested") == 16);
    REQUIRE(count(all, "Profiler task_name: child_service") == 16);
    REQUIRE(count(all, "\nchild_nested ") == 16);
    REQUIRE(count(all, "copy host to device") == 16);
    REQUIRE(count(all, "-- child_service time: ") == 1);

    // Every level has to fit a pipe nobody reads, 64 KB on Linux, with room to spare.
    for (int level : { 1, 2, 3, 4, 5 }) {
        CAPTURE(level);
        REQUIRE(child_stderr(level).size() < 32 * 1024);
    }
#else
    SKIP("needs /proc/self/exe");
#endif
}

TEST("profiler writes the open tasks of every thread when the process crashes") {
#ifdef __linux__
    for (int level : { 1, 5 }) {
        CAPTURE(level);
        const child_result crashed = run_child("[.profiler_crash]", level);
        // The signal is handed on, so the process still dies of it.
        REQUIRE(WIFSIGNALED(crashed.status));
        REQUIRE(WTERMSIG(crashed.status) == SIGSEGV);
        REQUIRE(count(crashed.text, "DAAL KERNEL_PROFILER: SIGSEGV, oneDAL tasks open:\n") == 1);
        // One line per thread with a task open, the signalled thread first.
        std::vector<std::string> threads;
        const std::string prefix = "\nDAAL KERNEL_PROFILER: thread ";
        for (auto at = crashed.text.find(prefix); at != std::string::npos;
             at = crashed.text.find(prefix, at + 1)) {
            const auto begin = at + prefix.size();
            threads.push_back(crashed.text.substr(begin, crashed.text.find('\n', begin) - begin));
        }
        REQUIRE(threads.size() == 2);
        REQUIRE(threads[0].find(" (signalled): crash_outer > crash_inner") != std::string::npos);
        REQUIRE(threads[1].find(": crash_worker") != std::string::npos);
        REQUIRE(threads[1].find("signalled") == std::string::npos);
    }
    for (int level : { 2, 3, 4 }) {
        CAPTURE(level);
        const child_result crashed = run_child("[.profiler_crash]", level);
        REQUIRE(WIFSIGNALED(crashed.status));
        REQUIRE(count(crashed.text, "oneDAL tasks open") == 0);
    }
#else
    SKIP("needs /proc/self/exe and POSIX signals");
#endif
}

} // namespace oneapi::dal::test
