/* file: service_profiler.cpp */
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
//  Kernel profiler state, shared by every library of the process.
//
//  Each thread records into its own tree of call paths, without a lock. A task opened on a thread
//  goes under the task that thread is in; on a thread running a chunk of a parallel region it goes
//  under the task that started the region, which the threading layer reports through
//  profiler_region_hooks. The report merges the threads' trees by call path.
//
//  Allocations made through oneDAL's allocators are charged to the task open on the allocating
//  thread. Live memory is counted process-wide in one peak window, so while other threads run tasks
//  the peak of a sequential task is approximate: it includes what they allocate, and their tasks
//  starting or ending restart the window. A thread inside a parallel region adds its blocks to the
//  process count in batches, at most every live_publish_interval_ns unless it holds back
//  live_cap_bytes, so a peak reached there can be short by live_cap_bytes per thread.
//  Copies between host and device are charged to the task the same way, without a process-wide
//  counter.
//
//  Each thread also keeps the names of its open tasks where a signal handler can read them, so that
//  at levels 1 and 5 a crash writes what every thread was running.
//--
*/

#include "src/services/service_profiler.h"
#include "src/threading/threading.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iterator>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>

#ifndef _WIN32
    #include <pthread.h>
    #include <signal.h>
    #include <unistd.h>
#endif

namespace daal
{
namespace internal
{
namespace
{
constexpr int memory_kinds   = 2;
constexpr int transfer_kinds = 3;

const char * const transfer_names[transfer_kinds] = { "host to device", "device to host", "device to device" };

// Runs of one call path or call site that are written where more than the first is: counted over
// all threads, so a loop of calls cannot fill a stderr pipe nobody drains.
constexpr std::uint64_t reported_runs = 16;

// Live memory a thread inside a parallel region holds back from the process count. Without it every
// small block makes all threads write the same counters.
constexpr std::int64_t live_batch_bytes = 16 * 1024;

// A thread inside a parallel region adds what it holds back at most this often, unless it is
// live_cap_bytes: a loop that allocates and frees larger blocks does not write the counters every time.
constexpr std::uint64_t live_publish_interval_ns = 50 * 1000;
constexpr std::int64_t live_cap_bytes            = 256 * 1024;

inline std::uint64_t now_ns()
{
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count());
}

/// A call path in one thread's tree; its parent may belong to another thread. The fields the owning
/// thread alone writes are atomic too, because a report may read them while the task runs.
struct node
{
    const node * parent;
    const char * name;
    std::uint64_t seq; // creation order, which the report keeps
    std::atomic<std::uint64_t> count    = { 0 };
    std::atomic<std::uint64_t> total_ns = { 0 };
    std::atomic<std::uint64_t> max_ns   = { 0 };
    std::atomic<std::uint64_t> min_ns   = { ~std::uint64_t(0) };
    std::atomic<bool> threading         = { false }; // ran as the body of a parallel region
    std::atomic<bool> on_queue          = { false }; // timed on a SYCL queue
    bool traced                         = false;     // the tracer writes no more runs of this path
    // The tracer writes no more copies of this direction on this path; set by any thread, as below.
    std::atomic<bool> copy_traced[transfer_kinds] = {};
    // Written by any thread running a chunk under this task.
    std::atomic<std::uint64_t> alloc_bytes[memory_kinds]      = {};
    std::atomic<std::uint64_t> alloc_count[memory_kinds]      = {};
    std::atomic<std::uint64_t> peak_bytes[memory_kinds]       = {};
    std::atomic<std::uint64_t> freed_bytes[memory_kinds]      = {};
    std::atomic<std::uint64_t> freed_count[memory_kinds]      = {};
    std::atomic<std::uint64_t> transfer_bytes[transfer_kinds] = {};
    std::atomic<std::uint64_t> transfer_count[transfer_kinds] = {};
};

/// An open task or, with task == nullptr, a chunk of a parallel region whose tasks go under anchor.
struct frame
{
    const node * anchor;
    node * task;
    std::uint64_t start;
    std::uint64_t paused                     = 0; // time of chunks of other regions this thread ran while in the task
    std::size_t pause_from                   = 0; // for an interrupting chunk: the first frame its time is taken out of
    bool interrupts                          = false;
    bool parallel                            = false; // inside a parallel region, where no peak is kept
    std::int64_t live_at_start[memory_kinds] = {};
    std::int64_t outer_peak[memory_kinds]    = {}; // the enclosing sequential task's peak so far
};

struct node_key
{
    const node * parent;
    const char * name;
    bool operator==(const node_key & other) const { return parent == other.parent && name == other.name; }
};

struct node_key_hash
{
    std::size_t operator()(const node_key & key) const { return std::hash<const void *>()(key.parent) * 31u ^ std::hash<const void *>()(key.name); }
};

// Hashers of this file's own type: a container of standard types alone would be exported from
// the library as a weak symbol and become part of its ABI.
struct address_hash
{
    std::size_t operator()(const char * address) const { return std::hash<const void *>()(address); }
};

struct text_hash
{
    std::size_t operator()(const std::string & text) const { return std::hash<std::string>()(text); }
};

/// An entry of the open tasks a signal handler reads: a task, or a chunk of the region `name` started.
struct open_entry
{
    const char * name;
    bool chunk;
};

// Open tasks a crash report shows per thread; deeper ones are written as "...".
constexpr std::size_t open_entry_slots = 32;

struct thread_state
{
    std::vector<frame> stack;
    const bool keeps_open_entries = is_crash_report_enabled(); // read once: checked on every task
    std::unordered_map<node_key, node *, node_key_hash> index;
    std::mutex nodes_mutex; // guards `nodes` against a report that walks it while this thread adds a node
    std::vector<std::unique_ptr<node> > nodes;
    std::unordered_set<const char *, address_hash> logged_sites; // call sites this thread has asked to log
    // Allocations recorded on this thread and not yet added to the shared counters.
    node * charged                              = nullptr; // the task the charged blocks belong to
    std::uint64_t charged_bytes[memory_kinds]   = {};
    std::uint64_t charged_count[memory_kinds]   = {};
    std::uint64_t freed_bytes[memory_kinds]     = {};
    std::uint64_t freed_count[memory_kinds]     = {};
    std::int64_t unpublished_live[memory_kinds] = {};
    std::uint64_t last_publish_ns               = 0; // when a parallel region last added them
    // Every copy made on this thread, in a task or not. Written by this thread only.
    std::atomic<std::uint64_t> transfer_bytes[transfer_kinds] = {};
    std::atomic<std::uint64_t> transfer_count[transfer_kinds] = {};
    // A copy of the stack's names for the crash handler, which cannot read a vector being resized.
    open_entry open[open_entry_slots]   = {};
    std::atomic<std::size_t> open_depth = { 0 };
    std::uint64_t crash_id              = 0;       // the thread's number in a crash report
    thread_state * crash_next           = nullptr; // the thread registered before this one
#ifndef _WIN32
    pthread_t handle = pthread_self();
#endif
};

/// A recorded block that is not freed yet.
struct block
{
    std::size_t size;
    int kind;
    const node * owner; // the task it was charged to, or nullptr
};

std::uint64_t address_hash_bits(const void * ptr)
{
    // Allocators hand out the same page offsets from every per-thread arena, so the low address bits
    // alone would collide; the multiply spreads the whole address.
    return (reinterpret_cast<std::uintptr_t>(ptr) >> 4) * 0x9E3779B97F4A7C15ull;
}

/// The recorded blocks of one shard by address. Open addressing with linear probing, so that
/// recording a block allocates nothing and reads one cache line when the table is not crowded.
class block_table
{
public:
    /// Records `value` at `ptr`. Returns true and the block it replaces when one is recorded there.
    bool insert(const void * ptr, const block & value, block & replaced)
    {
        // Past three quarters full the probe sequences get long. If no larger table can be
        // allocated, the block is recorded while a free slot remains and dropped after that.
        if ((size_ + 1) * 4 > capacity_ * 3 && !grow() && size_ + 1 >= capacity_) return false;
        const std::size_t at = find(ptr);
        if (slots_[at].ptr)
        {
            replaced         = slots_[at].value;
            slots_[at].value = value;
            return true;
        }
        slots_[at] = { ptr, value };
        ++size_;
        return false;
    }

    /// Removes the block recorded at `ptr`. Returns false when there is none.
    bool erase(const void * ptr, block & removed)
    {
        if (!capacity_) return false;
        std::size_t hole = find(ptr);
        if (!slots_[hole].ptr) return false;
        removed                = slots_[hole].value;
        const std::size_t mask = capacity_ - 1;
        // Close the hole: move back each following block whose own slot is not between the hole and it.
        for (std::size_t next = (hole + 1) & mask; slots_[next].ptr; next = (next + 1) & mask)
        {
            const std::size_t home = slot_of(slots_[next].ptr);
            const bool stays       = hole <= next ? (hole < home && home <= next) : (hole < home || home <= next);
            if (stays) continue;
            slots_[hole] = slots_[next];
            hole         = next;
        }
        slots_[hole].ptr = nullptr;
        --size_;
        return true;
    }

    /// Calls `visit(block &)` for every recorded block.
    template <typename Visit>
    void for_each(const Visit & visit)
    {
        for (std::size_t i = 0; i < capacity_; ++i)
        {
            if (slots_[i].ptr) visit(slots_[i].value);
        }
    }

private:
    struct slot
    {
        const void * ptr; // nullptr in a free slot
        block value;
    };

    std::size_t slot_of(const void * ptr) const { return (address_hash_bits(ptr) >> 20) & (capacity_ - 1); }

    /// The slot that holds `ptr`, or the free slot where it goes.
    std::size_t find(const void * ptr) const
    {
        std::size_t at = slot_of(ptr);
        while (slots_[at].ptr && slots_[at].ptr != ptr) at = (at + 1) & (capacity_ - 1);
        return at;
    }

    bool grow()
    {
        const std::size_t capacity = capacity_ ? capacity_ * 2 : initial_capacity;
        std::unique_ptr<slot[]> slots(new (std::nothrow) slot[capacity]());
        if (!slots) return false;
        slots.swap(slots_);
        const std::size_t old_capacity = capacity_;
        capacity_                      = capacity;
        for (std::size_t i = 0; i < old_capacity; ++i)
        {
            if (slots[i].ptr) slots_[find(slots[i].ptr)] = slots[i];
        }
        return true;
    }

    static constexpr std::size_t initial_capacity = 16;

    std::unique_ptr<slot[]> slots_;
    std::size_t capacity_ = 0; // a power of two, or 0 before the first block
    std::size_t size_     = 0;
};

/// Lock of a shard, held for one table update. Taking it is one atomic exchange, which is most
/// of what a recorded block costs; a waiting thread yields, as the holder may have been preempted.
class spin_lock
{
public:
    void lock()
    {
        while (locked_.exchange(true, std::memory_order_acquire))
        {
            while (locked_.load(std::memory_order_relaxed)) std::this_thread::yield();
        }
    }
    void unlock() { locked_.store(false, std::memory_order_release); }

private:
    std::atomic<bool> locked_ = { false };
};

/// Aligned to a cache line of its own: threads locking neighbouring shards would otherwise share one.
struct alignas(64) block_shard
{
    spin_lock mutex;
    block_table blocks;
};

// Enough shards that threads recording blocks at the same time rarely wait for one lock; with
// fewer, the cost of a block grows with the number of threads.
constexpr int shard_bits           = 10;
constexpr std::size_t block_shards = std::size_t(1) << shard_bits;

struct global_state
{
    std::mutex threads_mutex;
    std::vector<thread_state *> threads; // never freed: a thread that exits keeps its tree in the report
    std::atomic<std::uint64_t> next_seq { 0 };
    block_shard shards[block_shards];
    std::atomic<std::int64_t> live[memory_kinds]         = {};
    std::atomic<std::int64_t> region_peak[memory_kinds]  = {}; // since the innermost sequential task started
    std::atomic<std::int64_t> process_peak[memory_kinds] = {};
};

block_shard & shard_for(global_state & global, const void * ptr)
{
    return global.shards[address_hash_bits(ptr) >> (64 - shard_bits)];
}

/// Adds to a counter that only the calling thread writes, without a read-modify-write.
void owner_add(std::atomic<std::uint64_t> & target, std::uint64_t value)
{
    target.store(target.load(std::memory_order_relaxed) + value, std::memory_order_relaxed);
}

void atomic_max(std::atomic<std::int64_t> & target, std::int64_t value)
{
    std::int64_t current = target.load(std::memory_order_relaxed);
    while (current < value && !target.compare_exchange_weak(current, value, std::memory_order_relaxed))
    {
    }
}

void report_at_exit();
void install_crash_handler();
const void * region_capture();
void region_enter(const void * region);
void region_leave();

const profiler_region_hooks region_hooks = { region_capture, region_enter, region_leave };

// Never destroyed: tasks can still close from static destructors that run after the report.
global_state & state()
{
    static global_state * instance = new global_state();
    return *instance;
}

/// Arranges for the analyzer report at exit and the crash handler, as the level asks.
void register_exit_report()
{
    static std::once_flag once;
    std::call_once(once, [] {
        if (is_analyzer_enabled()) std::atexit(report_at_exit);
        if (is_crash_report_enabled()) install_crash_handler();
    });
}

thread_local thread_state * current_thread_state = nullptr;

// The threads of global_state as a list a signal handler can walk, newest first.
std::atomic<thread_state *> last_thread { nullptr };

thread_state & this_thread()
{
    if (!current_thread_state)
    {
        register_exit_report();
        // Regions started from now on report their chunks. Not done at load time: on Windows that
        // would load the threading library from inside DllMain.
        static std::once_flag hooks_once;
        std::call_once(hooks_once, [] {
            if (is_profiler_enabled()) _daal_threader_set_profiler_hooks(&region_hooks);
        });
        thread_state * created = new thread_state();
        global_state & global  = state();
        std::lock_guard<std::mutex> lock(global.threads_mutex);
        global.threads.push_back(created);
        created->crash_id   = global.threads.size();
        created->crash_next = last_thread.load(std::memory_order_relaxed);
        last_thread.store(created, std::memory_order_release);
        current_thread_state = created;
    }
    return *current_thread_state;
}

std::mutex & log_mutex()
{
    static std::mutex * const m = new std::mutex();
    return *m;
}

std::string format_time(std::uint64_t time_ns)
{
    std::ostringstream out;
    const double time = static_cast<double>(time_ns);
    if (time_ns == 0)
        out << "0.00s";
    else if (time > 1e9)
        out << std::fixed << std::setprecision(2) << time / 1e9 << "s";
    else if (time > 1e6)
        out << std::fixed << std::setprecision(2) << time / 1e6 << "ms";
    else if (time > 1e3)
        out << std::fixed << std::setprecision(2) << time / 1e3 << "us";
    else
        out << time_ns << "ns";
    return out.str();
}

std::string format_bytes(std::uint64_t bytes)
{
    std::ostringstream out;
    const double value = static_cast<double>(bytes);
    if (bytes >= (1ull << 30))
        out << std::fixed << std::setprecision(2) << value / (1ull << 30) << "GB";
    else if (bytes >= (1ull << 20))
        out << std::fixed << std::setprecision(2) << value / (1ull << 20) << "MB";
    else if (bytes >= (1ull << 10))
        out << std::fixed << std::setprecision(2) << value / (1ull << 10) << "KB";
    else
        out << bytes << "B";
    return out.str();
}

/// The task an allocation on this thread is charged to now, or nullptr.
node * charge_target(const thread_state & ts)
{
    if (ts.stack.empty()) return nullptr;
    const frame & f = ts.stack.back();
    // A chunk with no task open charges the task that started the region, which another thread owns.
    return f.task ? f.task : const_cast<node *>(f.anchor);
}

bool in_parallel_region(const thread_state & ts)
{
    return !ts.stack.empty() && ts.stack.back().parallel;
}

/// Adds the blocks this thread charged to a task to that task's counters.
void publish_charges(thread_state & ts)
{
    if (!ts.charged) return;
    for (int k = 0; k < memory_kinds; ++k)
    {
        if (ts.charged_count[k])
        {
            ts.charged->alloc_bytes[k].fetch_add(ts.charged_bytes[k], std::memory_order_relaxed);
            ts.charged->alloc_count[k].fetch_add(ts.charged_count[k], std::memory_order_relaxed);
            ts.charged_bytes[k] = 0;
            ts.charged_count[k] = 0;
        }
        if (ts.freed_count[k])
        {
            ts.charged->freed_bytes[k].fetch_add(ts.freed_bytes[k], std::memory_order_relaxed);
            ts.charged->freed_count[k].fetch_add(ts.freed_count[k], std::memory_order_relaxed);
            ts.freed_bytes[k] = 0;
            ts.freed_count[k] = 0;
        }
    }
    ts.charged = nullptr;
}

/// Makes `owner` the task this thread's next allocations and frees are charged to.
void charge_to(thread_state & ts, node * owner)
{
    if (owner == ts.charged) return;
    publish_charges(ts);
    ts.charged = owner;
}

/// Copies the top of the stack to the entries the crash handler reads, at the levels that have one.
void push_open_entry(thread_state & ts)
{
    if (!ts.keeps_open_entries) return;
    const std::size_t depth = ts.stack.size();
    if (depth <= open_entry_slots)
    {
        const frame & f    = ts.stack.back();
        const node * shown = f.task ? f.task : f.anchor;
        ts.open[depth - 1] = { shown ? shown->name : nullptr, !f.task };
    }
    std::atomic_signal_fence(std::memory_order_release);
    ts.open_depth.store(depth, std::memory_order_relaxed);
}

void pop_open_entries(thread_state & ts)
{
    if (!ts.keeps_open_entries) return;
    ts.open_depth.store(ts.stack.size(), std::memory_order_relaxed);
}

/// Adds the live memory this thread held back to the process count and raises the peaks.
void publish_live(thread_state & ts)
{
    global_state & global = state();
    for (int k = 0; k < memory_kinds; ++k)
    {
        const std::int64_t change = ts.unpublished_live[k];
        if (!change) continue;
        ts.unpublished_live[k]  = 0;
        const std::int64_t live = global.live[k].fetch_add(change, std::memory_order_relaxed) + change;
        if (change > 0)
        {
            atomic_max(global.region_peak[k], live);
            atomic_max(global.process_peak[k], live);
        }
    }
}

/// Counts `change` bytes of live memory: at once in sequential code, where the peak of the open
/// task is exact, and in batches inside a parallel region.
void add_live(thread_state & ts, int k, std::int64_t change)
{
    ts.unpublished_live[k] += change;
    if (in_parallel_region(ts))
    {
        const std::int64_t held_back = ts.unpublished_live[k] < 0 ? -ts.unpublished_live[k] : ts.unpublished_live[k];
        if (held_back < live_batch_bytes) return;
        if (held_back < live_cap_bytes)
        {
            const std::uint64_t now = now_ns();
            if (now - ts.last_publish_ns < live_publish_interval_ns) return;
            ts.last_publish_ns = now;
        }
    }
    publish_live(ts);
}

node * find_node(thread_state & ts, const node * parent, const char * name)
{
    const node_key key { parent, name };
    auto found = ts.index.find(key);
    if (found != ts.index.end()) return found->second;
    node * created = new node { parent, name, state().next_seq.fetch_add(1, std::memory_order_relaxed) };
    {
        std::lock_guard<std::mutex> lock(ts.nodes_mutex);
        ts.nodes.emplace_back(created);
    }
    ts.index.emplace(key, created);
    return created;
}

/// A call path the tracer has written, and how many of its runs.
struct traced_path
{
    std::vector<const char *> names;
    std::uint64_t runs;
};

/// Whether the tracer is to write this run of the call path of `n`: one of its first `limit` runs
/// on any thread. A non-null `copy` asks about the copies of that direction on the path instead.
bool claim_trace(const node * n, std::uint64_t limit, const char * copy = nullptr)
{
    std::vector<const char *> path;
    if (copy) path.push_back(copy);
    for (const node * at = n; at; at = at->parent) path.push_back(at->name);
    // Never destroyed: a task may still close while the process runs its static destructors.
    static std::vector<traced_path> * const traced = new std::vector<traced_path>();
    std::lock_guard<std::mutex> lock(log_mutex());
    const auto found = std::find_if(traced->begin(), traced->end(), [&](const traced_path & other) { return other.names == path; });
    if (found == traced->end())
    {
        traced->push_back({ path, 1 });
        return true;
    }
    if (found->runs >= limit) return false;
    ++found->runs;
    return true;
}

/// Whether the tracer is to write a copy of direction `k` charged to `owner` (nullptr outside any
/// task): one of the first `reported_runs` on that call path.
bool claim_copy_trace(node * owner, int k)
{
    static std::atomic<bool> outside_any_task[transfer_kinds] = {};
    std::atomic<bool> & used_up                               = owner ? owner->copy_traced[k] : outside_any_task[k];
    if (used_up.load(std::memory_order_relaxed)) return false;
    const bool claimed = claim_trace(owner, reported_runs, transfer_names[k]);
    if (!claimed) used_up.store(true, std::memory_order_relaxed);
    return claimed;
}

/// Takes the peak of a sequential task from the window it opened, and restores the enclosing one.
void close_peak_window(thread_state & ts, const frame & f, node * n)
{
    publish_live(ts);
    global_state & global = state();
    for (int k = 0; k < memory_kinds; ++k)
    {
        const std::int64_t peak = global.region_peak[k].load(std::memory_order_relaxed) - f.live_at_start[k];
        if (peak > 0 && static_cast<std::uint64_t>(peak) > n->peak_bytes[k].load(std::memory_order_relaxed))
            n->peak_bytes[k].store(static_cast<std::uint64_t>(peak), std::memory_order_relaxed);
        if (!ts.stack.empty())
        {
            atomic_max(global.region_peak[k], f.outer_peak[k]);
            continue;
        }
        // No enclosing window to restore: the next task starts from live memory. Written only
        // when the task allocated, so concurrent tasks on other threads do not contend here.
        const std::int64_t live = global.live[k].load(std::memory_order_relaxed);
        if (global.region_peak[k].load(std::memory_order_relaxed) != live) global.region_peak[k].store(live, std::memory_order_relaxed);
    }
}

/// Writes the tracer line of a closed task, unless the runs of its call path are used up.
void trace_task(node * n, std::uint64_t spent)
{
    const bool write = claim_trace(n, reported_runs);
    // Once the path's runs are used up, this thread stops asking.
    n->traced = !write;
    if (!write) return;
    std::ostringstream out;
    out << n->name << ' ' << format_time(spent) << '\n';
    const std::string text = out.str();
    profiler_log(text.data(), text.size());
}

void close_task(thread_state & ts, const frame & f, std::uint64_t end)
{
    node * n                    = f.task;
    const std::uint64_t elapsed = end > f.start ? end - f.start : 0;
    const std::uint64_t spent   = elapsed > f.paused ? elapsed - f.paused : 0;
    owner_add(n->count, 1);
    owner_add(n->total_ns, spent);
    if (spent > n->max_ns.load(std::memory_order_relaxed)) n->max_ns.store(spent, std::memory_order_relaxed);
    if (spent < n->min_ns.load(std::memory_order_relaxed)) n->min_ns.store(spent, std::memory_order_relaxed);
    if (ts.charged == n) publish_charges(ts);
    if (!f.parallel) close_peak_window(ts, f, n);
    if (is_tracer_enabled() && !n->traced) trace_task(n, spent);
}

int begin_task(thread_state & ts, const char * name, bool threading, bool on_queue)
{
    const node * parent = ts.stack.empty() ? nullptr : ts.stack.back().anchor;
    const bool in_chunk = !ts.stack.empty() && !ts.stack.back().task;
    node * n            = find_node(ts, parent, name);
    if (threading || in_chunk) n->threading.store(true, std::memory_order_relaxed);
    if (on_queue) n->on_queue.store(true, std::memory_order_relaxed);
    frame f { n, n, 0 };
    f.parallel = threading || (!ts.stack.empty() && ts.stack.back().parallel);
    if (!f.parallel)
    {
        publish_live(ts);
        global_state & global = state();
        for (int k = 0; k < memory_kinds; ++k)
        {
            f.live_at_start[k] = global.live[k].load(std::memory_order_relaxed);
            // Reset the enclosing task's window; usually nothing was allocated since it started, so
            // the window equals live memory and the write, which other threads contend on, is skipped.
            f.outer_peak[k] = global.region_peak[k].load(std::memory_order_relaxed);
            if (f.outer_peak[k] != f.live_at_start[k])
                f.outer_peak[k] = global.region_peak[k].exchange(f.live_at_start[k], std::memory_order_relaxed);
        }
    }
    f.start = now_ns();
    ts.stack.push_back(f);
    push_open_entry(ts);
    return static_cast<int>(ts.stack.size()) - 1;
}

void end_task(thread_state & ts, int depth)
{
    if (depth < 0 || depth >= static_cast<int>(ts.stack.size())) return;
    const std::uint64_t end = now_ns();
    while (static_cast<int>(ts.stack.size()) > depth)
    {
        // A chunk of a parallel region is closed by region_leave(), not by the tasks under it.
        if (!ts.stack.back().task) break;
        const frame f = ts.stack.back();
        ts.stack.pop_back();
        close_task(ts, f, end);
    }
    pop_open_entries(ts);
}

const void * region_capture()
{
    thread_state & ts = this_thread();
    return ts.stack.empty() ? nullptr : ts.stack.back().anchor;
}

void region_enter(const void * region)
{
    thread_state & ts   = this_thread();
    const node * parent = static_cast<const node *>(region);
    frame chunk { parent, nullptr, 0 };
    chunk.parallel = true;
    // A thread waiting inside other work may run a chunk of an unrelated region; its time is taken out
    // of the tasks above the region's parent, or of every open task when the parent is not on this thread.
    if (!ts.stack.empty() && ts.stack.back().anchor != parent)
    {
        chunk.interrupts = true;
        chunk.start      = now_ns();
        for (std::size_t i = ts.stack.size(); i-- > 0;)
        {
            if (ts.stack[i].anchor == parent)
            {
                chunk.pause_from = i + 1;
                break;
            }
        }
    }
    ts.stack.push_back(chunk);
    push_open_entry(ts);
}

void region_leave()
{
    thread_state & ts = this_thread();
    // Most chunks neither leave a task open nor interrupt another task, and then need no clock.
    std::uint64_t end = 0;
    while (!ts.stack.empty())
    {
        const frame f = ts.stack.back();
        ts.stack.pop_back();
        if (f.task)
        {
            if (!end) end = now_ns();
            close_task(ts, f, end);
            continue;
        }
        if (f.interrupts)
        {
            if (!end) end = now_ns();
            const std::uint64_t elapsed = end > f.start ? end - f.start : 0;
            for (std::size_t i = f.pause_from; i < ts.stack.size(); ++i) ts.stack[i].paused += elapsed;
        }
        break;
    }
    pop_open_entries(ts);
    publish_charges(ts);
    publish_live(ts);
}

// Merged tree used by the report.
struct merged
{
    std::string name;
    std::vector<std::unique_ptr<merged> > children;
    std::vector<std::pair<const thread_state *, std::uint64_t> > time_by_thread;
    std::uint64_t seq            = ~std::uint64_t(0);
    std::uint64_t count          = 0;
    std::uint64_t max_ns         = 0;
    std::uint64_t min_ns         = ~std::uint64_t(0);
    std::uint64_t time_ns        = 0;
    std::uint64_t self_ns        = 0;
    std::uint64_t all_threads_ns = 0;
    std::uint64_t min_thread_ns  = 0;
    bool parallel                = false;
    bool on_queue                = false;
    // Of the task alone until finish() adds the children in, except the peak.
    std::uint64_t alloc_bytes[memory_kinds]      = {};
    std::uint64_t alloc_count[memory_kinds]      = {};
    std::uint64_t peak_bytes[memory_kinds]       = {};
    std::uint64_t held_bytes[memory_kinds]       = {};
    std::uint64_t freed_bytes[memory_kinds]      = {};
    std::uint64_t freed_count[memory_kinds]      = {};
    std::uint64_t transfer_bytes[transfer_kinds] = {};
    std::uint64_t transfer_count[transfer_kinds] = {};
};

struct node_ptr_hash
{
    std::size_t operator()(const node * n) const { return std::hash<const void *>()(n); }
};

merged * merged_child(merged & parent, const char * name)
{
    for (auto & child : parent.children)
    {
        if (child->name == name) return child.get();
    }
    parent.children.emplace_back(new merged());
    parent.children.back()->name = name;
    return parent.children.back().get();
}

merged * resolve(merged & root, std::unordered_map<const node *, merged *, node_ptr_hash> & memo, const node * n)
{
    auto found = memo.find(n);
    if (found != memo.end()) return found->second;
    merged * parent = n->parent ? resolve(root, memo, n->parent) : &root;
    merged * m      = merged_child(*parent, n->name);
    memo.emplace(n, m);
    return m;
}

void add_time(merged & m, const thread_state * ts, std::uint64_t time_ns)
{
    for (auto & entry : m.time_by_thread)
    {
        if (entry.first == ts)
        {
            entry.second += time_ns;
            return;
        }
    }
    m.time_by_thread.emplace_back(ts, time_ns);
}

/// Settles the times: a parallel task takes the busiest thread's time, a sequential one the sum.
/// A row is capped at the row it is in: under nested parallel loops one thread may run the inner
/// chunks of several outer tasks, so its inner total can exceed any one outer task.
void finish(merged & m, bool parent_parallel, std::uint64_t limit)
{
    m.parallel |= parent_parallel;
    m.time_ns        = 0;
    m.all_threads_ns = 0;
    m.min_thread_ns  = m.time_by_thread.empty() ? 0 : ~std::uint64_t(0);
    for (const auto & entry : m.time_by_thread)
    {
        m.time_ns = m.parallel ? std::max(m.time_ns, entry.second) : m.time_ns + entry.second;
        m.all_threads_ns += entry.second;
        m.min_thread_ns = std::min(m.min_thread_ns, entry.second);
    }
    m.time_ns = std::min(m.time_ns, limit);
    std::sort(m.children.begin(), m.children.end(), [](const auto & a, const auto & b) { return a->seq < b->seq; });
    std::uint64_t child_time = 0;
    for (auto & child : m.children)
    {
        finish(*child, m.parallel, m.time_ns);
        child_time += child->time_ns;
        for (int k = 0; k < memory_kinds; ++k)
        {
            m.alloc_bytes[k] += child->alloc_bytes[k];
            m.alloc_count[k] += child->alloc_count[k];
            m.held_bytes[k] += child->held_bytes[k];
            m.freed_bytes[k] += child->freed_bytes[k];
            m.freed_count[k] += child->freed_count[k];
        }
        for (int k = 0; k < transfer_kinds; ++k)
        {
            m.transfer_bytes[k] += child->transfer_bytes[k];
            m.transfer_count[k] += child->transfer_count[k];
        }
    }
    m.self_ns = m.time_ns > child_time ? m.time_ns - child_time : 0;
}

std::unique_ptr<merged> build_tree()
{
    std::unique_ptr<merged> root(new merged());
    std::unordered_map<const node *, merged *, node_ptr_hash> memo;
    global_state & global = state();
    std::lock_guard<std::mutex> lock(global.threads_mutex);
    for (thread_state * ts : global.threads)
    {
        std::lock_guard<std::mutex> nodes_lock(ts->nodes_mutex);
        for (const auto & n : ts->nodes)
        {
            merged * m = resolve(*root, memo, n.get());
            m->count += n->count.load(std::memory_order_relaxed);
            m->max_ns = std::max(m->max_ns, n->max_ns.load(std::memory_order_relaxed));
            m->min_ns = std::min(m->min_ns, n->min_ns.load(std::memory_order_relaxed));
            m->seq    = std::min(m->seq, n->seq);
            m->parallel |= n->threading.load(std::memory_order_relaxed);
            m->on_queue |= n->on_queue.load(std::memory_order_relaxed);
            add_time(*m, ts, n->total_ns.load(std::memory_order_relaxed));
            for (int k = 0; k < memory_kinds; ++k)
            {
                m->alloc_bytes[k] += n->alloc_bytes[k].load(std::memory_order_relaxed);
                m->alloc_count[k] += n->alloc_count[k].load(std::memory_order_relaxed);
                m->peak_bytes[k] = std::max(m->peak_bytes[k], n->peak_bytes[k].load(std::memory_order_relaxed));
                m->freed_bytes[k] += n->freed_bytes[k].load(std::memory_order_relaxed);
                m->freed_count[k] += n->freed_count[k].load(std::memory_order_relaxed);
            }
            for (int k = 0; k < transfer_kinds; ++k)
            {
                m->transfer_bytes[k] += n->transfer_bytes[k].load(std::memory_order_relaxed);
                m->transfer_count[k] += n->transfer_count[k].load(std::memory_order_relaxed);
            }
        }
    }
    for (block_shard & shard : global.shards)
    {
        std::lock_guard<spin_lock> shard_guard(shard.mutex);
        shard.blocks.for_each([&](const block & held) {
            if (held.owner) resolve(*root, memo, held.owner)->held_bytes[held.kind] += held.size;
        });
    }
    for (auto & child : root->children) finish(*child, false, ~std::uint64_t(0));
    return root;
}

bool has_runs(const merged & m)
{
    if (m.count) return true;
    for (const auto & child : m.children)
    {
        if (has_runs(*child)) return true;
    }
    return false;
}

void flatten(const merged & m, std::int64_t parent, std::int64_t depth, std::vector<profiler_report_row> & rows)
{
    for (const auto & child : m.children)
    {
        if (!has_runs(*child)) continue;
        const std::int64_t index = static_cast<std::int64_t>(rows.size());
        rows.push_back({ child->name, parent, depth, child->parallel, child->count, child->time_ns, child->self_ns, child->max_ns,
                         static_cast<std::uint64_t>(child->time_by_thread.size()) });
        profiler_report_row & row = rows.back();
        row.on_queue              = child->on_queue;
        row.min_ns                = child->count ? child->min_ns : 0;
        row.all_threads_ns        = child->all_threads_ns;
        row.min_thread_ns         = child->min_thread_ns;
        for (int k = 0; k < memory_kinds; ++k)
        {
            row.alloc_bytes[k] = child->alloc_bytes[k];
            row.alloc_count[k] = child->alloc_count[k];
            row.peak_bytes[k]  = child->peak_bytes[k];
            row.held_bytes[k]  = child->held_bytes[k];
            row.freed_bytes[k] = child->freed_bytes[k];
            row.freed_count[k] = child->freed_count[k];
        }
        for (int k = 0; k < transfer_kinds; ++k)
        {
            row.transfer_bytes[k] = child->transfer_bytes[k];
            row.transfer_count[k] = child->transfer_count[k];
        }
        flatten(*child, index, depth + 1, rows);
    }
}

bool is_word_char(char c)
{
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_';
}

/// Whether a scope of a qualified name says nothing about the kernel: a library namespace or a keyword.
bool is_noise_scope(const std::string & scope)
{
    static const char * const noise[] = { "oneapi",  "dal",        "daal",   "backend", "internal", "detail", "v1",   "v2",
                                          "interop", "algorithms", "method", "task",    "struct",   "class",  "enum", "parameters" };
    return std::any_of(std::begin(noise), std::end(noise), [&](const char * n) { return scope == n; });
}

std::string without_anonymous_namespaces(std::string text)
{
    for (const char * anonymous : { "(anonymous namespace)::", "{anonymous}::", "`anonymous namespace'::" })
    {
        for (auto at = text.find(anonymous); at != std::string::npos; at = text.find(anonymous))
        {
            text.erase(at, std::strlen(anonymous));
        }
    }
    return text;
}

/// Reads the word at `i` and the spaces after it, and moves `i` past them.
std::string read_word(const std::string & text, std::size_t & i)
{
    std::size_t end = i;
    while (end < text.size() && is_word_char(text[end])) ++end;
    std::string word = text.substr(i, end - i);
    i                = end;
    while (i < text.size() && text[i] == ' ') ++i;
    return word;
}

/// Reads the qualified name at `i` and moves `i` past it. Of its scopes that are not noise,
/// `scopes[1]` gets the last and `scopes[0]` the one before it.
void read_qualified_name(const std::string & text, std::size_t & i, std::string scopes[2])
{
    for (;;)
    {
        std::string scope = read_word(text, i);
        // MSVC spells `struct x` and `class x`.
        const bool keyword = scope == "struct" || scope == "class" || scope == "enum";
        if (!is_noise_scope(scope))
        {
            if (scopes[0].empty()) scopes[0] = scopes[1];
            scopes[1] = std::move(scope);
        }
        const bool qualified = text.compare(i, 2, "::") == 0;
        if (qualified) i += 2;
        if (!qualified && !(keyword && i < text.size() && is_word_char(text[i]))) return;
    }
}

/// Shortens a qualified type name: the outer type keeps its first and last scopes that are not
/// library namespaces, a template argument keeps only its last one.
std::string shorten_type_name(const char * type, std::size_t length)
{
    const std::string text = without_anonymous_namespaces(std::string(type, length));
    std::string out;
    int depth     = 0;
    std::size_t i = 0;
    while (i < text.size())
    {
        if (!is_word_char(text[i]))
        {
            depth += (text[i] == '<') - (text[i] == '>');
            if (text[i] != ' ') out += text[i];
            ++i;
            continue;
        }
        std::string scopes[2];
        read_qualified_name(text, i, scopes);
        if (depth == 0 && !scopes[0].empty())
        {
            out += scopes[0];
            out += '.';
        }
        out += scopes[1];
    }
    return out;
}

std::string format_blocks(std::uint64_t bytes, std::uint64_t count)
{
    return format_bytes(bytes) + " in " + std::to_string(count) + (count == 1 ? " block" : " blocks");
}

/// Writes the analyzer line of one task.
void print_row(std::ostream & out, const profiler_report_row & row, std::uint64_t total)
{
    for (std::int64_t level = 0; level < row.depth; ++level) out << "|  ";
    out << "|-- " << row.name << " time: " << format_time(row.time_ns) << ' ' << std::fixed << std::setprecision(2)
        << (total > 0 ? 100.0 * static_cast<double>(row.time_ns) / static_cast<double>(total) : 0.0) << "% " << row.count << " times ";
    if (row.parallel)
        out << "in a parallel region on " << row.threads << " threads";
    else if (row.on_queue)
        out << "on a SYCL queue";
    else
        out << "in a sequential region";
    // One thread's time says little about a loop's work, and a sum of runs hides an uneven one.
    if (row.parallel)
    {
        out << ", " << format_time(row.all_threads_ns) << " over all threads";
        if (is_full_trace_enabled() && row.threads > 1) out << ", per thread min " << format_time(row.min_thread_ns);
    }
    else if (row.count > 1)
        out << ", per run min " << format_time(row.min_ns) << " max " << format_time(row.max_ns);
    static const char * const kind_names[memory_kinds] = { "host", "device" };
    for (int k = 0; k < memory_kinds; ++k)
    {
        if (row.alloc_count[k])
        {
            out << ", " << kind_names[k] << " memory " << format_blocks(row.alloc_bytes[k], row.alloc_count[k]);
            if (!row.parallel) out << " peak " << format_bytes(row.peak_bytes[k]);
            if (row.held_bytes[k]) out << " held " << format_bytes(row.held_bytes[k]);
        }
        if (row.freed_count[k]) out << ", " << kind_names[k] << " freed " << format_blocks(row.freed_bytes[k], row.freed_count[k]);
    }
    for (int k = 0; k < transfer_kinds; ++k)
    {
        if (!row.transfer_count[k]) continue;
        out << ", " << transfer_names[k] << ' ' << format_bytes(row.transfer_bytes[k]) << " in " << row.transfer_count[k]
            << (row.transfer_count[k] == 1 ? " copy" : " copies");
    }
    out << '\n';
}

/// Writes the line with every copy made on any thread, in a task or not.
void print_copy_totals(std::ostream & out)
{
    std::uint64_t bytes[transfer_kinds] = {};
    std::uint64_t count[transfer_kinds] = {};
    {
        global_state & global = state();
        std::lock_guard<std::mutex> lock(global.threads_mutex);
        for (const thread_state * ts : global.threads)
        {
            for (int k = 0; k < transfer_kinds; ++k)
            {
                bytes[k] += ts->transfer_bytes[k].load(std::memory_order_relaxed);
                count[k] += ts->transfer_count[k].load(std::memory_order_relaxed);
            }
        }
    }
    // A run with no copies, every host-only one, gets no line of zeros.
    if (!(count[0] + count[1] + count[2])) return;
    out << "DAAL KERNEL_PROFILER: copies";
    for (int k = 0; k < transfer_kinds; ++k)
    {
        out << (k ? ", " : " ") << transfer_names[k] << ' ' << format_bytes(bytes[k]) << " in " << count[k] << (count[k] == 1 ? " copy" : " copies");
    }
    out << '\n';
}

void report_at_exit()
{
    std::ostringstream out;
    profiler_print_report(out);
    const std::string text = out.str();
    profiler_log(text.data(), text.size());
}

#ifndef _WIN32
// What follows runs in a signal handler: it writes with write() and reads only atomics and the
// fixed open-task entries, which the threads fill before they publish their depth.
struct crash_signal
{
    int number;
    const char * name;
};

const crash_signal crash_signals[] = {
    { SIGSEGV, "SIGSEGV" }, { SIGBUS, "SIGBUS" }, { SIGFPE, "SIGFPE" }, { SIGILL, "SIGILL" }, { SIGABRT, "SIGABRT" }
};
constexpr std::size_t crash_signal_count = sizeof(crash_signals) / sizeof(crash_signals[0]);
struct sigaction previous_actions[crash_signal_count];

void write_raw(const char * text)
{
    std::size_t left = std::strlen(text);
    while (left > 0)
    {
        const ssize_t written = ::write(STDERR_FILENO, text, left);
        if (written < 0 && errno == EINTR) continue;
        if (written <= 0) return;
        text += written;
        left -= static_cast<std::size_t>(written);
    }
}

void write_raw_number(std::uint64_t value)
{
    char digits[24];
    char * at = digits + sizeof(digits);
    *--at     = '\0';
    do
    {
        *--at = static_cast<char>('0' + value % 10);
        value /= 10;
    } while (value);
    write_raw(at);
}

/// Writes the tasks open on `ts`, outermost first. Returns false and writes nothing when there are none.
bool write_open_tasks(const thread_state & ts, bool signalled)
{
    const std::size_t depth = ts.open_depth.load(std::memory_order_relaxed);
    std::atomic_signal_fence(std::memory_order_acquire);
    if (!depth) return false;
    write_raw("DAAL KERNEL_PROFILER: thread ");
    write_raw_number(ts.crash_id);
    write_raw(signalled ? " (signalled):" : ":");
    const std::size_t shown = depth < open_entry_slots ? depth : open_entry_slots;
    for (std::size_t i = 0; i < shown; ++i)
    {
        const open_entry entry = ts.open[i];
        write_raw(i ? " > " : " ");
        if (entry.chunk) write_raw(entry.name ? "[parallel loop of " : "[parallel loop");
        if (entry.name) write_raw(entry.name);
        if (entry.chunk) write_raw("]");
    }
    if (depth > shown) write_raw(" > ...");
    write_raw("\n");
    return true;
}

void write_crash_report(const char * signal_name)
{
    static std::atomic<bool> reported { false };
    if (reported.exchange(true)) return;
    write_raw("DAAL KERNEL_PROFILER: ");
    write_raw(signal_name);
    write_raw(", oneDAL tasks open:\n");
    const pthread_t self      = pthread_self();
    bool any                  = false;
    thread_state * const last = last_thread.load(std::memory_order_acquire);
    for (int signalled = 1; signalled >= 0; --signalled)
    {
        for (const thread_state * ts = last; ts; ts = ts->crash_next)
        {
            if ((pthread_equal(ts->handle, self) != 0) == (signalled != 0)) any |= write_open_tasks(*ts, signalled);
        }
    }
    if (!any) write_raw("DAAL KERNEL_PROFILER: none\n");
}

void crash_handler(int number, siginfo_t * info, void * context);

/// Whether the handler of `number` is still this file's, which a handler that gives up replaces.
bool crash_handler_installed(int number)
{
    struct sigaction current;
    if (sigaction(number, nullptr, &current) != 0) return true;
    return (current.sa_flags & SA_SIGINFO) && current.sa_sigaction == crash_handler;
}

void crash_handler(int number, siginfo_t * info, void * context)
{
    std::size_t index = 0;
    while (index + 1 < crash_signal_count && crash_signals[index].number != number) ++index;
    const struct sigaction & previous = previous_actions[index];
    const bool previous_is_function =
        (previous.sa_flags & SA_SIGINFO) ? previous.sa_sigaction != nullptr : previous.sa_handler != SIG_DFL && previous.sa_handler != SIG_IGN;
    if (previous_is_function)
    {
        // The GPU driver handles its own page faults here, so the report waits until the earlier
        // handler gives up on the signal by restoring another handler.
        if (previous.sa_flags & SA_SIGINFO)
            previous.sa_sigaction(number, info, context);
        else
            previous.sa_handler(number);
        if (!crash_handler_installed(number)) write_crash_report(crash_signals[index].name);
        return;
    }
    if (previous.sa_handler == SIG_IGN) return;
    write_crash_report(crash_signals[index].name);
    sigaction(number, &previous, nullptr);
    raise(number);
}

void install_crash_handler()
{
    struct sigaction action;
    std::memset(&action, 0, sizeof(action));
    action.sa_sigaction = crash_handler;
    sigemptyset(&action.sa_mask);
    action.sa_flags = SA_SIGINFO | SA_ONSTACK;
    for (std::size_t i = 0; i < crash_signal_count; ++i) sigaction(crash_signals[i].number, &action, &previous_actions[i]);
}
#else
void install_crash_handler() {}
#endif

} // namespace

DAAL_EXPORT int profiler_read_verbose_mode()
{
    static const int mode = [] {
        const char * const text = std::getenv("ONEDAL_VERBOSE");
        if (!text) return PROFILER_MODE_OFF;
        char * end        = nullptr;
        errno             = 0;
        const long parsed = std::strtol(text, &end, 10);
        const bool valid  = errno == 0 && end != text && *end == '\0' && parsed >= 0 && parsed <= 5;
        return valid ? static_cast<int>(parsed) : PROFILER_MODE_OFF;
    }();
    return mode;
}

DAAL_EXPORT void print_header()
{
    if (!is_profiler_enabled()) return;
    register_exit_report();
    daal::services::LibraryVersionInfo ver;
    std::ostringstream out;
    out << "Major version:          " << ver.majorVersion << '\n';
    out << "Minor version:          " << ver.minorVersion << '\n';
    out << "Update version:         " << ver.updateVersion << '\n';
    out << "Product status:         " << ver.productStatus << '\n';
    out << "Build:                  " << ver.build << '\n';
    out << "Build revision:         " << ver.build_rev << '\n';
    out << "Name:                   " << ver.name << '\n';
    out << "Processor optimization: " << ver.processor << '\n';
    out << '\n';
    const std::string text = out.str();
    profiler_log(text.data(), text.size());
}

DAAL_EXPORT const char * profiler_kernel_task_name(const char * type, std::size_t length, const char * suffix)
{
    std::string key(type, length);
    key += suffix;
    using name_map                = std::unordered_map<std::string, const char *, text_hash>;
    static name_map * const names = new name_map();
    std::lock_guard<std::mutex> lock(log_mutex());
    const auto found = names->find(key);
    if (found != names->end()) return found->second;
    const std::string text = shorten_type_name(type, length) + suffix;
    char * const name      = new char[text.size() + 1];
    std::memcpy(name, text.c_str(), text.size() + 1);
    names->emplace(std::move(key), name);
    return name;
}

DAAL_EXPORT bool profiler_claim_log_site(const char * site)
{
    thread_state & ts = this_thread();
    // A site whose runs are used up takes no lock on this thread again; the key is the literal's address.
    if (ts.logged_sites.count(site)) return false;
    const std::uint64_t limit = is_full_trace_enabled() ? reported_runs : 1;
    struct logged_site
    {
        std::string site;
        std::uint64_t runs;
    };
    static std::vector<logged_site> * const logged = new std::vector<logged_site>();
    bool claimed                                   = true;
    {
        std::lock_guard<std::mutex> lock(log_mutex());
        const auto found = std::find_if(logged->begin(), logged->end(), [&](const logged_site & other) { return other.site == site; });
        if (found == logged->end())
            logged->push_back({ site, 1 });
        else if ((claimed = found->runs < limit))
            ++found->runs;
    }
    if (!claimed || limit == 1) ts.logged_sites.insert(site);
    return claimed;
}

DAAL_EXPORT void profiler_log(const char * text, std::size_t length)
{
    std::lock_guard<std::mutex> lock(log_mutex());
    std::fwrite(text, 1, length, stderr);
    std::fflush(stderr);
}

DAAL_EXPORT int profiler_begin_task(const char * task_name, bool threading, bool on_queue)
{
    return begin_task(this_thread(), task_name, threading, on_queue);
}

DAAL_EXPORT void profiler_end_task(int depth)
{
    end_task(this_thread(), depth);
}

DAAL_EXPORT void profiler_record_alloc(const void * ptr, std::size_t size, profiler_memory_kind kind)
{
    if (!ptr) return;
    const int k           = static_cast<int>(kind);
    thread_state & ts     = this_thread();
    node * owner          = charge_target(ts);
    global_state & global = state();
    {
        block stale         = { 0, 0, nullptr };
        block_shard & shard = shard_for(global, ptr);
        std::lock_guard<spin_lock> lock(shard.mutex);
        // A block already at this address was released without a recorded free; drop it from live memory.
        if (shard.blocks.insert(ptr, block { size, k, owner }, stale)) ts.unpublished_live[stale.kind] -= static_cast<std::int64_t>(stale.size);
    }
    charge_to(ts, owner);
    if (owner)
    {
        ts.charged_bytes[k] += size;
        ts.charged_count[k] += 1;
    }
    add_live(ts, k, static_cast<std::int64_t>(size));
}

DAAL_EXPORT void profiler_record_free(const void * ptr)
{
    if (!ptr) return;
    global_state & global = state();
    block freed;
    {
        block_shard & shard = shard_for(global, ptr);
        std::lock_guard<spin_lock> lock(shard.mutex);
        if (!shard.blocks.erase(ptr, freed)) return;
    }
    thread_state & ts = this_thread();
    node * owner      = charge_target(ts);
    charge_to(ts, owner);
    if (owner)
    {
        ts.freed_bytes[freed.kind] += freed.size;
        ts.freed_count[freed.kind] += 1;
    }
    add_live(ts, freed.kind, -static_cast<std::int64_t>(freed.size));
}

DAAL_EXPORT void profiler_record_transfer(std::size_t size, profiler_transfer_kind kind)
{
    const int k       = static_cast<int>(kind);
    thread_state & ts = this_thread();
    node * owner      = charge_target(ts);
    owner_add(ts.transfer_bytes[k], size);
    owner_add(ts.transfer_count[k], 1);
    if (owner)
    {
        owner->transfer_bytes[k].fetch_add(size, std::memory_order_relaxed);
        owner->transfer_count[k].fetch_add(1, std::memory_order_relaxed);
    }
    if (is_tracer_enabled() && claim_copy_trace(owner, k))
    {
        std::vector<const char *> path;
        for (const node * at = owner; at; at = at->parent) path.push_back(at->name);
        std::string text = "copy ";
        text += transfer_names[k];
        text += ' ';
        text += std::to_string(size);
        text += " bytes ";
        if (path.empty()) text += "outside any task";
        for (std::size_t i = path.size(); i-- > 0;)
        {
            text += i + 1 == path.size() ? "in " : " > ";
            text += path[i];
        }
        text += '\n';
        profiler_log(text.data(), text.size());
    }
}

DAAL_EXPORT const profiler_region_hooks & profiler_threading_hooks()
{
    return region_hooks;
}

DAAL_EXPORT std::vector<profiler_report_row> profiler_report()
{
    std::vector<profiler_report_row> rows;
    flatten(*build_tree(), -1, 0, rows);
    return rows;
}

DAAL_EXPORT void profiler_print_report(std::ostream & out)
{
    const std::vector<profiler_report_row> rows = profiler_report();
    std::uint64_t total                         = 0;
    for (const auto & row : rows)
    {
        if (row.depth == 0) total += row.time_ns;
    }
    out << "Algorithm tree analyzer" << '\n';
    for (const auto & row : rows) print_row(out, row, total);
    out << "|--(end)" << '\n';
    out << "DAAL KERNEL_PROFILER: kernels total time " << format_time(total) << '\n';
    if (is_memory_tracking_enabled())
    {
        global_state & global = state();
        out << "DAAL KERNEL_PROFILER: memory peak host " << format_bytes(global.process_peak[0].load(std::memory_order_relaxed)) << ", device "
            << format_bytes(global.process_peak[1].load(std::memory_order_relaxed)) << '\n';
    }
    if (is_transfer_tracking_enabled()) print_copy_totals(out);
}

DAAL_EXPORT void profiler_reset()
{
    global_state & global = state();
    std::lock_guard<std::mutex> lock(global.threads_mutex);
    for (thread_state * ts : global.threads)
    {
        ts->stack.clear();
        ts->index.clear();
        ts->charged = nullptr;
        ts->open_depth.store(0, std::memory_order_relaxed);
        for (int k = 0; k < memory_kinds; ++k)
        {
            ts->charged_bytes[k] = 0;
            ts->charged_count[k] = 0;
            ts->freed_bytes[k]   = 0;
            ts->freed_count[k]   = 0;
        }
        std::lock_guard<std::mutex> nodes_lock(ts->nodes_mutex);
        ts->nodes.clear();
        for (int k = 0; k < transfer_kinds; ++k)
        {
            ts->transfer_bytes[k].store(0, std::memory_order_relaxed);
            ts->transfer_count[k].store(0, std::memory_order_relaxed);
        }
    }
    // Blocks still allocated stay counted as live, but no longer charged to a task.
    for (block_shard & shard : global.shards)
    {
        std::lock_guard<spin_lock> shard_guard(shard.mutex);
        shard.blocks.for_each([](block & held) { held.owner = nullptr; });
    }
    for (int k = 0; k < memory_kinds; ++k)
    {
        const std::int64_t live = global.live[k].load(std::memory_order_relaxed);
        global.region_peak[k].store(live, std::memory_order_relaxed);
        global.process_peak[k].store(live, std::memory_order_relaxed);
    }
}

} // namespace internal
} // namespace daal

extern "C" DAAL_EXPORT int _onedal_profiler_report(const char * path, int clear)
{
    std::ostringstream out;
    daal::internal::profiler_print_report(out);
    const std::string text = out.str();
    if (path)
    {
        std::ofstream file(path, std::ios::app);
        file.write(text.data(), static_cast<std::streamsize>(text.size()));
        file.flush();
        if (!file)
        {
            const std::string error = std::string("DAAL KERNEL_PROFILER: cannot write the report to '") + path + "'\n";
            daal::internal::profiler_log(error.data(), error.size());
            return -1;
        }
    }
    else
    {
        daal::internal::profiler_log(text.data(), text.size());
    }
    if (clear) daal::internal::profiler_reset();
    return 0;
}
