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

#include <array>
#include <atomic>
#include <exception>
#include <sstream>
#include <thread>

#include "oneapi/dal/backend/interop/table_conversion.hpp"
#include "oneapi/dal/test/engine/common.hpp"

namespace oneapi::dal::test {
namespace {

namespace dm = daal::data_management;
namespace interop = dal::backend::interop;

enum class op { acquire, drop_handle, read, drop_view, observe };

struct event {
    op operation;
    int client;
    int begin;
    int end;
    int result;
};

struct lifetime_model {
    std::array<bool, 2> handles{ true, true };
    std::array<bool, 2> views{ false, false };

    bool apply(const event& e) {
        switch (e.operation) {
            case op::acquire:
                if (!handles[e.client] || views[e.client]) {
                    return false;
                }
                views[e.client] = true;
                return e.result == 1;
            case op::drop_handle:
                if (!handles[e.client]) {
                    return false;
                }
                handles[e.client] = false;
                return e.result == 0;
            case op::read: return views[e.client] && e.result == 7;
            case op::drop_view:
                if (!views[e.client]) {
                    return false;
                }
                views[e.client] = false;
                return e.result == 0;
            case op::observe:
                return e.result == (handles[0] || handles[1] || views[0] || views[1] ? 0 : 1);
        }
        return false;
    }
};

using history = std::array<event, 10>;
constexpr unsigned all_events = (1u << history{}.size()) - 1;

bool linearizes(const history& calls, unsigned done = 0, lifetime_model state = {}) {
    if (done == all_events) {
        return state.apply({ op::observe, 0, 0, 0, 1 });
    }
    for (std::size_t i = 0; i < calls.size(); ++i) {
        const auto mask = 1u << i;
        if (done & mask) {
            continue;
        }
        bool has_predecessor = false;
        for (std::size_t j = 0; j < calls.size(); ++j) {
            if (!(done & (1u << j)) && calls[j].end < calls[i].begin) {
                has_predecessor = true;
                break;
            }
        }
        auto next = state;
        if (!has_predecessor && next.apply(calls[i]) && linearizes(calls, done | mask, next)) {
            return true;
        }
    }
    return false;
}

TEST("The lifetime oracle rejects an early free and a corrupted read", "[interop-model]") {
    const history ordered{ { { op::acquire, 0, 0, 1, 1 },
                             { op::drop_handle, 0, 2, 3, 0 },
                             { op::observe, 0, 4, 5, 0 },
                             { op::read, 0, 6, 7, 7 },
                             { op::drop_view, 0, 8, 9, 0 },
                             { op::acquire, 1, 10, 11, 1 },
                             { op::drop_handle, 1, 12, 13, 0 },
                             { op::read, 1, 14, 15, 7 },
                             { op::drop_view, 1, 16, 17, 0 },
                             { op::observe, 0, 18, 19, 1 } } };
    REQUIRE(linearizes(ordered));
    auto early = ordered;
    early[2].result = 1;
    REQUIRE_FALSE(linearizes(early));
    auto corrupted = ordered;
    corrupted[7].result = 11;
    REQUIRE_FALSE(linearizes(corrupted));
}

TEST("Concurrent bridge lifetimes admit a sequential explanation", "[interop-model]") {
    for (int trial = 0; trial < 100; ++trial) {
        CAPTURE(trial);
        std::atomic<int> freed{ 0 };
        std::array<dm::NumericTablePtr, 2> handles;
        {
            const array<float> owned{ new float[2]{ 7.f, 19.f }, 2, [&](const float* data) {
                                         delete[] data;
                                         freed.fetch_add(1, std::memory_order_seq_cst);
                                     } };
            const auto source = homogen_table::wrap(owned, 1, 2);
            const auto bridge = interop::convert_to_daal_table<float>(source);
            REQUIRE(bridge.get() != nullptr);
            handles = { bridge, bridge };
        }
        REQUIRE(freed.load() == 0);

        history calls;
        std::atomic<int> ticker{ 0 };
        std::atomic<bool> start{ false };
        std::atomic<int> acquiring{ 0 };
        std::array<std::exception_ptr, 2> errors;
        const auto record = [&](std::size_t index, op operation, int client, auto action) {
            const auto begin = ticker.fetch_add(1);
            const auto result = action();
            const auto end = ticker.fetch_add(1);
            calls[index] = { operation, client, begin, end, result };
        };
        const auto reader = [&](int client) {
            try {
                table view;
                const auto first = client * 4;
                while (!start.load(std::memory_order_acquire)) {
                    std::this_thread::yield();
                }
                record(first, op::acquire, client, [&] {
                    acquiring.fetch_add(1);
                    while (acquiring.load() != 2) {
                        std::this_thread::yield();
                    }
                    view = interop::convert_from_daal_table<float>(handles[client]);
                    return static_cast<int>(view.has_data());
                });
                record(first + 1, op::drop_handle, client, [&] {
                    handles[client].reset();
                    return 0;
                });
                std::this_thread::yield();
                record(first + 2, op::read, client, [&] {
                    const auto rows = row_accessor<const float>{ view }.pull();
                    return rows.get_count() == 2 && rows[0] == 7.f && rows[1] == 19.f ? 7 : -1;
                });
                record(first + 3, op::drop_view, client, [&] {
                    view = table{};
                    return 0;
                });
            }
            catch (...) {
                errors[client] = std::current_exception();
            }
        };

        std::thread first{ reader, 0 };
        std::thread second{ reader, 1 };
        start.store(true, std::memory_order_release);
        record(8, op::observe, 0, [&] {
            return freed.load();
        });
        first.join();
        second.join();
        for (const auto& error : errors) {
            if (error) {
                std::rethrow_exception(error);
            }
        }
        record(9, op::observe, 0, [&] {
            return freed.load();
        });
        if (!linearizes(calls)) {
            std::ostringstream trace;
            const std::array names{ "acquire", "drop_handle", "read", "drop_view", "observe" };
            for (const auto& call : calls) {
                trace << names[static_cast<int>(call.operation)] << " client " << call.client
                      << " [" << call.begin << ", " << call.end << "] = " << call.result << '\n';
            }
            FAIL("History has no sequential explanation:\n" << trace.str());
        }
    }
}

} // namespace
} // namespace oneapi::dal::test
