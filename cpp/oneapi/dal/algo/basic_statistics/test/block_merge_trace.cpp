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

#include <string_view>
#include <vector>

#include "oneapi/dal/algo/basic_statistics/backend/gpu/block_merge.hpp"
#ifdef ONEDAL_FORMAL_RECORD_TRACE
#include <iostream>
#else
#include "oneapi/dal/test/engine/catch.hpp"
#endif

namespace oneapi::dal::basic_statistics::test {

namespace {

using trace = std::vector<std::string_view>;

struct traced_buffer {
    trace& events;

    ~traced_buffer() {
        events.push_back("Free");
    }
};

struct block_event {
    const trace& events;
};

struct merge_event {
    trace& events;

    void wait_and_throw() const {
        events.push_back("Wait");
    }
};

struct traced_handler {
    const trace& events;
    bool depends_on_k1 = false;

    void depends_on(const block_event& dependency) {
        depends_on_k1 = &dependency.events == &events;
    }
};

struct traced_queue {
    trace& events;

    template <typename Command>
    merge_event submit(Command&& command) const {
        traced_handler handler{ events };
        command(handler);
        events.push_back(handler.depends_on_k1 ? "SubmitK2WithK1Dependency"
                                               : "SubmitK2WithoutK1Dependency");
        return { events };
    }
};

trace record_block_merge_trace() {
    trace events;
    events.reserve(4);
    traced_queue queue{ events };
    backend::run_block_merge(
        traced_buffer{ events },
        [&] {
            events.push_back("SubmitK1");
            return block_event{ events };
        },
        [&](const auto&, const block_event& dependency) {
            return backend::submit_block_merge(queue, dependency, [](auto&) {});
        });

    return events;
}

} // namespace

#ifndef ONEDAL_FORMAL_RECORD_TRACE
TEST_CASE("basic_statistics block merge follows the host protocol", "[basic_statistics][formal]") {
    const trace expected{ "SubmitK1", "SubmitK2WithK1Dependency", "Wait", "Free" };
    REQUIRE(record_block_merge_trace() == expected);
}
#endif

} // namespace oneapi::dal::basic_statistics::test

#ifdef ONEDAL_FORMAL_RECORD_TRACE
int main() {
    for (const auto event : oneapi::dal::basic_statistics::test::record_block_merge_trace()) {
        std::cout << event << '\n';
    }
}
#endif
