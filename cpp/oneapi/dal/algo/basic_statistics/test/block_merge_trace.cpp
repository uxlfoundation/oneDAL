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
#include "oneapi/dal/test/engine/catch.hpp"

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
    trace& events;

    void depends_on(const block_event& dependency) const {
        REQUIRE(&dependency.events == &events);
        events.push_back("DependsOnK1");
    }
};

struct traced_queue {
    trace& events;

    template <typename Command>
    merge_event submit(Command&& command) const {
        traced_handler handler{ events };
        command(handler);
        events.push_back("SubmitK2");
        return { events };
    }
};

} // namespace

TEST_CASE("basic_statistics block merge follows the host protocol", "[basic_statistics][formal]") {
    trace events;
    events.reserve(5);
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

    const trace expected{ "SubmitK1", "DependsOnK1", "SubmitK2", "Wait", "Free" };
    REQUIRE(events == expected);
}

} // namespace oneapi::dal::basic_statistics::test
