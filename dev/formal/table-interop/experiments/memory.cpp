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

#include "relacy/relacy.hpp"

// A caller hands off an immutable CSR snapshot to a different CPU thread.
template <rl::memory_order Store, rl::memory_order Load>
struct publish_csr : rl::test_suite<publish_csr<Store, Load>, 2> {
    rl::atomic<bool> ready;
    rl::var<int> value, column, start, end;

    void before() {
        ready($).store(false, rl::mo_relaxed);
        value($) = column($) = start($) = end($) = 0;
    }

    void thread(unsigned id) {
        if (id == 0) {
            value($) = 17;
            column($) = 2;
            start($) = 1;
            end($) = 2;
            ready($).store(true, Store);
        }
        else if (ready($).load(Load)) {
            RL_ASSERT(value($) == 17);
            RL_ASSERT(column($) == 2);
            RL_ASSERT(start($) == 1);
            RL_ASSERT(end($) == 2);
        }
    }
};

// Two separate owners drop references to the same backing allocation.
template <rl::memory_order Drop, bool Retain>
struct last_owner : rl::test_suite<last_owner<Drop, Retain>, 2> {
    rl::atomic<unsigned> references, freed;
    rl::var<int> finished[2];

    void before() {
        references($).store(2, rl::mo_relaxed);
        freed($).store(0, rl::mo_relaxed);
        finished[0]($) = finished[1]($) = 0;
    }

    void release() {
        const auto previous = references($).fetch_sub(1, Drop);
        RL_ASSERT(previous > 0);
        if (previous == 1) {
            RL_ASSERT(finished[0]($) == 1 && finished[1]($) == 1);
            RL_ASSERT(freed($).fetch_add(1, rl::mo_relaxed) == 0);
        }
    }

    void thread(unsigned id) {
        if (id == 0) {
            finished[0]($) = 1;
            release();
        }
        else {
            if (Retain) {
                references($).fetch_add(1, rl::mo_relaxed);
            }
            // Transfer from a direct owner to a view before using the backing memory.
            release();
            RL_ASSERT(references($).load(rl::mo_relaxed) > 0);
            finished[1]($) = 1;
            release();
        }
    }

    void after() {
        RL_ASSERT(references($).load(rl::mo_relaxed) == 0);
        RL_ASSERT(freed($).load(rl::mo_relaxed) == 1);
    }
};

template <typename Model>
bool expect(rl::test_result_e outcome) {
    rl::test_params params;
    params.search_type = rl::sched_full;
    rl::simulate<Model>(params);
    return params.test_result == outcome;
}

int main() {
    return expect<publish_csr<rl::mo_release, rl::mo_acquire>>(rl::test_result_success) &&
                   expect<publish_csr<rl::mo_relaxed, rl::mo_acquire>>(rl::test_result_data_race) &&
                   expect<publish_csr<rl::mo_release, rl::mo_relaxed>>(rl::test_result_data_race) &&
                   expect<last_owner<rl::mo_acq_rel, true>>(rl::test_result_success) &&
                   expect<last_owner<rl::mo_relaxed, true>>(rl::test_result_data_race) &&
                   expect<last_owner<rl::mo_acq_rel, false>>(rl::test_result_user_assert_failed)
               ? 0
               : 1;
}
