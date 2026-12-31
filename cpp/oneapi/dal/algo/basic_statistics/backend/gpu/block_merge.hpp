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

#pragma once

namespace oneapi::dal::basic_statistics::backend {

template <typename Queue, typename Event, typename Command>
auto submit_block_merge(Queue& queue, const Event& dependency, Command&& command) {
    auto event = queue.submit([&](auto& handler) {
        handler.depends_on(dependency);
        command(handler);
    });
    event.wait_and_throw();
    return event;
}

template <typename Buffers, typename SubmitBlocks, typename SubmitMerge>
auto run_block_merge(Buffers buffers, SubmitBlocks&& submit_blocks, SubmitMerge&& submit_merge) {
    const auto block_event = submit_blocks();
    // Keep ownership until the merge submission has waited for completion.
    return submit_merge(buffers, block_event);
}

} // namespace oneapi::dal::basic_statistics::backend
