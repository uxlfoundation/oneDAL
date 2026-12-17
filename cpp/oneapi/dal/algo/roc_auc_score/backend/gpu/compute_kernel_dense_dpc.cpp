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

#include "oneapi/dal/algo/roc_auc_score/backend/gpu/compute_kernel.hpp"
#include "oneapi/dal/detail/error_messages.hpp"
#include "oneapi/dal/exceptions.hpp"

#include "oneapi/dal/backend/primitives/sort.hpp"
#include "oneapi/dal/backend/primitives/utils.hpp"
#include "oneapi/dal/table/row_accessor.hpp"

#include "oneapi/dal/detail/profiler.hpp"

namespace oneapi::dal::roc_auc_score::backend {

namespace bk = dal::backend;
namespace pr = dal::backend::primitives;

using dal::backend::context_gpu;
using input_t = compute_input<task::compute>;
using result_t = compute_result<task::compute>;
using descriptor_t = detail::descriptor_base<task::compute>;

/// Partial AUC state of a contiguous range of (score, label) pairs sorted by descending score.
/// The first and last tie groups stay open because they may continue into neighboring ranges.
/// For a whole array, AUC = (ln * lp + acc + rn * (2 * (lp + mp) + rp)) / (2 * P * N).
template <typename Float>
struct auc_summary {
    Float first_key;
    Float last_key;
    std::uint64_t lp; // positives and negatives in the first tie group
    std::uint64_t ln;
    std::uint64_t rp; // positives and negatives in the last tie group, unused when single
    std::uint64_t rn;
    std::uint64_t mp; // positives and negatives in the closed groups between them
    std::uint64_t mn;
    std::uint64_t acc; // sum of n_g * (2 * positives_before_g + p_g) over the closed groups
    std::uint32_t valid;
    std::uint32_t single; // the whole range is one tie group
};

template <typename Float>
inline std::uint64_t positive_count(const auc_summary<Float>& s) {
    return s.single ? s.lp : s.lp + s.mp + s.rp;
}

template <typename Float>
inline std::uint64_t negative_count(const auc_summary<Float>& s) {
    return s.single ? s.ln : s.ln + s.mn + s.rn;
}

template <typename Float>
inline void add_closed_group(auc_summary<Float>& s,
                             std::uint64_t positives_before,
                             std::uint64_t p,
                             std::uint64_t n) {
    s.acc += n * (2 * positives_before + p);
    s.mp += p;
    s.mn += n;
}

/// Combines summaries of two adjacent ranges, `a` before `b`. Not commutative.
template <typename Float>
inline auc_summary<Float> combine(const auc_summary<Float>& a, const auc_summary<Float>& b) {
    if (!a.valid) {
        return b;
    }
    if (!b.valid) {
        return a;
    }
    const bool merge = a.last_key == b.first_key;
    const std::uint64_t pa = positive_count(a);
    const std::uint64_t ar_p = a.single ? a.lp : a.rp;
    const std::uint64_t ar_n = a.single ? a.ln : a.rn;

    auc_summary<Float> c = a;
    c.last_key = b.last_key;
    if (merge && a.single && b.single) {
        c.lp += b.lp;
        c.ln += b.ln;
        return c;
    }
    c.single = 0;
    if (merge) {
        // The last group of `a` and the first group of `b` are one tie group.
        const std::uint64_t p = ar_p + b.lp;
        const std::uint64_t n = ar_n + b.ln;
        if (a.single) {
            c.lp = p;
            c.ln = n;
        }
        else if (b.single) {
            c.rp = p;
            c.rn = n;
        }
        else {
            add_closed_group(c, pa - ar_p, p, n);
        }
    }
    else {
        if (!a.single) {
            add_closed_group(c, pa - ar_p, ar_p, ar_n);
        }
        if (b.single) {
            c.rp = b.lp;
            c.rn = b.ln;
        }
        else {
            add_closed_group(c, pa, b.lp, b.ln);
        }
    }
    // Closed groups of `b` counted their positives from the start of `b`.
    c.acc += b.acc + 2 * pa * b.mn;
    c.mp += b.mp;
    c.mn += b.mn;
    if (!b.single) {
        c.rp = b.rp;
        c.rn = b.rn;
    }
    return c;
}

template <typename Float, typename KeyAcc, typename LabelAcc>
inline auc_summary<Float> summarize_range(const KeyAcc& keys,
                                          const LabelAcc& labels,
                                          std::int64_t begin,
                                          std::int64_t end) {
    auc_summary<Float> s{};
    if (begin >= end) {
        return s;
    }
    s.valid = 1;
    s.single = 1;
    s.first_key = keys[begin];
    Float current = s.first_key;
    std::uint64_t p = 0;
    std::uint64_t n = 0;
    for (std::int64_t i = begin; i < end; ++i) {
        const Float key = keys[i];
        if (key != current) {
            if (s.single) {
                s.lp = p;
                s.ln = n;
                s.single = 0;
            }
            else {
                add_closed_group(s, s.lp + s.mp, p, n);
            }
            current = key;
            p = 0;
            n = 0;
        }
        const std::uint64_t label = labels[i];
        p += label;
        n += 1 - label;
    }
    if (s.single) {
        s.lp = p;
        s.ln = n;
    }
    else {
        s.rp = p;
        s.rn = n;
    }
    s.last_key = current;
    return s;
}

/// Fills `keys` with the scores as a device array that the in-place sort may overwrite.
template <typename Float>
sycl::event pull_sort_keys(sycl::queue& queue, const table& scores, pr::ndarray<Float, 1>& keys) {
    dal::array<Float> block;
    row_accessor<const Float>{ scores }.pull(queue, block, { 0, -1 }, sycl::usm::alloc::device);
    // A mutable block is a private converted copy; an immutable one is the caller's memory.
    if (!block.has_mutable_data()) {
        auto copy = dal::array<Float>::empty(queue, block.get_count(), sycl::usm::alloc::device);
        auto event = queue.memcpy(copy.get_mutable_data(),
                                  block.get_data(),
                                  block.get_count() * sizeof(Float));
        keys = pr::ndarray<Float, 1>::wrap_mutable(copy, { copy.get_count() });
        return event;
    }
    keys = pr::ndarray<Float, 1>::wrap_mutable(block, { block.get_count() });
    return {};
}

template <typename Float>
double compute_roc_auc_score(sycl::queue& queue, const table& y0_table, const table& y1_table) {
    ONEDAL_PROFILER_TASK(roc_auc_score.compute, queue);
    using summary_t = auc_summary<Float>;
    using msg = dal::detail::error_messages;

    pr::ndarray<Float, 1> keys;
    auto keys_event = pull_sort_keys<Float>(queue, y1_table, keys);
    const auto y0 = pr::table2ndarray_1d<Float>(queue, y0_table, sycl::usm::alloc::device);
    const std::int64_t row_count = keys.get_count();
    ONEDAL_ASSERT(y0.get_count() == row_count);

    auto labels =
        pr::ndarray<std::uint32_t, 1>::empty(queue, { row_count }, sycl::usm::alloc::device);
    const Float* y0_ptr = y0.get_data();
    const Float* keys_ptr = keys.get_data();
    std::uint32_t* labels_ptr = labels.get_mutable_data();
    auto prepare_event = queue.submit([&](sycl::handler& h) {
        h.parallel_for(bk::make_range_1d(row_count), [=](sycl::id<1> i) {
            labels_ptr[i] = static_cast<std::uint32_t>(y0_ptr[i] != Float(0));
        });
    });

    auto sort_event = pr::radix_sort_indices_inplace_dpl<Float, std::uint32_t, false>(
        queue,
        keys,
        labels,
        { keys_event, prepare_event });

    // Each work-item folds `chunk` consecutive pairs, then summaries, in order until one is left.
    // Tuning parameter: 64 was best overall on PVC across 1e6-1e8 rows; retune for other hardware.
    constexpr std::int64_t chunk = 64;
    std::int64_t count = (row_count + chunk - 1) / chunk;
    auto sums = pr::ndarray<summary_t, 1>::empty(queue, { count }, sycl::usm::alloc::device);
    auto next_sums = pr::ndarray<summary_t, 1>::empty(queue,
                                                      { (count + chunk - 1) / chunk },
                                                      sycl::usm::alloc::device);
    summary_t* src = sums.get_mutable_data();
    summary_t* dst = next_sums.get_mutable_data();
    auto event = queue.submit([&](sycl::handler& h) {
        h.depends_on(sort_event);
        h.parallel_for(bk::make_range_1d(count), [=](sycl::id<1> id) {
            const std::int64_t begin = id[0] * chunk;
            src[id] = summarize_range<Float>(keys_ptr,
                                             labels_ptr,
                                             begin,
                                             std::min(begin + chunk, row_count));
        });
    });
    while (count > 1) {
        const std::int64_t src_count = count;
        count = (count + chunk - 1) / chunk;
        event = queue.submit([&](sycl::handler& h) {
            h.depends_on(event);
            h.parallel_for(bk::make_range_1d(count), [=](sycl::id<1> id) {
                const std::int64_t begin = id[0] * chunk;
                const std::int64_t end = std::min(begin + chunk, src_count);
                summary_t s{};
                for (std::int64_t i = begin; i < end; ++i) {
                    s = combine<Float>(s, src[i]);
                }
                dst[id] = s;
            });
        });
        std::swap(src, dst);
    }

    summary_t s;
    queue.memcpy(&s, src, sizeof(summary_t), event).wait_and_throw();

    const std::uint64_t positives = positive_count(s);
    const std::uint64_t negatives = negative_count(s);
    if (positives == 0 || negatives == 0) {
        throw domain_error(msg::input_responses_contain_only_one_unique_value_expect_two());
    }
    std::uint64_t doubled_area = s.ln * s.lp + s.acc;
    if (!s.single) {
        doubled_area += s.rn * (2 * (s.lp + s.mp) + s.rp);
    }
    return static_cast<double>(doubled_area) /
           (2.0 * static_cast<double>(positives) * static_cast<double>(negatives));
}

template <typename Float>
struct compute_kernel_gpu<Float, method::dense, task::compute> {
    result_t operator()(const context_gpu& ctx,
                        const descriptor_t& desc,
                        const input_t& input) const {
        auto& queue = ctx.get_queue();
        return result_t{}.set_score(
            compute_roc_auc_score<Float>(queue, input.get_y0(), input.get_y1()));
    }
};

template struct compute_kernel_gpu<float, method::dense, task::compute>;
template struct compute_kernel_gpu<double, method::dense, task::compute>;

} // namespace oneapi::dal::roc_auc_score::backend
