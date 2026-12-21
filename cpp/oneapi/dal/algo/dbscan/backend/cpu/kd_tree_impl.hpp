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

/// DBSCAN on top of a k-d tree radius search, for low-dimensional Euclidean data.
///
/// The brute-force route computes all n^2 distances. When the data has few columns a k-d tree
/// prunes almost every pair, so the radius queries cost close to O(n log n) in total. The route
/// is chosen by `compute_parameters::cpu_kd_tree_max_column_count`.
///
/// The result is the same clustering as the brute-force route:
/// - an observation is core when the sum of the weights of the observations within `epsilon`
///   (itself included, squared distance compared with `epsilon^2` using `<=`) reaches
///   `min_observations`;
/// - core observations within `epsilon` of each other are in one cluster;
/// - clusters are numbered in the order of their first core observation;
/// - a border observation takes the smallest cluster number among its core neighbors,
///   which is the cluster the breadth-first search of the brute-force route reaches it from.

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <memory>
#include <vector>

#include "oneapi/dal/detail/threading.hpp"

namespace oneapi::dal::dbscan::backend::kd_tree {

namespace de = dal::detail;

template <typename Float>
class tree {
public:
    static constexpr std::int64_t leaf_size = 32;
    static constexpr std::int64_t max_depth = 128;

    /// Builds the tree over `data`, a row-major `row_count x column_count` array.
    /// The tree keeps a copy of the rows ordered so that every leaf is contiguous.
    tree(const Float* data, std::int64_t row_count, std::int64_t column_count)
            : n_(row_count),
              d_(column_count) {
        index_.resize(n_);
        for (std::int64_t i = 0; i < n_; ++i) {
            index_[i] = i;
        }
        // A node with more than `leaf_size` points is split in halves, so each leaf holds at
        // least `leaf_size / 2` points and a binary tree has fewer than twice as many nodes
        const std::int64_t max_nodes = 2 * (n_ / (leaf_size / 2) + 1) + 1;
        nodes_.resize(max_nodes);
        lo_.resize(max_nodes * d_);
        hi_.resize(max_nodes * d_);
        build(data);

        points_.resize(n_ * d_);
        de::threader_for_blocked(n_, 1024, [&](std::int64_t first, std::int64_t last) {
            for (std::int64_t pos = first; pos < last; ++pos) {
                const Float* src = data + index_[pos] * d_;
                std::copy(src, src + d_, points_.data() + pos * d_);
            }
        });
    }

    std::int64_t get_row_count() const {
        return n_;
    }

    /// Observation number in the input of the point at each leaf-order position
    const std::vector<std::int64_t>& get_index() const {
        return index_;
    }

    /// Calls `visit(pos)` for every point within `sq_eps` (squared distance) of `query`, where
    /// `pos` is the position of the point in the leaf order. Stops once `visit` returns `true`.
    template <typename Visit>
    void radius_visit(const Float* query, Float sq_eps, Visit&& visit) const {
        std::int64_t stack[max_depth];
        std::int64_t top = 0;
        stack[top++] = 0;
        while (top > 0) {
            const node& nd = nodes_[stack[--top]];
            if (box_distance(nd.id, query) > sq_eps) {
                continue;
            }
            if (nd.left < 0) {
                for (std::int64_t pos = nd.begin; pos < nd.end; ++pos) {
                    if (point_distance(pos, query) <= sq_eps && visit(pos)) {
                        return;
                    }
                }
                continue;
            }
            stack[top++] = nd.right;
            stack[top++] = nd.left;
        }
    }

    const Float* get_point(std::int64_t pos) const {
        return points_.data() + pos * d_;
    }

private:
    struct node {
        std::int64_t id = 0;
        std::int64_t begin = 0;
        std::int64_t end = 0;
        std::int64_t left = -1;
        std::int64_t right = -1;
    };

    Float box_distance(std::int64_t id, const Float* q) const {
        const Float* lo = lo_.data() + id * d_;
        const Float* hi = hi_.data() + id * d_;
        Float s = 0;
        for (std::int64_t j = 0; j < d_; ++j) {
            const Float below = lo[j] - q[j];
            const Float above = q[j] - hi[j];
            const Float gap = below > 0 ? below : (above > 0 ? above : Float(0));
            s += gap * gap;
        }
        return s;
    }

    Float point_distance(std::int64_t pos, const Float* q) const {
        const Float* p = points_.data() + pos * d_;
        Float s = 0;
        for (std::int64_t j = 0; j < d_; ++j) {
            const Float t = p[j] - q[j];
            s += t * t;
        }
        return s;
    }

    /// Computes the bounding box of the node and, when it holds more than `leaf_size` points,
    /// splits it at the median of its widest dimension. Returns `true` when it was split.
    bool split(const Float* data, node& nd, std::atomic<std::int64_t>& node_count) {
        Float* lo = lo_.data() + nd.id * d_;
        Float* hi = hi_.data() + nd.id * d_;
        const Float* first = data + index_[nd.begin] * d_;
        std::copy(first, first + d_, lo);
        std::copy(first, first + d_, hi);
        for (std::int64_t pos = nd.begin + 1; pos < nd.end; ++pos) {
            const Float* p = data + index_[pos] * d_;
            for (std::int64_t j = 0; j < d_; ++j) {
                lo[j] = std::min(lo[j], p[j]);
                hi[j] = std::max(hi[j], p[j]);
            }
        }
        if (nd.end - nd.begin <= leaf_size) {
            return false;
        }
        std::int64_t axis = 0;
        for (std::int64_t j = 1; j < d_; ++j) {
            if (hi[j] - lo[j] > hi[axis] - lo[axis]) {
                axis = j;
            }
        }
        if (!(hi[axis] > lo[axis])) {
            return false; // all points coincide
        }
        const std::int64_t mid = nd.begin + (nd.end - nd.begin) / 2;
        std::nth_element(index_.begin() + nd.begin,
                         index_.begin() + mid,
                         index_.begin() + nd.end,
                         [&](std::int64_t a, std::int64_t b) {
                             return data[a * d_ + axis] < data[b * d_ + axis];
                         });
        const std::int64_t l = node_count.fetch_add(2);
        nodes_[l] = node{ l, nd.begin, mid, -1, -1 };
        nodes_[l + 1] = node{ l + 1, mid, nd.end, -1, -1 };
        nd.left = l;
        nd.right = l + 1;
        return true;
    }

    /// Builds the tree level by level; the nodes of one level are split in parallel.
    void build(const Float* data) {
        std::atomic<std::int64_t> node_count{ 1 };
        nodes_[0] = node{ 0, 0, n_, -1, -1 };
        std::vector<std::int64_t> level{ 0 };
        std::vector<std::int64_t> next;
        std::vector<std::uint8_t> was_split;
        while (!level.empty()) {
            const std::int64_t count = static_cast<std::int64_t>(level.size());
            was_split.assign(count, 0);
            de::threader_for_blocked(count, 1, [&](std::int64_t first, std::int64_t last) {
                for (std::int64_t k = first; k < last; ++k) {
                    was_split[k] = split(data, nodes_[level[k]], node_count) ? 1 : 0;
                }
            });
            next.clear();
            for (std::int64_t k = 0; k < count; ++k) {
                if (was_split[k]) {
                    next.push_back(nodes_[level[k]].left);
                    next.push_back(nodes_[level[k]].right);
                }
            }
            level.swap(next);
        }
    }

    std::int64_t n_;
    std::int64_t d_;
    std::vector<std::int64_t> index_;
    std::vector<node> nodes_;
    std::vector<Float> lo_;
    std::vector<Float> hi_;
    std::vector<Float> points_;
};

/// Lock-free union-find: the larger root is linked under the smaller one.
class disjoint_sets {
public:
    explicit disjoint_sets(std::int64_t n) : parent_(new std::atomic<std::int64_t>[n]) {
        for (std::int64_t i = 0; i < n; ++i) {
            parent_[i].store(i, std::memory_order_relaxed);
        }
    }

    std::int64_t find(std::int64_t x) const {
        for (;;) {
            const std::int64_t p = parent_[x].load(std::memory_order_relaxed);
            if (p == x) {
                return x;
            }
            const std::int64_t gp = parent_[p].load(std::memory_order_relaxed);
            if (gp != p) {
                // Path halving; a failed exchange only means another thread moved it first.
                std::int64_t expected = p;
                parent_[x].compare_exchange_weak(expected, gp, std::memory_order_relaxed);
            }
            x = gp;
        }
    }

    void unite(std::int64_t a, std::int64_t b) {
        for (;;) {
            a = find(a);
            b = find(b);
            if (a == b) {
                return;
            }
            if (a > b) {
                std::swap(a, b);
            }
            std::int64_t expected = b;
            if (parent_[b].compare_exchange_strong(expected, a, std::memory_order_relaxed)) {
                return;
            }
        }
    }

private:
    std::unique_ptr<std::atomic<std::int64_t>[]> parent_;
};

/// Output of `compute`; the arrays are indexed by the observation number of the input
struct clustering {
    std::vector<std::int32_t> responses; // cluster number or -1 for noise
    std::vector<std::uint8_t> is_core;
    std::int64_t cluster_count = 0;
};

/// @param[in] data       Row-major `row_count x column_count` observations
/// @param[in] weights    `row_count` observation weights, or `nullptr` for unit weights
template <typename Float>
clustering compute(const Float* data,
                   const Float* weights,
                   std::int64_t row_count,
                   std::int64_t column_count,
                   double epsilon,
                   double min_observations) {
    constexpr std::int64_t grain = 1024;
    const std::int64_t n = row_count;
    const Float sq_eps = static_cast<Float>(epsilon) * static_cast<Float>(epsilon);
    const Float min_obs = static_cast<Float>(min_observations);

    const tree<Float> t(data, n, column_count);
    const auto& index = t.get_index(); // leaf position -> observation

    // Weights in the leaf order, so the radius visitor reads them next to the points
    std::vector<Float> w(n, Float(1));
    if (weights) {
        de::threader_for_blocked(n, grain, [&](std::int64_t first, std::int64_t last) {
            for (std::int64_t pos = first; pos < last; ++pos) {
                w[pos] = weights[index[pos]];
            }
        });
    }

    // A negative weight can bring the sum back below the threshold, so the count may stop
    // early only when all the weights are non-negative
    const bool can_stop_early =
        !weights || std::all_of(weights, weights + n, [](Float x) { return x >= Float(0); });

    // 1. Core flags, in the leaf order; the count stops as soon as it reaches the threshold
    std::vector<std::uint8_t> core(n, 0);
    de::threader_for_blocked(n, grain, [&](std::int64_t first, std::int64_t last) {
        for (std::int64_t pos = first; pos < last; ++pos) {
            Float total = 0;
            t.radius_visit(t.get_point(pos), sq_eps, [&](std::int64_t q) {
                total += w[q];
                return can_stop_early && total >= min_obs;
            });
            core[pos] = total >= min_obs ? 1 : 0;
        }
    });

    // 2. Connect the core points within epsilon of each other
    disjoint_sets sets(n);
    de::threader_for_blocked(n, grain, [&](std::int64_t first, std::int64_t last) {
        for (std::int64_t pos = first; pos < last; ++pos) {
            if (!core[pos]) {
                continue;
            }
            t.radius_visit(t.get_point(pos), sq_eps, [&](std::int64_t q) {
                if (q > pos && core[q]) {
                    sets.unite(pos, q);
                }
                return false;
            });
        }
    });

    // 3. Number the clusters in the order of their first core observation in the input
    std::vector<std::int64_t> position(n);
    de::threader_for_blocked(n, grain, [&](std::int64_t first, std::int64_t last) {
        for (std::int64_t pos = first; pos < last; ++pos) {
            position[index[pos]] = pos;
        }
    });
    std::vector<std::int32_t> root_label(n, -1);
    std::vector<std::int32_t> label(n, -1); // in the leaf order
    clustering res;
    std::int64_t cluster_count = 0;
    for (std::int64_t i = 0; i < n; ++i) {
        const std::int64_t pos = position[i];
        if (!core[pos]) {
            continue;
        }
        const std::int64_t root = sets.find(pos);
        if (root_label[root] < 0) {
            root_label[root] = static_cast<std::int32_t>(cluster_count++);
        }
        label[pos] = root_label[root];
    }
    res.cluster_count = cluster_count;

    // 4. Border points take the smallest cluster number among their core neighbors
    de::threader_for_blocked(n, grain, [&](std::int64_t first, std::int64_t last) {
        for (std::int64_t pos = first; pos < last; ++pos) {
            if (core[pos]) {
                continue;
            }
            std::int32_t best = -1;
            t.radius_visit(t.get_point(pos), sq_eps, [&](std::int64_t q) {
                if (core[q] && (best < 0 || label[q] < best)) {
                    best = label[q];
                }
                return false;
            });
            label[pos] = best;
        }
    });

    res.responses.resize(n);
    res.is_core.resize(n);
    de::threader_for_blocked(n, grain, [&](std::int64_t first, std::int64_t last) {
        for (std::int64_t pos = first; pos < last; ++pos) {
            res.responses[index[pos]] = label[pos];
            res.is_core[index[pos]] = core[pos];
        }
    });
    return res;
}

} // namespace oneapi::dal::dbscan::backend::kd_tree
