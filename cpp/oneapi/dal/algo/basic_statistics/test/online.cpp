/*******************************************************************************
* Copyright 2021 Intel Corporation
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

#include <cmath>
#include <utility>
#include <vector>

#include "oneapi/dal/algo/basic_statistics/test/fixture.hpp"
#include "oneapi/dal/test/engine/tables.hpp"
#include "oneapi/dal/test/engine/io.hpp"

namespace oneapi::dal::basic_statistics::test {

namespace te = dal::test::engine;
namespace la = te::linalg;
namespace bs = oneapi::dal::basic_statistics;

template <typename TestType>
class basic_statistics_online_test
        : public basic_statistics_test<TestType, basic_statistics_online_test<TestType>> {};

TEMPLATE_LIST_TEST_M(basic_statistics_online_test,
                     "basic_statistics common flow no weights",
                     "[basic_statistics][integration][online]",
                     basic_statistics_types) {
    SKIP_IF(this->not_float64_friendly());
    const te::dataframe data =
        GENERATE_DATAFRAME(te::dataframe_builder{ 100, 10 }.fill_normal(-30, 30, 7777),
                           te::dataframe_builder{ 200, 20 }.fill_normal(-30, 30, 7777),
                           te::dataframe_builder{ 200, 530 }.fill_normal(-30, 30, 7777),
                           te::dataframe_builder{ 500, 250 }.fill_normal(0, 1, 7777),
                           te::dataframe_builder{ 6000, 20 }.fill_normal(-30, 30, 7777),
                           te::dataframe_builder{ 6000, 530 }.fill_normal(-30, 30, 7777),
                           te::dataframe_builder{ 10000, 20 }.fill_normal(-0.5, 0.5, 7777));

    std::shared_ptr<te::dataframe> weights;
    const bool use_weights = GENERATE(0, 1);
    const int64_t nBlocks = GENERATE(1, 3, 10);

    if (use_weights) {
        const auto row_count = data.get_row_count();
        weights = std::make_shared<te::dataframe>(
            te::dataframe_builder{ row_count, 1 }.fill_normal(0, 1, 777).build());
    }

    const bs::result_option_id res_min_max = result_options::min | result_options::max;
    const bs::result_option_id res_mean_varc = result_options::mean | result_options::variance;
    const bs::result_option_id res_all =
        bs::result_option_id(dal::result_option_id_base(mask_full));

    const bs::result_option_id compute_mode = GENERATE_COPY(res_min_max, res_mean_varc, res_all);

    this->online_general_checks(data, weights, compute_mode, nBlocks);
}

// A one-row block used to make the online variance NaN.
TEMPLATE_LIST_TEST_M(basic_statistics_online_test,
                     "basic_statistics online with one-row blocks",
                     "[basic_statistics][integration][online]",
                     basic_statistics_types) {
    SKIP_IF(this->not_float64_friendly());
    using float_t = std::tuple_element_t<0, TestType>;
    const float_t data[] = { 1, 2, 3, 6 };
    const auto desc =
        this->get_descriptor(result_options::sum_squares_centered | result_options::variance);

    bs::partial_compute_result<> partial;
    for (std::int64_t row = 0; row < 2; ++row) {
        partial = this->partial_compute(desc, partial, homogen_table::wrap(data + 2 * row, 1, 2));
    }
    const auto result = this->finalize_compute(desc, partial);

    const auto ssc = row_accessor<const float_t>(result.get_sum_squares_centered()).pull();
    const auto variance = row_accessor<const float_t>(result.get_variance()).pull();
    REQUIRE(ssc[0] == 2);
    REQUIRE(ssc[1] == 8);
    REQUIRE(variance[0] == 2);
    REQUIRE(variance[1] == 8);
}

// Means near 1e8 make m1*m1 + m2*m2 - 2*m1*m2 cancel; (m2 - m1)^2 keeps the variance.
TEMPLATE_LIST_TEST_M(basic_statistics_online_test,
                     "basic_statistics online merge with a large offset",
                     "[basic_statistics][integration][online]",
                     basic_statistics_types) {
    using float_t = std::tuple_element_t<0, TestType>;
    SKIP_IF(this->not_float64_friendly());
    SKIP_IF((!std::is_same_v<float_t, double>));
    constexpr std::int64_t row_count = 3000;
    const te::dataframe df =
        te::dataframe_builder{ row_count, 1 }.fill_uniform(1e8 - 1.0, 1e8 + 1.0, 7777).build();
    const auto data = df.get_table(this->get_policy(), this->get_homogen_table_id());
    const auto mode = result_options::sum_squares_centered | result_options::variance;
    const auto desc = this->get_descriptor(mode);
    bs::partial_compute_result<> partial;
    for (const auto& block : te::split_table_by_rows<float_t>(this->get_policy(), data, 3)) {
        partial = this->partial_compute(desc, partial, block);
    }
    this->check_compute_result(mode, data, table{}, this->finalize_compute(desc, partial), 1e-6);
}

// finalize_compute must leave the partial result as it was, so it can be finalized again
// or extended with more blocks.
TEMPLATE_LIST_TEST_M(basic_statistics_online_test,
                     "basic_statistics finalize twice on the same partial result",
                     "[basic_statistics][integration][online]",
                     basic_statistics_types) {
    SKIP_IF(this->not_float64_friendly());
    using float_t = std::tuple_element_t<0, TestType>;
    const te::dataframe data = te::dataframe_builder{ 6, 3 }.fill_normal(-30, 30, 7777).build();
    const auto data_table = data.get_table(this->get_policy(), this->get_homogen_table_id());
    const auto desc =
        this->get_descriptor(bs::result_option_id(dal::result_option_id_base(mask_full)));
    const int64_t nBlocks = GENERATE(1, 3);

    bs::partial_compute_result<> partial;
    for (const auto& block :
         te::split_table_by_rows<float_t>(this->get_policy(), data_table, nBlocks)) {
        partial = this->partial_compute(desc, partial, block);
    }

    const std::vector<table> partial_tables = {
        partial.get_partial_n_rows(),      partial.get_partial_min(),
        partial.get_partial_max(),         partial.get_partial_sum(),
        partial.get_partial_sum_squares(), partial.get_partial_sum_squares_centered()
    };
    // A copy, not a view: for a host table row_accessor can return the table's own data.
    const auto copy_values = [](const table& t) {
        const auto ary = row_accessor<const float_t>{ t }.pull();
        return std::vector<float_t>(ary.get_data(), ary.get_data() + ary.get_count());
    };
    std::vector<std::vector<float_t>> before;
    for (const auto& t : partial_tables) {
        before.push_back(copy_values(t));
    }

    const auto first = this->finalize_compute(desc, partial);
    for (std::size_t i = 0; i < partial_tables.size(); ++i) {
        CAPTURE(i);
        REQUIRE(copy_values(partial_tables[i]) == before[i]);
    }

    const auto second = this->finalize_compute(desc, partial);
    const std::vector<std::pair<table, table>> results = {
        { first.get_min(), second.get_min() },
        { first.get_max(), second.get_max() },
        { first.get_sum(), second.get_sum() },
        { first.get_sum_squares(), second.get_sum_squares() },
        { first.get_sum_squares_centered(), second.get_sum_squares_centered() },
        { first.get_mean(), second.get_mean() },
        { first.get_second_order_raw_moment(), second.get_second_order_raw_moment() },
        { first.get_variance(), second.get_variance() },
        { first.get_standard_deviation(), second.get_standard_deviation() },
        { first.get_variation(), second.get_variation() },
    };
    for (std::size_t i = 0; i < results.size(); ++i) {
        CAPTURE(i);
        REQUIRE(copy_values(results[i].second) == copy_values(results[i].first));
    }
}

/// Sweep the result option masks that the common flow above does not reach.
///
/// The partial descriptor derived by `get_desc_to_compute` must request a superset
/// of what the user asked for: any statistic left out of it is never written by the
/// init step of `partial_compute`, so `finalize_compute` reads an empty partial
/// table. Mixed masks such as `min | max | sum` used to fall into a branch that
/// dropped min/max from the partial descriptor, which aborted the GPU online flow
/// with "Row count and column count do not match element count in array". The three
/// masks exercised by the common flow (`min | max`, `mean | variance`, all) all
/// happen to avoid that branch, so nothing caught it.
TEMPLATE_LIST_TEST_M(basic_statistics_online_test,
                     "basic_statistics online result option mask sweep",
                     "[basic_statistics][integration][online]",
                     basic_statistics_types) {
    SKIP_IF(this->not_float64_friendly());
    const te::dataframe data =
        GENERATE_DATAFRAME(te::dataframe_builder{ 100, 10 }.fill_normal(-30, 30, 7777),
                           te::dataframe_builder{ 200, 20 }.fill_normal(-30, 30, 7777));

    const std::int64_t nBlocks = GENERATE(1, 3);

    // Every single statistic on its own, plus the mixed masks that cross the
    // min/max and sums groups.
    const bs::result_option_id compute_mode =
        GENERATE_COPY(bs::result_option_id(result_options::min),
                      bs::result_option_id(result_options::max),
                      bs::result_option_id(result_options::sum),
                      bs::result_option_id(result_options::sum_squares),
                      bs::result_option_id(result_options::sum_squares_centered),
                      bs::result_option_id(result_options::mean),
                      bs::result_option_id(result_options::second_order_raw_moment),
                      bs::result_option_id(result_options::variance),
                      bs::result_option_id(result_options::standard_deviation),
                      bs::result_option_id(result_options::variation),
                      result_options::min | result_options::sum,
                      result_options::max | result_options::sum_squares,
                      result_options::min | result_options::max | result_options::sum,
                      result_options::min | result_options::max | result_options::sum_squares,
                      result_options::min | result_options::sum_squares_centered,
                      result_options::max | result_options::variance,
                      result_options::min | result_options::max | result_options::mean);

    this->online_general_checks(data, std::shared_ptr<te::dataframe>{}, compute_mode, nBlocks);
}

// One-row blocks as in scikit-learn's StandardScaler partial_fit stability test, with a larger
// |mean| / std. The gold values are computed from this data in exact rational arithmetic.
TEMPLATE_LIST_TEST_M(basic_statistics_online_test,
                     "basic_statistics online merge of small blocks far from the origin",
                     "[basic_statistics][integration][online]",
                     basic_statistics_types) {
    using float_t = std::tuple_element_t<0, TestType>;
    SKIP_IF(this->not_float64_friendly());
    SKIP_IF((!std::is_same_v<float_t, double>));
    constexpr std::int64_t row_count = 100;
    constexpr std::int64_t column_count = 2;
    static const double data[] = {
        29999999995000.0,   -50000000007777.78, //
        29999999998737.375, -50000000000303.03, //
        30000000002474.746, -49999999992828.28, //
        29999999996111.11,  -50000000005555.555, //
        29999999999848.484, -49999999998080.805, //
        30000000003585.86,  -49999999990606.06, //
        29999999997222.223, -50000000003333.336, //
        30000000000959.598, -49999999995858.586, //
        30000000004696.97,  -50000000008585.86, //
        29999999998333.332, -50000000001111.11, //
        30000000002070.707, -49999999993636.37, //
        29999999995707.07,  -50000000006363.63, //
        29999999999444.445, -49999999998888.89, //
        30000000003181.816, -49999999991414.14, //
        29999999996818.184, -50000000004141.414, //
        30000000000555.555, -49999999996666.664, //
        30000000004292.93,  -50000000009393.94, //
        29999999997929.293, -50000000001919.195, //
        30000000001666.668, -49999999994444.445, //
        29999999995303.03,  -50000000007171.72, //
        29999999999040.402, -49999999999696.97, //
        30000000002777.777, -49999999992222.22, //
        29999999996414.14,  -50000000004949.49, //
        30000000000151.516, -49999999997474.75, //
        30000000003888.89,  -49999999990000.0, //
        29999999997525.254, -50000000002727.27, //
        30000000001262.625, -49999999995252.52, //
        30000000005000.0,   -50000000007979.8, //
        29999999998636.363, -50000000000505.05, //
        30000000002373.74,  -49999999993030.305, //
        29999999996010.1,   -50000000005757.58, //
        29999999999747.477, -49999999998282.83, //
        30000000003484.848, -49999999990808.08, //
        29999999997121.21,  -50000000003535.35, //
        30000000000858.586, -49999999996060.61, //
        30000000004595.96,  -50000000008787.875, //
        29999999998232.324, -50000000001313.13, //
        30000000001969.695, -49999999993838.38, //
        29999999995606.062, -50000000006565.66, //
        29999999999343.434, -49999999999090.91, //
        30000000003080.81,  -49999999991616.164, //
        29999999996717.17,  -50000000004343.44, //
        30000000000454.547, -49999999996868.69, //
        30000000004191.918, -50000000009595.96, //
        29999999997828.28,  -50000000002121.21, //
        30000000001565.656, -49999999994646.46, //
        29999999995202.02,  -50000000007373.734, //
        29999999998939.395, -49999999999898.99, //
        30000000002676.77,  -49999999992424.24, //
        29999999996313.133, -50000000005151.516, //
        30000000000050.504, -49999999997676.766, //
        30000000003787.88,  -49999999990202.02, //
        29999999997424.242, -50000000002929.29, //
        30000000001161.617, -49999999995454.55, //
        30000000004898.99,  -50000000008181.82, //
        29999999998535.355, -50000000000707.07, //
        30000000002272.727, -49999999993232.32, //
        29999999995909.09,  -50000000005959.59, //
        29999999999646.465, -49999999998484.85, //
        30000000003383.84,  -49999999991010.1, //
        29999999997020.203, -50000000003737.375, //
        30000000000757.574, -49999999996262.625, //
        30000000004494.95,  -50000000008989.9, //
        29999999998131.312, -50000000001515.15, //
        30000000001868.688, -49999999994040.41, //
        29999999995505.05,  -50000000006767.68, //
        29999999999242.426, -49999999999292.93, //
        30000000002979.797, -49999999991818.18, //
        29999999996616.16,  -50000000004545.45, //
        30000000000353.535, -49999999997070.71, //
        30000000004090.91,  -50000000009797.98, //
        29999999997727.273, -50000000002323.234, //
        30000000001464.645, -49999999994848.484, //
        29999999995101.01,  -50000000007575.76, //
        29999999998838.383, -50000000000101.01, //
        30000000002575.758, -49999999992626.266, //
        29999999996212.12,  -50000000005353.54, //
        29999999999949.496, -49999999997878.79, //
        30000000003686.867, -49999999990404.04, //
        29999999997323.23,  -50000000003131.31, //
        30000000001060.605, -49999999995656.56, //
        30000000004797.98,  -50000000008383.836, //
        29999999998434.344, -50000000000909.09, //
        30000000002171.72,  -49999999993434.34, //
        29999999995808.082, -50000000006161.62, //
        29999999999545.453, -49999999998686.87, //
        30000000003282.83,  -49999999991212.125, //
        29999999996919.19,  -50000000003939.39, //
        30000000000656.566, -49999999996464.65, //
        30000000004393.938, -50000000009191.92, //
        29999999998030.305, -50000000001717.17, //
        30000000001767.676, -49999999994242.42, //
        29999999995404.04,  -50000000006969.695, //
        29999999999141.414, -49999999999494.95, //
        30000000002878.79,  -49999999992020.2, //
        29999999996515.152, -50000000004747.48, //
        30000000000252.523, -49999999997272.73, //
        30000000003989.9,   -50000000010000.0, //
        29999999997626.26,  -50000000002525.25, //
        30000000001363.637, -49999999995050.51, //
    };
    static const double gold_mean[] = { 30000000000000.0, -50000000000000.0 };
    static const double gold_variance[] = { 8587558.617000388, 34350234.46800155 };

    const auto mode = result_options::mean | result_options::variance;
    const auto desc = this->get_descriptor(mode);
    const auto data_table = homogen_table::wrap(data, row_count, column_count);
    // 100 blocks are the one-row blocks of the scikit-learn test.
    const std::int64_t block_count = GENERATE(100, 15);
    bs::partial_compute_result<> partial;
    for (const auto& block :
         te::split_table_by_rows<float_t>(this->get_policy(), data_table, block_count)) {
        partial = this->partial_compute(desc, partial, block);
    }
    const auto result = this->finalize_compute(desc, partial);
    this->check_compute_result(mode, data_table, table{}, result, 1e-6);
    this->check_for_exception_for_non_requested_results(mode, result);

    this->check_if_close(result.get_variance(),
                         homogen_table::wrap(gold_variance, 1, column_count),
                         "variance",
                         1e-6);
    const auto mean = row_accessor<const double>{ result.get_mean() }.pull();
    for (std::int64_t j = 0; j < column_count; ++j) {
        CAPTURE(block_count, j, mean[j], gold_mean[j]);
        // In units of std, as one ulp of a mean near 3e13 is already about 1e-6 std.
        REQUIRE(std::abs(mean[j] - gold_mean[j]) <= 1e-4 * std::sqrt(gold_variance[j]));
    }
}

} // namespace oneapi::dal::basic_statistics::test
