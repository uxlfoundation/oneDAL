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
#include <cstdint>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <vector>

#include <nlohmann/json.hpp>

#include "oneapi/dal/test/engine/bench/config.hpp"

namespace oneapi::dal::test::bench {

// Keeps the order of the arguments in the file, which is their order in the case names.
using json = nlohmann::ordered_json;

struct config_request {
    benchmark::internal::Benchmark* b;
    std::string entry;
    std::vector<std::string> names;
};

// A function, as benchmarks of other files are registered during static initialization.
static std::vector<config_request>& get_requests() {
    static std::vector<config_request> requests;
    return requests;
}

/// The values of the dataset arguments; an argument is an index in this list.
static std::vector<std::string>& get_dataset_names() {
    static std::vector<std::string> names;
    return names;
}

/// The objects of an entry, which is one object or a list of them.
static std::vector<json> get_objects(const json& config, const std::string& entry) {
    const auto it = config.find(entry);
    if (it == config.end()) {
        throw std::runtime_error("no entry '" + entry + "'");
    }
    const auto objects = it->is_array() ? it->get<std::vector<json>>() : std::vector<json>{ *it };
    if (objects.empty()) {
        throw std::runtime_error("'" + entry + "' is an empty list");
    }
    for (const auto& object : objects) {
        if (!object.is_object()) {
            throw std::runtime_error("'" + entry + "' has to be an object or a list of objects");
        }
    }
    return objects;
}

/// Replaces "base" with the arguments of that entry; the ones of `args` take precedence.
static std::vector<json> expand_base(const json& config, json args) {
    const auto it = args.find("base");
    if (it == args.end()) {
        return { args };
    }
    if (!it->is_string()) {
        throw std::runtime_error("'base' has to be the name of an entry");
    }
    auto expanded = get_objects(config, it->get<std::string>());
    args.erase("base");
    for (auto& object : expanded) {
        if (object.contains("base")) {
            throw std::runtime_error("the base entry has a 'base' itself");
        }
        object.update(args);
    }
    return expanded;
}

static bool is_dataset_arg(const std::string& name) {
    const std::string suffix = "_dataset";
    return name == "dataset" ||
           (name.size() > suffix.size() &&
            name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0);
}

static std::vector<std::int64_t> get_values(const json& args, const std::string& name) {
    const auto it = args.find(name);
    if (it == args.end()) {
        throw std::runtime_error("no argument '" + name + "'");
    }
    if (!it->is_array() || it->empty()) {
        throw std::runtime_error("'" + name + "' has to be a non-empty list");
    }
    std::vector<std::int64_t> values;
    for (const auto& value : *it) {
        if (is_dataset_arg(name)) {
            if (!value.is_string()) {
                throw std::runtime_error("'" + name + "' has a value " + value.dump() +
                                         ", not a file name");
            }
            auto& names = get_dataset_names();
            const auto file = value.get<std::string>();
            const auto position = std::find(names.begin(), names.end(), file);
            values.push_back(std::distance(names.begin(), position));
            if (position == names.end()) {
                names.push_back(file);
            }
        }
        else if (value.is_boolean()) {
            values.push_back(value.get<bool>());
        }
        else if (value.is_number_integer()) {
            values.push_back(value.get<std::int64_t>());
        }
        else {
            throw std::runtime_error("'" + name + "' has a value " + value.dump() +
                                     ", not an integer or a boolean");
        }
    }
    return values;
}

static void add_args(const config_request& request, const json& args) {
    std::vector<std::vector<std::int64_t>> values;
    for (const auto& name : request.names) {
        values.push_back(get_values(args, name));
    }
    if (args.size() != request.names.size()) {
        throw std::runtime_error("the objects of the list have different arguments");
    }
    request.b->ArgsProduct(values);
}

static void apply_config(config_request& request, const json& config) {
    for (const auto& object : get_objects(config, request.entry)) {
        for (const auto& args : expand_base(config, object)) {
            if (request.names.empty()) {
                for (const auto& item : args.items()) {
                    request.names.push_back(item.key());
                }
                request.b->ArgNames(request.names);
            }
            add_args(request, args);
        }
    }
}

void args_from_config(benchmark::internal::Benchmark* b, const std::string& entry) {
    get_requests().push_back({ b, entry, {} });
}

static const config_request& get_request(const benchmark::State& state) {
    for (const auto& request : get_requests()) {
        if (request.b->GetName() == state.name()) {
            return request;
        }
    }
    throw std::runtime_error(state.name() + " does not take its arguments from a file");
}

bool has_arg(const benchmark::State& state, const std::string& name) {
    const auto& names = get_request(state).names;
    return std::find(names.begin(), names.end(), name) != names.end();
}

std::int64_t get_arg(const benchmark::State& state, const std::string& name) {
    const auto& request = get_request(state);
    const auto& names = request.names;
    const auto it = std::find(names.begin(), names.end(), name);
    if (it == names.end()) {
        throw std::runtime_error(request.entry + ": no argument '" + name + "'");
    }
    return state.range(std::distance(names.begin(), it));
}

std::string get_dataset_name(const benchmark::State& state, const std::string& name) {
    return get_dataset_names().at(get_arg(state, name));
}

void load_config(const std::string& path) {
    if (get_requests().empty()) {
        return;
    }
    if (path.empty()) {
        throw std::runtime_error("Set --bench_config=<file> to the arguments of the benchmarks");
    }
    std::ifstream file{ path };
    if (!file) {
        throw std::runtime_error("Cannot open " + path);
    }
    json config;
    try {
        config = json::parse(file);
    }
    catch (const json::exception& e) {
        throw std::runtime_error(path + ": " + e.what());
    }
    for (auto& request : get_requests()) {
        try {
            apply_config(request, config);
        }
        catch (const std::runtime_error& e) {
            throw std::runtime_error(path + ": " + request.entry + ": " + e.what());
        }
    }
}

} // namespace oneapi::dal::test::bench
