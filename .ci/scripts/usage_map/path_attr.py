#===============================================================================
# Copyright contributors to the oneDAL project
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#===============================================================================

"""path_attr.py <build> -> out-<build>/PATHS.md + paths.json

For every DAAL row tiered T2s or T2m in out-<build>/CANDIDATES.md, attribute each A line
(executed by a real consumer) to the entry path it is reached through:

  oneapi-sk    reached forward from oneapi/dal/algo/X (call graph; other algo
               entries are not crossed) and X is run by sklearnex on CPU
               -> path (a): sklearnex -> oneapi/dal -> DAAL kernel
  oneapi-nosk  reached from oneapi/dal/algo/X, but no sklearnex CPU unit runs X
  daal4py      no oneapi ancestor; only daal4py / daal4py-api / model-builders run it
               -> path (b)/(c): daal4py wrapper or daal4py estimators -> DAAL public API
  sk-other     sklearnex (or workloads) runs it, no oneapi ancestor in the tree
               (entry lies outside the tree, e.g. daal4py C++ called from python)
  gpu-only     only sklearnex-gpu runs it (GPU build; host DAAL code, not in CPU graph)

Lines: A lines of the CANDIDATES row are re-derived exactly as report2.py does
(union of REAL unit line sets, GPU units folded in) and checked against the row.
Line -> entry category uses the owning function (functions.csv start lines).
Public-API layer (heuristic, reported only): include/ headers and
*types/input/result/parameter/container/dispatcher/iface sources.

Verdict per row, "deprecate daal4py wrapper + DAAL public API, keep kernel":
  confirmed  every A line has an oneapi ancestor that sklearnex runs
  not-safe   some A lines lose their only entry (daal4py / sk-other lines)
  unclear    no line lost, but some have no static entry evidence (gpu-only, oneapi-nosk, other,
             sk-internal, sk-nopath)

Bridges B1-B7 are hand-written sklearnex -> daal4py links, each site re-read and regex-checked.
Live bridges are attached to the rows they cover ("bridges" in paths.json).
Read-only on the workdir (USAGE_MAP_WORK, default cwd); writes only into out-<build>/.
candidates.py reads paths.json: confirmed -> "T2s deprecate API now"; not-safe with no bridge and no sk-public
loss -> "T2d deprecate daal4py API"; the rest -> "T2m migrate sklearnex first".
"""
import csv
import gzip
import json
import os
import re
import subprocess
import sys
from collections import Counter, defaultdict, deque, namedtuple
from functools import lru_cache

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from usage_consts import CPU, FILTERED, PUBLIC, REAL, SRC_ROOT, U, area, load_units  # noqa: E402

B = sys.argv[1] if len(sys.argv) > 1 else "cov2"
OUT = os.path.join(U, f"out-{B}")
SKX = os.path.join(U, "sklearnex-2026.1")
SK_CPU = {"sklearnex", "workloads"}
D4P_CPU = {"daal4py", "model-builders"}
CPU_REAL = SK_CPU | D4P_CPU
D4P = D4P_CPU | {"daal4py-api"}
BRIDGE_CATEGORIES = ("sk-other", "sk+daal4py-no-oneapi")
# DAAL batch-dispatch sources: the public layer that daal4py calls into (not kernels)
PUB_SRC = re.compile(r"^cpp/daal/src/algorithms/[^/]+/[^/]*batch[^/]*\.(cpp|i)$")
PUB_RE = re.compile(r"(^cpp/daal/include/)|(/[^/]*(types|input|result|parameter|container|dispatcher|iface|interface)[^/]*\.(h|cpp|i)$)")


def load(p):
    with gzip.open(p, "rt") as fh:
        return json.load(fh)


def oneapi_algo(f):
    if f and f.startswith("cpp/oneapi/dal/algo/"):
        return f.split("/")[4]
    return None


def load_time_lines(f):
    """Serialization-registration lines (report2.load_time): excluded from GPU hits."""
    try:
        src = open(os.path.join(U, "oneDAL-gpu", f), errors="replace").read().splitlines()
    except OSError:
        return set()
    return {i + 1 for i, t in enumerate(src) if t.lstrip().startswith("__DAAL_REGISTER_SERIALIZATION_CLASS")}


def candidate_rows():
    # T2m and T2d are included too: a re-run after candidates.py split the T2s rows must see all of them
    rows = []
    for line in open(os.path.join(OUT, "CANDIDATES.md")):
        c = [x.strip() for x in line.strip().strip("|").split("|")]
        if len(c) >= 7 and c[0].startswith(("T2s", "T2m", "T2d")):
            rows.append(dict(api=c[1], comp=c[2], sub=c[3], lines=int(c[4]), A=int(c[5]), P=int(c[6])))
    return rows


def load_graph(functions):
    raw_graph = load(f"{U}/data/{B}/callgraph.json.gz")
    # Constructor and destructor aliases can differ in mangled name.
    # Resolve missing names with c++filt and join on the CPU-normalized demangled name.
    nid_of = {m: (f, CPU.sub("CPU", d)) for m, (f, _, d) in functions.items()}
    dem2nid = defaultdict(set)
    for nid in set(nid_of.values()):
        dem2nid[nid[1]].add(nid)
    missing = sorted({n for caller, callees in raw_graph.items() for n in [caller, *callees] if n not in nid_of})
    demangled = subprocess.run(["c++filt"], input="\n".join(missing), capture_output=True, text=True).stdout.splitlines()
    aliases = {m: dem2nid.get(CPU.sub("CPU", d), set()) for m, d in zip(missing, demangled)}

    def nodes(name):
        return [nid_of[name]] if name in nid_of else aliases.get(name, ())

    graph = defaultdict(set)
    reverse = defaultdict(set)
    alias_edges = 0
    for caller, callees in raw_graph.items():
        for source in nodes(caller):
            for callee in callees:
                for target in nodes(callee):
                    if source != target:
                        graph[source].add(target)
                        reverse[target].add(source)
                        alias_edges += callee not in nid_of
    print("callgraph: nodes", len(set(graph) | set(reverse)), "edges", sum(map(len, graph.values())), "via alias", alias_edges)
    return graph, reverse


def load_functions():
    with open(os.path.join(OUT, "functions.csv")) as fh:
        functions = list(csv.DictReader(fh))
    by_file = defaultdict(list)
    for record in functions:
        record["groups_l"] = record["groups"].split("+") if record["groups"] else []
        record["nid"] = (record["file"], record["function"])
        by_file[record["file"]].append((int(record["line"]), record))
    for starts in by_file.values():
        starts.sort(key=lambda item: item[0])
    return functions, by_file


def gpu_unit_names():
    return [name for name in sorted(os.listdir(f"{U}/data/gpu")) if name.startswith("gpu_")]


def load_group_lines(units, gpu_names):
    group_lines = {g: defaultdict(set) for g in REAL + PUBLIC + FILTERED}
    for uid, unit in units.items():
        path = f"{U}/data/{B}/{uid}.json.gz"
        if os.path.exists(path):
            for f, lines in load(path)["lines"].items():
                group_lines[unit["consumer"]][f] |= set(lines)
    for name in gpu_names:
        for f, lines in load(f"{U}/data/gpu/{name}")["lines"].items():
            group_lines["sklearnex-gpu"][f] |= set(lines) - load_time_lines(f)
    return group_lines


def line_sets(universe, group_lines):
    real = {}
    public = {}
    for f, lines in universe.items():
        real[f] = set().union(*(group_lines[g].get(f, set()) for g in REAL)) & lines
        public[f] = set().union(*(group_lines[g].get(f, set()) for g in PUBLIC)) & lines - real[f]
    return real, public


def load_unit_hits(units, gpu_names, real_lines):
    consumers = {}
    hits = {}
    for uid, unit in units.items():
        path = f"{U}/data/{B}/{uid}.json.gz"
        if not os.path.exists(path):
            continue
        label = unit.get("id") or uid
        consumers[label] = unit["consumer"]
        hits[label] = {(f, line) for f, lines in load(path)["lines"].items() if f in real_lines
                       for line in lines if line in real_lines[f]}

    gpu_registration_lines = lru_cache(maxsize=None)(load_time_lines)
    for name in gpu_names:
        data = load(f"{U}/data/gpu/{name}")
        label = name[:-len(".json.gz")] if name.endswith(".json.gz") else name
        consumers[label] = "sklearnex-gpu"
        hits[label] = {(f, line) for f, lines in data["lines"].items() if f in real_lines
                       for line in lines if line in real_lines[f] and line not in gpu_registration_lines(f)}
    return consumers, hits


LineCoverage = namedtuple("LineCoverage", ["by_group", "real", "public", "unit_consumers", "unit_hits"])


def load_line_coverage(universe):
    units = {u["uid"]: u for u in load_units(B)}
    gpu_names = gpu_unit_names()
    group_lines = load_group_lines(units, gpu_names)
    real, public = line_sets(universe, group_lines)
    unit_consumers, unit_hits = load_unit_hits(units, gpu_names, real)
    return LineCoverage(group_lines, real, public, unit_consumers, unit_hits)


def label_oneapi_paths(graph, reverse):
    sources = defaultdict(list)
    for nid in list(reverse) + list(graph):
        algo = oneapi_algo(nid[0])
        if algo:
            sources[algo].append(nid)
    labels = defaultdict(set)
    for algo, nodes in sources.items():
        seen = set(nodes)
        stack = list(nodes)
        while stack:
            for target in graph.get(stack.pop(), ()):
                if target in seen:
                    continue
                # Other oneAPI algorithm entries belong to their own traversal.
                target_algo = oneapi_algo(target[0])
                if target_algo is not None and target_algo != algo:
                    continue
                seen.add(target)
                stack.append(target)
                labels[target].add(algo)
    return labels


def sklearnex_algorithms(functions):
    algos = set()
    for record in functions:
        algo = oneapi_algo(record["file"])
        if algo and "sklearnex" in record["groups_l"]:
            algos.add(algo)
    return algos


def function_category(record, labels, sklearnex_algos):
    groups = set(record["groups_l"])
    if "sklearnex-gpu" in groups and not (groups & CPU_REAL):
        return "gpu-only"
    entries = labels.get(record["nid"], set())
    if entries & sklearnex_algos:
        return "oneapi-sk"
    if entries:
        return "oneapi-nosk"
    if groups & D4P:
        return "daal4py"
    if groups & SK_CPU:
        return "sk-other"
    return "other"


def owner(by_file, f, line):
    best = None
    for start, record in by_file.get(f, []):
        if start > line:
            break
        best = record
    return best


def is_public_source(f):
    return bool(PUB_RE.search(f) or PUB_SRC.search(f))


def reachable_nodes(graph, sources, block_public):
    seen = set(sources)
    queue = deque(sources)
    while queue:
        node = queue.popleft()
        for target in graph.get(node, ()):
            if target in seen or (block_public and is_public_source(target[0])):
                continue
            seen.add(target)
            queue.append(target)
    return seen


def bridge_reachability(graph, sk_nodes, key):
    # Exclude oneAPI entry points and callers that belong to the candidate row.
    outside = [n for n in sk_nodes if area(n[0]) != key and oneapi_algo(n[0]) is None]
    return dict(all=reachable_nodes(graph, outside, False),
                np=reachable_nodes(graph, [n for n in outside if not is_public_source(n[0])], True))


def bridge_category(nid, reach):
    if nid in reach["np"]:
        return "sk-internal"
    if nid in reach["all"]:
        return "sk-public"
    return "sk-nopath"


def line_category(record, sk_hit, d4p_hit, oneapi_entries, hit_groups):
    if record is None:
        return "unowned"
    if sk_hit and oneapi_entries:
        return "oneapi-sk"
    if sk_hit and d4p_hit:
        return "sk+daal4py-no-oneapi"
    if sk_hit:
        return "sk-other"
    if d4p_hit:
        return "daal4py"
    if "sklearnex-gpu" in hit_groups:
        return "gpu-only"
    return "other"


def real_line_hits(files, coverage):
    for f in files:
        for line in coverage.real[f]:
            yield f, line, {g for g in REAL if line in coverage.by_group[g].get(f, ())}


def attribute_lines(files, coverage, by_file, labels, sklearnex_algos, reach):
    line_counts = Counter()
    entry_counts = Counter()
    d4p_counts = Counter()
    public_counts = Counter()
    bridge = defaultdict(Counter)
    category_lines = defaultdict(set)
    owners = defaultdict(Counter)
    for f, line, hit_groups in real_line_hits(files, coverage):
        record = owner(by_file, f, line)
        oneapi_entries = labels.get(record["nid"], set()) & sklearnex_algos if record else set()
        sk_hit = bool(hit_groups & SK_CPU)
        d4p_groups = hit_groups & D4P_CPU
        category = line_category(record, sk_hit, bool(d4p_groups), oneapi_entries, hit_groups)
        line_counts[category] += 1
        category_lines[category].add((f, line))
        if record is not None:
            owners[category][record["function"][:110]] += 1
        if category in BRIDGE_CATEGORIES:
            bridge[category][bridge_category(record["nid"], reach)] += 1
        if category == "oneapi-sk":
            entry_counts.update(sorted(oneapi_entries))
        if d4p_groups and not sk_hit:
            d4p_counts["+".join(sorted(d4p_groups))] += 1
        if PUB_RE.search(f):
            public_counts[category] += 1
    return dict(line_cats=dict(line_counts), pub_line_cats=dict(public_counts),
                oneapi_entries=dict(entry_counts.most_common(8)), daal4py_groups=dict(d4p_counts),
                bridge={c: dict(v) for c, v in bridge.items()},
                units_by_cat=count_units_by_category(category_lines, coverage),
                owner_examples={c: v.most_common(3) for c, v in owners.items()})


def count_units_by_category(category_lines, coverage):
    counts = {}
    for category, lines in category_lines.items():
        consumers = Counter(coverage.unit_consumers[label] for label, hits in coverage.unit_hits.items() if hits & lines)
        counts[category] = dict(sorted(consumers.items()))
    return counts


def attribute_candidates(functions, by_file, graph, labels, coverage):
    sklearnex_algos = sklearnex_algorithms(functions)
    function_counts = defaultdict(Counter)
    for record in functions:
        if record["class"] == "A":
            key = (record["api"], record["component"], record["sub"])
            function_counts[key][function_category(record, labels, sklearnex_algos)] += 1
    sk_nodes = [r["nid"] for r in functions if set(r["groups_l"]) & SK_CPU]
    out = []
    for row in candidate_rows():
        key = (row["api"], row["comp"], row["sub"])
        files = [f for f in coverage.real if area(f) == key]
        reach = bridge_reachability(graph, sk_nodes, key)
        attribution = attribute_lines(files, coverage, by_file, labels, sklearnex_algos, reach)
        counts = function_counts[key]
        out.append(dict(row, A_check=sum(len(coverage.real[f]) for f in files),
                        P_check=sum(len(coverage.public[f]) for f in files), fns=sum(counts.values()),
                        fn_cats=dict(counts), **attribution))
    return out


def set_verdict(row):
    lc = row["line_cats"]
    br = row["bridge"]
    sk_pub = sum(br.get(c, {}).get("sk-public", 0) for c in BRIDGE_CATEGORIES)
    sk_int = sum(br.get(c, {}).get("sk-internal", 0) + br.get(c, {}).get("sk-nopath", 0)
                 for c in BRIDGE_CATEGORIES)
    row["lost_breakdown"] = {"daal4py-only": lc.get("daal4py", 0), "sk-public": sk_pub}
    row["lost_lines"] = lc.get("daal4py", 0) + sk_pub
    row["unknown_lines"] = sum(lc.get(k, 0) for k in ("gpu-only", "unowned", "other", "oneapi-nosk")) + sk_int
    row["kept_lines"] = lc.get("oneapi-sk", 0)
    row["verdict"] = ("not-safe" if row["lost_lines"] else "unclear" if row["unknown_lines"] else "confirmed")
    row["A_match"] = row["A_check"] == row["A"]
    row["P_match"] = row["P_check"] == row["P"]


def write_results(out):
    for row in out:
        set_verdict(row)
    bridges = check_bridges()
    for row in out:
        keys = {row["comp"], f"{row['comp']}/{row['sub']}"}
        row["bridges"] = [b["id"].split()[0] for b in bridges
                          if b["status"].startswith("live") and b["check_ok"] and keys & set(b["keys"])]
    with open(os.path.join(OUT, "paths.json"), "w") as fh:
        json.dump({"rows": out, "bridges": bridges}, fh, indent=1)
    write_md(out)
    write_bridges(bridges)
    for row in out:
        print(row["comp"], row["sub"], "A", row["A"], row["A_check"], "P", row["P"], row["P_check"],
              dict(row["line_cats"]), row["verdict"])


def main():
    os.makedirs(OUT, exist_ok=True)
    universe = load(f"{U}/data/{B}/universe.json.gz")
    lines = {f: set(v) for f, v in universe["lines"].items()}
    for f, v in load(f"{U}/data/gpu/universe.json.gz")["lines"].items():
        lines.setdefault(f, set()).update(v)
    graph, reverse = load_graph(universe["functions"])
    functions, by_file = load_functions()
    coverage = load_line_coverage(lines)
    labels = label_oneapi_paths(graph, reverse)
    write_results(attribute_candidates(functions, by_file, graph, labels, coverage))


# Hand-written daal4py bridges, each checked by check_bridges(); DAAL headers are checked under USAGE_MAP_SRC.
# The daal4py C++ sources are not in the checkout: each bridge's keys (the rows it covers) are set by hand.
BRIDGES = [
    dict(id="B1 sklearn.metrics.pairwise_distances (cosine, correlation)",
         sk=[("sklearnex/metrics/pairwise.py", 17, r"import pairwise_distances")],
         sk_dispatch=("sklearnex/dispatcher.py", 269, r"sklearn\.metrics\.pairwise_distances"),
         d4p=[("daal4py/sklearn/metrics/_pairwise.py", 67, r"daal4py\.cosine_distance"),
              ("daal4py/sklearn/metrics/_pairwise.py", 74, r"daal4py\.correlation_distance"),
              ("daal4py/sklearn/metrics/_pairwise.py", 139, r"return _daal4py_cosine_distance_dense")],
         daal=["cpp/daal/include/algorithms/distance/cosine_distance.h",
               "cpp/daal/include/algorithms/distance/correlation_distance.h"],
         keys=["cordistance", "cosdistance"],
         rows="cordistance, cosdistance", status="live",
         note="Gate in _pairwise_distances (_pairwise.py:83-141): metric in {cosine, correlation}, Y is None, "
              "dense float64 input; otherwise sklearn fallback."),
    dict(id="B2 ElasticNet / Lasso (sklearnex re-exports the daal4py classes)",
         sk=[("sklearnex/linear_model/coordinate_descent.py", 18,
              r"from daal4py\.sklearn\.linear_model import ElasticNet, Lasso")],
         d4p=[("daal4py/sklearn/linear_model/_coordinate_descent.py", 190, r"daal4py\.optimization_solver_mse"),
              ("daal4py/sklearn/linear_model/_coordinate_descent.py", 195,
               r"daal4py\.optimization_solver_coordinate_descent"),
              ("daal4py/sklearn/linear_model/_coordinate_descent.py", 218, r"daal4py\.elastic_net_training"),
              ("daal4py/sklearn/linear_model/_coordinate_descent.py", 385, r"daal4py\.lasso_regression_training")],
         daal=["cpp/daal/include/algorithms/elastic_net/elastic_net_training_batch.h",
               "cpp/daal/include/algorithms/lasso_regression/lasso_regression_training_batch.h",
               "cpp/daal/include/algorithms/optimization_solver/coordinate_descent/coordinate_descent_batch.h",
               "cpp/daal/include/algorithms/optimization_solver/objective_function/mse_batch.h"],
         keys=["elastic_net", "lasso_regression", "optimization_solver/coordinate_descent",
               "optimization_solver/include"],
         rows="elastic_net, lasso_regression, optimization_solver (coordinate_descent, include)", status="live",
         note="_coordinate_descent.py:584-590: when the daal4py fit returns None the sklearn fit runs instead."),
    dict(id="B3 LogisticRegressionCV (sklearnex.preview, opt-in)",
         sk=[("sklearnex/preview/linear_model/logistic_regression.py", 36,
              r"fit = _daal4py_LogisticRegressionCV\.fit")],
         d4p=[("daal4py/sklearn/linear_model/logistic_path.py", 477, r"def daal4py_fit_cv"),
              ("daal4py/sklearn/linear_model/logistic_path.py", 897, r"def logistic_regression_path_dispatcher"),
              ("daal4py/sklearn/linear_model/logistic_path.py", 1027, r"logistic_regression_path_d4p\("),
              ("daal4py/sklearn/linear_model/logistic_path.py", 311, r"func = _daal4py_loss_and_grad")],
         daal=["cpp/daal/include/algorithms/optimization_solver/objective_function/logistic_loss_batch.h",
               "cpp/daal/include/algorithms/optimization_solver/objective_function/cross_entropy_loss_batch.h"],
         keys=["logistic_regression/include", "objective_function/logistic_loss",
               "objective_function/cross_entropy_loss"],
         rows="logistic_regression (include), objective_function (logistic_loss, cross_entropy_loss)",
         status="live (guard daal >= 2024.1, sklearnex/preview/linear_model/logistic_regression.py:19)",
         note="daal4py_fit_cv:477 patches _logistic_regression_path and runs the sklearn fit; the patched path "
              "reaches logistic_regression_path_dispatcher:897, which calls logistic_regression_path_d4p (:1027)."),
    dict(id="B4 LogisticRegression (non-preview)",
         sk=[("sklearnex/linear_model/logistic_regression.py", 26, r"if daal_check_version\(\(2024, \"P\", 1\)\)")],
         d4p=[("sklearnex/linear_model/logistic_regression.py", 612,
               r"LogisticRegression = _daal4py_LogisticRegression")],
         daal=[], keys=["logistic_regression"], rows="logistic_regression -", status="guarded-out",
         note="daal4py LogisticRegression is assigned only in the else branch (line 611) of the daal >= 2024.1 check."),
    dict(id="B5 Ridge / KMeans / PCA fallbacks",
         sk=[("sklearnex/linear_model/ridge.py", 21, r"if daal_check_version\(\(2024, \"P\", 600\)\)"),
             ("sklearnex/cluster/k_means.py", 21, r"if daal_check_version\(\(2023, \"P\", 200\)\)"),
             ("sklearnex/decomposition/pca.py", 21, r"if daal_check_version\(\(2024, \"P\", 100\)\)")],
         d4p=[("sklearnex/linear_model/ridge.py", 417, r"from daal4py\.sklearn\.linear_model import Ridge"),
              ("sklearnex/cluster/k_means.py", 552, r"from daal4py\.sklearn\.cluster import KMeans"),
              ("sklearnex/decomposition/pca.py", 555, r"from daal4py\.sklearn\.decomposition import PCA")],
         daal=[], keys=["ridge_regression", "kmeans", "pca"], rows="ridge_regression, kmeans, pca",
         status="guarded-out",
         note="daal4py imports sit in else branches of the version guards (ridge.py:416, k_means.py:551, pca.py:554)."),
    dict(id="B6 SVC (daal4py)",
         sk=[("sklearnex/svm/__init__.py", 19, r"if daal_check_version\(\(2021, \"P\", 300\)\)")],
         d4p=[("sklearnex/svm/__init__.py", 24, r"from daal4py\.sklearn\.svm import SVC")],
         daal=[], keys=["svm"], rows="svm", status="guarded-out", note="Else branch only when daal < 2021.3.0."),
    dict(id="B7 mahalanobis (covariance)",
         sk=[("sklearnex/covariance/incremental_covariance.py", 51,
              r"partial\(pairwise_distances, metric=\"mahalanobis\"\)"),
             ("sklearnex/preview/covariance/covariance.py", 47,
              r"partial\(pairwise_distances, metric=\"mahalanobis\"\)")],
         d4p=[("daal4py/sklearn/metrics/_pairwise.py", 83, r"def _pairwise_distances")],
         daal=[], keys=["covariance"], rows="covariance -, covariance include", status="no DAAL path",
         note="_pairwise_distances gates on metric in {cosine, correlation}; mahalanobis fails the gate and goes to "
              "_sklearn_pairwise_distances. No DAAL kernel is reached through this route."),
]


def check_bridges():
    res = []
    for b in BRIDGES:
        ok = True
        sites = []
        for path, ln, rx in b["sk"] + b["d4p"] + ([b["sk_dispatch"]] if "sk_dispatch" in b else []):
            text = open(os.path.join(SKX, path), encoding="utf-8").read().splitlines()
            # the regex must match the cited line or one within 3 lines of it
            hit = [i + 1 for i in range(max(0, ln - 4), min(len(text), ln + 3)) if re.search(rx, text[i])]
            ok &= bool(hit)
            tag = "ok" if hit else "MISMATCH"
            sites.append(f"{path}:{ln} {tag}" + (f" (matched {hit[0]})" if hit else ""))
        hdr = []
        for h in b["daal"]:
            e = os.path.exists(os.path.join(SRC_ROOT, h))
            ok &= e
            hdr.append(f"{h} {'ok' if e else 'MISSING'}")
        res.append(dict(b, sites=sites, headers=hdr, check_ok=ok))
    return res


def write_bridges(res):
    L = ["", "## daal4py bridges (hand-written; each site re-read and regex-checked by the script)", "",
         "| bridge | sklearnex site | daal4py site(s) | DAAL headers (source tree) | rows | status | check |",
         "|---|---|---|---|---|---|---|"]
    for b in res:
        L.append(f"| {b['id']} | {'; '.join(s for s in b['sites'] if s.startswith('sklearnex')) or '-'} | "
                 f"{'; '.join(s for s in b['sites'] if s.startswith('daal4py')) or '-'} | "
                 f"{'; '.join(b['headers']) or '-'} | {b['rows']} | {b['status']} | "
                 f"{'ok' if b['check_ok'] else 'FAIL'} |")
    L += ["", "Notes:", ""] + [f"- {b['id']}: {b['note']}" for b in res]
    with open(os.path.join(OUT, "PATHS.md"), "a") as fh:
        fh.write("\n".join(L) + "\n")


def write_md(out):
    L = [f"# Entry-path attribution, build {B}", "",
         f"Generated by `path_attr.py`. Per DAAL row of `out-{B}/CANDIDATES.md` tiered T2s or T2m, each A line is attributed",
         "to the entry path real consumers reach it through (line -> owning function, functions.csv starts).",
         "`A ok`/`P ok` = the re-derived line counts equal the CANDIDATES row.", "",
         "Paths: **oneapi-sk** = (a) sklearnex -> oneapi/dal algo run by sklearnex -> DAAL kernel; "
         "**daal4py** = only daal4py / daal4py-api / model-builders run it, no oneapi ancestor (path b/c); "
         "**sk+daal4py-no-oneapi** / **sk-other** = sklearnex runs it, no in-tree oneapi ancestor; "
         "**gpu-only** = sklearnex-gpu only; **unowned** = line-to-function attribution failed.", "",
         "Verdict: **not-safe** if an A line is lost when the wrapper goes (daal4py-only, or sklearnex-run and "
         "reachable only through the DAAL public layer); **unclear** if an A line has no static evidence either way "
         "(sk-internal, sk-nopath, gpu-only, other); **confirmed** otherwise (includes rows with 0 A lines).", "",
         "| comp | sub | lines | A | P | A ok | P ok | oneapi-sk | daal4py | sk-public | sk-internal | sk-nopath | gpu-only | other | verdict | bridges |",
         "|---|---|---:|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|"]
    for o in out:
        lc = o["line_cats"]
        br = o["bridge"]

        def bsum(st):
            return sum(br.get(c, {}).get(st, 0) for c in BRIDGE_CATEGORIES)
        other = sum(lc.get(k, 0) for k in ("unowned", "other", "oneapi-nosk"))
        L.append(f"| {o['comp']} | {o['sub']} | {o['lines']} | {o['A']} | {o['P']} | "
                 f"{'yes' if o['A_match'] else 'NO'} | {'yes' if o['P_match'] else 'NO'} | "
                 f"{lc.get('oneapi-sk', 0)} | {lc.get('daal4py', 0)} | {bsum('sk-public')} | "
                 f"{bsum('sk-internal')} | {bsum('sk-nopath')} | {lc.get('gpu-only', 0)} | {other} | "
                 f"{o['verdict']} | {', '.join(o['bridges']) or '-'} |")
    vc = Counter(o["verdict"] for o in out)
    L += ["", f"Counts over {len(out)} rows: " + ", ".join(f"{k} {vc[k]}" for k in ("confirmed", "not-safe", "unclear")) + ".", "",
          "Limits and corrections (read before using the verdicts):", "",
          "- Entry path (a) is the only path with a source-verified oneapi route: `oneapi-sk` lines. Where "
          "`oneapi-sk` is 0 and the row is `not-safe`, the wrapper is the only sklearnex route found (rows "
          "cordistance, cosdistance, elastic_net, lasso_regression, optimization_solver coordinate_descent, "
          "logistic_regression include via preview CV). Those verdicts are backed by bridges B1-B3, not only by the graph.",
          "- The graph is direct calls only. DAAL dispatches through virtual `ContainerIface`/`Batch` objects and "
          "daal4py is Python-side, so `sk-nopath` lines are unresolved, not proof of no sklearnex path. Those lines "
          "make a row `unclear` unless a daal4py-only line already makes it `not-safe`.",
          "- `sk-internal` / `sk-public` use sklearnex-run functions of other components as sources. Same-component "
          "callers are excluded so a kernel does not count as its own entry.",
          "- Earlier claim retracted: covariance mahalanobis is NOT a DAAL path. `_pairwise_distances` gates on "
          "cosine/correlation and falls back to sklearn for mahalanobis (bridge B7).",
          "- B4, B5, B6 (LogisticRegression, Ridge, KMeans, PCA, SVC daal4py fallbacks) are guarded out for daal "
          "2026.1 and contribute no lines.", ""]
    L += ["## Evidence per row", ""]
    for o in out:
        L.append(f"### {o['comp']} / {o['sub']} (A={o['A']}, verdict {o['verdict']})")
        L.append("")
        L.append(f"- lost: daal4py-only {o['lost_breakdown']['daal4py-only']}, sk-public "
                 f"{o['lost_breakdown']['sk-public']}; kept (oneapi-sk) {o['kept_lines']}; "
                 f"unknown {o['unknown_lines']}")
        for c in ("oneapi-sk", "daal4py", "sk+daal4py-no-oneapi", "sk-other", "gpu-only", "other", "unowned"):
            if o["line_cats"].get(c):
                ex = "; ".join(f"`{n}` ({k})" for n, k in o["owner_examples"].get(c, [])) or "-"
                un = ", ".join(f"{k} {v}" for k, v in o["units_by_cat"].get(c, {}).items()) or "-"
                L.append(f"- {c}: {o['line_cats'][c]} lines; units [{un}]; owners: {ex}")
        if o["oneapi_entries"]:
            L.append(f"- oneapi entry algos: {o['oneapi_entries']}")
        L.append("")
    open(os.path.join(OUT, "PATHS.md"), "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
