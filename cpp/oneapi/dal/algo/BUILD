load(
    "@onedal//dev/bazel:dal.bzl",
    "dal_collect_modules",
    "dal_collect_parameters",
    "dal_collect_test_suites",
)

package(default_visibility = ["//visibility:public"])

PARAMETRIZED_ALGOS = [
    "covariance",
    "decision_forest",
    "linear_regression",
    "logistic_regression",
    "pca",
]

ALGOS = [
    "basic_statistics",
    "chebyshev_distance",
    "connected_components",
    "correlation_distance",
    "cosine_distance",
    "dbscan",
    "hdbscan",
    "decision_tree",
    "finiteness_checker",
    "roc_auc",
    "jaccard",
    "kmeans",
    "kmeans_init",
    "knn",
    "linear_kernel",
    "logloss_objective",
    "louvain",
    "minkowski_distance",
    "objective_function",
    "polynomial_kernel",
    "rbf_kernel",
    "sigmoid_kernel",
    "shortest_paths",
    "subgraph_isomorphism",
    "svm",
    "triangle_counting",
] + PARAMETRIZED_ALGOS

dal_collect_modules(
    name = "algo",
    modules = ALGOS,
    root = "@onedal//cpp/oneapi/dal/algo",
)

dal_collect_parameters(
    name = "parameters",
    modules = PARAMETRIZED_ALGOS,
    root = "@onedal//cpp/oneapi/dal/algo",
)

dal_collect_test_suites(
    name = "tests",
    root = "@onedal//cpp/oneapi/dal/algo",
    modules = ALGOS,
)
