"""Wholesale customer segmentation with K-Means on log-transformed spending.

Pipeline
--------
1. Load the UCI Wholesale customers data (440 rows).
2. Transform the six annual spending columns with ``log1p`` and standardise
   them. The raw columns are strongly right-skewed (skewness 2.6 to 11.2), and
   without the log transform K-Means isolates a handful of extreme customers.
3. For every k in ``2..max_k`` compute the silhouette score, the smallest
   cluster share and the bootstrap stability: K-Means is refitted on bootstrap
   resamples, every refitted model labels all customers, and the adjusted Rand
   index (ARI) with the full-data clustering is averaged.
4. Select k: among the k whose smallest cluster holds at least 5% of the
   customers and whose mean bootstrap ARI is at least 0.75, take the one with
   the highest silhouette score (fallbacks are recorded in the metrics file).
5. Describe each segment only with computed statistics of dataset columns:
   median spending relative to the overall median, and the Channel and Region
   composition.

``python -m src.segmentation`` writes the segmented CSV, ``reports/metrics.json``
and ``reports/cluster_profiles.csv``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = ROOT / "data" / "Wholesale_customers_data.csv"
DEFAULT_OUTPUT_PATH = ROOT / "data" / "segmented_customers.csv"
DEFAULT_REPORTS_DIR = ROOT / "reports"
# Official UCI copy; byte-identical to data/Wholesale_customers_data.csv.
UCI_DATA_URL = "https://archive.ics.uci.edu/static/public/292/data.csv"
UCI_DATA_SHA256 = "c3d018c643565b85cee733c4a2ac76dd76e080e857cb23f0ccfcc2e15a6c17ef"

SPENDING_COLUMNS = [
    "Fresh",
    "Milk",
    "Grocery",
    "Frozen",
    "Detergents_Paper",
    "Delicassen",
]
CHANNELS = {1: "Horeca", 2: "Retail"}
REGIONS = {1: "Lisbon", 2: "Oporto", 3: "Other"}

RANDOM_STATE = 42
N_INIT = 10
MAX_K = 8
N_BOOTSTRAP = 100
MIN_CLUSTER_SHARE = 0.05
MIN_BOOTSTRAP_ARI = 0.75
# A segment is "high" in a category when its median is at least 1.5 times the
# overall median, and "low" when it is at most 1/1.5 of it.
RELATIVE_SPEND_THRESHOLD = 1.5


def download_data(destination: Path, url: str = UCI_DATA_URL) -> Path:
    """Download the UCI CSV to ``destination`` after checking its SHA-256."""
    with urlopen(url, timeout=60) as response:
        content = response.read()
    digest = hashlib.sha256(content).hexdigest()
    if digest != UCI_DATA_SHA256:
        raise ValueError(f"{url} has SHA-256 {digest}, expected {UCI_DATA_SHA256}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(content)
    return destination


def load_data(file_path: str | Path = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Load the dataset from ``file_path``.

    If the default ``data/Wholesale_customers_data.csv`` is missing, it is
    downloaded from the UCI repository. A custom path that does not exist is an
    error.
    """
    path = Path(file_path)
    if not path.exists():
        if path.resolve() != DEFAULT_DATA_PATH.resolve():
            raise FileNotFoundError(f"{path} not found")
        print(f"[WARN] {path} not found; downloading {UCI_DATA_URL}")
        download_data(path, url=UCI_DATA_URL)
    return pd.read_csv(path)


def make_transformer() -> Pipeline:
    """``log1p`` followed by standardisation."""
    return make_pipeline(
        FunctionTransformer(np.log1p, feature_names_out="one-to-one"), StandardScaler()
    )


def preprocess_data(
    df: pd.DataFrame, feature_cols: Sequence[str] | None = None
) -> tuple[pd.DataFrame, np.ndarray, Pipeline, list[str]]:
    """Return raw features, transformed features, the fitted transformer and the columns.

    Channel and Region are not used for clustering; they are used afterwards to
    describe the segments.
    """
    feature_cols = list(SPENDING_COLUMNS if feature_cols is None else feature_cols)
    missing = [c for c in feature_cols if c not in df.columns]
    if missing:
        raise ValueError(f"missing columns: {missing}")
    X = df[feature_cols].copy()
    if (X < 0).any().any():
        raise ValueError("spending values must be non-negative for log1p")
    transformer = make_transformer()
    X_scaled = transformer.fit_transform(X)
    return X, X_scaled, transformer, feature_cols


def train_kmeans(
    X_scaled: np.ndarray, n_clusters: int = 2, random_state: int = RANDOM_STATE
) -> KMeans:
    """Fit K-Means with ``n_init=10`` restarts."""
    return KMeans(n_clusters=n_clusters, n_init=N_INIT, random_state=random_state).fit(X_scaled)


def order_labels_by_size(labels: np.ndarray) -> np.ndarray:
    """Relabel clusters so that 0 is the largest (ties: original label order)."""
    counts = np.bincount(labels)
    order = sorted(range(len(counts)), key=lambda c: (-counts[c], c))
    mapping = np.empty(len(counts), dtype=int)
    mapping[order] = np.arange(len(counts))
    return mapping[labels]


def bootstrap_stability(
    X_scaled: np.ndarray,
    n_clusters: int,
    n_bootstrap: int = N_BOOTSTRAP,
    random_state: int = RANDOM_STATE,
    reference: np.ndarray | None = None,
) -> np.ndarray:
    """ARI between the full-data clustering and clusterings of bootstrap resamples.

    Each bootstrap model is fitted on a resample (rows drawn with replacement)
    and then labels every customer, so all ARIs compare labelings of the same
    440 customers.
    """
    if reference is None:
        reference = train_kmeans(X_scaled, n_clusters, random_state).labels_
    rng = np.random.default_rng(random_state)
    n = len(X_scaled)
    scores = np.empty(n_bootstrap)
    for b in range(n_bootstrap):
        idx = rng.integers(0, n, n)
        model = train_kmeans(X_scaled[idx], n_clusters, random_state=random_state + b + 1)
        scores[b] = adjusted_rand_score(reference, model.predict(X_scaled))
    return scores


def evaluate_clusters(
    X_scaled: np.ndarray,
    max_k: int = MAX_K,
    n_bootstrap: int = N_BOOTSTRAP,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Inertia, silhouette, cluster sizes and bootstrap ARI for k = 2..max_k."""
    if max_k < 2:
        raise ValueError("max_k must be >= 2")
    rows = []
    for k in range(2, max_k + 1):
        model = train_kmeans(X_scaled, k, random_state)
        sizes = np.bincount(model.labels_, minlength=k)
        ari = bootstrap_stability(X_scaled, k, n_bootstrap, random_state, model.labels_)
        rows.append(
            {
                "k": k,
                "inertia": float(model.inertia_),
                "silhouette": float(silhouette_score(X_scaled, model.labels_)),
                "min_cluster_share": float(sizes.min() / len(X_scaled)),
                "cluster_sizes": sorted(sizes.tolist(), reverse=True),
                "bootstrap_ari_mean": float(ari.mean()),
                "bootstrap_ari_std": float(ari.std()),
            }
        )
    return pd.DataFrame(rows)


def select_k(
    evaluation: pd.DataFrame,
    min_share: float = MIN_CLUSTER_SHARE,
    min_ari: float = MIN_BOOTSTRAP_ARI,
) -> tuple[int, str]:
    """Highest silhouette among k that meet both criteria; returns (k, rule applied)."""
    size_ok = evaluation["min_cluster_share"] >= min_share
    stable = evaluation["bootstrap_ari_mean"] >= min_ari
    for mask, rule in (
        (
            size_ok & stable,
            f"min cluster share >= {min_share} and mean bootstrap ARI >= {min_ari}",
        ),
        (size_ok, f"no k met the ARI threshold; min cluster share >= {min_share} only"),
        (evaluation["k"] > 0, "no k met either threshold; highest silhouette"),
    ):
        candidates = evaluation[mask]
        if not candidates.empty:
            best = candidates.sort_values(["silhouette", "k"], ascending=[False, True]).iloc[0]
            return int(best["k"]), rule
    raise ValueError("empty evaluation table")


def apply_pca(X_scaled: np.ndarray, n_components: int = 2) -> tuple[np.ndarray, PCA]:
    """Project the transformed features for 2-D visualisation."""
    pca = PCA(n_components=n_components, random_state=RANDOM_STATE)
    return pca.fit_transform(X_scaled), pca


def generate_cluster_profiles(df: pd.DataFrame, feature_cols: Sequence[str]) -> pd.DataFrame:
    """Per-cluster size, mean and median spending, and Channel/Region shares."""
    feature_cols = list(feature_cols)
    grouped = df.groupby("Cluster")
    profiles = grouped[feature_cols].mean().round(2)
    medians = grouped[feature_cols].median().add_suffix("_median")
    profiles = profiles.join(medians)
    profiles["Customer_Count"] = grouped.size()
    profiles["Pct_Total"] = (profiles["Customer_Count"] / len(df) * 100).round(2)
    for column, names in (("Channel", CHANNELS), ("Region", REGIONS)):
        if column in df.columns:
            shares = pd.crosstab(df["Cluster"], df[column], normalize="index").reindex(
                columns=list(names), fill_value=0.0
            )
            for code, name in names.items():
                profiles[f"{name}_Share"] = shares[code]
    return profiles


def describe_segments(
    df: pd.DataFrame,
    feature_cols: Sequence[str] = SPENDING_COLUMNS,
    threshold: float = RELATIVE_SPEND_THRESHOLD,
) -> dict[int, dict]:
    """Data-derived description of each cluster.

    ``relative_median`` is the cluster median divided by the overall median of
    each spending column. Columns at or above ``threshold`` are "high", at or
    below ``1 / threshold`` are "low". The label combines these with the
    majority sales channel.
    """
    overall = df[list(feature_cols)].median()
    out = {}
    for cluster, group in df.groupby("Cluster"):
        ratio = group[list(feature_cols)].median() / overall
        high = [c for c in feature_cols if ratio[c] >= threshold]
        low = [c for c in feature_cols if ratio[c] <= 1 / threshold]
        parts = []
        if high:
            parts.append("higher " + ", ".join(high))
        if low:
            parts.append("lower " + ", ".join(low))
        if not parts:
            parts.append("spending close to the overall median")
        description = {
            "size": int(len(group)),
            "share": len(group) / len(df),
            "relative_median": {c: float(v) for c, v in ratio.items()},
            "high": high,
            "low": low,
        }
        if "Channel" in df.columns:
            channel_share = group["Channel"].value_counts(normalize=True)
            top = int(channel_share.idxmax())
            description["majority_channel"] = CHANNELS.get(top, str(top))
            description["majority_channel_share"] = float(channel_share.max())
            parts.append(
                f"{description['majority_channel_share']:.0%} {description['majority_channel']}"
            )
        description["label"] = f"Segment {cluster}: " + "; ".join(parts)
        out[int(cluster)] = description
    return out


def run(
    data_path: str | Path = DEFAULT_DATA_PATH,
    n_clusters: int | None = None,
    max_k: int = MAX_K,
    n_bootstrap: int = N_BOOTSTRAP,
) -> dict:
    """Run the full analysis and return the segmented frame and all metrics."""
    df = load_data(data_path)
    _, X_scaled, _, feature_cols = preprocess_data(df)
    evaluation = evaluate_clusters(X_scaled, max_k, n_bootstrap)
    if n_clusters is None:
        k, rule = select_k(evaluation)
        source = "automatic"
    else:
        if n_clusters < 2:
            raise ValueError("--clusters must be >= 2")
        k, rule, source = n_clusters, "set with --clusters", "user"

    model = train_kmeans(X_scaled, k)
    segmented = df.copy()
    segmented["Cluster"] = order_labels_by_size(model.labels_)
    X_pca, pca = apply_pca(X_scaled)
    segmented["PCA1"], segmented["PCA2"] = X_pca[:, 0], X_pca[:, 1]

    if k in set(evaluation["k"]):
        row = evaluation.set_index("k").loc[k]
        ari_mean, ari_std = (
            float(row["bootstrap_ari_mean"]),
            float(row["bootstrap_ari_std"]),
        )
    else:
        stability = bootstrap_stability(X_scaled, k, n_bootstrap, reference=model.labels_)
        ari_mean, ari_std = float(stability.mean()), float(stability.std())
    sizes = segmented["Cluster"].value_counts().sort_index()
    metrics = {
        "data": {
            "n_customers": int(len(df)),
            "spending_columns": feature_cols,
            "skewness_raw": {c: float(df[c].skew()) for c in feature_cols},
            "skewness_log1p": {c: float(np.log1p(df[c]).skew()) for c in feature_cols},
        },
        "protocol": {
            "transform": "log1p then StandardScaler on the six spending columns",
            "model": f"KMeans(n_init={N_INIT}, random_state={RANDOM_STATE})",
            "k_range": [2, max_k],
            "bootstrap": f"{n_bootstrap} resamples with replacement; each refitted model "
            "labels all customers; ARI against the full-data clustering",
            "selection_rule": rule,
            "k_source": source,
        },
        "evaluation": evaluation.to_dict(orient="records"),
        "selected": {
            "k": k,
            "silhouette": float(silhouette_score(X_scaled, model.labels_)),
            "bootstrap_ari_mean": ari_mean,
            "bootstrap_ari_std": ari_std,
            "cluster_sizes": {int(c): int(n) for c, n in sizes.items()},
            "min_cluster_share": float(sizes.min() / len(df)),
            "pca_explained_variance_ratio": [float(v) for v in pca.explained_variance_ratio_],
        },
        "segments": describe_segments(segmented, feature_cols),
    }
    if "Channel" in df.columns:
        metrics["selected"]["ari_with_channel"] = float(
            adjusted_rand_score(df["Channel"], segmented["Cluster"])
        )
    return {
        "segmented": segmented,
        "profiles": generate_cluster_profiles(segmented, feature_cols),
        "evaluation": evaluation,
        "pca": pca,
        "model": model,
        "metrics": metrics,
    }


def write_reports(result: dict, reports_dir: Path) -> list[Path]:
    reports_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = reports_dir / "metrics.json"
    metrics_path.write_text(json.dumps(result["metrics"], indent=2) + "\n", encoding="utf-8")
    profiles_path = reports_dir / "cluster_profiles.csv"
    result["profiles"].to_csv(profiles_path)
    return [metrics_path, profiles_path]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Wholesale customer segmentation (K-Means)")
    parser.add_argument("--data", default=DEFAULT_DATA_PATH, help="input CSV")
    parser.add_argument(
        "--clusters",
        type=int,
        default=None,
        help="number of clusters (default: selected from silhouette and bootstrap stability)",
    )
    parser.add_argument("--output", default=DEFAULT_OUTPUT_PATH, help="segmented CSV to write")
    parser.add_argument("--reports-dir", type=Path, default=DEFAULT_REPORTS_DIR)
    parser.add_argument("--max-k", type=int, default=MAX_K)
    parser.add_argument("--bootstrap", type=int, default=N_BOOTSTRAP, help="bootstrap resamples")
    args = parser.parse_args(argv)

    result = run(args.data, args.clusters, args.max_k, args.bootstrap)
    metrics = result["metrics"]
    print(f"Loaded {metrics['data']['n_customers']} customers.")
    print("k | silhouette | smallest cluster | bootstrap ARI (mean ± std)")
    for row in result["evaluation"].itertuples():
        print(
            f"{row.k} | {row.silhouette:.4f} | {row.min_cluster_share:6.1%} | "
            f"{row.bootstrap_ari_mean:.3f} ± {row.bootstrap_ari_std:.3f}"
        )
    selected = metrics["selected"]
    print(f"Selected k = {selected['k']} ({metrics['protocol']['selection_rule']})")
    for segment in metrics["segments"].values():
        print(f"  {segment['label']} (n={segment['size']})")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    result["segmented"].to_csv(output, index=False)
    print(f"Wrote {output}")
    for path in write_reports(result, args.reports_dir):
        print(f"Wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
