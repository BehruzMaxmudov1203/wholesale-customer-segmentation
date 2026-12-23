"""Contract tests: committed outputs, README numbers and figure generation."""

import json

import numpy as np
import pandas as pd
import pytest

from src import generate_visuals
from src import segmentation as seg

ROOT = seg.ROOT
METRICS = json.loads((ROOT / "reports" / "metrics.json").read_text(encoding="utf-8"))
README = (ROOT / "README.md").read_text(encoding="utf-8")


def test_no_cluster_smaller_than_five_percent():
    assert METRICS["selected"]["min_cluster_share"] >= seg.MIN_CLUSTER_SHARE


def test_committed_evaluation_matches_a_fresh_computation(X_scaled):
    for row in METRICS["evaluation"]:
        model = seg.train_kmeans(X_scaled, row["k"])
        sizes = sorted(np.bincount(model.labels_).tolist(), reverse=True)
        assert sizes == row["cluster_sizes"], row["k"]
        silhouette = seg.silhouette_score(X_scaled, model.labels_)
        assert silhouette == pytest.approx(row["silhouette"], abs=1e-6)
    table = pd.DataFrame(METRICS["evaluation"])
    assert seg.select_k(table)[0] == METRICS["selected"]["k"]


def test_selected_k_stability_is_reproducible(X_scaled):
    k = METRICS["selected"]["k"]
    scores = seg.bootstrap_stability(X_scaled, k, seg.N_BOOTSTRAP)
    assert scores.mean() == pytest.approx(METRICS["selected"]["bootstrap_ari_mean"], abs=0.02)


def test_committed_segmented_csv_matches_metrics():
    segmented = pd.read_csv(ROOT / "data" / "segmented_customers.csv")
    sizes = segmented["Cluster"].value_counts().sort_index()
    assert {str(k): int(v) for k, v in sizes.items()} == METRICS["selected"]["cluster_sizes"]


def test_readme_numbers_come_from_metrics_file():
    selected = METRICS["selected"]
    assert f"{selected['silhouette']:.3f}" in README
    assert f"{selected['bootstrap_ari_mean']:.3f} ± {selected['bootstrap_ari_std']:.3f}" in README
    for row in METRICS["evaluation"]:
        line = (
            f"| {row['k']} | {row['silhouette']:.3f} | {row['min_cluster_share']:.1%} | "
            f"{row['bootstrap_ari_mean']:.3f} ± {row['bootstrap_ari_std']:.3f} |"
        )
        assert line in README, line
    for segment in METRICS["segments"].values():
        assert segment["label"] in README
    assert f"ARI between segments and `Channel` is {selected['ari_with_channel']:.3f}" in README
    pc1, pc2 = selected["pca_explained_variance_ratio"]
    assert f"explain {pc1:.1%} and {pc2:.1%} of the variance" in README
    best = max(METRICS["evaluation"], key=lambda row: row["silhouette"])
    assert best["k"] == selected["k"]  # stated in "Choosing k"
    assert "also has the highest silhouette score of all k tested" in README


def test_readme_profile_table_matches_the_reports():
    profiles = pd.read_csv(ROOT / "reports" / "cluster_profiles.csv", index_col="Cluster")
    segments = METRICS["segments"]
    cells = [
        f"{profiles.loc[c, 'Customer_Count']} ({profiles.loc[c, 'Customer_Count'] / 440:.1%})"
        for c in profiles.index
    ]
    assert f"| Customers | {' | '.join(cells)} |" in README
    for column in seg.SPENDING_COLUMNS:
        cells = [
            f"{profiles.loc[c, column + '_median']:,.0f} "
            f"({segments[str(c)]['relative_median'][column]:.2f}×)"
            for c in profiles.index
        ]
        row = f"| Median `{column}` (× overall median) | {' | '.join(cells)} |"
        assert row in README, row
    for prefix, names in (("Channel", seg.CHANNELS), ("Region", seg.REGIONS)):
        for name in names.values():
            cells = [f"{profiles.loc[c, name + '_Share']:.1%}" for c in profiles.index]
            row = f"| {prefix}: {name} | {' | '.join(cells)} |"
            assert row in README, row


def test_readme_skewness_table_matches_the_metrics_file():
    data = METRICS["data"]
    for column in seg.SPENDING_COLUMNS:
        raw, log = data["skewness_raw"][column], data["skewness_log1p"][column]
        row = f"| `{column}` | {raw:.2f} | {log:.2f} |"
        assert row in README, row
    assert f"skewness up to {max(data['skewness_raw'].values()):.1f}" in README


def test_committed_profiles_match_the_segmented_csv():
    segmented = pd.read_csv(ROOT / "data" / "segmented_customers.csv")
    fresh = seg.generate_cluster_profiles(segmented, seg.SPENDING_COLUMNS)
    committed = pd.read_csv(ROOT / "reports" / "cluster_profiles.csv", index_col="Cluster")
    pd.testing.assert_frame_equal(fresh, committed, check_dtype=False, check_names=False)


def test_readme_has_no_invented_attributes():
    """Attributes and strategies of the previous README that are not in the data."""
    for phrase in (
        "**Order Frequency**",
        "Bi-weekly",
        "corporate contracts",
        "VIP",
        "Net-60",
        "Mega-Buyers",
        "client retention",
        "Operational Focus",
    ):
        assert phrase not in README, phrase


def test_generate_visuals_writes_six_figures(quick_result, tmp_path):
    paths = generate_visuals.generate_figures(quick_result, tmp_path)
    assert len(paths) == 6
    assert all(p.is_file() and p.stat().st_size > 10_000 for p in paths)


def test_generate_visuals_has_no_hard_coded_results():
    source = (ROOT / "src" / "generate_visuals.py").read_text(encoding="utf-8")
    for fragment in ("N=45", "N=393", "Bulk", "n_clusters=3", "x=3"):
        assert fragment not in source
