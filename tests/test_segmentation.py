import hashlib
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_blobs
from sklearn.preprocessing import StandardScaler

from src import segmentation as seg


def test_preprocess_applies_log1p_then_standard_scaling(df):
    X, X_scaled, transformer, cols = seg.preprocess_data(df)
    assert cols == seg.SPENDING_COLUMNS
    expected = StandardScaler().fit_transform(np.log1p(df[cols]))
    np.testing.assert_allclose(X_scaled, expected)
    np.testing.assert_allclose(X_scaled.mean(axis=0), 0, atol=1e-12)
    np.testing.assert_allclose(transformer.transform(X), X_scaled)


def test_log_transform_reduces_skewness(df):
    raw = df[seg.SPENDING_COLUMNS].skew()
    logged = np.log1p(df[seg.SPENDING_COLUMNS]).skew()
    assert (raw > 2.5).all()
    assert (logged.abs() < raw).all()


def test_preprocess_rejects_bad_input(df):
    with pytest.raises(ValueError, match="missing"):
        seg.preprocess_data(df.drop(columns="Milk"))
    negative = df.copy()
    negative.loc[0, "Fresh"] = -1
    with pytest.raises(ValueError, match="non-negative"):
        seg.preprocess_data(negative)


def test_bootstrap_stability_is_high_for_separated_clusters():
    X, _ = make_blobs(n_samples=300, centers=3, cluster_std=0.5, random_state=0)
    scores = seg.bootstrap_stability(X, 3, n_bootstrap=10)
    assert scores.shape == (10,)
    assert scores.min() > 0.99


def test_bootstrap_stability_is_reproducible(X_scaled):
    a = seg.bootstrap_stability(X_scaled, 3, n_bootstrap=5)
    b = seg.bootstrap_stability(X_scaled, 3, n_bootstrap=5)
    np.testing.assert_array_equal(a, b)
    assert ((-1 <= a) & (a <= 1)).all()


def test_evaluate_clusters_table(X_scaled):
    table = seg.evaluate_clusters(X_scaled, max_k=4, n_bootstrap=3)
    assert table["k"].tolist() == [2, 3, 4]
    assert table["cluster_sizes"].map(sum).eq(len(X_scaled)).all()
    assert table["silhouette"].between(-1, 1).all()
    with pytest.raises(ValueError):
        seg.evaluate_clusters(X_scaled, max_k=1)


def _table(rows):
    columns = ["k", "silhouette", "min_cluster_share", "bootstrap_ari_mean"]
    return pd.DataFrame(rows, columns=columns)


def test_select_k_requires_size_and_stability():
    table = _table([[2, 0.30, 0.40, 0.90], [3, 0.50, 0.01, 0.95], [4, 0.40, 0.20, 0.60]])
    assert seg.select_k(table)[0] == 2  # k=3 has a tiny cluster, k=4 is unstable
    table = _table([[2, 0.30, 0.40, 0.90], [3, 0.35, 0.10, 0.80]])
    assert seg.select_k(table)[0] == 3


def test_select_k_fallbacks_are_reported():
    k, rule = seg.select_k(_table([[2, 0.3, 0.4, 0.5], [3, 0.4, 0.3, 0.6]]))
    assert k == 3 and "no k met the ARI threshold" in rule
    k, rule = seg.select_k(_table([[2, 0.3, 0.01, 0.5], [3, 0.4, 0.02, 0.6]]))
    assert k == 3 and "either threshold" in rule


def test_order_labels_by_size():
    labels = np.array([2, 2, 2, 0, 1, 1])
    np.testing.assert_array_equal(seg.order_labels_by_size(labels), [0, 0, 0, 2, 1, 1])


def test_segment_descriptions_use_dataset_columns_only(quick_result):
    segmented = quick_result["segmented"]
    for cluster, desc in seg.describe_segments(segmented).items():
        assert set(desc["relative_median"]) == set(seg.SPENDING_COLUMNS)
        assert set(desc["high"]) | set(desc["low"]) <= set(seg.SPENDING_COLUMNS)
        assert desc["majority_channel"] in seg.CHANNELS.values()
        assert desc["label"].startswith(f"Segment {cluster}: ")
        group = segmented[segmented["Cluster"] == cluster]
        ratio = group["Grocery"].median() / segmented["Grocery"].median()
        assert desc["relative_median"]["Grocery"] == pytest.approx(ratio, abs=1e-3)


def test_profiles_include_medians_and_shares(quick_result):
    profiles = quick_result["profiles"]
    assert profiles["Customer_Count"].sum() == 440
    assert {"Fresh_median", "Horeca_Share", "Retail_Share", "Lisbon_Share"} <= set(profiles)
    np.testing.assert_allclose(profiles[["Horeca_Share", "Retail_Share"]].sum(axis=1), 1)


def test_cluster_zero_is_the_largest(quick_result):
    sizes = quick_result["segmented"]["Cluster"].value_counts().sort_index()
    assert sizes.is_monotonic_decreasing


def test_output_without_directory_part(tmp_path, monkeypatch):
    """Regression test: `--output out.csv` crashed in os.makedirs('')."""
    monkeypatch.chdir(tmp_path)
    args = ["--output", "out.csv", "--reports-dir", "reports", "--max-k", "3", "--bootstrap", "2"]
    assert seg.main(args) == 0
    assert len(pd.read_csv(tmp_path / "out.csv")) == 440
    assert (tmp_path / "reports" / "metrics.json").is_file()


def test_module_cli_runs_from_another_directory(tmp_path):
    env = {**os.environ, "PYTHONPATH": str(seg.ROOT), "MPLBACKEND": "Agg"}
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.segmentation",
            "--output",
            "out.csv",
            "--reports-dir",
            "reports",
            "--max-k",
            "3",
            "--bootstrap",
            "2",
            "--clusters",
            "3",
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "Selected k = 3" in result.stdout
    assert (tmp_path / "out.csv").is_file()


def _local_copy_as_url(tmp_path, content: bytes) -> str:
    source = tmp_path / "source.csv"
    source.write_bytes(content)
    return source.as_uri()


def test_missing_default_file_is_downloaded_into_a_new_folder(tmp_path, monkeypatch):
    target = tmp_path / "data" / "Wholesale_customers_data.csv"
    committed = (seg.ROOT / "data" / "Wholesale_customers_data.csv").read_bytes()
    monkeypatch.setattr(seg, "DEFAULT_DATA_PATH", target)
    monkeypatch.setattr(seg, "UCI_DATA_URL", _local_copy_as_url(tmp_path, committed))
    loaded = seg.load_data(target)
    assert target.read_bytes() == committed
    assert loaded.shape == (440, 8)


def test_download_rejects_a_changed_file(tmp_path):
    committed = (seg.ROOT / "data" / "Wholesale_customers_data.csv").read_bytes()
    url = _local_copy_as_url(tmp_path, committed + b"2,3,1,1,1,1,1,1\n")
    with pytest.raises(ValueError, match="SHA-256"):
        seg.download_data(tmp_path / "out" / "data.csv", url=url)
    assert not (tmp_path / "out" / "data.csv").exists()


def test_committed_csv_has_the_pinned_checksum():
    content = (seg.ROOT / "data" / "Wholesale_customers_data.csv").read_bytes()
    assert hashlib.sha256(content).hexdigest() == seg.UCI_DATA_SHA256


def test_missing_custom_path_is_not_downloaded(tmp_path, monkeypatch):
    def no_download(*args, **kwargs):
        raise AssertionError("download attempted")

    monkeypatch.setattr(seg, "urlopen", no_download)
    with pytest.raises(FileNotFoundError):
        seg.load_data(tmp_path / "missing.csv")


def test_profiles_report_zero_share_for_an_absent_region():
    df = pd.DataFrame(
        {
            "Cluster": [0, 0, 1],
            "Channel": [1, 2, 1],
            "Region": [3, 3, 1],
            "Fresh": [1.0, 2.0, 3.0],
        }
    )
    profiles = seg.generate_cluster_profiles(df, ["Fresh"])
    assert profiles["Oporto_Share"].tolist() == [0.0, 0.0]
    assert profiles.loc[0, "Other_Share"] == 1.0
    assert profiles.loc[1, "Lisbon_Share"] == 1.0
