import pytest

from src import segmentation as seg


@pytest.fixture(scope="session")
def df():
    return seg.load_data(seg.DEFAULT_DATA_PATH)


@pytest.fixture(scope="session")
def X_scaled(df):
    return seg.preprocess_data(df)[1]


@pytest.fixture(scope="session")
def quick_result():
    """Cheap end-to-end run (few bootstrap resamples) for smoke tests."""
    return seg.run(seg.DEFAULT_DATA_PATH, max_k=4, n_bootstrap=3)
