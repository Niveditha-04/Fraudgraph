"""
Integration test: runs the dataset validation in data/validate_dataset.py.
Downloads the Elliptic Bitcoin dataset if it is not cached (a few hundred MB,
public). Skipped when the dataset cannot be loaded, for example without
network access.
"""
import pytest

from data.validate_dataset import validate


@pytest.fixture(scope="module")
def data():
    try:
        return validate()
    except SystemExit:
        raise
    except Exception as exc:  # no network, no cached dataset, download blocked
        pytest.skip(f"Elliptic dataset unavailable: {exc}")


def test_elliptic_dataset_matches_published_counts(data):
    assert data.num_nodes == 203_769
    assert data.edge_index.shape[1] == 234_355
    assert int(data.train_mask.sum()) + int(data.val_mask.sum()) + int(data.test_mask.sum()) <= data.num_nodes


def test_temporal_split_masks_are_mutually_exclusive(data):
    overlap_train_val = (data.train_mask & data.val_mask).any()
    overlap_val_test = (data.val_mask & data.test_mask).any()
    overlap_train_test = (data.train_mask & data.test_mask).any()
    assert not overlap_train_val
    assert not overlap_val_test
    assert not overlap_train_test
