from pathlib import Path

import pandas as pd
import pytest

from execution.dataset import (
    DatasetPreparationError,
    cleanup_dataset,
    prepare_dataset,
)


def test_valid_dataframe_is_prepared():
    dataframe = pd.DataFrame({
        "name": ["A", "B"],
        "revenue": [100, 200],
    })

    path = prepare_dataset(dataframe)

    try:
        assert isinstance(path, Path)
        assert path.exists()
        assert path.name == "dataset.csv"

    finally:
        cleanup_dataset(path)


def test_prepared_dataset_contains_correct_data():
    dataframe = pd.DataFrame({
        "name": ["A", "B"],
        "revenue": [100, 200],
    })

    path = prepare_dataset(dataframe)

    try:
        result = pd.read_csv(path)

        pd.testing.assert_frame_equal(
            result,
            dataframe,
        )

    finally:
        cleanup_dataset(path)


def test_cleanup_removes_temporary_workspace():
    dataframe = pd.DataFrame({
        "name": ["A"],
        "revenue": [100],
    })

    path = prepare_dataset(dataframe)
    temp_dir = path.parent

    assert temp_dir.exists()

    cleanup_dataset(path)

    assert not temp_dir.exists()


def test_none_dataset_is_rejected():
    with pytest.raises(DatasetPreparationError):
        prepare_dataset(None)


def test_non_dataframe_is_rejected():
    with pytest.raises(DatasetPreparationError):
        prepare_dataset(
            ["not", "a", "dataframe"]
        )


def test_empty_dataframe_is_rejected():
    dataframe = pd.DataFrame()

    with pytest.raises(DatasetPreparationError):
        prepare_dataset(dataframe)