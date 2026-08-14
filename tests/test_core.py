import io

import pandas as pd
import pytest

from core.loader import FileLoadError, load_dataset
from core.profiler import profile_dataset
from core.validator import validate_dataset


# ─────────────────────────────────────────────
# LOADER TESTS
# ─────────────────────────────────────────────

def test_load_valid_csv():
    file = io.BytesIO(
        b"name,age\nJaanvi,20\nRahul,22"
    )
    file.name = "customers.csv"

    dataframe = load_dataset(file)

    assert len(dataframe) == 2
    assert list(dataframe.columns) == ["name", "age"]


def test_load_valid_excel():
    buffer = io.BytesIO()

    dataframe = pd.DataFrame({
        "name": ["Jaanvi", "Rahul"],
        "age": [20, 22],
    })

    with pd.ExcelWriter(
        buffer,
        engine="openpyxl"
    ) as writer:
        dataframe.to_excel(
            writer,
            index=False
        )

    buffer.seek(0)
    buffer.name = "customers.xlsx"

    result = load_dataset(buffer)

    assert len(result) == 2
    assert list(result.columns) == ["name", "age"]


def test_reject_unsupported_file():
    file = io.BytesIO(
        b"some random content"
    )
    file.name = "data.txt"

    with pytest.raises(FileLoadError):
        load_dataset(file)


def test_reject_empty_csv():
    file = io.BytesIO(b"")

    file.name = "empty.csv"

    with pytest.raises(FileLoadError):
        load_dataset(file)


def test_reject_empty_dataset():
    file = io.BytesIO(
        b"name,age\n"
    )

    file.name = "empty_rows.csv"

    with pytest.raises(FileLoadError):
        load_dataset(file)


# ─────────────────────────────────────────────
# PROFILER TESTS
# ─────────────────────────────────────────────

def test_profile_dataset():
    dataframe = pd.DataFrame({
        "name": ["A", "B", "C"],
        "age": [20, 21, 22],
        "city": ["Delhi", "Delhi", "Mumbai"],
    })

    profile = profile_dataset(dataframe)

    assert profile["row_count"] == 3
    assert profile["column_count"] == 3
    assert len(profile["columns"]) == 3


def test_profile_detects_numeric_column():
    dataframe = pd.DataFrame({
        "revenue": [100, 200, 300]
    })

    profile = profile_dataset(dataframe)

    revenue_column = profile["columns"][0]

    assert revenue_column["semantic_type"] == "numeric"


def test_profile_detects_missing_values():
    dataframe = pd.DataFrame({
        "revenue": [100, None, 300]
    })

    profile = profile_dataset(dataframe)

    revenue_column = profile["columns"][0]

    assert revenue_column["missing_count"] == 1


# ─────────────────────────────────────────────
# VALIDATOR TESTS
# ─────────────────────────────────────────────

def test_valid_dataset_passes():
    dataframe = pd.DataFrame({
        "name": ["A", "B", "C"],
        "revenue": [100, 200, 300],
    })

    result = validate_dataset(dataframe)

    assert result.valid is True
    assert len(result.errors) == 0


def test_empty_dataset_fails():
    dataframe = pd.DataFrame()

    result = validate_dataset(dataframe)

    assert result.valid is False
    assert len(result.errors) > 0


def test_high_missing_values_generate_warning():
    dataframe = pd.DataFrame({
        "revenue": [100, None, None, None],
    })

    result = validate_dataset(dataframe)

    assert result.valid is True
    assert len(result.warnings) > 0


def test_duplicate_rows_generate_warning():
    dataframe = pd.DataFrame({
        "name": ["A", "A", "B"],
        "revenue": [100, 100, 200],
    })

    result = validate_dataset(dataframe)

    assert result.valid is True
    assert any(
        issue.code == "DUPLICATE_ROWS"
        for issue in result.warnings
    )


def test_infinite_values_fail_validation():
    dataframe = pd.DataFrame({
        "revenue": [100, float("inf"), 300],
    })

    result = validate_dataset(dataframe)

    assert result.valid is False
    assert any(
        issue.code == "INFINITE_VALUES"
        for issue in result.errors
    )