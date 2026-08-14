from typing import Any

import pandas as pd


def detect_column_type(series: pd.Series) -> str:
    """
    Determine a useful semantic type for a dataset column.
    """

    if pd.api.types.is_numeric_dtype(series):
        return "numeric"

    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"

    if pd.api.types.is_bool_dtype(series):
        return "boolean"

    return "categorical"


def profile_dataset(dataframe: pd.DataFrame) -> dict[str, Any]:
    """
    Generate a structured profile of the dataset.

    The profile contains metadata and statistics rather than
    sending the complete raw dataset to the AI model.
    """

    if dataframe is None:
        raise ValueError("Dataset cannot be None.")

    if dataframe.empty:
        raise ValueError("Cannot profile an empty dataset.")

    columns = []

    for column in dataframe.columns:
        series = dataframe[column]

        column_info = {
            "name": str(column),
            "dtype": str(series.dtype),
            "semantic_type": detect_column_type(series),
            "missing_count": int(series.isna().sum()),
            "missing_percentage": round(
                float(series.isna().mean() * 100), 2
            ),
            "unique_count": int(series.nunique(dropna=True)),
        }

        if pd.api.types.is_numeric_dtype(series):
            column_info["statistics"] = {
                "min": safe_value(series.min()),
                "max": safe_value(series.max()),
                "mean": safe_value(series.mean()),
                "median": safe_value(series.median()),
            }

        elif column_info["semantic_type"] == "categorical":
            column_info["top_values"] = (
                series
                .value_counts(dropna=True)
                .head(10)
                .to_dict()
            )

        columns.append(column_info)

    profile = {
        "row_count": int(len(dataframe)),
        "column_count": int(len(dataframe.columns)),
        "columns": columns,
        "duplicate_rows": int(dataframe.duplicated().sum()),
        "memory_usage_mb": round(
            float(dataframe.memory_usage(deep=True).sum())
            / (1024 * 1024),
            2,
        ),
    }

    return profile


def safe_value(value: Any) -> Any:
    """
    Convert Pandas/Numpy values into JSON-safe Python values.
    """

    if pd.isna(value):
        return None

    if hasattr(value, "item"):
        return value.item()

    return value