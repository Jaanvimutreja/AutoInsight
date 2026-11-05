import shutil
import tempfile
from pathlib import Path

import pandas as pd


class DatasetPreparationError(Exception):
    """Raised when a dataset cannot be prepared for execution."""
    pass


def prepare_dataset(dataframe: pd.DataFrame) -> Path:
    """
    Store a validated DataFrame inside a temporary execution workspace.

    Returns the path to the temporary CSV file.
    """

    if dataframe is None:
        raise DatasetPreparationError(
            "Dataset cannot be None."
        )

    if not isinstance(dataframe, pd.DataFrame):
        raise DatasetPreparationError(
            "Dataset must be a Pandas DataFrame."
        )

    if dataframe.empty:
        raise DatasetPreparationError(
            "Cannot prepare an empty dataset."
        )

    try:
        temp_dir = Path(
            tempfile.mkdtemp(
                prefix="autoinsight_dataset_"
            )
        )

        dataset_path = temp_dir / "dataset.csv"

        dataframe.to_csv(
            dataset_path,
            index=False,
        )

        return dataset_path

    except (OSError, ValueError) as error:
        raise DatasetPreparationError(
            f"Unable to prepare dataset: {error}"
        ) from error


def cleanup_dataset(dataset_path: Path) -> None:
    """
    Completely remove the temporary dataset workspace.
    """

    if not isinstance(dataset_path, Path):
        return

    temp_dir = dataset_path.parent

    if not temp_dir.name.startswith(
        "autoinsight_dataset_"
    ):
        return

    try:
        if temp_dir.exists():
            shutil.rmtree(temp_dir)

    except OSError as error:
        raise DatasetPreparationError(
            f"Unable to clean up temporary dataset: {error}"
        ) from error