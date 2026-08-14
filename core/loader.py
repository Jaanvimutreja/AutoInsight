from pathlib import Path
from typing import BinaryIO

import pandas as pd


ALLOWED_EXTENSIONS = {".csv", ".xlsx"}
MAX_FILE_SIZE_MB = 50


class FileLoadError(Exception):
    """Raised when a dataset cannot be loaded safely."""
    pass


def validate_file(file: BinaryIO) -> None:
    """
    Validate basic file properties before attempting to read it.
    """

    if file is None:
        raise FileLoadError("No file was provided.")

    filename = getattr(file, "name", "")

    if not filename:
        raise FileLoadError("The uploaded file has no valid filename.")

    extension = Path(filename).suffix.lower()

    if extension not in ALLOWED_EXTENSIONS:
        raise FileLoadError(
            f"Unsupported file type: {extension or 'unknown'}. "
            f"Allowed types: CSV and XLSX."
        )

    file.seek(0, 2)
    file_size_mb = file.tell() / (1024 * 1024)
    file.seek(0)

    if file_size_mb > MAX_FILE_SIZE_MB:
        raise FileLoadError(
            f"File is too large ({file_size_mb:.2f} MB). "
            f"Maximum allowed size is {MAX_FILE_SIZE_MB} MB."
        )


def load_dataset(file: BinaryIO) -> pd.DataFrame:
    """
    Safely load a CSV or XLSX file into a Pandas DataFrame.
    """

    validate_file(file)

    filename = getattr(file, "name", "")
    extension = Path(filename).suffix.lower()

    try:
        if extension == ".csv":
            dataframe = pd.read_csv(file)

        elif extension == ".xlsx":
            dataframe = pd.read_excel(file, engine="openpyxl")

        else:
            raise FileLoadError("Unsupported file type.")

    except UnicodeDecodeError:
        raise FileLoadError(
            "The CSV encoding could not be detected. "
            "Please upload a UTF-8 encoded CSV file."
        )

    except pd.errors.EmptyDataError:
        raise FileLoadError(
            "The uploaded file is empty."
        )

    except pd.errors.ParserError:
        raise FileLoadError(
            "The CSV structure could not be parsed. "
            "Please check for malformed rows or separators."
        )

    except Exception as error:
        raise FileLoadError(
            f"Unable to read the dataset: {error}"
        ) from error

    if dataframe.empty:
        raise FileLoadError(
            "The dataset contains no rows."
        )

    dataframe.columns = [
        str(column).strip()
        for column in dataframe.columns
    ]

    return dataframe