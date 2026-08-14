from dataclasses import dataclass, field

import pandas as pd


@dataclass
class ValidationIssue:
    level: str
    code: str
    message: str
    column: str | None = None


@dataclass
class ValidationResult:
    valid: bool
    issues: list[ValidationIssue] = field(default_factory=list)

    @property
    def errors(self) -> list[ValidationIssue]:
        return [
            issue for issue in self.issues
            if issue.level == "ERROR"
        ]

    @property
    def warnings(self) -> list[ValidationIssue]:
        return [
            issue for issue in self.issues
            if issue.level == "WARNING"
        ]


def validate_dataset(dataframe: pd.DataFrame) -> ValidationResult:
    """
    Validate whether a dataset is suitable for analysis.
    """

    issues: list[ValidationIssue] = []

    if dataframe is None:
        issues.append(
            ValidationIssue(
                level="ERROR",
                code="DATASET_NONE",
                message="No dataset was provided."
            )
        )
        return ValidationResult(valid=False, issues=issues)

    if dataframe.empty:
        issues.append(
            ValidationIssue(
                level="ERROR",
                code="DATASET_EMPTY",
                message="The dataset contains no rows."
            )
        )
        return ValidationResult(valid=False, issues=issues)

    if len(dataframe.columns) == 0:
        issues.append(
            ValidationIssue(
                level="ERROR",
                code="NO_COLUMNS",
                message="The dataset contains no columns."
            )
        )
        return ValidationResult(valid=False, issues=issues)

    # Check for duplicate column names
    duplicated_columns = dataframe.columns[
        dataframe.columns.duplicated()
    ].tolist()

    if duplicated_columns:
        issues.append(
            ValidationIssue(
                level="ERROR",
                code="DUPLICATE_COLUMNS",
                message=(
                    "Duplicate column names detected: "
                    f"{duplicated_columns}"
                )
            )
        )

    # Check for completely empty columns
    for column in dataframe.columns:
        if dataframe[column].isna().all():
            issues.append(
                ValidationIssue(
                    level="WARNING",
                    code="EMPTY_COLUMN",
                    message="Column contains only missing values.",
                    column=str(column)
                )
            )

    # Check missing-value percentage
    for column in dataframe.columns:
        missing_percentage = (
            dataframe[column].isna().mean() * 100
        )

        if missing_percentage >= 50:
            issues.append(
                ValidationIssue(
                    level="WARNING",
                    code="HIGH_MISSINGNESS",
                    message=(
                        f"{missing_percentage:.1f}% of values are missing."
                    ),
                    column=str(column)
                )
            )

    # Check duplicate rows
    duplicate_rows = int(dataframe.duplicated().sum())

    if duplicate_rows > 0:
        percentage = (
            duplicate_rows / len(dataframe)
        ) * 100

        issues.append(
            ValidationIssue(
                level="WARNING",
                code="DUPLICATE_ROWS",
                message=(
                    f"{duplicate_rows} duplicate rows detected "
                    f"({percentage:.1f}% of dataset)."
                )
            )
        )

    # Check infinite numeric values
    numeric_columns = dataframe.select_dtypes(
        include="number"
    ).columns

    for column in numeric_columns:
        infinite_count = int(
            dataframe[column]
            .isin([float("inf"), float("-inf")])
            .sum()
        )

        if infinite_count > 0:
            issues.append(
                ValidationIssue(
                    level="ERROR",
                    code="INFINITE_VALUES",
                    message=(
                        f"{infinite_count} infinite values detected."
                    ),
                    column=str(column)
                )
            )

    has_errors = any(
        issue.level == "ERROR"
        for issue in issues
    )

    return ValidationResult(
        valid=not has_errors,
        issues=issues
    )