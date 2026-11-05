import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from execution.dataset import (
    cleanup_dataset,
    prepare_dataset,
)


DEFAULT_TIMEOUT_SECONDS = 10


class ExecutionError(Exception):
    """Raised when controlled code execution fails."""
    pass


@dataclass
class ExecutionResult:
    success: bool
    stdout: str
    stderr: str
    timed_out: bool
    return_code: int


def run_code(
    code: str,
    timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS,
    working_directory: Path | None = None,
) -> ExecutionResult:
    """
    Execute already-validated Python code in a separate process.

    IMPORTANT:
    This is a process-isolation layer, not a complete security sandbox.
    Static validation must happen before this function is called.
    """

    if not isinstance(code, str) or not code.strip():
        raise ExecutionError("No executable code was provided.")

    if timeout_seconds <= 0:
        raise ExecutionError(
            "Timeout must be greater than zero."
        )

    if working_directory is None:
        with tempfile.TemporaryDirectory(
            prefix="autoinsight_run_"
        ) as temp_dir:
            return _execute_process(
                code,
                timeout_seconds,
                Path(temp_dir),
            )

    return _execute_process(
        code,
        timeout_seconds,
        working_directory,
    )


def _execute_process(
    code: str,
    timeout_seconds: int,
    working_directory: Path,
) -> ExecutionResult:
    """Internal process execution helper."""

    working_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    script_path = working_directory / "analysis.py"

    script_path.write_text(
        code,
        encoding="utf-8",
    )

    safe_environment = {
        "SYSTEMROOT": os.environ.get(
            "SYSTEMROOT",
            "",
        ),
        "PATH": os.environ.get(
            "PATH",
            "",
        ),
        "TEMP": os.environ.get(
            "TEMP",
            str(working_directory),
        ),
        "TMP": os.environ.get(
            "TMP",
            str(working_directory),
        ),
        "PYTHONIOENCODING": "utf-8",
    }

    try:
        process = subprocess.run(
            [
                sys.executable,
                "-I",
                str(script_path),
            ],
            cwd=working_directory,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            env=safe_environment,
        )

    except subprocess.TimeoutExpired as error:
        return ExecutionResult(
            success=False,
            stdout=error.stdout or "",
            stderr=error.stderr or "",
            timed_out=True,
            return_code=-1,
        )

    except OSError as error:
        raise ExecutionError(
            f"Unable to start execution process: {error}"
        ) from error

    return ExecutionResult(
        success=process.returncode == 0,
        stdout=process.stdout,
        stderr=process.stderr,
        timed_out=False,
        return_code=process.returncode,
    )


def run_analysis(
    code: str,
    dataframe: pd.DataFrame,
    timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS,
) -> ExecutionResult:
    """
    Prepare a dataset, execute analysis code against it,
    and always clean up the temporary dataset afterward.
    """

    dataset_path = prepare_dataset(dataframe)
    execution_directory = dataset_path.parent

    try:
        result = run_code(
            code=code,
            timeout_seconds=timeout_seconds,
            working_directory=execution_directory,
        )

        return result

    finally:
        cleanup_dataset(dataset_path)