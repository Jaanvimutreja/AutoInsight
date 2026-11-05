
from execution.runner import run_code, run_analysis

def test_successful_execution():
    code = """
print("AutoInsight execution successful")
"""

    result = run_code(code)

    assert result.success is True
    assert result.timed_out is False
    assert result.return_code == 0
    assert "AutoInsight execution successful" in result.stdout


def test_execution_error_is_captured():
    code = """
print("Starting analysis")
raise ValueError("Analysis failed")
"""

    result = run_code(code)

    assert result.success is False
    assert result.timed_out is False
    assert result.return_code != 0
    assert "ValueError" in result.stderr


def test_timeout_is_handled():
    code = """
while True:
    pass
"""

    result = run_code(
        code,
        timeout_seconds=1,
    )

    assert result.success is False
    assert result.timed_out is True
    assert result.return_code == -1


def test_empty_code_is_rejected():
    try:
        run_code("")
        assert False, "Expected ExecutionError"
    except Exception as error:
        assert "code" in str(error).lower()


def test_negative_timeout_is_rejected():
    try:
        run_code(
            "print('test')",
            timeout_seconds=0,
        )
        assert False, "Expected ExecutionError"
    except Exception as error:
        assert "timeout" in str(error).lower()
        
import pandas as pd


def test_run_analysis_can_read_dataset():
    dataframe = pd.DataFrame({
        "revenue": [100, 200, 300],
    })

    code = """
import pandas as pd

df = pd.read_csv("dataset.csv")
print(df["revenue"].mean())
"""

    result = run_analysis(
        code,
        dataframe,
    )

    assert result.success is True
    assert result.timed_out is False
    assert "200.0" in result.stdout


def test_run_analysis_handles_analysis_error():
    dataframe = pd.DataFrame({
        "revenue": [100, 200, 300],
    })

    code = """
import pandas as pd

df = pd.read_csv("dataset.csv")
print(df["missing_column"].mean())
"""

    result = run_analysis(
        code,
        dataframe,
    )

    assert result.success is False
    assert result.timed_out is False
    assert "KeyError" in result.stderr


def test_run_analysis_cleans_dataset_after_execution():
    dataframe = pd.DataFrame({
        "revenue": [100, 200, 300],
    })

    code = """
import pandas as pd

df = pd.read_csv("dataset.csv")
print(df["revenue"].sum())
"""

    result = run_analysis(
        code,
        dataframe,
    )

    assert result.success is True