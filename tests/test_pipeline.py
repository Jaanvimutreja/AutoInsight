import pandas as pd
import pytest

from core.pipeline import (
    MAX_REPAIR_ATTEMPTS,
    AnalysisSession,
    ApprovalStatus,
    PipelineError,
    approve_generated_code,
    approve_plan,
    create_analysis_session,
    execute_approved_analysis,
    generate_code_for_approved_plan,
    reject_plan,
    repair_failed_analysis,
    validate_generated_analysis,
)


def sample_dataframe():
    return pd.DataFrame({
        "revenue": [100, 200, 300],
        "region": ["North", "South", "North"],
    })


def sample_profile():
    return {
        "row_count": 3,
        "column_count": 2,
        "columns": [
            {
                "name": "revenue",
                "semantic_type": "numeric",
                "missing_count": 0,
            },
            {
                "name": "region",
                "semantic_type": "categorical",
                "missing_count": 0,
            },
        ],
    }


def test_new_session_requires_plan_approval():
    session = create_analysis_session(
        question="Why did revenue change?",
        dataframe=sample_dataframe(),
        profile=sample_profile(),
    )

    assert isinstance(session, AnalysisSession)
    assert session.plan is not None
    assert session.plan_approval == ApprovalStatus.PENDING


def test_code_cannot_be_generated_without_approval():
    session = create_analysis_session(
        question="Find the average revenue.",
        dataframe=sample_dataframe(),
        profile=sample_profile(),
    )

    with pytest.raises(PipelineError):
        generate_code_for_approved_plan(session)


def test_plan_can_be_rejected():
    session = create_analysis_session(
        question="Find the average revenue.",
        dataframe=sample_dataframe(),
        profile=sample_profile(),
    )

    reject_plan(session)

    assert session.plan_approval == ApprovalStatus.REJECTED


def test_rejected_plan_cannot_generate_code():
    session = create_analysis_session(
        question="Find the average revenue.",
        dataframe=sample_dataframe(),
        profile=sample_profile(),
    )

    reject_plan(session)

    with pytest.raises(PipelineError):
        generate_code_for_approved_plan(session)


def test_plan_can_be_approved():
    session = create_analysis_session(
        question="Find the average revenue.",
        dataframe=sample_dataframe(),
        profile=sample_profile(),
    )

    approve_plan(session)

    assert session.plan_approval == ApprovalStatus.APPROVED


def test_plan_cannot_be_approved_twice():
    session = create_analysis_session(
        question="Find the average revenue.",
        dataframe=sample_dataframe(),
        profile=sample_profile(),
    )

    approve_plan(session)

    with pytest.raises(PipelineError):
        approve_plan(session)


def test_plan_cannot_be_rejected_after_approval():
    session = create_analysis_session(
        question="Find the average revenue.",
        dataframe=sample_dataframe(),
        profile=sample_profile(),
    )

    approve_plan(session)

    with pytest.raises(PipelineError):
        reject_plan(session)


def test_code_generation_requires_approved_plan(monkeypatch):
    session = create_analysis_session(
        question="Find the average revenue.",
        dataframe=sample_dataframe(),
        profile=sample_profile(),
    )

    approve_plan(session)

    class FakeGeneratedCode:
        code = 'print("analysis")'
        explanation = "Test analysis."

    def fake_generator(analysis_plan):
        return FakeGeneratedCode()

    monkeypatch.setattr(
        "core.pipeline.generate_analysis_code",
        fake_generator,
    )

    generate_code_for_approved_plan(session)

    assert session.generated_code is not None
    assert session.code_approval == ApprovalStatus.PENDING


def test_generated_code_is_security_validated(monkeypatch):
    session = create_analysis_session(
        question="Find the average revenue.",
        dataframe=sample_dataframe(),
        profile=sample_profile(),
    )

    approve_plan(session)

    class FakeGeneratedCode:
        code = 'print("analysis")'
        explanation = "Test analysis."

    def fake_generator(analysis_plan):
        return FakeGeneratedCode()

    monkeypatch.setattr(
        "core.pipeline.generate_analysis_code",
        fake_generator,
    )

    generate_code_for_approved_plan(session)
    validate_generated_analysis(session)

    assert session.security_result is not None
    assert session.security_result.safe is True


def test_execution_requires_code_approval(monkeypatch):
    session = create_analysis_session(
        question="Find the average revenue.",
        dataframe=sample_dataframe(),
        profile=sample_profile(),
    )

    approve_plan(session)

    class FakeGeneratedCode:
        code = 'print("analysis")'
        explanation = "Test analysis."

    def fake_generator(analysis_plan):
        return FakeGeneratedCode()

    monkeypatch.setattr(
        "core.pipeline.generate_analysis_code",
        fake_generator,
    )

    generate_code_for_approved_plan(session)
    validate_generated_analysis(session)

    with pytest.raises(PipelineError):
        execute_approved_analysis(session)


def test_execution_requires_security_validation(monkeypatch):
    session = create_analysis_session(
        question="Find the average revenue.",
        dataframe=sample_dataframe(),
        profile=sample_profile(),
    )

    approve_plan(session)

    class FakeGeneratedCode:
        code = 'print("analysis")'
        explanation = "Test analysis."

    def fake_generator(analysis_plan):
        return FakeGeneratedCode()

    monkeypatch.setattr(
        "core.pipeline.generate_analysis_code",
        fake_generator,
    )

    generate_code_for_approved_plan(session)

    # Security validation is intentionally skipped.
    # Approval must therefore be blocked.

    with pytest.raises(PipelineError):
        approve_generated_code(session)


def test_successful_execution_is_stored(monkeypatch):
    session = create_analysis_session(
        question="Find the average revenue.",
        dataframe=sample_dataframe(),
        profile=sample_profile(),
    )

    approve_plan(session)

    class FakeGeneratedCode:
        code = 'print("analysis")'
        explanation = "Test analysis."

    def fake_generator(analysis_plan):
        return FakeGeneratedCode()

    monkeypatch.setattr(
        "core.pipeline.generate_analysis_code",
        fake_generator,
    )

    generate_code_for_approved_plan(session)
    validate_generated_analysis(session)
    approve_generated_code(session)

    class FakeExecutionResult:
        success = True
        stdout = "200.0"
        stderr = ""
        timed_out = False
        return_code = 0

    def fake_runner(code, dataframe):
        return FakeExecutionResult()

    monkeypatch.setattr(
        "core.pipeline.run_analysis",
        fake_runner,
    )

    execute_approved_analysis(session)

    assert session.execution_result is not None
    assert session.execution_result.success is True
    assert session.execution_result.stdout == "200.0"


def test_failed_execution_can_trigger_repair(monkeypatch):
    session = create_analysis_session(
        question="Find the average revenue.",
        dataframe=sample_dataframe(),
        profile=sample_profile(),
    )

    approve_plan(session)

    class FakeGeneratedCode:
        code = 'print(df["wrong_column"].mean())'
        explanation = "Test analysis."

    def fake_generator(analysis_plan):
        return FakeGeneratedCode()

    monkeypatch.setattr(
        "core.pipeline.generate_analysis_code",
        fake_generator,
    )

    generate_code_for_approved_plan(session)
    validate_generated_analysis(session)
    approve_generated_code(session)

    class FakeExecutionResult:
        success = False
        stdout = ""
        stderr = "KeyError: wrong_column"
        timed_out = False
        return_code = 1

    def fake_runner(code, dataframe):
        return FakeExecutionResult()

    monkeypatch.setattr(
        "core.pipeline.run_analysis",
        fake_runner,
    )

    execute_approved_analysis(session)

    class FakeRepairResult:
        code = 'print("200.0")'
        explanation = "Fixed the column reference."
        diagnosis = "The original column name was incorrect."

    def fake_repair(
        failed_code,
        error_message,
        analysis_plan,
    ):
        return FakeRepairResult()

    monkeypatch.setattr(
        "core.pipeline.repair_analysis_code",
        fake_repair,
    )

    repair_failed_analysis(session)

    assert session.repair_attempts == 1
    assert session.repair_result is not None
    assert session.generated_code.code == 'print("200.0")'
    assert session.code_approval == ApprovalStatus.PENDING
    assert session.security_result is None


def test_repair_is_blocked_after_max_attempts():
    session = create_analysis_session(
        question="Find the average revenue.",
        dataframe=sample_dataframe(),
        profile=sample_profile(),
    )

    session.repair_attempts = MAX_REPAIR_ATTEMPTS

    with pytest.raises(PipelineError):
        repair_failed_analysis(session)


def test_repair_requires_failed_execution():
    session = create_analysis_session(
        question="Find the average revenue.",
        dataframe=sample_dataframe(),
        profile=sample_profile(),
    )

    with pytest.raises(PipelineError):
        repair_failed_analysis(session)


def test_repaired_code_requires_security_validation_again(
    monkeypatch,
):
    session = create_analysis_session(
        question="Find the average revenue.",
        dataframe=sample_dataframe(),
        profile=sample_profile(),
    )

    approve_plan(session)

    class FakeGeneratedCode:
        code = 'print("original")'
        explanation = "Original."

    def fake_generator(analysis_plan):
        return FakeGeneratedCode()

    monkeypatch.setattr(
        "core.pipeline.generate_analysis_code",
        fake_generator,
    )

    generate_code_for_approved_plan(session)

    class FakeSecurityResult:
        safe = True
        reason = "Safe."

    monkeypatch.setattr(
        "core.pipeline.validate_generated_code",
        lambda code: FakeSecurityResult(),
    )

    validate_generated_analysis(session)
    approve_generated_code(session)

    class FakeExecutionResult:
        success = False
        stdout = ""
        stderr = "KeyError"
        timed_out = False
        return_code = 1

    monkeypatch.setattr(
        "core.pipeline.run_analysis",
        lambda code, dataframe: FakeExecutionResult(),
    )

    execute_approved_analysis(session)

    class FakeRepairResult:
        code = 'print("repaired")'
        explanation = "Fixed."
        diagnosis = "Incorrect column."

    monkeypatch.setattr(
        "core.pipeline.repair_analysis_code",
        lambda failed_code, error_message, analysis_plan: (
            FakeRepairResult()
        ),
    )

    repair_failed_analysis(session)

    assert session.security_result is None
    assert session.code_approval == ApprovalStatus.PENDING