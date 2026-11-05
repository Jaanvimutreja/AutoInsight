from dataclasses import dataclass
from enum import Enum
from typing import Any

import pandas as pd

from ai.generator import (
    GeneratedCode,
    generate_analysis_code,
)
from ai.planner import (
    AnalysisPlan,
    create_analysis_plan,
)
from ai.repair import (
    RepairResult,
    repair_analysis_code,
)
from execution.runner import (
    ExecutionResult,
    run_analysis,
)
from execution.validator import (
    SecurityResult,
    validate_generated_code,
)


class ApprovalStatus(str, Enum):
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"


class PipelineError(Exception):
    """Raised when the AutoInsight pipeline cannot continue."""
    pass


MAX_REPAIR_ATTEMPTS = 3


@dataclass
class AnalysisRequest:
    question: str
    dataframe: pd.DataFrame
    profile: dict[str, Any]


@dataclass
class AnalysisSession:
    request: AnalysisRequest

    plan: AnalysisPlan | None = None
    plan_approval: ApprovalStatus = ApprovalStatus.PENDING

    generated_code: GeneratedCode | None = None
    security_result: SecurityResult | None = None
    code_approval: ApprovalStatus = ApprovalStatus.PENDING

    execution_result: ExecutionResult | None = None

    repair_result: RepairResult | None = None
    repair_attempts: int = 0


def create_analysis_session(
    question: str,
    dataframe: pd.DataFrame,
    profile: dict[str, Any],
) -> AnalysisSession:
    """
    Create a new analysis session and generate the initial plan.

    The plan always starts in PENDING state.
    """

    if not isinstance(question, str) or not question.strip():
        raise PipelineError(
            "Analysis question cannot be empty."
        )

    if not isinstance(dataframe, pd.DataFrame):
        raise PipelineError(
            "Analysis data must be a Pandas DataFrame."
        )

    if dataframe.empty:
        raise PipelineError(
            "Analysis dataset cannot be empty."
        )

    if not isinstance(profile, dict):
        raise PipelineError(
            "Dataset profile must be a dictionary."
        )

    try:
        plan = create_analysis_plan(
            dataset_profile=profile,
            user_question=question,
        )

    except Exception as error:
        raise PipelineError(
            f"Unable to create analysis plan: {error}"
        ) from error

    return AnalysisSession(
        request=AnalysisRequest(
            question=question.strip(),
            dataframe=dataframe,
            profile=profile,
        ),
        plan=plan,
    )


def approve_plan(
    session: AnalysisSession,
) -> AnalysisSession:
    """Approve the AI-generated analysis plan."""

    if session.plan is None:
        raise PipelineError(
            "There is no analysis plan to approve."
        )

    if session.plan_approval != ApprovalStatus.PENDING:
        raise PipelineError(
            "Analysis plan has already been decided."
        )

    session.plan_approval = ApprovalStatus.APPROVED

    return session


def reject_plan(
    session: AnalysisSession,
) -> AnalysisSession:
    """Reject the AI-generated analysis plan."""

    if session.plan is None:
        raise PipelineError(
            "There is no analysis plan to reject."
        )

    if session.plan_approval != ApprovalStatus.PENDING:
        raise PipelineError(
            "Analysis plan has already been decided."
        )

    session.plan_approval = ApprovalStatus.REJECTED

    return session


def generate_code_for_approved_plan(
    session: AnalysisSession,
) -> AnalysisSession:
    """Generate code only after explicit plan approval."""

    if session.plan is None:
        raise PipelineError(
            "No analysis plan exists."
        )

    if session.plan_approval != ApprovalStatus.APPROVED:
        raise PipelineError(
            "User approval is required before generating code."
        )

    try:
        generated_code = generate_analysis_code(
            analysis_plan={
                "objective": session.plan.objective,
                "steps": session.plan.steps,
                "columns": session.plan.columns,
                "reasoning": session.plan.reasoning,
            }
        )

    except Exception as error:
        raise PipelineError(
            f"Unable to generate analysis code: {error}"
        ) from error

    session.generated_code = generated_code

    session.security_result = None
    session.code_approval = ApprovalStatus.PENDING

    return session


def validate_generated_analysis(
    session: AnalysisSession,
) -> AnalysisSession:
    """Run deterministic security validation on generated code."""

    if session.generated_code is None:
        raise PipelineError(
            "No generated code exists."
        )

    try:
        security_result = validate_generated_code(
            session.generated_code.code
        )

    except Exception as error:
        raise PipelineError(
            f"Security validation failed: {error}"
        ) from error

    session.security_result = security_result

    if not security_result.safe:
        session.code_approval = ApprovalStatus.REJECTED

    return session


def approve_generated_code(
    session: AnalysisSession,
) -> AnalysisSession:
    """Approve generated code after it passes security validation."""

    if session.generated_code is None:
        raise PipelineError(
            "No generated code exists."
        )

    if session.security_result is None:
        raise PipelineError(
            "Code must pass security validation first."
        )

    if not session.security_result.safe:
        raise PipelineError(
            "Security validation failed."
        )

    if session.code_approval != ApprovalStatus.PENDING:
        raise PipelineError(
            "Code approval has already been decided."
        )

    session.code_approval = ApprovalStatus.APPROVED

    return session


def reject_generated_code(
    session: AnalysisSession,
) -> AnalysisSession:
    """Reject generated code."""

    if session.generated_code is None:
        raise PipelineError(
            "No generated code exists."
        )

    if session.code_approval != ApprovalStatus.PENDING:
        raise PipelineError(
            "Code approval has already been decided."
        )

    session.code_approval = ApprovalStatus.REJECTED

    return session


def execute_approved_analysis(
    session: AnalysisSession,
) -> AnalysisSession:
    """Execute code only after security validation and user approval."""

    if session.generated_code is None:
        raise PipelineError(
            "No generated code exists."
        )

    if session.security_result is None:
        raise PipelineError(
            "Code must be security validated first."
        )

    if not session.security_result.safe:
        raise PipelineError(
            "Security validation failed."
        )

    if session.code_approval != ApprovalStatus.APPROVED:
        raise PipelineError(
            "User approval is required before execution."
        )

    try:
        session.execution_result = run_analysis(
            code=session.generated_code.code,
            dataframe=session.request.dataframe,
        )

    except Exception as error:
        raise PipelineError(
            f"Analysis execution failed: {error}"
        ) from error

    return session


def repair_failed_analysis(
    session: AnalysisSession,
) -> AnalysisSession:
    """
    Ask the repair agent to propose a correction after
    a failed execution.

    Repaired code is automatically returned to PENDING state.
    It must pass security validation and receive user approval again.
    """

    if session.execution_result is None:
        raise PipelineError(
            "No execution result exists."
        )

    if session.execution_result.success:
        raise PipelineError(
            "Cannot repair a successful execution."
        )

    if session.repair_attempts >= MAX_REPAIR_ATTEMPTS:
        raise PipelineError(
            "Maximum repair attempts reached."
        )

    if session.plan is None:
        raise PipelineError(
            "Analysis plan is missing."
        )

    if session.generated_code is None:
        raise PipelineError(
            "Generated code is missing."
        )

    error_message = (
        session.execution_result.stderr
        or "Analysis failed without an error message."
    )

    try:
        repair_result = repair_analysis_code(
            failed_code=session.generated_code.code,
            error_message=error_message,
            analysis_plan={
                "objective": session.plan.objective,
                "steps": session.plan.steps,
                "columns": session.plan.columns,
                "reasoning": session.plan.reasoning,
            },
        )

    except Exception as error:
        raise PipelineError(
            f"Unable to repair analysis: {error}"
        ) from error

    session.repair_result = repair_result
    session.repair_attempts += 1

    session.generated_code = GeneratedCode(
        code=repair_result.code,
        explanation=repair_result.explanation,
    )

    # A repaired program is completely untrusted again.
    session.security_result = None
    session.code_approval = ApprovalStatus.PENDING
    session.execution_result = None

    return session


def continue_analysis_workflow(
    session: AnalysisSession,
) -> AnalysisSession:
    """
    Advance the analysis session to the next safe stage.

    IMPORTANT:
    This function NEVER approves a plan or generated code
    on behalf of the user.

    It only performs operations that do not require
    human approval.
    """

    # ---------------------------------------------------------
    # Stage 1: Plan approval
    # ---------------------------------------------------------

    if session.plan_approval == ApprovalStatus.PENDING:
        return session

    if session.plan_approval == ApprovalStatus.REJECTED:
        return session

    # ---------------------------------------------------------
    # Stage 2: Generate code
    # ---------------------------------------------------------

    if session.generated_code is None:
        return generate_code_for_approved_plan(
            session
        )

    # ---------------------------------------------------------
    # Stage 3: Security validation
    # ---------------------------------------------------------

    if session.security_result is None:
        return validate_generated_analysis(
            session
        )

    # ---------------------------------------------------------
    # Stage 4: Security blocked
    # ---------------------------------------------------------

    if not session.security_result.safe:
        return session

    # ---------------------------------------------------------
    # Stage 5: Code approval
    # ---------------------------------------------------------

    if session.code_approval == ApprovalStatus.PENDING:
        return session

    if session.code_approval == ApprovalStatus.REJECTED:
        return session

    # ---------------------------------------------------------
    # Stage 6: Execute
    # ---------------------------------------------------------

    if session.execution_result is None:
        return execute_approved_analysis(
            session
        )

    # ---------------------------------------------------------
    # Stage 7: Successful result
    # ---------------------------------------------------------

    if session.execution_result.success:
        return session

    # ---------------------------------------------------------
    # Stage 8: Failed execution
    # ---------------------------------------------------------

    if session.repair_attempts >= MAX_REPAIR_ATTEMPTS:
        return session

    # ---------------------------------------------------------
    # Stage 9: Repair
    # ---------------------------------------------------------

    return repair_failed_analysis(
        session
    )