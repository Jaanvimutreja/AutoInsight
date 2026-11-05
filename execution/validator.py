import ast
from dataclasses import dataclass


class CodeSecurityError(Exception):
    """Raised when generated code violates security rules."""
    pass


@dataclass
class SecurityResult:
    safe: bool
    reason: str


# Imports that are not required for normal Pandas analysis.
BLOCKED_MODULES = {
    "os",
    "subprocess",
    "sys",
    "shutil",
    "socket",
    "requests",
    "httpx",
    "urllib",
    "pathlib",
    "ctypes",
    "pickle",
    "marshal",
    "builtins",
}


# Functions that can interact with the operating system,
# filesystem, network, processes, or dynamic code execution.
BLOCKED_FUNCTIONS = {
    "eval",
    "exec",
    "compile",
    "open",
    "__import__",
    "input",
}


def validate_generated_code(code: str) -> SecurityResult:
    """
    Perform static security validation on AI-generated Python code.

    This function does NOT execute the code.
    """

    if not isinstance(code, str):
        raise CodeSecurityError(
            "Generated code must be a string."
        )

    if not code.strip():
        raise CodeSecurityError(
            "Generated code is empty."
        )

    try:
        tree = ast.parse(code)
    except SyntaxError as error:
        raise CodeSecurityError(
            f"Generated code contains invalid Python syntax: {error}"
        ) from error

    for node in ast.walk(tree):

        # Check imports
        if isinstance(node, ast.Import):
            for alias in node.names:
                module = alias.name.split(".")[0]

                if module in BLOCKED_MODULES:
                    raise CodeSecurityError(
                        f"Import of '{module}' is not permitted."
                    )

        # Check "from module import ..."
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                module = node.module.split(".")[0]

                if module in BLOCKED_MODULES:
                    raise CodeSecurityError(
                        f"Import from '{module}' is not permitted."
                    )

        # Check dangerous function calls
        elif isinstance(node, ast.Call):

            if isinstance(node.func, ast.Name):
                if node.func.id in BLOCKED_FUNCTIONS:
                    raise CodeSecurityError(
                        f"Function '{node.func.id}' is not permitted."
                    )

            elif isinstance(node.func, ast.Attribute):
                if node.func.attr in BLOCKED_FUNCTIONS:
                    raise CodeSecurityError(
                        f"Function '{node.func.attr}' is not permitted."
                    )

    return SecurityResult(
        safe=True,
        reason="Code passed static security validation."
    )