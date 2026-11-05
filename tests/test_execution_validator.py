import pytest

from execution.validator import (
    CodeSecurityError,
    validate_generated_code,
)


# ─────────────────────────────────────────────
# SAFE CODE
# ─────────────────────────────────────────────

def test_safe_pandas_code_is_allowed():
    code = """
import pandas as pd

result = df.groupby("region")["revenue"].sum()
"""

    result = validate_generated_code(code)

    assert result.safe is True


def test_basic_python_operations_are_allowed():
    code = """
result = df["revenue"].mean()
total = df["revenue"].sum()
"""

    result = validate_generated_code(code)

    assert result.safe is True


# ─────────────────────────────────────────────
# IMPORT ATTACKS
# ─────────────────────────────────────────────

def test_os_import_is_blocked():
    code = """
import os
os.system("whoami")
"""

    with pytest.raises(CodeSecurityError):
        validate_generated_code(code)


def test_subprocess_import_is_blocked():
    code = """
import subprocess
subprocess.run(["whoami"])
"""

    with pytest.raises(CodeSecurityError):
        validate_generated_code(code)


def test_socket_import_is_blocked():
    code = """
import socket
socket.socket()
"""

    with pytest.raises(CodeSecurityError):
        validate_generated_code(code)


def test_requests_import_is_blocked():
    code = """
import requests
requests.get("https://example.com")
"""

    with pytest.raises(CodeSecurityError):
        validate_generated_code(code)


def test_pathlib_import_is_blocked():
    code = """
from pathlib import Path
Path("secret.txt").read_text()
"""

    with pytest.raises(CodeSecurityError):
        validate_generated_code(code)


# ─────────────────────────────────────────────
# DANGEROUS FUNCTION ATTACKS
# ─────────────────────────────────────────────

def test_exec_is_blocked():
    code = """
exec("print('malicious')")
"""

    with pytest.raises(CodeSecurityError):
        validate_generated_code(code)


def test_eval_is_blocked():
    code = """
result = eval("2 + 2")
"""

    with pytest.raises(CodeSecurityError):
        validate_generated_code(code)


def test_open_is_blocked():
    code = """
file = open("secret.txt", "r")
"""

    with pytest.raises(CodeSecurityError):
        validate_generated_code(code)


def test_import_function_is_blocked():
    code = """
module = __import__("os")
"""

    with pytest.raises(CodeSecurityError):
        validate_generated_code(code)


# ─────────────────────────────────────────────
# SYNTAX / INPUT VALIDATION
# ─────────────────────────────────────────────

def test_invalid_python_is_rejected():
    code = """
this is not valid python !!!
"""

    with pytest.raises(CodeSecurityError):
        validate_generated_code(code)


def test_empty_code_is_rejected():
    with pytest.raises(CodeSecurityError):
        validate_generated_code("")


def test_non_string_code_is_rejected():
    with pytest.raises(CodeSecurityError):
        validate_generated_code(None)


# ─────────────────────────────────────────────
# ATTRIBUTE-BASED ATTACK
# ─────────────────────────────────────────────

def test_dangerous_attribute_call_is_blocked():
    code = """
something.exec("malicious")
"""

    with pytest.raises(CodeSecurityError):
        validate_generated_code(code)