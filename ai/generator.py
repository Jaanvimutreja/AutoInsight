import json
from dataclasses import dataclass
from typing import Any

from groq import Groq

from config import get_groq_api_key


class GeneratorError(Exception):
    """Raised when analysis code cannot be generated safely."""
    pass


@dataclass
class GeneratedCode:
    code: str
    explanation: str


def validate_generated_response(
    response: dict[str, Any],
) -> GeneratedCode:

    if not isinstance(response, dict):
        raise GeneratorError(
            "AI returned an invalid response format."
        )

    required_fields = {"code", "explanation"}

    missing_fields = required_fields - response.keys()

    if missing_fields:
        raise GeneratorError(
            f"Generated response is missing: {missing_fields}"
        )

    code = response["code"]
    explanation = response["explanation"]

    if not isinstance(code, str) or not code.strip():
        raise GeneratorError(
            "Generated code is empty."
        )

    if not isinstance(explanation, str):
        raise GeneratorError(
            "Generated explanation must be text."
        )

    return GeneratedCode(
        code=code.strip(),
        explanation=explanation.strip(),
    )


def generate_analysis_code(
    analysis_plan: dict[str, Any],
) -> GeneratedCode:

    if not isinstance(analysis_plan, dict):
        raise GeneratorError(
            "Invalid analysis plan."
        )

    prompt = f"""
You are AutoInsight's Python data-analysis code generator.

Generate code ONLY for the approved analysis plan.

The dataset is available as:

dataset.csv

The Python program must:

- import pandas as pd
- read dataset.csv into a DataFrame named df
- use only columns that exist in the approved plan
- perform only the requested analysis
- print the final result
- use matplotlib only when visualization is explicitly required
- never access files other than dataset.csv

SECURITY RULES:

Do NOT:
- import os
- import sys
- import subprocess
- import socket
- import requests
- import pathlib
- import shutil
- use eval()
- use exec()
- use compile()
- access environment variables
- access secrets
- execute shell commands
- install packages
- make network requests

IMPORTANT OUTPUT RULE:

Return ONLY one valid JSON object.

The JSON object MUST contain exactly:

code
explanation

The value of "code" MUST be a complete Python program.

The value of "explanation" MUST be a short plain-text explanation.

Do not put markdown fences around the code.

Do not add any text before or after the JSON object.

Approved analysis plan:

{json.dumps(analysis_plan, ensure_ascii=False, default=str)}
"""

    try:
        client = Groq(
            api_key=get_groq_api_key()
        )

        response = client.chat.completions.create(
            model="openai/gpt-oss-20b",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a careful Python data-analysis "
                        "code generator. "
                        "Return valid JSON only."
                    ),
                },
                {
                    "role": "user",
                    "content": prompt,
                },
            ],
            temperature=0,
            include_reasoning=False,
            response_format={
                "type": "json_object"
            },
        )

        if not response.choices:
            raise GeneratorError(
                "Groq returned no response choices."
            )

        content = response.choices[0].message.content

        if not content:
            raise GeneratorError(
                "Groq returned an empty response."
            )

        try:
            raw_response = json.loads(content)

        except json.JSONDecodeError as error:
            raise GeneratorError(
                "Groq returned invalid JSON."
            ) from error

        return validate_generated_response(
            raw_response
        )

    except GeneratorError:
        raise

    except Exception as error:
        raise GeneratorError(
            f"Unable to generate analysis code: {error}"
        ) from error