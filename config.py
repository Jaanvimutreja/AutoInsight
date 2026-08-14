import os


class ConfigurationError(Exception):
    """Raised when required application configuration is missing."""
    pass


def get_groq_api_key() -> str:
    """
    Retrieve the Groq API key from the runtime environment.

    The key is never stored in source code.
    """

    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise ConfigurationError(
            "GROQ_API_KEY is not configured."
        )

    return api_key
