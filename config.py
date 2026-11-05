import streamlit as st


class ConfigurationError(Exception):
    """Raised when required application configuration is missing."""
    pass


def get_groq_api_key() -> str:
    """
    Retrieve the Groq API key from Streamlit secrets.

    The key is never stored in source code.
    """

    try:
        api_key = st.secrets["GROQ_API_KEY"]

    except (KeyError, FileNotFoundError):
        raise ConfigurationError(
            "GROQ_API_KEY is not configured."
        )

    if not isinstance(api_key, str) or not api_key.strip():
        raise ConfigurationError(
            "GROQ_API_KEY is empty."
        )

    return api_key.strip()