"""
core/config.py — System-wide Configuration
"""

from pydantic_settings import BaseSettings
from pydantic import Field


# -----------------------------------------------------------------------------
# Settings — reads from your .env file automatically
# -----------------------------------------------------------------------------

class Settings(BaseSettings):
    """
    Loads config from environment variables / .env file.
    Priority: environment variable > .env file > default value
    """

    openai_api_key: str = Field(default="")
    llm_model: str      = Field(default="gpt-4o-mini")

    class Config:
        env_file = ".env"
        extra    = "ignore"


# Single shared instance — imported by every other module
settings = Settings()