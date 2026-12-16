"""The single source of runtime configuration for the intermediate harness.

Every value that comes from the environment is read here, once, and validated
by pydantic. No other module reads ``os.environ``. Callers build a ``Settings``
object (usually through ``get_settings``) and pass the pieces they need on:

    settings = get_settings()
    run_agent(..., limits=settings.execution_limits(),
              retry_policy=settings.retry_policy())

Precedence, highest first (a waterfall):

1. Real process environment variables (a secret store or CI wins over a file).
2. The nearest ``.env`` file, if any. pydantic-settings' own ``env_file_depth``
   searches the current working directory, then its parent, then the parent's
   parent, one at a time, up to ``DOTENV_SEARCH_DEPTH`` parents. The first one
   found is used on its own (files are not merged). A value in ``.env`` always
   beats a value passed in code.
3. Arguments passed to ``Settings(...)`` in code.
4. The defaults in this module.

A missing ``.env`` is not an error. An empty value counts as unset, so it falls
through to the next level. Variables use the ``HARNESS_`` prefix, except the
API key, which keeps the standard ``OPENAI_API_KEY`` name. ``.env`` is ignored
by git (see ``.gitignore``); never commit it, and start from ``.env.example``.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field, SecretStr, model_validator
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
)

from intermediate_agentic_harness.execution import ExecutionLimits
from intermediate_agentic_harness.reliability import RetryPolicy
from intermediate_agentic_harness.session_log import NullRecorder, SessionRecorder

ReasoningEffort = Literal["minimal", "low", "medium", "high"]

# How many parent folders of the current directory to search for ".env"
# (pydantic-settings' env_file_depth). Large enough to reach the filesystem root.
DOTENV_SEARCH_DEPTH = 100


class Settings(BaseSettings):
    """Validated runtime configuration. Immutable after construction."""

    model_config = SettingsConfigDict(
        env_prefix="HARNESS_",
        extra="ignore",
        frozen=True,
        case_sensitive=False,
        # Optional file layer: skipped silently when no file is found.
        env_file=".env",
        env_file_depth=DOTENV_SEARCH_DEPTH,
        # utf-8-sig also accepts a BOM written by some Windows editors.
        env_file_encoding="utf-8-sig",
        # An empty variable (common in CI and docker-compose) means "unset".
        env_ignore_empty=True,
    )

    # Note: extra="ignore" applies to constructor arguments only; an unknown
    # HARNESS_* variable (a typo such as HARNESS_MAX_STEP) is ignored by
    # pydantic-settings, so check variable names against the fields below.

    # --- Execution limits (see ExecutionLimits) ---------------------------
    # The run timeout covers the whole run: every model turn, retry and tool
    # call. It must hold openai_request_timeout_seconds x retry_max_attempts plus
    # the backoff (60 x 3 + 3 = 183 s), so 240 s lets one slow turn use all three
    # attempts. The core dataclass default (30 s) is meant for the offline demo.
    timeout_seconds: float = Field(default=240.0, gt=0, allow_inf_nan=False)
    max_steps: int = Field(default=5, ge=1)
    max_tool_calls: int = Field(default=10, ge=0)

    # --- Retry policy (see RetryPolicy) -----------------------------------
    # Three attempts in total, because every retried request may be billed. The
    # delay doubles from 1 s up to the 8 s cap; 0.1 s is too short for a
    # rate-limited or overloaded API, and Retry-After is not read (decision D9).
    retry_max_attempts: int = Field(default=3, ge=1)
    retry_initial_delay_seconds: float = Field(default=1.0, ge=0, allow_inf_nan=False)
    retry_max_delay_seconds: float = Field(default=8.0, ge=0, allow_inf_nan=False)

    # --- OpenAI Responses adapter (Phase 07) ------------------------------
    # The key is read from the conventional OPENAI_API_KEY name, not
    # HARNESS_OPENAI_API_KEY. SecretStr keeps it out of repr(), logs and
    # tracebacks; call .get_secret_value() only where the client is built.
    openai_api_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("OPENAI_API_KEY"),
        repr=False,
    )
    openai_model_id: str = Field(default="gpt-6-luna", min_length=1)
    # Reasoning tokens count against this cap, and a response cut off by it is a
    # permanent error (decision D4). Too low fails runs; too high only raises the
    # worst-case cost per call. Placeholder until the live smoke test (Step 6).
    openai_max_output_tokens: int = Field(default=16384, ge=1)
    # Per request. A request that times out is retried and may be billed again,
    # so a slow but valid answer must not be cut off. Keep it at or below the run
    # timeout, which is the hard stop.
    openai_request_timeout_seconds: float = Field(
        default=60.0, gt=0, allow_inf_nan=False
    )
    openai_reasoning_effort: ReasoningEffort | None = None
    # None means "use the provider default" (parallel calls enabled).
    openai_allows_parallel_tool_calls: bool | None = None
    # False is the safe default: responses are not retained by the provider.
    openai_stores_responses: bool = False

    # --- Session log (see plans/SESSION_LOGGING_STRUCTLOG_PLAN.md) --------
    # One JSON Lines file per run, holding full prompts, answers and tool
    # output in clear text. Off by default; turn it on for real-model runs.
    session_log_is_on: bool = False
    # A relative path is resolved against the current working directory.
    session_log_dir: Path = Path("logs/sessions")
    # Files older than this many days are deleted when a new session opens.
    session_log_retention_days: int = Field(default=7, ge=1, le=36_500)

    @model_validator(mode="after")
    def _delays_are_ordered(self) -> Settings:
        if self.retry_initial_delay_seconds > self.retry_max_delay_seconds:
            raise ValueError(
                "retry_initial_delay_seconds must not exceed retry_max_delay_seconds."
            )
        return self

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        """Order the sources: process environment, nearest .env, arguments."""
        # Secrets directories (file_secret_settings) are deliberately unsupported.
        return env_settings, dotenv_settings, init_settings

    def execution_limits(self) -> ExecutionLimits:
        """Build the harness limits; other limits keep their defaults."""
        return ExecutionLimits(
            timeout_seconds=self.timeout_seconds,
            max_steps=self.max_steps,
            max_tool_calls=self.max_tool_calls,
        )

    def retry_policy(self) -> RetryPolicy:
        """Build the retry policy used for model calls and tools."""
        return RetryPolicy(
            max_attempts=self.retry_max_attempts,
            initial_delay_seconds=self.retry_initial_delay_seconds,
            max_delay_seconds=self.retry_max_delay_seconds,
        )

    def session_recorder(self) -> SessionRecorder | NullRecorder:
        """Build the session log recorder; a no-op one when logging is off."""
        if not self.session_log_is_on:
            return NullRecorder()
        secrets = (
            [self.openai_api_key.get_secret_value()]
            if self.openai_api_key is not None
            else []
        )
        return SessionRecorder(
            self.session_log_dir,
            retention_days=self.session_log_retention_days,
            secrets=secrets,
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide settings, read from the environment once.

    Tests that change the environment should construct ``Settings()`` directly
    or call ``get_settings.cache_clear()``.
    """
    return Settings()
