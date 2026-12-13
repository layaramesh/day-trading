"""Paper-only enforcement.

This system must never talk to a live brokerage account. The guard is layered:

1. The only trading base URL in the code base is ``PAPER_TRADING_BASE_URL``.
   ``tools/check_paper_only.py`` (run in CI and by the test suite) fails if the
   live trading host appears anywhere else in the repository.
2. ``assert_paper_environment`` refuses to start when the environment points the
   Alpaca SDK at any other trading URL, or when keys are supplied under the
   SDK's generic variable names instead of the paper-specific names below.
3. ``paper_credentials`` only ever reads the paper-specific variable names.

Phase 3 adds a startup call to the paper endpoint that must succeed with these
keys before any order code runs (live keys are rejected by the paper endpoint).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Mapping
from urllib.parse import urlparse

PAPER_TRADING_BASE_URL = "https://paper-api.alpaca.markets"
PAPER_TRADING_HOST = "paper-api.alpaca.markets"

KEY_ENV = "ALPACA_PAPER_API_KEY"
SECRET_ENV = "ALPACA_PAPER_API_SECRET"

# Variables the Alpaca SDKs read on their own. If any of these is set, an SDK
# could silently pick it up, so we refuse to run unless it is the paper URL.
SDK_BASE_URL_VARS = ("APCA_API_BASE_URL", "ALPACA_BASE_URL", "ALPACA_API_BASE_URL")
# Generic key variables: refused, so that a live key exported for some other tool
# can never be picked up by this one.
SDK_KEY_VARS = ("APCA_API_KEY_ID", "APCA_API_SECRET_KEY", "ALPACA_API_KEY", "ALPACA_SECRET_KEY")


class PaperOnlyViolation(RuntimeError):
    """Raised when anything suggests a non-paper brokerage connection."""


@dataclass(frozen=True)
class PaperCredentials:
    key_id: str
    secret: str

    def __repr__(self) -> str:  # never print secrets
        return f"PaperCredentials(key_id='{self.key_id[:4]}…', secret='***')"

    __str__ = __repr__


def assert_paper_url(url: str) -> None:
    """Raise unless ``url`` is exactly the Alpaca paper trading endpoint."""
    parsed = urlparse(url.strip())
    if parsed.scheme != "https" or parsed.hostname != PAPER_TRADING_HOST or parsed.port not in (None, 443):
        raise PaperOnlyViolation(f"Refusing non-paper trading endpoint: {parsed.scheme}://{parsed.hostname}")
    if parsed.username or parsed.password:
        raise PaperOnlyViolation("Refusing a trading URL that embeds credentials")


def assert_paper_environment(env: Mapping[str, str] | None = None) -> None:
    """Refuse to run if the environment could route orders anywhere but paper."""
    env = os.environ if env is None else env
    for var in SDK_BASE_URL_VARS:
        value = env.get(var)
        if value:
            assert_paper_url(value)
    present = [v for v in SDK_KEY_VARS if env.get(v)]
    if present:
        raise PaperOnlyViolation(
            "Generic Alpaca key variables are set (" + ", ".join(present) + "). "
            f"Unset them and use {KEY_ENV} / {SECRET_ENV} with paper keys only."
        )


def paper_credentials(env: Mapping[str, str] | None = None) -> PaperCredentials:
    env = os.environ if env is None else env
    assert_paper_environment(env)
    key, secret = env.get(KEY_ENV, "").strip(), env.get(SECRET_ENV, "").strip()
    if not key or not secret:
        raise PaperOnlyViolation(f"Missing {KEY_ENV} or {SECRET_ENV}")
    return PaperCredentials(key, secret)
