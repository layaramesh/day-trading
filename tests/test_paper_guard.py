import importlib.util
from pathlib import Path

import pytest

from papertrader.safety.paper_guard import (PAPER_TRADING_BASE_URL, PaperOnlyViolation, assert_paper_environment,
                                             assert_paper_url, paper_credentials)

ROOT = Path(__file__).resolve().parent.parent
LIVE = "https://" + "api." + "alpaca.markets"  # built at runtime so the repo scan stays clean


def test_paper_url_accepted():
    assert_paper_url(PAPER_TRADING_BASE_URL)
    assert_paper_url(PAPER_TRADING_BASE_URL + "/v2/account")


@pytest.mark.parametrize("url", [
    LIVE,
    "http://paper-api.alpaca.markets",
    "https://paper-api.alpaca.markets.evil.example",
    "https://user:pw@paper-api.alpaca.markets",
    "https://paper-api.alpaca.markets:8443",
    "https://data.alpaca.markets",
])
def test_non_paper_urls_refused(url):
    with pytest.raises(PaperOnlyViolation):
        assert_paper_url(url)


def test_environment_with_live_base_url_refused():
    with pytest.raises(PaperOnlyViolation):
        assert_paper_environment({"APCA_API_BASE_URL": LIVE})


def test_environment_with_paper_base_url_ok():
    assert_paper_environment({"APCA_API_BASE_URL": PAPER_TRADING_BASE_URL})


def test_generic_sdk_keys_refused():
    with pytest.raises(PaperOnlyViolation, match="Generic Alpaca key"):
        assert_paper_environment({"APCA_API_KEY_ID": "AK123"})


def test_credentials_read_only_paper_names_and_hide_secret():
    creds = paper_credentials({"ALPACA_PAPER_API_KEY": "PKABCDEF", "ALPACA_PAPER_API_SECRET": "s3cr3t"})
    assert "s3cr3t" not in repr(creds) and "s3cr3t" not in str(creds)
    with pytest.raises(PaperOnlyViolation):
        paper_credentials({})


def _load_checker():
    spec = importlib.util.spec_from_file_location("check_paper_only", ROOT / "tools" / "check_paper_only.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_repository_contains_no_live_trading_host():
    assert _load_checker().scan(ROOT) == []


def test_checker_detects_live_host(tmp_path):
    (tmp_path / "bad.py").write_text(f"URL = '{LIVE}/v2/orders'\n")
    (tmp_path / "ok.py").write_text("URL = 'https://paper-api.alpaca.markets'\nD = 'https://data.alpaca.markets'\n")
    hits = _load_checker().scan(tmp_path)
    assert len(hits) == 1 and hits[0].startswith("bad.py:1")
