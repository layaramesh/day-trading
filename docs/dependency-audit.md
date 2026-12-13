# Dependency audit (2026-12-13)

Approved by laya on 2026-12-13. Versions are pinned in `pyproject.toml` and, with every
transitive dependency, in `requirements.lock`. CI runs `pip-audit` on every change.

Result on 2026-12-13: `pip-audit` reported no known vulnerabilities. All 35 packages use
permissive licences (MIT, BSD, Apache 2.0, PSF) or MPL 2.0 (certifi, hypothesis), which is
file-level copyleft and fine for unmodified use. Virtual environment size: about 420 MB on disk.

| Package | Version | Licence | Why |
| --- | --- | --- | --- |
| alpaca-py | 0.45.0 | Apache-2.0 | Official Alpaca SDK (paper trading, market data) |
| pandas | 3.1.2 | BSD-3-Clause | Bars and results |
| numpy | 2.5.5 | BSD-3-Clause | Indicators and maths |
| pyarrow | 26.0.1 | Apache-2.0 | Parquet bar cache |
| scipy | 1.18.1 | BSD-3-Clause | Statistical tests |
| pydantic | 2.14.4 | MIT | Validated messages (also used by alpaca-py) |
| fastapi | 0.168.0 | MIT | Read-only dashboard API |
| uvicorn | 0.56.0 | BSD-3-Clause | Dashboard server |
| pytest | 9.2.0 | MIT | Tests (dev) |
| hypothesis | 6.173.2 | MPL-2.0 | Property-based tests (dev) |

Notable transitive packages: requests, urllib3, websockets, msgpack, sseclient-py (alpaca-py);
starlette, anyio, opentelemetry-api (fastapi). Full list: `requirements.lock`.
