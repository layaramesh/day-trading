from .gap_continuation import GapContinuation
from .intraday_momentum import IntradayMomentum
from .orb import OpeningRangeBreakout
from .vwap_reversion import VwapReversion

STRATEGIES = {cls.id: cls for cls in (OpeningRangeBreakout, IntradayMomentum, VwapReversion, GapContinuation)}
