"""Transaction cost and slippage model.

Commission is $0 at Alpaca. Regulatory fees apply to sells. Slippage is a
fixed floor per side by asset class plus a fraction of the fill bar's range,
always against us. ``multiplier`` scales every cost (the 2x cost-robustness gate).

The fee rates are defaults to check against the current SEC Section 31 rate and
FINRA TAF schedule before relying on small-dollar results; they are tiny next
to slippage.
"""

from __future__ import annotations

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class CostModel:
    slippage_bps_etf: float = 3.0
    slippage_bps_stock: float = 8.0
    range_fraction: float = 0.10          # extra slippage: this share of the bar's high-low range
    sec_fee_per_dollar_sold: float = 0.0000278
    taf_per_share_sold: float = 0.000195
    taf_max_per_trade: float = 9.79
    multiplier: float = 1.0

    def scaled(self, multiplier: float) -> "CostModel":
        return replace(self, multiplier=self.multiplier * multiplier)

    def slippage(self, price: float, bar_high: float, bar_low: float, asset_class: str) -> float:
        bps = self.slippage_bps_etf if asset_class == "etf" else self.slippage_bps_stock
        rng = max(0.0, bar_high - bar_low)
        return self.multiplier * (price * bps / 10_000 + self.range_fraction * rng)

    def buy_price(self, price: float, bar_high: float, bar_low: float, asset_class: str) -> float:
        return price + self.slippage(price, bar_high, bar_low, asset_class)

    def sell_price(self, price: float, bar_high: float, bar_low: float, asset_class: str) -> float:
        return max(0.01, price - self.slippage(price, bar_high, bar_low, asset_class))

    def sell_fees(self, qty: int, price: float) -> float:
        taf = min(self.taf_per_share_sold * qty, self.taf_max_per_trade)
        return self.multiplier * (self.sec_fee_per_dollar_sold * qty * price + taf)
