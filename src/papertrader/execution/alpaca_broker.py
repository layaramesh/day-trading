"""Alpaca PAPER broker. Refuses to construct against anything but the paper endpoint."""

from __future__ import annotations

from ..safety.paper_guard import PAPER_TRADING_BASE_URL, PaperCredentials, PaperOnlyViolation, assert_paper_url
from .broker import BrokerAccount, BrokerError, BrokerOrder, BrokerPosition, DuplicateClientOrderId, MarketClock


def _url_of(client) -> str:
    url = getattr(client, "_base_url", "")
    return getattr(url, "value", url)


class AlpacaPaperBroker:
    def __init__(self, creds: PaperCredentials, client=None):
        if client is None:
            from alpaca.trading.client import TradingClient
            client = TradingClient(creds.key_id, creds.secret, paper=True, url_override=PAPER_TRADING_BASE_URL)
        assert_paper_url(str(_url_of(client)))
        self._c = client

    def verify(self) -> BrokerAccount:
        """Startup check: the paper endpoint must accept these keys. Live keys are rejected by it."""
        acct = self.account()
        if acct.trading_blocked:
            raise PaperOnlyViolation("paper account is blocked from trading")
        return acct

    def _wrap(self, fn, *args, **kw):
        try:
            return fn(*args, **kw)
        except Exception as exc:  # alpaca-py raises APIError and requests exceptions
            text = str(exc)
            if "client_order_id must be unique" in text:
                raise DuplicateClientOrderId(text) from exc
            raise BrokerError(text) from exc

    @staticmethod
    def _order(o, parent: str | None = None) -> BrokerOrder:
        val = lambda x: getattr(x, "value", x)
        return BrokerOrder(str(o.id), o.client_order_id, o.symbol, val(o.side), int(float(o.qty or 0)),
                           int(float(o.filled_qty or 0)), float(o.filled_avg_price) if o.filled_avg_price else None,
                           val(o.status), val(o.order_class) or "simple", o.created_at, parent)

    def account(self) -> BrokerAccount:
        a = self._wrap(self._c.get_account)
        return BrokerAccount(a.account_number, float(a.equity), float(a.cash), float(a.buying_power), str(getattr(a.status, "value", a.status)),
                             bool(a.trading_blocked or a.account_blocked))

    def positions(self) -> dict[str, BrokerPosition]:
        out = {}
        for p in self._wrap(self._c.get_all_positions):
            out[p.symbol] = BrokerPosition(p.symbol, int(float(p.qty)), float(p.avg_entry_price), float(p.market_value or 0))
        return out

    def open_orders(self) -> list[BrokerOrder]:
        from alpaca.trading.enums import QueryOrderStatus
        from alpaca.trading.requests import GetOrdersRequest
        out = []
        for o in self._wrap(self._c.get_orders, GetOrdersRequest(status=QueryOrderStatus.OPEN, nested=True)):
            parent = self._order(o)
            if parent.is_open:
                out.append(parent)
            out.extend(leg for leg in (self._order(x, o.client_order_id) for x in (o.legs or [])) if leg.is_open)
        return out

    def order_by_client_id(self, client_order_id: str) -> BrokerOrder | None:
        try:
            return self._order(self._c.get_order_by_client_id(client_order_id))
        except Exception as exc:
            if "not found" in str(exc).lower() or "404" in str(exc):
                return None
            raise BrokerError(str(exc)) from exc

    def submit_entry(self, client_order_id, symbol, qty, stop, take_profit) -> BrokerOrder:
        from alpaca.trading.enums import OrderClass, OrderSide, TimeInForce
        from alpaca.trading.requests import MarketOrderRequest, StopLossRequest, TakeProfitRequest
        req = MarketOrderRequest(symbol=symbol, qty=qty, side=OrderSide.BUY, time_in_force=TimeInForce.DAY,
                                 client_order_id=client_order_id,
                                 order_class=OrderClass.BRACKET if take_profit else OrderClass.OTO,
                                 stop_loss=StopLossRequest(stop_price=round(stop, 2)),
                                 take_profit=TakeProfitRequest(limit_price=round(take_profit, 2)) if take_profit else None)
        return self._order(self._wrap(self._c.submit_order, req))

    def submit_exit(self, client_order_id, symbol, qty) -> BrokerOrder:
        from alpaca.trading.enums import OrderSide, TimeInForce
        from alpaca.trading.requests import MarketOrderRequest
        req = MarketOrderRequest(symbol=symbol, qty=qty, side=OrderSide.SELL, time_in_force=TimeInForce.DAY,
                                 client_order_id=client_order_id)
        return self._order(self._wrap(self._c.submit_order, req))

    def cancel_orders_for(self, symbol: str) -> None:
        for o in self.open_orders():
            if o.symbol == symbol:
                self._wrap(self._c.cancel_order_by_id, o.broker_id)

    def cancel_all(self) -> None:
        self._wrap(self._c.cancel_orders)

    def close_all_positions(self) -> None:
        self._wrap(self._c.close_all_positions, cancel_orders=True)

    def clock(self) -> MarketClock:
        c = self._wrap(self._c.get_clock)
        return MarketClock(c.timestamp, c.is_open, c.next_open, c.next_close)
