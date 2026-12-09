"""Demo-only profit exits for positions opened by this system."""

from __future__ import annotations

import math

from infrastructure.execution.safety import ExecutionDisabledError


class DemoProfitManager:
    """Close only this system's demo positions after positive net floating P/L."""

    def __init__(self, *, api=None, magic=735021, deviation_points=20,
                 expected_profit_buffer=0.0):
        if (isinstance(expected_profit_buffer, bool)
                or not isinstance(expected_profit_buffer, (int, float))
                or not math.isfinite(expected_profit_buffer) or expected_profit_buffer < 0):
            raise ValueError("expected_profit_buffer must be finite and non-negative")
        self.api = api
        self.magic = int(magic)
        self.deviation_points = int(deviation_points)
        self.expected_profit_buffer = float(expected_profit_buffer)

    def managed_positions(self, symbol):
        api = self._api()
        positions = api.positions_get(symbol=symbol)
        if positions is None:
            raise ExecutionDisabledError("MT5 could not read positions for profit monitoring")
        return [position for position in positions
                if int(getattr(position, "magic", -1)) == self.magic]

    def close_profitable_positions(self, symbol, *, profit_threshold=0.0):
        if isinstance(profit_threshold, bool) or not isinstance(profit_threshold, (int, float)):
            raise ValueError("profit_threshold must be a finite number")
        if not math.isfinite(float(profit_threshold)):
            raise ValueError("profit_threshold must be a finite number")
        api = self._api()
        closed = []
        for position in self.managed_positions(symbol):
            net_profit = (float(getattr(position, "profit", 0.0))
                          + float(getattr(position, "swap", 0.0))
                          + float(getattr(position, "commission", 0.0)))
            if net_profit <= float(profit_threshold):
                continue
            closed.append(self._close(api, position, symbol, net_profit, float(profit_threshold)))
        return closed

    def _close(self, api, position, symbol, net_profit, profit_threshold):
        terminal, account = api.terminal_info(), api.account_info()
        if (terminal is None or account is None or not getattr(terminal, "connected", False)
                or not getattr(terminal, "trade_allowed", False)):
            raise ExecutionDisabledError("MT5 is not connected and trade-enabled")
        if getattr(account, "trade_mode", None) != getattr(api, "ACCOUNT_TRADE_MODE_DEMO", 0):
            raise ExecutionDisabledError("Profit exits are restricted to a verified MT5 demo account")
        info, tick = api.symbol_info(symbol), api.symbol_info_tick(symbol)
        if info is None or tick is None:
            raise ExecutionDisabledError("MT5 symbol metadata or tick is unavailable for profit exit")
        close_type = (api.ORDER_TYPE_SELL if position.type == api.POSITION_TYPE_BUY
                      else api.ORDER_TYPE_BUY)
        price = float(tick.bid if close_type == api.ORDER_TYPE_SELL else tick.ask)
        request = {
            "action": api.TRADE_ACTION_DEAL,
            "symbol": symbol,
            "volume": float(position.volume),
            "type": close_type,
            "position": int(position.ticket),
            "price": price,
            "deviation": self.deviation_points,
            "magic": self.magic,
            "comment": "profit-exit",
            "type_time": api.ORDER_TIME_GTC,
            "type_filling": self._filling(api, info),
        }
        checked = api.order_check(request)
        if checked is None or getattr(checked, "retcode", None) != 0:
            details = repr(checked)
            if checked is None:
                last_error = getattr(api, "last_error", None)
                if callable(last_error):
                    details += f"; last_error={last_error()!r}"
            else:
                details += f"; comment={getattr(checked, 'comment', None)!r}"
            raise ExecutionDisabledError(f"Broker rejected profit close: {details}")
        latest_positions = api.positions_get(ticket=int(position.ticket))
        if latest_positions is None:
            raise ExecutionDisabledError("MT5 could not recheck the position before profit close")
        if not latest_positions:
            return {"ticket": int(position.ticket), "status": "ALREADY_CLOSED"}
        latest = latest_positions[0]
        latest_net = (float(getattr(latest, "profit", 0.0))
                      + float(getattr(latest, "swap", 0.0))
                      + float(getattr(latest, "commission", 0.0)))
        latest_tick = api.symbol_info_tick(symbol)
        if latest_tick is None:
            raise ExecutionDisabledError("MT5 did not provide a fresh tick before profit close")
        price = float(latest_tick.bid if close_type == api.ORDER_TYPE_SELL else latest_tick.ask)
        request["price"] = price
        checked = api.order_check(request)
        if checked is None or getattr(checked, "retcode", None) != 0:
            raise ExecutionDisabledError(f"MT5 rejected refreshed profit-close precheck: {checked!r}")
        net_at_close = latest_net
        calculator = getattr(api, "order_calc_profit", None)
        if callable(calculator):
            position_order_type = (api.ORDER_TYPE_BUY if position.type == api.POSITION_TYPE_BUY
                                   else api.ORDER_TYPE_SELL)
            calculated = calculator(position_order_type, symbol, float(position.volume),
                                    float(position.price_open), price)
            if calculated is None or not math.isfinite(float(calculated)):
                raise ExecutionDisabledError("MT5 could not estimate net P/L at the refreshed close quote")
            net_at_close = (float(calculated) + float(getattr(latest, "swap", 0.0))
                            + float(getattr(latest, "commission", 0.0)))
        required_profit = float(profit_threshold) + self.expected_profit_buffer
        if net_at_close <= required_profit:
            return {"ticket": int(position.ticket), "status": "NO_LONGER_PROFITABLE",
                    "net_profit_at_recheck": round(net_at_close, 6),
                    "minimum_net_profit": required_profit}
        result = api.order_send(request)
        accepted = {api.TRADE_RETCODE_DONE, api.TRADE_RETCODE_DONE_PARTIAL}
        if result is None or getattr(result, "retcode", None) not in accepted:
            raise ExecutionDisabledError(f"MT5 did not confirm profit close: {result!r}")
        return {
            "ticket": int(position.ticket),
            "net_profit_before_close": net_profit,
            "status": "CLOSED",
            "order": getattr(result, "order", None),
            "deal": getattr(result, "deal", None),
        }

    @staticmethod
    def _filling(api, info):
        if getattr(info, "trade_exemode", None) == getattr(api, "SYMBOL_TRADE_EXECUTION_MARKET", -1):
            flags = int(getattr(info, "filling_mode", 0))
            if flags & getattr(api, "SYMBOL_FILLING_IOC", 2):
                return api.ORDER_FILLING_IOC
            if flags & getattr(api, "SYMBOL_FILLING_FOK", 1):
                return api.ORDER_FILLING_FOK
            raise ExecutionDisabledError("Symbol has no supported market-order fill mode")
        return api.ORDER_FILLING_RETURN

    def _api(self):
        if self.api is not None:
            return self.api
        try:
            import MetaTrader5 as mt5
        except ImportError as exc:
            raise ExecutionDisabledError("MetaTrader5 package is not installed") from exc
        self.api = mt5
        return mt5
