from types import SimpleNamespace

from infrastructure.execution.position_manager import DemoProfitManager


class FakeMT5:
    ACCOUNT_TRADE_MODE_DEMO = 0
    POSITION_TYPE_BUY = 0
    ORDER_TYPE_BUY = 0
    ORDER_TYPE_SELL = 1
    TRADE_ACTION_DEAL = 1
    ORDER_TIME_GTC = 0
    SYMBOL_TRADE_EXECUTION_MARKET = 2
    SYMBOL_FILLING_IOC = 2
    SYMBOL_FILLING_FOK = 1
    ORDER_FILLING_IOC = 1
    ORDER_FILLING_FOK = 0
    ORDER_FILLING_RETURN = 2
    TRADE_RETCODE_DONE = 10009
    TRADE_RETCODE_DONE_PARTIAL = 10010

    def __init__(self, positions):
        self.positions = positions
        self.sent = []
        self.estimated_close_profit = 0.20

    def positions_get(self, *, symbol=None, ticket=None):
        matches = self.positions
        if symbol is not None:
            matches = [position for position in matches if position.symbol == symbol]
        if ticket is not None:
            matches = [position for position in matches if position.ticket == ticket]
        return tuple(matches)

    def terminal_info(self):
        return SimpleNamespace(connected=True, trade_allowed=True)

    def account_info(self):
        return SimpleNamespace(trade_mode=self.ACCOUNT_TRADE_MODE_DEMO)

    def symbol_info(self, _symbol):
        return SimpleNamespace(trade_exemode=2, filling_mode=2)

    def symbol_info_tick(self, _symbol):
        return SimpleNamespace(bid=1999.9, ask=2000.0)

    def order_check(self, _request):
        return SimpleNamespace(retcode=0)

    def order_send(self, request):
        self.sent.append(request)
        self.positions = [p for p in self.positions if p.ticket != request["position"]]
        return SimpleNamespace(retcode=self.TRADE_RETCODE_DONE, order=12, deal=34)

    def order_calc_profit(self, *_args):
        return self.estimated_close_profit


def _position(ticket, *, magic=735021, profit=0.1, position_type=1):
    return SimpleNamespace(ticket=ticket, symbol="XAUUSD", type=position_type,
                           volume=0.01, price_open=2000.0, profit=profit, swap=0.0,
                           commission=0.0, magic=magic)


def test_profit_manager_closes_only_its_profitable_demo_positions():
    api = FakeMT5([
        _position(1, profit=0.10),
        _position(2, profit=-0.05),
        _position(3, magic=0, profit=1.0),
    ])
    manager = DemoProfitManager(api=api)

    result = manager.close_profitable_positions("XAUUSD")

    assert [item["ticket"] for item in result] == [1]
    assert result[0]["status"] == "CLOSED"
    assert api.sent[0]["position"] == 1
    assert api.sent[0]["type"] == api.ORDER_TYPE_BUY
    assert {position.ticket for position in api.positions} == {2, 3}


def test_profit_manager_requires_positive_fresh_quote_profit_after_buffer():
    api = FakeMT5([_position(1, profit=0.06)])
    api.estimated_close_profit = -0.02
    result = DemoProfitManager(api=api).close_profitable_positions("XAUUSD")
    assert result[0]["status"] == "NO_LONGER_PROFITABLE"
    assert result[0]["net_profit_at_recheck"] == -0.02
    assert not api.sent


def test_profit_manager_closes_only_after_fresh_profit_clears_buffer():
    api = FakeMT5([_position(1, profit=0.20)])
    result = DemoProfitManager(api=api).close_profitable_positions("XAUUSD")
    assert result[0]["status"] == "CLOSED"
    assert api.sent[0]["price"] == 2000.0


def test_profit_manager_closes_at_any_positive_net_profit_by_default():
    api = FakeMT5([_position(1, profit=0.01)])
    api.estimated_close_profit = 0.01
    result = DemoProfitManager(api=api).close_profitable_positions("XAUUSD")
    assert result[0]["status"] == "CLOSED"
