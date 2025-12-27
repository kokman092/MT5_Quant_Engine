import MetaTrader5 as mt5

class PositionSizer:
    def __init__(self, client, risk_per_trade=0.02):
        """
        :param risk_per_trade: 0.02 means risk 2% of account balance per trade.
        """
        self.client = client
        self.risk_pct = risk_per_trade

    def get_lot_size(self, stop_loss_points, symbol):
        """Calculates lot size based on Risk % and Stop Loss distance."""
        account_info = mt5.account_info()
        if account_info is None: return 0.01

        balance = account_info.balance
        risk_amount = balance * self.risk_pct
        
        # Get symbol details
        symbol_info = mt5.symbol_info(symbol)
        if symbol_info is None: return 0.01
        
        tick_value = symbol_info.trade_tick_value
        if tick_value == 0: return 0.01
        
        # Math: Risk / (SL_Points * Tick_Value)
        lot_size = risk_amount / (stop_loss_points * tick_value)
        
        # Normalize to valid step (e.g. 0.01, 0.02)
        step = symbol_info.volume_step
        lot_size = round(lot_size / step) * step
        
        # Clip to min/max
        lot_size = max(lot_size, symbol_info.volume_min)
        lot_size = min(lot_size, symbol_info.volume_max)
        
        return round(lot_size, 2)