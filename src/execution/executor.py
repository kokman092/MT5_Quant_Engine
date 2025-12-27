import MetaTrader5 as mt5
from ..config import Config

class Executor:
    def __init__(self, symbol=None, volume=None, deviation=None, magic=None):
        self.symbol = symbol or Config.SYMBOL
        self.volume = volume or Config.VOLUME
        self.deviation = deviation or Config.DEVIATION
        self.magic = magic or Config.MAGIC_NUMBER

    def execute_trade(self, direction, price=None, sl=None, tp=None):
        """
        Places a Buy or Sell order on MT5.
        """
        # Get current Bid/Ask prices if not provided
        if price is None:
            tick = mt5.symbol_info_tick(self.symbol)
            if tick is None:
                print("❌ Failed to get symbol info (Market might be closed)")
                return False

            price = tick.ask if direction == "buy" else tick.bid

        type_order = mt5.ORDER_TYPE_BUY if direction == "buy" else mt5.ORDER_TYPE_SELL
        
        # Calculate SL/TP if not provided
        if sl is None or tp is None:
            # NOTE: Bitcoin moves 500 points easily, Forex moves 0.0050
            sl_dist = 500.0 if "BTC" in self.symbol else 0.0050
            tp_dist = 500.0 if "BTC" in self.symbol else 0.0050

            sl = price - sl_dist if direction == "buy" else price + sl_dist
            tp = price + tp_dist if direction == "buy" else price - tp_dist

        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": self.symbol,
            "volume": self.volume,
            "type": type_order,
            "price": price,
            "sl": sl,
            "tp": tp,
            "deviation": self.deviation,
            "magic": self.magic,
            "comment": "AI Bot Trade",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_IOC,
        }
        
        # Send Order
        result = mt5.order_send(request)
        
        if result.retcode != mt5.TRADE_RETCODE_DONE:
            print(f"❌ Order Failed: {result.comment} (Code: {result.retcode})")
            return False
        else:
            print(f"✅ Order Executed: {direction.upper()} at {price} | Ticket: {result.order}")
            return True
