import MetaTrader5 as mt5

class OrderManager:
    def __init__(self, symbol, deviation=20, magic_number=999):
        self.symbol = symbol
        self.deviation = deviation
        self.magic_number = magic_number

    def place_order(self, direction, volume, price, stop_loss, take_profit, probability):
        """Sends a raw order to MT5."""
        
        order_type = mt5.ORDER_TYPE_BUY if direction == "buy" else mt5.ORDER_TYPE_SELL
        
        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": self.symbol,
            "volume": volume,
            "type": order_type,
            "price": price,
            "sl": stop_loss,
            "tp": take_profit,
            "deviation": self.deviation,
            "magic": self.magic_number,
            "comment": f"AI Conf: {probability:.2f}",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_IOC,
        }
        
        result = mt5.order_send(request)
        return result
    
    def close_all_positions(self):
        """Closes all open trades for this symbol."""
        positions = mt5.positions_get(symbol=self.symbol)
        if positions is None: return
        
        for pos in positions:
            tick = mt5.symbol_info_tick(self.symbol)
            type_close = mt5.ORDER_TYPE_SELL if pos.type == mt5.ORDER_TYPE_BUY else mt5.ORDER_TYPE_BUY
            price_close = tick.bid if type_close == mt5.ORDER_TYPE_SELL else tick.ask
            
            request = {
                "action": mt5.TRADE_ACTION_DEAL,
                "symbol": self.symbol,
                "volume": pos.volume,
                "type": type_close,
                "position": pos.ticket,
                "price": price_close,
                "deviation": self.deviation,
                "magic": self.magic_number,
                "comment": "AI Close",
                "type_time": mt5.ORDER_TIME_GTC,
                "type_filling": mt5.ORDER_FILLING_IOC,
            }
            mt5.order_send(request)
            print(f"🔒 Closed Position {pos.ticket}")