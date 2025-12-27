import logging
import logging.config
import yaml
import time
import os
import MetaTrader5 as mt5
import pandas as pd             # <--- Moved to top
from datetime import datetime

# Import Custom Modules
from src.strategies.ai_trend_follower import AITrendStrategy
from src.execution.order_manager import OrderManager
from src.execution.position_sizer import PositionSizer
from src.connectors.mt5_client import MT5Client

class TrainingBotRF:
    def __init__(self):
        # 1. Setup Logging
        self.setup_logging()
        self.logger = logging.getLogger(__name__)
        self.logger.info("🚀 Initializing AI Trading Bot (Random Forest)...")

        # 2. Load Configuration
        self.config = self.load_config("config/settings.yaml")
        self.risk_config = self.load_config("config/risk_profile.yaml")

        self.symbol = self.config['trading']['symbol']
        self.timeframe = self.config['trading']['timeframe']
        
        # 3. Initialize MT5 Connection
        self.client = MT5Client()
        if not self.client.start():
            self.logger.critical("❌ Failed to connect to MetaTrader 5. Exiting.")
            exit(1)

        # 4. Initialize Components
        self.logger.info("🧠 Loading AI Strategy...")
        try:
            self.strategy = AITrendStrategy(
                model_path=self.config['paths']['model'],
                scaler_path=self.config['paths']['scaler']
            )
        except Exception as e:
            self.logger.critical(f"❌ Failed to load Strategy: {e}")
            exit(1)

        self.logger.info("💼 Initializing Execution Modules...")
        self.position_sizer = PositionSizer(
            client=self.client,
            risk_per_trade=self.risk_config['risk_management']['risk_per_trade']
        )
        self.order_manager = OrderManager(
            symbol=self.symbol,
            magic_number=self.config['trading']['magic_number']
        )
        
        self.logger.info("✅ Bot Initialization Complete.")

    def setup_logging(self):
        """Loads logging configuration from file."""
        config_path = "config/logging.conf"
        if os.path.exists(config_path):
            logging.config.fileConfig(config_path)
        else:
            logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
            print("⚠️ Logging config not found. Using default.")

    def load_config(self, path):
        """Safely loads a YAML configuration file."""
        if not os.path.exists(path):
            self.logger.critical(f"❌ Configuration file not found: {path}")
            raise FileNotFoundError(f"Config missing: {path}")
        
        with open(path, 'r') as file:
            try:
                return yaml.safe_load(file)
            except yaml.YAMLError as e:
                self.logger.critical(f"❌ YAML Syntax Error in {path}: {e}")
                raise

    def run(self):
        """The Main Trading Loop"""
        self.logger.info(f"🤖 Bot Started on {self.symbol}. Press Ctrl+C to stop.")
        
        while True:
            try:
                # 1. Check existing positions
                positions = mt5.positions_get(symbol=self.symbol)
                if positions and len(positions) > 0:
                    self.logger.info(f"⏳ Position already open on {self.symbol}. Waiting...")
                    time.sleep(60)
                    continue

                # 2. Get Market Data 
                rates = mt5.copy_rates_from_pos(self.symbol, self.timeframe, 0, 500)
                if rates is None:
                    self.logger.error("❌ Failed to fetch market data.")
                    time.sleep(10)
                    continue
                
                # 3. Get AI Signal
                df = pd.DataFrame(rates)
                df['time'] = pd.to_datetime(df['time'], unit='s')
                
                signal, confidence = self.strategy.analyze_market(df)

                if signal:
                    self.logger.info(f"🔮 Prediction: {confidence:.4f} | Signal: {signal.upper()}")
                    
                    # 4. Calculate Position Size
                    tick = mt5.symbol_info_tick(self.symbol)
                    if not tick:
                        continue
                        
                    current_price = tick.ask if signal == "buy" else tick.bid
                    
                    # Calculate SL/TP
                    # WARNING: Ensure 'default_sl_pips' in config is large enough for Bitcoin (e.g. 500)
                    sl_points = self.risk_config['stops']['default_sl_pips'] 
                    
                    stop_loss = current_price - sl_points if signal == "buy" else current_price + sl_points
                    take_profit = current_price + sl_points if signal == "buy" else current_price - sl_points
                    
                    # Get Lot Size
                    lot_size = self.position_sizer.get_lot_size(
                        stop_loss_points=sl_points, 
                        symbol=self.symbol
                    )

                    if lot_size > 0:
                        self.logger.info(f"🚀 Executing {signal.upper()} | Size: {lot_size} | SL: {stop_loss}")
                        result = self.order_manager.place_order(
                            direction=signal,
                            volume=lot_size,
                            price=current_price,
                            stop_loss=stop_loss,
                            take_profit=take_profit,
                            probability=confidence
                        )
                        
                        if result.retcode != mt5.TRADE_RETCODE_DONE:
                             self.logger.error(f"❌ Order Failed: {result.comment}")
                        else:
                             self.logger.info(f"✅ Order Placed: Ticket {result.order}")
                    else:
                        self.logger.warning("⚠️ Calculated lot size is 0. Trade skipped.")
                else:
                    self.logger.info(f"💤 No Signal (Conf: {confidence:.4f}). Waiting...")

                time.sleep(60)

            except KeyboardInterrupt:
                self.logger.info("🛑 Bot stopped by user.")
                break
            except Exception as e:
                self.logger.error(f"⚠️ Unexpected Error: {e}", exc_info=True)
                time.sleep(60)

        self.client.shutdown()

if __name__ == "__main__":
    bot = TrainingBotRF()
    bot.run()