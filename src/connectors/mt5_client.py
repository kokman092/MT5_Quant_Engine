import MetaTrader5 as mt5
import os
import logging
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

class MT5Client:
    def __init__(self):
        self.login = int(os.getenv("MT5_LOGIN"))
        self.password = os.getenv("MT5_PASSWORD")
        self.server = os.getenv("MT5_SERVER")
        self.path = os.getenv("MT5_PATH")
        
        # Setup basic logging
        logging.basicConfig(
            filename='logs/trading.log', 
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s'
        )
        self.logger = logging.getLogger(__name__)

    def start(self):
        """Attempts to initialize and login to MT5."""
        
        # 1. Initialize the terminal
        # If a path is provided, launch that specific terminal
        if self.path:
            init_result = mt5.initialize(path=self.path)
        else:
            init_result = mt5.initialize()

        if not init_result:
            self.logger.error(f"MT5 Initialization failed. Error: {mt5.last_error()}")
            return False

        # 2. Login to the account
        login_result = mt5.login(
            login=self.login, 
            password=self.password, 
            server=self.server
        )

        if login_result:
            self.logger.info(f"Connected to account: {self.login} on {self.server}")
            print(f"✅ Successfully connected to {self.login}")
            return True
        else:
            self.logger.critical(f"Login failed. Error: {mt5.last_error()}")
            print(f"❌ Login Failed: {mt5.last_error()}")
            return False

    def get_account_info(self):
        """Returns account details (Balance, Equity, Leverage)."""
        info = mt5.account_info()
        if info:
            return info._asdict()
        else:
            self.logger.error("Failed to fetch account info")
            return None

    def shutdown(self):
        """Closes the connection safely."""
        mt5.shutdown()
        self.logger.info("MT5 connection closed.")
        print("See you next time!")

# Quick Test block to verify this file works in isolation
if __name__ == "__main__":
    client = MT5Client()
    if client.start():
        info = client.get_account_info()
        print(f"Current Balance: ${info['balance']}")
        client.shutdown()