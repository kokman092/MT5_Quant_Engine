# Import from the NEW Professional file (trader_rf), not the old one (trader)
from trader_rf import AI_Trader_RF  

def main():
    try:
        print("🚀 Launching Professional AI Bot...")
        
        # Initialize the NEW Random Forest Bot
        bot = AI_Trader_RF()
        bot.run()
        
    except KeyboardInterrupt:
        print("\n🛑 Bot Stopped by User")
    except Exception as e:
        print(f"❌ Fatal Error: {e}")
        input("Press Enter to exit...")

if __name__ == "__main__":
    main()