import MetaTrader5 as mt5

def main():
    if not mt5.initialize():
        print("❌ MT5 Init Failed")
        return

    print("🔍 Scanning all symbols for 'BTC' or 'Bit'...")
    symbols = mt5.symbols_get()
    
    found_count = 0
    for s in symbols:
        # Search for common crypto keywords
        if "BTC" in s.name or "Bit" in s.name or "CRYPTO" in s.path:
            print(f"👉 Found: '{s.name}' (Path: {s.path})")
            found_count += 1
            
            # OPTIONAL: Try to enable it automatically
            selected = mt5.symbol_select(s.name, True)
            if selected:
                print(f"   ✅ Successfully enabled '{s.name}' in Market Watch")
            else:
                print(f"   ⚠️ Could not enable '{s.name}'")

    if found_count == 0:
        print("❌ No Bitcoin symbols found. Your broker might not support Crypto.")
    
    mt5.shutdown()

if __name__ == "__main__":
    main()