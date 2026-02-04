import yfinance as yf
import pandas as pd

ticker = "LICI.NS"
tick = yf.Ticker(ticker)

print("--- Actions ---")
print(tick.actions.tail())

print("\n--- History (default) ---")
hist = tick.history(period="1mo")
print(hist.tail())

print("\n--- History (auto_adjust=False) ---")
hist_no_adj = tick.history(period="1mo", auto_adjust=False)
print(hist_no_adj.tail())
