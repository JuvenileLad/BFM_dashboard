import yfinance as yf

ticker = "LICI.NS"
t = yf.Ticker(ticker)

print("Fast Info Previous Close:", t.fast_info.previous_close)
try:
    info = t.info
    print("Info RegularMarketPreviousClose:", info.get('regularMarketPreviousClose'))
    print("Info PreviousClose:", info.get('previousClose'))
    print("Info CurrentPrice:", info.get('currentPrice'))
except Exception as e:
    print("Info Fetch Error:", e)
