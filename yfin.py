import yfinance as yf

def get_lic_history(
    period: str = "5y",
    interval: str = "1d",
    auto_adjust: bool = False,
):
    """
    Fetch historical OHLCV data for LIC (India) from Yahoo Finance.
    NSE ticker: LICI.NS
    (Alternative BSE ticker sometimes: LICI.BO)
    """
    ticker = "LICI.NS"
    df = yf.download(
        tickers=ticker,
        period=period,
        interval=interval,
        auto_adjust=auto_adjust,
        progress=False,
        group_by="column",
    )
    return df

if __name__ == "__main__":
    df = get_lic_history(period="10y", interval="1d")
    if df.empty:
        raise SystemExit(
            "No data returned. Check internet access and that the ticker is correct (try LICI.NS)."
        )

    print(df.tail(10))
    df.to_csv("LICI_NS_history.csv", index=True)
    print("\nSaved to: LICI_NS_history.csv")