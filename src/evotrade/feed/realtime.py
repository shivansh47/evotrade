"""
src/evotrade/feed/realtime.py
Real-time NSE data feed using yfinance.

Fetches latest OHLCV for NSE stocks (ticker suffix .NS).
Returns data in the same format as processed parquet for seamless
integration with the trained PPO agent.
"""

import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timedelta
from typing import List, Dict, Optional
import logging

logger = logging.getLogger(__name__)

# NSE stock tickers with .NS suffix
NSE_TICKERS = {
    "RELIANCE": "RELIANCE.NS",
    "TCS": "TCS.NS",
    "HDFCBANK": "HDFCBANK.NS",
    "INFY": "INFY.NS",
    "ICICIBANK": "ICICIBANK.NS",
    "HINDUNILVR": "HINDUNILVR.NS",
    "ITC": "ITC.NS",
    "SBIN": "SBIN.NS",
    "BHARTIARTL": "BHARTIARTL.NS",
    "BAJFINANCE": "BAJFINANCE.NS",
}


def fetch_latest_data(
    symbols: List[str],
    period: str = "60d",
    interval: str = "1d",
) -> pd.DataFrame:
    """
    Fetch latest OHLCV data for given NSE symbols using yfinance.

    Parameters
    ----------
    symbols : List[str]
        List of stock symbols without .NS suffix (e.g., ["RELIANCE", "TCS"]).
    period : str
        yfinance period string (e.g., "60d" for 60 days).
    interval : str
        yfinance interval string (e.g., "1d" for daily).

    Returns
    -------
    pd.DataFrame
        DataFrame with columns: date, open, high, low, close, volume, symbol.
        Sorted by symbol then date.
    """
    all_data = []

    for symbol in symbols:
        ticker = NSE_TICKERS.get(symbol, f"{symbol}.NS")
        logger.info(f"Fetching {ticker}...")

        try:
            tk = yf.Ticker(ticker)
            hist = tk.history(period=period, interval=interval)

            if hist.empty:
                logger.warning(f"No data returned for {ticker}")
                continue

            hist = hist.reset_index()
            hist.columns = [c.lower() for c in hist.columns]

            # Ensure required columns exist
            required = ["date", "open", "high", "low", "close", "volume"]
            missing = [c for c in required if c not in hist.columns]
            if missing:
                logger.warning(f"Missing columns {missing} for {ticker}")
                continue

            hist["symbol"] = symbol
            hist = hist[required + ["symbol"]]
            all_data.append(hist)

        except Exception as e:
            logger.error(f"Error fetching {ticker}: {e}")
            continue

    if not all_data:
        raise ValueError("No data fetched for any symbol")

    df = pd.concat(all_data, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"])
    # yfinance returns tz-aware (IST); convert to UTC for consistency with training
    if df["date"].dt.tz is None:
        df["date"] = df["date"].dt.tz_localize("UTC")
    else:
        df["date"] = df["date"].dt.tz_convert("UTC")
    df = df.sort_values(["symbol", "date"]).reset_index(drop=True)

    # Drop rows with NaN close (e.g., incomplete current bar)
    df = df.dropna(subset=["close"])

    return df


def fetch_latest_prices(symbols: List[str]) -> Dict[str, float]:
    """
    Fetch only the latest closing price for each symbol.
    Useful for quick price checks during paper trading.

    Returns
    -------
    Dict[str, float]
        Mapping of symbol -> latest close price.
    """
    prices = {}
    for symbol in symbols:
        ticker = NSE_TICKERS.get(symbol, f"{symbol}.NS")
        try:
            tk = yf.Ticker(ticker)
            hist = tk.history(period="1d", interval="1m")
            if not hist.empty:
                prices[symbol] = float(hist["Close"].iloc[-1])
        except Exception as e:
            logger.error(f"Error fetching price for {ticker}: {e}")
    return prices


def get_latest_row(df: pd.DataFrame, symbol: str) -> Optional[pd.Series]:
    """
    Get the most recent row for a given symbol from a DataFrame.
    """
    sym_df = df[df["symbol"] == symbol]
    if sym_df.empty:
        return None
    return sym_df.iloc[-1]
