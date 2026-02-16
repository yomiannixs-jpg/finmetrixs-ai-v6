"""
Market Terminal: technical indicator dashboard for uploaded datasets.

No external data APIs required: works off uploaded price series.
"""
from __future__ import annotations
from typing import Dict, Tuple
import numpy as np
import pandas as pd


def sma(s: pd.Series, window: int) -> pd.Series:
    return s.rolling(window).mean()


def ema(s: pd.Series, span: int) -> pd.Series:
    return s.ewm(span=span, adjust=False).mean()


def rsi(s: pd.Series, window: int = 14) -> pd.Series:
    d = s.diff()
    up = d.clip(lower=0.0)
    dn = (-d).clip(lower=0.0)
    rs = up.rolling(window).mean() / dn.rolling(window).mean()
    return 100.0 - (100.0 / (1.0 + rs))


def macd(s: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> Tuple[pd.Series, pd.Series]:
    m = ema(s, fast) - ema(s, slow)
    sig = ema(m, signal)
    return m, sig


def bollinger(s: pd.Series, window: int = 20, n_std: float = 2.0) -> Tuple[pd.Series, pd.Series, pd.Series]:
    mid = sma(s, window)
    sd = s.rolling(window).std(ddof=0)
    upper = mid + n_std * sd
    lower = mid - n_std * sd
    return lower, mid, upper


def build_indicator_pack(price: pd.Series) -> Dict[str, pd.Series]:
    p = price.dropna().astype(float)
    out = {}
    out["SMA_20"] = sma(p, 20)
    out["SMA_50"] = sma(p, 50)
    out["EMA_20"] = ema(p, 20)
    out["RSI_14"] = rsi(p, 14)
    m, sig = macd(p)
    out["MACD"] = m
    out["MACD_Signal"] = sig
    lo, mid, up = bollinger(p)
    out["BB_Lower"] = lo
    out["BB_Mid"] = mid
    out["BB_Upper"] = up
    return out
