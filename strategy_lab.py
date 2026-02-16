"""
Strategy Lab: simple, robust backtests using uploaded price/return series.

Includes:
- Momentum
- Mean-reversion (z-score)
- Sector rotation (top-N momentum)
Outputs:
- Cumulative returns
- Drawdown
- Rolling Sharpe
- VaR/ES
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Optional, Tuple
import numpy as np
import pandas as pd

from optimizer import compute_var_es, max_drawdown, rolling_sharpe, annualize_factor


def _safe_returns(prices: pd.DataFrame) -> pd.DataFrame:
    px = prices.replace([np.inf, -np.inf], np.nan).ffill(limit=3).dropna(how="all")
    r = px.pct_change().replace([np.inf, -np.inf], np.nan)
    return r.dropna(how="all")


def _eq_curve(r: pd.Series) -> pd.Series:
    return (1.0 + r.fillna(0.0)).cumprod()


def _to_weekly(r: pd.DataFrame, freq: str = "W-FRI") -> pd.DataFrame:
    return r.resample(freq).apply(lambda x: (1.0 + x).prod() - 1.0).dropna(how="all")


@dataclass
class BacktestResult:
    returns: pd.Series
    equity: pd.Series
    drawdown: pd.Series
    rolling_sharpe: pd.Series
    metrics: pd.Series


def _metrics(r: pd.Series, freq: str) -> pd.Series:
    ann = annualize_factor(freq)
    mu = r.mean() * ann
    vol = r.std(ddof=0) * np.sqrt(ann)
    sharpe = mu / vol if vol > 0 else np.nan
    eq = _eq_curve(r)
    mdd = max_drawdown(eq)
    var95, es95 = compute_var_es(r, 0.05)
    cagr = float(eq.iloc[-1] ** (ann / max(1, len(r))) - 1.0) if len(r) else np.nan
    return pd.Series({"AnnReturn": mu, "AnnVol": vol, "Sharpe": sharpe, "CAGR": cagr, "MaxDrawdown": mdd, "VaR(5%)": var95, "ES(5%)": es95})


def momentum_strategy(returns_w: pd.DataFrame, lookback: int = 12, top_n: int = 1) -> BacktestResult:
    # signal: past cumulative return over lookback
    r = returns_w.copy()
    scores = (1.0 + r).rolling(lookback).apply(np.prod, raw=True) - 1.0
    # choose top_n assets each week
    w = scores.apply(lambda row: row.rank(ascending=False, method="first") <= top_n, axis=1).astype(float)
    w = w.div(w.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)
    strat_r = (r * w).sum(axis=1)
    eq = _eq_curve(strat_r)
    dd = (eq / eq.cummax()) - 1.0
    rs = rolling_sharpe(strat_r, window=26, ann=annualize_factor("W"))
    return BacktestResult(strat_r, eq, dd, rs, _metrics(strat_r, "W"))


def mean_reversion_strategy(returns_w: pd.DataFrame, lookback: int = 26, z_entry: float = 1.0) -> BacktestResult:
    # simple: trade the cross-sectional mean; if recent return unusually high -> short; low -> long
    mkt = returns_w.mean(axis=1)
    z = (mkt - mkt.rolling(lookback).mean()) / mkt.rolling(lookback).std(ddof=0)
    pos = pd.Series(0.0, index=mkt.index)
    pos[z > z_entry] = -1.0
    pos[z < -z_entry] = 1.0
    strat_r = pos.shift(1).fillna(0.0) * mkt  # one-week lag
    eq = _eq_curve(strat_r)
    dd = (eq / eq.cummax()) - 1.0
    rs = rolling_sharpe(strat_r, window=26, ann=annualize_factor("W"))
    return BacktestResult(strat_r, eq, dd, rs, _metrics(strat_r, "W"))


def sector_rotation_strategy(returns_w: pd.DataFrame, lookback: int = 12, top_n: int = 2) -> BacktestResult:
    # same as momentum but always diversified across top_n
    return momentum_strategy(returns_w, lookback=lookback, top_n=top_n)
