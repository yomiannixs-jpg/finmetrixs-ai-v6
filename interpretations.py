"""
Plain-English interpretations for tables and charts.

These are meant to be:
- Longer than a one-liner
- Understandable to non-technical readers
- Still accurate
"""
from __future__ import annotations
from typing import Dict, Optional
import numpy as np
import pandas as pd


def _fmt_pct(x: float) -> str:
    if x is None or (isinstance(x, float) and (np.isnan(x) or np.isinf(x))):
        return "n/a"
    return f"{100*x:.2f}%"


def _fmt(x: float) -> str:
    if x is None or (isinstance(x, float) and (np.isnan(x) or np.isinf(x))):
        return "n/a"
    return f"{x:.4f}"


def interpret_optimizer(perf: pd.DataFrame, weights: pd.Series) -> str:
    if perf is None or perf.empty:
        return "No performance table was produced. This usually happens when the uploaded file has missing dates or non-numeric columns."
    lines = []
    if "Portfolio" in perf.index:
        p = perf.loc["Portfolio"]
        lines.append(
            f"**Portfolio summary:** The optimized portfolio (equal-weight baseline in this build) has an annualized return of {_fmt(p['AnnReturn'])}, "
            f"annualized volatility of {_fmt(p['AnnVol'])}, and a Sharpe ratio of {_fmt(p['Sharpe'])}. "
            f"The worst peak-to-trough loss in the backtest (max drawdown) is {_fmt(p['MaxDrawdown'])}. "
            f"At the 5% level, historical Value-at-Risk is {_fmt(p['VaR(5%)'])} and Expected Shortfall is {_fmt(p['ES(5%)'])}."
        )
    # Top/Bottom assets
    if "Sharpe" in perf.columns:
        asset_perf = perf.drop(index=["Portfolio"], errors="ignore").dropna(subset=["Sharpe"])
        if not asset_perf.empty:
            top = asset_perf["Sharpe"].sort_values(ascending=False).head(3)
            bot = asset_perf["Sharpe"].sort_values(ascending=True).head(3)
            lines.append(
                f"**Best risk-adjusted sectors:** {', '.join([f'{i} (Sharpe={_fmt(v)})' for i,v in top.items()])}. "
                f"**Weakest risk-adjusted sectors:** {', '.join([f'{i} (Sharpe={_fmt(v)})' for i,v in bot.items()])}."
            )
    # Weights
    if weights is not None and len(weights) > 0:
        w_sorted = weights.sort_values(ascending=False)
        topw = ", ".join([f"{k} ({_fmt_pct(v)})" for k,v in w_sorted.head(min(6, len(w_sorted))).items()])
        lines.append(f"**Current weights:** The portfolio allocates across sectors as follows (largest weights first): {topw}.")
        lines.append(
            "Interpretation tip: higher weight means that sector has a bigger impact on portfolio gains/losses. "
            "If a single sector dominates, risk becomes concentrated; if weights are spread out, risk is diversified."
        )
    lines.append(
        "**How to read the charts:**\n"
        "- *Cumulative returns* show how ₦1 invested would have grown over time.\n"
        "- *Drawdown* shows the percentage drop from the most recent peak (a measure of pain during losing streaks).\n"
        "- *Rolling Sharpe* shows how risk-adjusted performance changes over time (higher is better, negative means losses dominated)."
    )
    return "\n\n".join(lines)


def interpret_vol_models(metrics: pd.DataFrame, dm_p: pd.DataFrame) -> str:
    if metrics is None or metrics.empty:
        return "No volatility-model comparison table was produced. Upload data and click **Run model comparison**."
    best = metrics.index[0]
    best_rmse = metrics.iloc[0]["RMSE"]
    lines = []
    lines.append(
        f"**Which volatility model performs best?** Based on out-of-sample RMSE (lower is better), the current best model is **{best}** "
        f"(RMSE={_fmt(best_rmse)}). Models are ranked using only the test sample (the part of data the model did *not* see during fitting)."
    )
    lines.append(
        "**How to read the forecast chart:**\n"
        "- The *Realized* line is the actual weekly volatility proxy computed from your data.\n"
        "- Each model line is that model’s forecast of the same volatility measure.\n"
        "- A good model tracks major spikes (crisis periods) *and* comes back down after volatility normalizes."
    )
    if dm_p is not None and isinstance(dm_p, pd.DataFrame) and not dm_p.empty:
        lines.append(
            "**Diebold–Mariano (DM) test (pairwise p-values):** DM tests whether two models have statistically different forecast accuracy. "
            "A small p-value (e.g., < 0.05) suggests one model forecasts significantly better than the other (for the chosen loss). "
            "Use the matrix to see which models are genuinely better, not just slightly lower in RMSE due to noise."
        )
    lines.append(
        "**Recommendation rule of thumb:**\n"
        "1) Start with the top RMSE model.\n"
        "2) Confirm it is not statistically indistinguishable from others (DM p-values).\n"
        "3) Prefer the simpler model if two models are tied (more stable and less likely to overfit)."
    )
    return "\n\n".join(lines)


def interpret_backtest(metrics: pd.Series, name: str) -> str:
    if metrics is None or metrics.empty:
        return f"No backtest metrics were produced for {name}."
    return (
        f"**{name} strategy summary:** This strategy has annualized return {_fmt(metrics.get('AnnReturn'))}, volatility {_fmt(metrics.get('AnnVol'))}, "
        f"and Sharpe ratio {_fmt(metrics.get('Sharpe'))}. The maximum drawdown is {_fmt(metrics.get('MaxDrawdown'))}. "
        f"At the 5% risk level, VaR is {_fmt(metrics.get('VaR(5%)'))} and Expected Shortfall is {_fmt(metrics.get('ES(5%)'))}. "
        "Use the cumulative return and drawdown charts together: strong returns with shallow drawdowns are preferable."
    )
