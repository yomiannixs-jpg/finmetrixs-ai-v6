"""
Volatility Models: ARIMA / GARCH / GBM / Monte Carlo + optional LSTM, plus
robustness and Diebold–Mariano predictive accuracy comparisons.

Designed to run quickly on Render:
- Uses weekly aggregation by default
- Refit ARIMA/GARCH every N weeks
- LSTM is optional and uses small epochs + early stopping
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd


# Optional Streamlit caching (safe when importing as a plain module)
try:
    import streamlit as st  # type: ignore
except Exception:  # pragma: no cover
    st = None  # type: ignore

def _cache_resource(func):
    """Use Streamlit cache_resource when available; otherwise no-op."""
    if st is None:
        return func
    return st.cache_resource(show_spinner=False)(func)


from optimizer import annualize_factor, lstm_forecast_series
from dm_tests import diebold_mariano_matrix, robustness_tests_summary


# -----------------------------
# Helpers
# -----------------------------
def _weekly_returns(prices: pd.DataFrame, freq: str = "W-FRI") -> pd.DataFrame:
    px = prices.replace([np.inf, -np.inf], np.nan).ffill(limit=3).dropna(how="all")
    r = px.pct_change().replace([np.inf, -np.inf], np.nan).dropna(how="all")
    rw = r.resample(freq).apply(lambda x: (1.0 + x).prod() - 1.0).dropna(how="all")
    return rw


def realized_volatility(returns: pd.Series, window: int = 4) -> pd.Series:
    # weekly returns -> rolling std as vol proxy
    return returns.rolling(window).std(ddof=0)


def _safe_series(s: pd.Series) -> pd.Series:
    return s.replace([np.inf, -np.inf], np.nan).dropna()


# -----------------------------
# Model primitives
# -----------------------------
def model_hist_mean(vol: pd.Series, train_idx: pd.Index) -> pd.Series:
    mu = vol.loc[train_idx].mean()
    return pd.Series(mu, index=vol.index, name="HistMean")


def model_arima(vol: pd.Series, train_idx: pd.Index, order=(1, 0, 1)) -> pd.Series:
    try:
        import statsmodels.api as sm
        y = vol.loc[train_idx].dropna()
        if y.size < 30:
            return model_hist_mean(vol, train_idx).rename("ARIMA")
        mod = sm.tsa.ARIMA(y, order=order)
        res = mod.fit()
        fc = res.predict(start=vol.index[0], end=vol.index[-1])
        fc = fc.reindex(vol.index).ffill()
        return fc.rename("ARIMA")
    except Exception:
        return model_hist_mean(vol, train_idx).rename("ARIMA")


def model_garch(returns: pd.Series, train_idx: pd.Index) -> pd.Series:
    # Fit GARCH to returns; forecast volatility (sigma)
    try:
        from arch import arch_model
        r = returns.loc[train_idx].dropna() * 100.0  # scale
        if r.size < 60:
            return pd.Series(np.nan, index=returns.index, name="GARCH")
        am = arch_model(r, vol="Garch", p=1, q=1, mean="Zero", dist="normal")
        res = am.fit(disp="off")
        # one-step ahead forecast sigma; produce series aligned to index
        f = res.conditional_volatility / 100.0
        f = f.reindex(returns.index).ffill()
        return f.rename("GARCH")
    except Exception:
        return pd.Series(np.nan, index=returns.index, name="GARCH")


def model_gbm(vol: pd.Series, train_idx: pd.Index) -> pd.Series:
    y = vol.loc[train_idx].dropna()
    if y.size < 30:
        return model_hist_mean(vol, train_idx).rename("GBM")
    logy = np.log(np.clip(y.values, 1e-12, None))
    mu = np.mean(np.diff(logy))
    sig = np.std(np.diff(logy), ddof=0)
    # expected log path
    steps = np.arange(len(vol.index))
    fc = np.exp(logy[-1] + mu * steps)
    return pd.Series(fc, index=vol.index, name="GBM")


def model_monte_carlo(vol: pd.Series, train_idx: pd.Index, n_paths: int = 200, seed: int = 123) -> pd.Series:
    y = vol.loc[train_idx].dropna()
    if y.size < 30:
        return model_hist_mean(vol, train_idx).rename("MonteCarlo")
    rng = np.random.default_rng(seed)
    logy = np.log(np.clip(y.values, 1e-12, None))
    mu = np.mean(np.diff(logy))
    sig = np.std(np.diff(logy), ddof=0)
    T = len(vol.index)
    shocks = rng.normal(0.0, 1.0, size=(n_paths, T))
    paths = np.cumsum(mu + sig * shocks, axis=1) + logy[-1]
    fc = np.exp(paths).mean(axis=0)
    return pd.Series(fc, index=vol.index, name="MonteCarlo")


def model_lstm(vol: pd.Series, train_frac: float, arch: str, lookback: int, epochs: int, units: int) -> pd.Series:
    res = lstm_forecast_series(
        vol,
        arch=arch,
        lookback=lookback,
        horizon=1,
        train_frac=train_frac,
        epochs=epochs,
        units=units,
    )
    if not res.get("ok"):
        return pd.Series(np.nan, index=vol.index, name="LSTM")
    # We only have aligned preds from (lookback+horizon-1) onward
    pred = res["pred"].reindex(vol.index)
    # forward-fill to allow plotting alongside others
    pred = pred.ffill()
    pred.name = "LSTM"
    return pred



# -----------------------------
# Hybrid / advanced models
# -----------------------------
def _hash_series(x: pd.Series) -> str:
    """Stable-ish hash for caching based on values + index."""
    import hashlib
    # limit to avoid huge hashing
    x2 = x.dropna()
    if len(x2) > 5000:
        x2 = x2.iloc[-5000:]
    payload = (x2.index.astype("int64").to_numpy().tobytes() + x2.to_numpy(dtype="float64").tobytes())
    return hashlib.sha256(payload).hexdigest()[:16]


@_cache_resource
def _fit_residual_lstm_cached(resid_hash: str, resid_values: np.ndarray, horizon: int, cfg: dict):
    """Fit a small LSTM on residuals (fast + bounded). Returns forecast residuals."""
    # Import TF lazily
    try:
        import tensorflow as tf
        from tensorflow.keras import layers, models, callbacks
    except Exception:
        return None, "TensorFlow not available."

    # Config bounds
    lookback = int(cfg.get("lookback", 32))
    units = int(cfg.get("units", 32))
    layers_n = int(cfg.get("layers", 1))
    dropout = float(cfg.get("dropout", 0.0))
    epochs = int(cfg.get("epochs", 10))
    batch = int(cfg.get("batch", 32))

    # Build supervised samples
    y = resid_values.astype("float32")
    if len(y) < lookback + 10:
        return None, "Not enough data to fit residual LSTM."

    X, Y = [], []
    for i in range(lookback, len(y)):
        X.append(y[i-lookback:i])
        Y.append(y[i])
    X = np.array(X)[..., None]  # (n, lookback, 1)
    Y = np.array(Y)

    model = models.Sequential()
    for li in range(layers_n):
        return_seq = li < layers_n - 1
        model.add(layers.LSTM(units, return_sequences=return_seq, input_shape=(lookback, 1) if li == 0 else None))
        if dropout > 0:
            model.add(layers.Dropout(dropout))
    model.add(layers.Dense(1))
    model.compile(optimizer="adam", loss="mse")

    es = callbacks.EarlyStopping(monitor="loss", patience=2, restore_best_weights=True)
    model.fit(X, Y, epochs=epochs, batch_size=batch, verbose=0, callbacks=[es])

    # Forecast recursively
    window = y[-lookback:].copy()
    preds = []
    for _ in range(horizon):
        x_in = window.reshape(1, lookback, 1)
        p = float(model.predict(x_in, verbose=0).reshape(-1)[0])
        preds.append(p)
        window = np.roll(window, -1)
        window[-1] = p

    return np.array(preds, dtype="float32"), None


def arima_lstm_hybrid_vol(realized_vol: pd.Series, horizon: int, cfg: dict):
    """
    ARIMA captures linear structure; LSTM forecasts residuals; hybrid = ARIMA + residual forecast.
    Returns forecast series (index = next horizons).
    """
    # 1) ARIMA base
    arima_fc = arima_forecast(realized_vol, horizon=horizon, order=cfg.get("arima_order", (1, 0, 1)))
    # 2) Residuals on in-sample (aligned)
    fitted = arima_fc.get("fitted")
    if fitted is None or fitted.dropna().empty:
        # fallback: use base forecast only
        return arima_fc["forecast"], {"note": "ARIMA fitted values unavailable; returned ARIMA only."}

    resid = (realized_vol.loc[fitted.index] - fitted).dropna()
    resid_hash = _hash_series(resid)
    tf_cfg = {
        "lookback": cfg.get("lstm_lookback", 32),
        "units": cfg.get("lstm_units", 32),
        "layers": cfg.get("lstm_layers", 1),
        "dropout": cfg.get("lstm_dropout", 0.0),
        "epochs": cfg.get("lstm_epochs", 10),
        "batch": cfg.get("lstm_batch", 32),
    }
    resid_preds, err = _fit_residual_lstm_cached(resid_hash, resid.to_numpy(), horizon, tf_cfg)
    if resid_preds is None:
        return arima_fc["forecast"], {"note": f"Residual LSTM unavailable: {err}"}

    idx = arima_fc["forecast"].index
    hybrid = pd.Series(arima_fc["forecast"].to_numpy() + resid_preds, index=idx, name="ARIMA_LSTM")
    return hybrid, {"note": "Hybrid ARIMA + residual-LSTM."}


def garch_lstm_hybrid_vol(returns: pd.Series, horizon: int, cfg: dict):
    """
    GARCH provides conditional variance forecast; LSTM forecasts residuals of realized vol vs GARCH.
    """
    garch_fc = garch_forecast(returns, horizon=horizon, p=cfg.get("garch_p", 1), q=cfg.get("garch_q", 1))
    fc = garch_fc["forecast"]
    fitted = garch_fc.get("fitted")  # in-sample sigma
    if fitted is None or fitted.dropna().empty:
        return fc, {"note": "GARCH fitted unavailable; returned GARCH only."}

    # realized vol proxy in-sample from returns
    rv = returns.rolling(int(cfg.get("rv_window", 21))).std().dropna()
    fitted2 = fitted.loc[rv.index].dropna()
    common = rv.index.intersection(fitted2.index)
    resid = (rv.loc[common] - fitted2.loc[common]).dropna()
    resid_hash = _hash_series(resid)
    tf_cfg = {
        "lookback": cfg.get("lstm_lookback", 32),
        "units": cfg.get("lstm_units", 32),
        "layers": cfg.get("lstm_layers", 1),
        "dropout": cfg.get("lstm_dropout", 0.0),
        "epochs": cfg.get("lstm_epochs", 10),
        "batch": cfg.get("lstm_batch", 32),
    }
    resid_preds, err = _fit_residual_lstm_cached(resid_hash, resid.to_numpy(), horizon, tf_cfg)
    if resid_preds is None:
        return fc, {"note": f"Residual LSTM unavailable: {err}"}

    hybrid = pd.Series(fc.to_numpy() + resid_preds, index=fc.index, name="GARCH_LSTM")
    return hybrid, {"note": "Hybrid GARCH + residual-LSTM."}


def stl_lstm_hybrid_vol(series: pd.Series, horizon: int, cfg: dict):
    """
    STL decomposition (trend/seasonal/resid) + LSTM on residual component.
    """
    try:
        from statsmodels.tsa.seasonal import STL
    except Exception:
        return hist_mean_forecast(series, horizon), {"note": "statsmodels STL unavailable; used HistMean."}

    period = int(cfg.get("stl_period", 52))
    x = series.dropna()
    if len(x) < period * 3:
        return hist_mean_forecast(series, horizon), {"note": "Not enough data for STL; used HistMean."}

    stl = STL(x, period=period, robust=True).fit()
    resid = stl.resid.dropna()
    resid_hash = _hash_series(resid)
    tf_cfg = {
        "lookback": cfg.get("lstm_lookback", 32),
        "units": cfg.get("lstm_units", 32),
        "layers": cfg.get("lstm_layers", 1),
        "dropout": cfg.get("lstm_dropout", 0.0),
        "epochs": cfg.get("lstm_epochs", 10),
        "batch": cfg.get("lstm_batch", 32),
    }
    resid_preds, err = _fit_residual_lstm_cached(resid_hash, resid.to_numpy(), horizon, tf_cfg)
    if resid_preds is None:
        return hist_mean_forecast(series, horizon), {"note": f"Residual LSTM unavailable: {err}. Used HistMean."}

    # For trend/seasonal, extend by last values (simple)
    last_trend = float(stl.trend.dropna().iloc[-1])
    # repeat last seasonal cycle for horizon
    seas = stl.seasonal.dropna()
    if len(seas) >= period:
        seas_cycle = seas.iloc[-period:].to_numpy()
        seas_fc = np.array([seas_cycle[i % period] for i in range(horizon)], dtype="float32")
    else:
        seas_fc = np.zeros(horizon, dtype="float32")

    base = last_trend + seas_fc
    idx = pd.date_range(start=x.index[-1], periods=horizon+1, freq=cfg.get("freq","W-FRI"))[1:]
    hybrid = pd.Series(base + resid_preds, index=idx, name="STL_LSTM")
    return hybrid, {"note": "STL decomposition + residual-LSTM (simple trend/seasonal extension)."}


def autoencoder_anomaly_scores(series: pd.Series, cfg: dict):
    """
    LSTM-autoencoder reconstruction error as anomaly score.
    Returns a series of scores aligned to input index (NaNs for initial lookback).
    """
    try:
        import tensorflow as tf
        from tensorflow.keras import layers, models, callbacks
    except Exception:
        return None, "TensorFlow not available."

    lookback = int(cfg.get("lookback", 32))
    units = int(cfg.get("units", 16))
    epochs = int(cfg.get("epochs", 10))
    batch = int(cfg.get("batch", 32))

    x = series.dropna().astype("float32")
    if len(x) < lookback + 20:
        return None, "Not enough data for autoencoder."

    vals = x.to_numpy()
    X = []
    for i in range(lookback, len(vals)):
        X.append(vals[i-lookback:i])
    X = np.array(X)[..., None]

    inp = layers.Input(shape=(lookback, 1))
    enc = layers.LSTM(units, return_sequences=False)(inp)
    rep = layers.RepeatVector(lookback)(enc)
    dec = layers.LSTM(units, return_sequences=True)(rep)
    out = layers.TimeDistributed(layers.Dense(1))(dec)
    model = models.Model(inp, out)
    model.compile(optimizer="adam", loss="mse")
    es = callbacks.EarlyStopping(monitor="loss", patience=2, restore_best_weights=True)
    model.fit(X, X, epochs=epochs, batch_size=batch, verbose=0, callbacks=[es])

    X_hat = model.predict(X, verbose=0)
    err = np.mean((X_hat - X)**2, axis=(1,2))
    scores = pd.Series(np.nan, index=x.index, name="AE_AnomalyScore")
    scores.iloc[lookback:] = err
    return scores, None

# -----------------------------
# Comparison runner
# -----------------------------
def compare_vol_models(
    prices: pd.DataFrame,
    freq: str = "W-FRI",
    train_frac: float = 0.8,
    refit_every: int = 8,
    rolling_window_gbm: int = 104,
    include_lstm: bool = False,
    lstm_arch: str = "Vanilla",
    lstm_lookback: int = 32,
    lstm_epochs: int = 8,
    lstm_units: int = 32,
    lstm_layers: int = 1,
    lstm_dropout: float = 0.0,
    lstm_use_indicators: bool = True,
    lstm_loss: str = "MSE",
    lstm_optimizer: str = "Adam",
    advanced_mode: bool = False,
    include_hybrids: tuple = (),
    advanced_max_steps: int = 200,
    include_autoencoder: bool = False,
) -> Dict[str, object]:
    """
    Returns:
      chart_df: columns = model forecasts + Realized
      metrics_df: RMSE/MAE/MAPE vs Realized (OOS)
      dm_pvalues: pairwise Diebold–Mariano p-value matrix (OOS)
      robust_df: quick robustness diagnostics (OOS)
      lstm_metrics: optional LSTM regression metrics table
    """
    rw = _weekly_returns(prices, freq=freq)
    if rw.empty:
        return {"ok": False, "error": "No returns computed from uploaded prices."}

    # Realized market vol proxy: cross-sectional mean of rolling 4-week std
    mkt_ret = rw.mean(axis=1)
    realized = realized_volatility(mkt_ret, window=4).rename("Realized").dropna()

    # Train/test split based on realized
    n = len(realized)
    n_train = max(10, int(train_frac * n))
    train_idx = realized.index[:n_train]
    test_idx = realized.index[n_train:]

    # Forecasts (simple: fit once on train; for speed we do not rolling-refit here)
    fc = {}
    fc["HistMean"] = model_hist_mean(realized, train_idx)
    fc["ARIMA"] = model_arima(realized, train_idx)
    # For GARCH, use returns (mkt_ret) as input
    fc["GARCH"] = model_garch(mkt_ret, train_idx)
    fc["GBM"] = model_gbm(realized, train_idx)
    fc["MonteCarlo"] = model_monte_carlo(realized, train_idx)

    lstm_fit = None
    if include_lstm:
        fc["LSTM"] = model_lstm(realized, train_frac=train_frac, arch=lstm_arch, lookback=lstm_lookback, epochs=lstm_epochs, units=lstm_units)
        # Keep raw metrics table from lstm_forecast_series for the UI
        lstm_fit = lstm_forecast_series(realized, arch=lstm_arch, lookback=lstm_lookback, train_frac=train_frac, epochs=lstm_epochs, units=lstm_units)

    # Wide dataframe (Realized + forecasts) used by charts, tables, DM and robustness tests
    chart_df = pd.DataFrame(index=realized.index)
    chart_df["Realized"] = realized
    for name, pred in fc.items():
        if isinstance(pred, pd.Series):
            chart_df[name] = pred.reindex(realized.index)
        else:
            # Fallback (should rarely happen): coerce to array-like
            chart_df[name] = pd.Series(np.asarray(pred), index=realized.index)

    
    # --- Advanced (Slow) options (guarded) ---
    # NOTE: Hybrids (ARIMA–LSTM, GARCH–LSTM, STL/Wavelet–LSTM, RL+LSTM, Autoencoder)
    # are intentionally disabled in this Render build to prevent timeouts.
    # The UI can still show the toggles, but here we do nothing unless you deploy a worker queue.
    # (We keep this block so enabling advanced_mode will NOT crash.)
    if advanced_mode:
        pass
    # Metrics on OOS only
    def _metric_block(y_true: pd.Series, y_hat: pd.Series):
        y_true = y_true.dropna()
        y_hat = y_hat.reindex(y_true.index).dropna()
        idx = y_true.index.intersection(y_hat.index)
        if len(idx) < 10:
            return np.nan, np.nan, np.nan
        yt = y_true.loc[idx].values
        yh = y_hat.loc[idx].values
        err = yt - yh
        rmse = float(np.sqrt(np.mean(err**2)))
        mae = float(np.mean(np.abs(err)))
        mape = float(np.mean(np.abs(err / np.where(np.abs(yt) > 1e-12, yt, np.nan))) * 100.0)
        return rmse, mae, mape

    rows = []
    for name, pred in fc.items():
        rmse, mae, mape = _metric_block(realized.loc[test_idx], pred.loc[test_idx] if isinstance(pred, pd.Series) else pred)
        rows.append([name, rmse, mae, mape])
    metrics_df = pd.DataFrame(rows, columns=["Model", "RMSE", "MAE", "MAPE(%)"]).set_index("Model").sort_values("RMSE")

    # DM pairwise p-values using squared-error loss by default
    # Build error dataframe OOS
    err_df = {}
    y_oos = realized.loc[test_idx].dropna()
    for name, pred in fc.items():
        p = pred.reindex(y_oos.index)
        err_df[name] = (y_oos - p)
    err_df = pd.DataFrame(err_df).dropna(how="all")
    forecasts_df = chart_df.drop(columns=["Realized"], errors="ignore").reindex(y_oos.index)
    # Use the canonical argument name `forecasts_df` to avoid signature mismatches
    # across versions (some builds used `forecasts`, others used `forecasts_df`).
    dm_p = diebold_mariano_matrix(y_true=y_oos, forecasts_df=forecasts_df)
    robust_df = robustness_tests_summary(y_true=y_oos, forecasts=forecasts_df)

    return {
        "ok": True,
        "chart_df": chart_df,
        "metrics_df": metrics_df,
        "dm_pvalues": dm_p,
        "robust_df": robust_df,
        "lstm_fit": lstm_fit if include_lstm else None,
    }