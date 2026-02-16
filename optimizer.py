"""
Optimizer module for Finmetrix AI — NGX Pro Terminal.

Key goals:
- Accept NGX multi-sheet XLSX or wide CSV/XLSX (Date + many columns)
- Compute returns, optimize a simple portfolio (equal-weight baseline in this build)
- Optionally run LSTM-based forecasting / regime classification (if TensorFlow available)
- Produce rich outputs used by the Streamlit UI (tables + charts + plain-English narratives)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple, List

import numpy as np
import pandas as pd


# -----------------------------
# Utilities
# -----------------------------
def _to_datetime_index(df: pd.DataFrame, date_col_guess: str = "Date") -> pd.DataFrame:
    df = df.copy()
    if date_col_guess in df.columns:
        df[date_col_guess] = pd.to_datetime(df[date_col_guess], errors="coerce")
        df = df.dropna(subset=[date_col_guess]).set_index(date_col_guess)
    if not isinstance(df.index, pd.DatetimeIndex):
        # Try infer first column as date
        c0 = df.columns[0]
        try:
            d = pd.to_datetime(df[c0], errors="coerce")
            if d.notna().mean() > 0.8:
                df = df.dropna(subset=[c0]).set_index(d.rename("Date"))
                df = df.drop(columns=[c0], errors="ignore")
        except Exception:
            pass
    df = df.sort_index()
    return df


def prices_to_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Daily log returns from price levels."""
    prices = prices.copy()
    prices = prices.replace([np.inf, -np.inf], np.nan).dropna(how="all")
    # forward fill tiny gaps; don't overdo it
    prices = prices.ffill(limit=3)
    rets = np.log(prices / prices.shift(1))
    rets = rets.replace([np.inf, -np.inf], np.nan).dropna(how="all")
    return rets


def annualize_factor(freq: str) -> float:
    # For NGX daily prices, assume ~252 trading days
    if freq.upper().startswith("W"):
        return 52.0
    if freq.upper().startswith("M"):
        return 12.0
    return 252.0


def compute_var_es(returns: pd.Series, alpha: float = 0.05) -> Tuple[float, float]:
    """Historical VaR and Expected Shortfall (ES) at alpha."""
    r = returns.dropna().values
    if r.size == 0:
        return np.nan, np.nan
    q = np.quantile(r, alpha)
    es = r[r <= q].mean() if np.any(r <= q) else q
    return float(q), float(es)


def max_drawdown(equity: pd.Series) -> float:
    eq = equity.dropna()
    if eq.empty:
        return np.nan
    peak = eq.cummax()
    dd = (eq / peak) - 1.0
    return float(dd.min())


def rolling_sharpe(returns: pd.Series, window: int = 26, ann: float = 52.0) -> pd.Series:
    r = returns.dropna()
    if r.empty:
        return pd.Series(dtype=float)
    mu = r.rolling(window).mean()
    sd = r.rolling(window).std(ddof=0)
    return (mu / sd) * np.sqrt(ann)


def performance_table(returns: pd.DataFrame, freq: str = "W-FRI") -> pd.DataFrame:
    """Compute performance metrics per column."""
    ann = annualize_factor(freq)
    out = []
    for c in returns.columns:
        r = returns[c].dropna()
        if r.empty:
            out.append([c, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan])
            continue
        mu = r.mean() * ann
        vol = r.std(ddof=0) * np.sqrt(ann)
        sharpe = mu / vol if vol > 0 else np.nan
        eq = (1 + r).cumprod()
        mdd = max_drawdown(eq)
        var95, es95 = compute_var_es(r, 0.05)
        out.append([c, mu, vol, sharpe, mdd, var95, es95])
    return pd.DataFrame(out, columns=["Series", "AnnReturn", "AnnVol", "Sharpe", "MaxDrawdown", "VaR(5%)", "ES(5%)"]).set_index("Series")


# -----------------------------
# Portfolio optimization (baseline: equal weight)
# -----------------------------
def optimize_equal_weight(returns: pd.DataFrame) -> pd.Series:
    """Equal-weight portfolio over available assets."""
    cols = [c for c in returns.columns if returns[c].dropna().size > 5]
    if not cols:
        return pd.Series(dtype=float)
    w = pd.Series(1.0 / len(cols), index=cols)
    return w


def portfolio_returns(returns: pd.DataFrame, weights: pd.Series) -> pd.Series:
    cols = [c for c in weights.index if c in returns.columns]
    if not cols:
        return pd.Series(dtype=float)
    w = weights.loc[cols].values
    r = returns[cols].fillna(0.0).values @ w
    return pd.Series(r, index=returns.index, name="Portfolio")


# -----------------------------
# LSTM: forecasting + regime mapping
# -----------------------------
def _tf_available() -> bool:
    try:
        import tensorflow as tf  # noqa: F401
        return True
    except Exception:
        return False


def _make_supervised(series: pd.Series, lookback: int = 20, horizon: int = 1) -> Tuple[np.ndarray, np.ndarray]:
    y = series.dropna().astype(float)
    if y.size <= lookback + horizon + 5:
        return np.empty((0, lookback, 1)), np.empty((0,))
    vals = y.values
    X, Y = [], []
    for i in range(lookback, len(vals) - horizon + 1):
        X.append(vals[i - lookback:i])
        Y.append(vals[i + horizon - 1])
    X = np.array(X).reshape(-1, lookback, 1)
    Y = np.array(Y).reshape(-1, 1)
    return X, Y


def _build_lstm_model(arch: str, lookback: int, units: int = 32, dropout: float = 0.1):
    import tensorflow as tf

    arch = (arch or "Vanilla LSTM").lower()
    inp = tf.keras.Input(shape=(lookback, 1))
    x = inp

    if "cnn" in arch:
        x = tf.keras.layers.Conv1D(filters=16, kernel_size=3, padding="same", activation="relu")(x)
        x = tf.keras.layers.MaxPooling1D(pool_size=2)(x)

    if "bidirectional" in arch or "bi-lstm" in arch:
        x = tf.keras.layers.Bidirectional(tf.keras.layers.LSTM(units, return_sequences=("stacked" in arch or "attention" in arch or "encoder" in arch)))(x)
    else:
        x = tf.keras.layers.LSTM(units, return_sequences=("stacked" in arch or "attention" in arch or "encoder" in arch))(x)

    if "stacked" in arch or "deep" in arch:
        x = tf.keras.layers.Dropout(dropout)(x)
        x = tf.keras.layers.LSTM(units, return_sequences=("attention" in arch or "encoder" in arch))(x)

    if "attention" in arch:
        # Simple attention over time
        score = tf.keras.layers.Dense(1)(x)
        weights = tf.keras.layers.Softmax(axis=1)(score)
        context = tf.keras.layers.Multiply()([x, weights])
        x = tf.keras.layers.Lambda(lambda z: tf.reduce_sum(z, axis=1))(context)
    elif "encoder" in arch or "seq2seq" in arch or "decoder" in arch:
        # lightweight: take last state
        x = tf.keras.layers.Lambda(lambda z: z[:, -1, :] if len(z.shape) == 3 else z)(x)
    else:
        if len(x.shape) == 3:
            x = tf.keras.layers.Lambda(lambda z: z[:, -1, :])(x)

    x = tf.keras.layers.Dropout(dropout)(x)
    out = tf.keras.layers.Dense(1)(x)
    model = tf.keras.Model(inp, out)
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="mse")
    return model


def lstm_forecast_series(
    series: pd.Series,
    arch: str = "Vanilla LSTM",
    lookback: int = 20,
    horizon: int = 1,
    train_frac: float = 0.8,
    epochs: int = 15,
    batch_size: int = 32,
    units: int = 32,
    dropout: float = 0.1,
    patience: int = 3,
) -> Dict[str, object]:
    """
    Fit an LSTM (selected architecture) and forecast the target series one-step ahead.
    Returns in-sample / OOS forecasts + accuracy metrics.
    """
    if not _tf_available():
        return {"ok": False, "error": "TensorFlow not available in this environment."}

    X, Y = _make_supervised(series, lookback=lookback, horizon=horizon)
    if X.shape[0] < 20:
        return {"ok": False, "error": "Not enough data for LSTM. Increase sample or reduce lookback/horizon."}

    n = X.shape[0]
    n_train = max(10, int(train_frac * n))
    Xtr, Ytr = X[:n_train], Y[:n_train]
    Xte, Yte = X[n_train:], Y[n_train:]

    import tensorflow as tf
    model = _build_lstm_model(arch=arch, lookback=lookback, units=units, dropout=dropout)
    cb = [tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience, restore_best_weights=True)]
    history = model.fit(
        Xtr, Ytr,
        validation_split=0.2 if Xtr.shape[0] >= 30 else 0.0,
        epochs=epochs,
        batch_size=batch_size,
        verbose=0,
        callbacks=cb,
    )

    pred_tr = model.predict(Xtr, verbose=0).reshape(-1)
    pred_te = model.predict(Xte, verbose=0).reshape(-1)

    ytr = Ytr.reshape(-1)
    yte = Yte.reshape(-1)

    def _metrics(y_true, y_hat):
        y_true = np.asarray(y_true)
        y_hat = np.asarray(y_hat)
        err = y_true - y_hat
        rmse = float(np.sqrt(np.mean(err**2))) if err.size else np.nan
        mae = float(np.mean(np.abs(err))) if err.size else np.nan
        mape = float(np.mean(np.abs(err / np.where(np.abs(y_true) > 1e-12, y_true, np.nan))) * 100.0) if err.size else np.nan
        # R^2
        ssr = float(np.sum(err**2))
        sst = float(np.sum((y_true - np.mean(y_true))**2)) if err.size else np.nan
        r2 = float(1.0 - ssr / sst) if sst and sst > 0 else np.nan
        return rmse, mae, mape, r2

    rmse_tr, mae_tr, mape_tr, r2_tr = _metrics(ytr, pred_tr)
    rmse_te, mae_te, mape_te, r2_te = _metrics(yte, pred_te)

    # Align predictions back to dates
    aligned = series.dropna().iloc[lookback + horizon - 1:].copy()
    dates = aligned.index
    y_all = Y.reshape(-1)
    pred_all = np.concatenate([pred_tr, pred_te]) if pred_te.size else pred_tr
    pred_series = pd.Series(pred_all, index=dates[:pred_all.size], name="LSTM_Pred")
    true_series = pd.Series(y_all[:pred_all.size], index=dates[:pred_all.size], name="True")

    return {
        "ok": True,
        "model_arch": arch,
        "lookback": lookback,
        "horizon": horizon,
        "train_frac": train_frac,
        "history": history.history if hasattr(history, "history") else {},
        "pred": pred_series,
        "true": true_series,
        "metrics": pd.DataFrame(
            [
                ["Train", rmse_tr, mae_tr, mape_tr, r2_tr],
                ["Test", rmse_te, mae_te, mape_te, r2_te],
            ],
            columns=["Split", "RMSE", "MAE", "MAPE(%)", "R2"],
        ).set_index("Split"),
    }


def map_regimes(vol: pd.Series, thr_low: float, thr_high: float) -> pd.Series:
    """0=Low, 1=Med, 2=High"""
    v = vol.copy()
    reg = pd.Series(index=v.index, dtype="int64")
    reg[v <= thr_low] = 0
    reg[(v > thr_low) & (v <= thr_high)] = 1
    reg[v > thr_high] = 2
    return reg


# -----------------------------
# High-level pipeline used by Streamlit
# -----------------------------
@dataclass
class OptimizerResults:
    prices: pd.DataFrame
    returns_d: pd.DataFrame
    returns_w: pd.DataFrame
    weights: pd.Series
    portfolio_w: pd.Series
    perf_table: pd.DataFrame
    rolling_sharpe: pd.DataFrame
    drawdown: pd.Series
    weights_heatmap: pd.DataFrame
    lstm: Optional[Dict[str, object]] = None


def run_optimizer(
    prices: pd.DataFrame,
    freq: str = "W-FRI",
    train_frac: float = 0.8,
    use_lstm: bool = False,
    lstm_arch: str = "Vanilla LSTM",
    lstm_lookback: int = 20,
    lstm_epochs: int = 15,
    lstm_units: int = 32,
) -> OptimizerResults:
    prices = _to_datetime_index(prices)
    returns_d = prices_to_returns(prices).dropna(how="all")
    returns_w = returns_d.resample(freq).sum().dropna(how="all")

    weights = optimize_equal_weight(returns_w)
    port_w = portfolio_returns(returns_w, weights)

    # Bench: equal-weight of all series (if weights already equal, same)
    returns_with_port = returns_w.copy()
    returns_with_port["Portfolio"] = port_w

    perf = performance_table(returns_with_port, freq=freq)

    # extra charts
    ann = annualize_factor(freq)
    roll_sh = pd.DataFrame({c: rolling_sharpe(returns_with_port[c], window=26, ann=ann) for c in returns_with_port.columns})
    eq = (1 + port_w.fillna(0.0)).cumprod()
    dd = (eq / eq.cummax()) - 1.0

    # weights heatmap (static in this baseline; still useful)
    weights_heatmap = pd.DataFrame([weights.values], columns=weights.index, index=[returns_w.index.max() if len(returns_w.index) else pd.NaT])

    lstm_res = None
    if use_lstm:
        # Use market volatility proxy as target: cross-sectional mean of rolling 21d vols (weekly)
        rolling21 = returns_d.rolling(21).std(ddof=0)
        market_vol_d = rolling21.mean(axis=1).dropna()
        market_vol_w = market_vol_d.resample(freq).last().dropna()
        lstm_res = lstm_forecast_series(
            market_vol_w,
            arch=lstm_arch,
            lookback=lstm_lookback,
            horizon=1,
            train_frac=train_frac,
            epochs=lstm_epochs,
            units=lstm_units,
        )

    return OptimizerResults(
        prices=prices,
        returns_d=returns_d,
        returns_w=returns_w,
        weights=weights,
        portfolio_w=port_w,
        perf_table=perf,
        rolling_sharpe=roll_sh,
        drawdown=dd,
        weights_heatmap=weights_heatmap,
        lstm=lstm_res,
    )
