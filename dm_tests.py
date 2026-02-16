
from typing import List, Optional

import numpy as np
import pandas as pd


def _dm_stat(loss_diff: np.ndarray, h: int = 1) -> float:
    """
    Diebold–Mariano statistic with Newey–West variance for h-step forecast.
    """
    d = loss_diff - np.nanmean(loss_diff)
    d = d[~np.isnan(d)]
    T = len(d)
    if T < 10:
        return np.nan

    # NW with lag = h-1 (common) but we use max(1, h-1)
    L = max(1, h - 1)
    gamma0 = np.mean(d * d)
    var = gamma0
    for lag in range(1, L + 1):
        cov = np.mean(d[lag:] * d[:-lag])
        w = 1 - lag / (L + 1)
        var += 2 * w * cov

    if var <= 0:
        return np.nan

    dm = np.sqrt(T) * np.mean(d) / np.sqrt(var)
    return float(dm)


def dm_pairwise_pvalues(y_true, forecasts_df=None, loss: str = "mse", h: int = 1,
                       realized_col: str = "Realized", model_cols=None, **kwargs) -> pd.DataFrame:
    """Pairwise Diebold–Mariano p-values (two-sided).

    This helper is intentionally **backward compatible** with older app builds:
    - New style: dm_pairwise_pvalues(y_true, forecasts_df, loss="mse", h=1)
      where forecasts_df columns are model forecasts (and optionally includes a 'Realized' column).
    - Old style: dm_pairwise_pvalues(table_df, realized_col, model_cols, loss="sq")
      where table_df contains realized and model forecast columns.

    Parameters
    ----------
    y_true : array-like or pd.DataFrame
        Realized series (1D). If a DataFrame is passed, it is treated as the old-style table_df.
    forecasts_df : pd.DataFrame, optional
        Forecasts wide DataFrame (each column a model). If it contains `realized_col`, it will be used.
    loss : str
        'mse'/'sq' -> squared error; 'mae'/'abs' -> absolute error.
    h : int
        Forecast horizon for the DM variance correction (Newey–West style).
    realized_col : str
        Name of realized column if forecasts_df includes it.
    model_cols : list[str], optional
        Explicit model columns (otherwise inferred from forecasts_df).
    """
    from scipy import stats

    # --- Backward compatibility: old signature dm_pairwise_pvalues(table_df, realized_col, model_cols, loss="sq")
    if isinstance(y_true, pd.DataFrame) and forecasts_df is not None and isinstance(forecasts_df, str):
        # called as (table_df, realized_col, model_cols, ...)
        table_df = y_true
        realized_col = forecasts_df
        model_cols = kwargs.get("model_cols", None)
        # third positional arg passed through kwargs by diebold_mariano_matrix? handle common case:
        if model_cols is None and "model_cols" in kwargs:
            model_cols = kwargs["model_cols"]
        forecasts_df = table_df
        y_true = None

    if isinstance(y_true, pd.DataFrame):
        # old-style direct: dm_pairwise_pvalues(table_df, realized_col, model_cols, ...)
        table_df = y_true
        if model_cols is None:
            # infer model columns as all except realized_col
            model_cols = [c for c in table_df.columns if c != realized_col]
        df = table_df[[realized_col] + list(model_cols)].dropna(how="any")
        y = df[realized_col].to_numpy()
        fc = df[list(model_cols)]
    else:
        # new-style: y_true array + forecasts_df DataFrame
        if forecasts_df is None:
            raise ValueError("forecasts_df is required when y_true is not a DataFrame.")
        df = forecasts_df.copy()
        if realized_col in df.columns:
            y = df[realized_col].to_numpy()
            fc = df.drop(columns=[realized_col])
        else:
            y = np.asarray(y_true).reshape(-1)
            fc = df
        if model_cols is not None:
            fc = fc[list(model_cols)]
        # align and drop missing rows
        tmp = pd.concat([pd.Series(y, name="_y_true"), fc], axis=1).dropna(how="any")
        y = tmp["_y_true"].to_numpy()
        fc = tmp.drop(columns=["_y_true"])

    # loss function
    l = (loss or "").lower()
    is_abs = l in {"mae", "abs", "l1", "absolute"}
    def loss_fn(e):
        return np.abs(e) if is_abs else (e ** 2)

    model_cols = list(fc.columns)
    losses = {}
    for m in model_cols:
        e = y - fc[m].to_numpy()
        losses[m] = loss_fn(e)

    pmat = pd.DataFrame(index=model_cols, columns=model_cols, dtype=float)
    for mi in model_cols:
        for mj in model_cols:
            if mi == mj:
                pmat.loc[mi, mj] = np.nan
                continue
            d = losses[mi] - losses[mj]
            dm = _dm_stat(d, h=max(int(h), 1))
            if np.isnan(dm):
                p = np.nan
            else:
                p = 2 * (1 - stats.norm.cdf(abs(dm)))
            pmat.loc[mi, mj] = float(p)
    return pmat


# ---------------------------------------------------------------------
# Public API expected by the Streamlit app
# ---------------------------------------------------------------------

def diebold_mariano_matrix(y_true=None, forecasts_df=None, loss="mse", h=1, **kwargs):
    """Return a pairwise DM-test p-value matrix.

    Earlier app versions sometimes called this with the keyword ``forecasts``
    instead of ``forecasts_df`` (e.g. ``diebold_mariano_matrix(y_true=..., forecasts=...)``).
    On Render this shows up as: "unexpected keyword argument 'forecasts'".
    We accept both names here to make deployments resilient.
    """

    # Compatibility shim for alternate keyword names
    if forecasts_df is None and "forecasts" in kwargs:
        forecasts_df = kwargs["forecasts"]
    if y_true is None and "y" in kwargs:
        y_true = kwargs["y"]

    if forecasts_df is None or y_true is None:
        raise ValueError("diebold_mariano_matrix requires y_true and forecasts_df")
    """Return pairwise Diebold–Mariano p-values (DataFrame).

    Parameters
    ----------
    y_true : array-like
        Realized series aligned with forecasts_df.
    forecasts_df : pd.DataFrame
        Columns = model names, values = forecasts.
    loss : {"mse","mae"}
        Loss differential to use.
    h : int
        Forecast horizon (used as the DM lag).
    """
    return dm_pairwise_pvalues(y_true, forecasts_df, loss=loss, h=h)

def robustness_tests_summary(y_true, forecasts_df, lags=10):
    """Compute a small set of robustness diagnostics per model.

    Returns a DataFrame with:
      RMSE, MAE, MAPE, R2, Bias (mean error),
      JB_p (Jarque–Bera normality p-value),
      LB_p (Ljung–Box autocorrelation p-value at `lags`).
    """
    import numpy as np
    import pandas as pd

    try:
        from statsmodels.stats.diagnostic import acorr_ljungbox
        from statsmodels.stats.stattools import jarque_bera
    except Exception:
        acorr_ljungbox = None
        jarque_bera = None

    y = np.asarray(y_true, dtype=float)
    out = []
    for col in forecasts_df.columns:
        f = np.asarray(forecasts_df[col], dtype=float)
        mask = np.isfinite(y) & np.isfinite(f)
        if mask.sum() < 5:
            out.append({"Model": col})
            continue
        yt = y[mask]
        ft = f[mask]
        err = yt - ft

        rmse = float(np.sqrt(np.mean(err**2)))
        mae = float(np.mean(np.abs(err)))
        mape = float(np.mean(np.abs(err) / (np.abs(yt) + 1e-12)) * 100.0)
        # R2 vs mean benchmark
        denom = float(np.sum((yt - yt.mean())**2))
        r2 = float(1.0 - np.sum(err**2) / denom) if denom > 0 else np.nan
        bias = float(np.mean(err))

        jb_p = np.nan
        if jarque_bera is not None and err.size >= 8:
            try:
                jb_p = float(jarque_bera(err)[1])
            except Exception:
                jb_p = np.nan

        lb_p = np.nan
        if acorr_ljungbox is not None and err.size >= (lags + 2):
            try:
                lb = acorr_ljungbox(err, lags=[lags], return_df=True)
                lb_p = float(lb["lb_pvalue"].iloc[0])
            except Exception:
                lb_p = np.nan

        out.append({
            "Model": col,
            "RMSE": rmse,
            "MAE": mae,
            "MAPE_%": mape,
            "R2": r2,
            "Bias": bias,
            "JB_p": jb_p,
            "LB_p": lb_p,
        })

    df = pd.DataFrame(out).set_index("Model")
    return df
