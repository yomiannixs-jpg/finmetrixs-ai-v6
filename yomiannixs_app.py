import io
from typing import Optional, List

import numpy as np
import pandas as pd
import streamlit as st

try:
    import statsmodels.api as sm
except Exception:
    sm = None

from utils_data import read_any_prices, infer_date_column

def _safe_numeric(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for c in out.columns:
        if out[c].dtype == "O":
            out[c] = pd.to_numeric(out[c], errors="coerce")
    return out

def _make_long(df: pd.DataFrame) -> pd.DataFrame:
    # ensure datetime index if possible
    if not isinstance(df.index, pd.DatetimeIndex):
        dc = infer_date_column(df)
        if dc is not None:
            df = df.copy()
            df[dc] = pd.to_datetime(df[dc], errors="coerce")
            df = df.dropna(subset=[dc]).set_index(dc)
    return df.sort_index()

def render_yomiannixs_lab(uploaded_file):
    """Regression Models tab (renamed from Yomiannixs Lab)."""
    st.header("Regression Models")
    st.caption("Econometrics & finance regression toolkit: OLS, Robust SE, HAC (Newey–West), and diagnostics.")

    if uploaded_file is None:
        st.info("Upload a CSV/XLSX in the sidebar to run regressions.")
        return

    # Compatibility: some older builds used read_any_prices(filename, ...),
    # newer builds accept a file-like object. Pass both where possible.
    try:
        df = read_any_prices(uploaded_file, filename=getattr(uploaded_file, "name", None))
    except TypeError:
        # Fallback to the simplest call signature
        df = read_any_prices(uploaded_file)
    if df is None or len(df) == 0:
        st.error("Could not read the uploaded file.")
        return

    df = _make_long(_safe_numeric(df))
    num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    if len(num_cols) < 2:
        st.warning("Need at least 2 numeric columns to run a regression.")
        st.dataframe(df.head(20))
        return

    with st.expander("Preview data", expanded=True):
        st.dataframe(df[num_cols].head(50), use_container_width=True)

    st.subheader("Model specification")
    y_col = st.selectbox("Dependent variable (Y)", num_cols, index=0)
    x_cols = st.multiselect("Independent variables (X)", [c for c in num_cols if c != y_col], default=[c for c in num_cols if c != y_col][:2])

    add_const = st.checkbox("Include intercept", value=True)
    se_type = st.selectbox("Standard errors", ["Classical (OLS)", "Robust (HC1)", "HAC (Newey–West)"])
    hac_lags = 0
    if se_type == "HAC (Newey–West)":
        hac_lags = st.number_input("HAC lags", min_value=0, max_value=50, value=5, step=1)

    run = st.button("Run regression", type="primary", use_container_width=True)

    if not run:
        st.info("Choose variables and click **Run regression**.")
        return

    if sm is None:
        st.error("statsmodels is not installed in this environment. Add `statsmodels` to requirements.txt.")
        return

    if len(x_cols) == 0:
        st.warning("Select at least one X variable.")
        return

    data = df[[y_col] + x_cols].dropna()
    y = data[y_col].astype(float).values
    X = data[x_cols].astype(float)
    if add_const:
        X = sm.add_constant(X, has_constant="add")

    model = sm.OLS(y, X)
    res = model.fit()

    # apply SE adjustment
    if se_type == "Robust (HC1)":
        res = res.get_robustcov_results(cov_type="HC1")
    elif se_type == "HAC (Newey–West)":
        res = res.get_robustcov_results(cov_type="HAC", maxlags=int(hac_lags))

    st.subheader("Results")
    # compact table
    params = pd.DataFrame({
        "coef": res.params,
        "std_err": res.bse,
        "t": res.tvalues,
        "p_value": res.pvalues
    })
    st.dataframe(params, use_container_width=True)

    st.markdown("**Model fit**")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("R²", f"{getattr(res,'rsquared',np.nan):.4f}" if hasattr(res,'rsquared') else "—")
    col2.metric("Adj. R²", f"{getattr(res,'rsquared_adj',np.nan):.4f}" if hasattr(res,'rsquared_adj') else "—")
    col3.metric("N", f"{int(res.nobs)}")
    col4.metric("AIC", f"{getattr(res,'aic',np.nan):.2f}" if hasattr(res,'aic') else "—")

    with st.expander("Full statsmodels summary"):
        st.text(res.summary().as_text())

    # Plain-English interpretation
    st.subheader("Plain-English interpretation")
    bullets = []
    # strongest coefficient by abs t
    try:
        p_no_const = params.copy()
        if "const" in p_no_const.index:
            p_no_const = p_no_const.drop(index="const")
        top = p_no_const.reindex(p_no_const["t"].abs().sort_values(ascending=False).index).head(1)
        if len(top):
            nm = top.index[0]
            coef = float(top.iloc[0]["coef"])
            pv = float(top.iloc[0]["p_value"])
            direction = "increases" if coef > 0 else "decreases"
            sig = "statistically significant" if pv < 0.05 else "not statistically significant"
            bullets.append(f"The strongest relationship is **{nm}**: a 1-unit increase in {nm} is associated with a {direction} in **{y_col}** of about {abs(coef):.4g} units (this is {sig} at the 5% level).")

        r2 = getattr(res, "rsquared", None)
        if r2 is not None:
            bullets.append(f"Overall, the model explains about **{r2*100:.1f}%** of the variation in {y_col} (R²).")

        if se_type.startswith("HAC"):
            bullets.append("We used **Newey–West (HAC)** standard errors to be robust to autocorrelation and heteroskedasticity in the residuals.")
        elif se_type.startswith("Robust"):
            bullets.append("We used **robust (HC1)** standard errors to reduce sensitivity to heteroskedasticity.")
    except Exception:
        pass

    st.markdown("\n".join([f"- {b}" for b in bullets]) if bullets else "See the coefficient table above for direction and significance.")

    # Diagnostics plots (lightweight)
    st.subheader("Diagnostics")
    fitted = res.fittedvalues
    resid = res.resid

    diag_df = pd.DataFrame({"fitted": fitted, "residual": resid})
    st.line_chart(diag_df["residual"], height=180)
    st.caption("Residuals over time (look for large spikes or persistent patterns).")

    # Download bundle
    files = {}
    files["regression/coefficients.csv"] = params.to_csv(index=True)
    files["regression/data_used.csv"] = data.to_csv(index=True)
    files["regression/summary.txt"] = res.summary().as_text()
    files["regression/interpretation.md"] = "\n".join([f"- {b}" for b in bullets]) if bullets else "See tables."
    import zipfile, io
    bio = io.BytesIO()
    with zipfile.ZipFile(bio, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for k,v in files.items():
            z.writestr(k, v if isinstance(v,str) else v.decode())
    st.download_button("Download regression outputs (ZIP)", data=bio.getvalue(),
                       file_name="finmetrix_regression_outputs.zip",
                       mime="application/zip", use_container_width=True)
