import streamlit as st
import pandas as pd
import numpy as np

# Robust import: older/newer bundles may expose either `load_price_data` or
# `load_prices_from_upload`. We accept both to avoid deploy/import errors.
try:
    from utils_data import load_price_data  # type: ignore
except Exception:
    import utils_data  # type: ignore
    load_price_data = getattr(
        utils_data,
        "load_price_data",
        getattr(utils_data, "load_prices_from_upload"),
    )
from optimizer import run_optimizer
from vol_models import compare_vol_models
from yomiannixs_app import render_yomiannixs_lab
from market_terminal import build_indicator_pack
from strategy_lab import _safe_returns, _to_weekly, momentum_strategy, mean_reversion_strategy, sector_rotation_strategy
from interpretations import interpret_optimizer, interpret_vol_models, interpret_backtest

# --- Global feature toggles (safe defaults) ---
advanced_mode: bool = False
include_hybrids: bool = False
include_stl_wavelet: bool = False
include_autoencoder: bool = False
include_rl: bool = False

import io
import zipfile
from datetime import datetime

def _zip_bytes(files: dict) -> bytes:
    """files: {path_in_zip: bytes}"""
    bio = io.BytesIO()
    with zipfile.ZipFile(bio, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for name, data in files.items():
            if data is None:
                continue
            if isinstance(data, str):
                data = data.encode("utf-8")
            z.writestr(name, data)
    return bio.getvalue()

def _plain_english_section(title: str, bullets: list[str]) -> str:
    out = [f"# {title}", ""]
    out += [f"- {b}" for b in bullets if b]
    out.append("")
    return "\n".join(out)


st.set_page_config(page_title="Finmetrix AI — NGX Pro Terminal", layout="wide")

# ---------------------------------------------------------------------
# Global ZIP output handoff
# ---------------------------------------------------------------------
# We keep the latest generated ZIP bundle in session_state so it can be
# downloaded from anywhere (including the sidebar), even if the user
# navigates away from the page that created it.

def _sidebar_zip_download():
    zb = st.session_state.get("zip_bytes")
    zn = st.session_state.get("zip_name", "finmetrix_outputs.zip")
    if zb:
        st.sidebar.markdown("---")
        st.sidebar.subheader("Download outputs")
        st.sidebar.download_button(
            "Download all outputs (ZIP)",
            data=zb,
            file_name=zn,
            mime="application/zip",
            use_container_width=True,
        )

# -----------------------------
# Session state helpers
# -----------------------------
def _ss_get(key, default=None):
    if key not in st.session_state:
        st.session_state[key] = default
    return st.session_state[key]


def _load_uploaded(file) -> pd.DataFrame:
    if file is None:
        return None
    file_bytes = file.getvalue()
    name = file.name.lower()
    return load_price_data(file_bytes, filename=name)


@st.cache_data(show_spinner=False)
def _cached_load(file_bytes: bytes, filename: str) -> pd.DataFrame:
    return load_price_data(file_bytes, filename=filename)


def sidebar_upload():
    st.sidebar.header("Upload")
    up = st.sidebar.file_uploader("Upload XLSX/XLS/CSV", type=["xlsx", "xls", "csv"])
    # Keep the raw uploaded file available to other modules (e.g., Regression Models)
    st.session_state["uploaded_file"] = up
    if up is not None:
        try:
            df = _cached_load(up.getvalue(), up.name.lower())
            st.session_state["prices_df"] = df
            st.sidebar.success(f"Loaded: {up.name}  •  shape={df.shape}")
        except Exception as e:
            st.session_state["prices_df"] = None
            st.sidebar.error(f"Could not read file: {e}")

    df = _ss_get("prices_df", None)
    if df is not None and isinstance(df, pd.DataFrame) and not df.empty:
        with st.sidebar.expander("Preview (first 10 rows)", expanded=False):
            st.dataframe(df.head(10), use_container_width=True)
    return df


# -----------------------------
# Navigation
# -----------------------------
st.sidebar.header("Navigation")
page = st.sidebar.radio("Go to", ["NGX Optimizer", "Volatility Models", "Market Terminal", "Strategy Lab", "Regression Models", "About / Help"])

prices = sidebar_upload()

# Show ZIP download button (if any outputs were generated)
_sidebar_zip_download()


# -----------------------------
# Header
# -----------------------------
st.title("Finmetrix AI — NGX Pro Terminal")
st.caption("NGX Optimizer + Volatility Forecasting Lab + Market Terminal + Strategy Lab (with robustness & Diebold–Mariano tests).")


def need_data():
    st.info("Upload a dataset in the left sidebar to enable this module.")


# -----------------------------
# NGX Optimizer
# -----------------------------
if page == "NGX Optimizer":
    st.header("NGX Optimizer")
    st.write("Uploads: multi-sheet XLSX (each sheet is one sector/index price series) or wide CSV/XLSX (Date + many columns).")

    if prices is None or prices.empty:
        need_data()
    else:
        st.sidebar.subheader("Optimizer settings")
        freq = st.sidebar.selectbox("Aggregation frequency", ["W-FRI", "W-MON", "M"], index=0)
        train_frac = st.sidebar.slider("Training fraction (for LSTM)", 0.50, 0.90, 0.80, 0.01)

        st.sidebar.markdown("---")
        st.sidebar.subheader("LSTM options (optional)")
        use_lstm = st.sidebar.checkbox("Enable LSTM (volatility forecasting)", value=False)
        lstm_arch = st.sidebar.selectbox(
            "LSTM architecture",
            [
                "Vanilla LSTM",
                "Stacked (Deep) LSTM",
                "Bidirectional LSTM (Bi-LSTM)",
                "Encoder–Decoder LSTM (Seq2Seq-lite)",
                "LSTM with Attention",
                "CNN-LSTM",
            ],
            index=0,
            disabled=not use_lstm,
        )
        lstm_lookback = st.sidebar.slider("Lookback (timesteps)", 8, 60, 20, 1, disabled=not use_lstm)
        lstm_epochs = st.sidebar.slider("Epochs", 5, 50, 15, 1, disabled=not use_lstm)
        lstm_units = st.sidebar.select_slider("Hidden units", options=[16, 32, 64, 128], value=32, disabled=not use_lstm)

        st.sidebar.markdown("---")
        advanced_mode = st.sidebar.checkbox("Advanced (Slow) — Hybrids/Autoencoder (Render-safe limits)", value=False)
        include_hybrids = ()
        include_autoencoder = False
        advanced_max_steps = 200
        if advanced_mode:
            include_hybrids = tuple(st.sidebar.multiselect(
                "Hybrid models (OOS only)",
                ["ARIMA_LSTM", "GARCH_LSTM", "STL_LSTM"],
                default=["ARIMA_LSTM"],
            ))
            include_autoencoder = st.sidebar.checkbox("Autoencoder anomaly scores (diagnostic)", value=False)
            advanced_max_steps = st.sidebar.select_slider("Max OOS steps (speed cap)", options=[50, 100, 200, 300], value=200)


        run = st.sidebar.button("Run optimizer + generate outputs", type="primary")

        if run:
            with st.spinner("Running optimizer..."):
                res = run_optimizer(
                    prices=prices,
                    freq=freq,
                    train_frac=train_frac,
                    use_lstm=use_lstm,
                    lstm_arch=lstm_arch,
                    lstm_lookback=lstm_lookback,
                    lstm_epochs=lstm_epochs,
                    lstm_units=lstm_units,
                )
            st.session_state["opt_res"] = res

        res = _ss_get("opt_res", None)
        if res is None:
            st.info("Click **Run optimizer + generate outputs** to compute portfolio outputs.")
        else:
            # Tables
            st.subheader("Portfolio weights")
            st.dataframe(res.weights.to_frame("Weight"), use_container_width=True)

            st.subheader("Performance metrics (includes VaR/ES)")
            st.dataframe(res.perf_table, use_container_width=True)

            # Charts
            st.subheader("Cumulative returns")
            eq_assets = (1.0 + res.returns_w.fillna(0.0)).cumprod()
            eq_assets["Portfolio"] = (1.0 + res.portfolio_w.fillna(0.0)).cumprod()
            st.line_chart(eq_assets, use_container_width=True)

            st.subheader("Portfolio drawdown")
            st.line_chart(res.drawdown, use_container_width=True)

            st.subheader("Rolling Sharpe ratio")
            st.line_chart(res.rolling_sharpe, use_container_width=True)

            st.subheader("Weights heatmap / matrix (latest)")
            st.dataframe(res.weights_heatmap, use_container_width=True)

            # Narrative
            st.subheader("Plain-English interpretation")
            st.markdown(interpret_optimizer(res.perf_table, res.weights))

            # LSTM outputs
            if res.lstm is not None:
                st.subheader("LSTM volatility forecasting (accuracy metrics)")
                if not res.lstm.get("ok"):
                    st.warning(res.lstm.get("error", "LSTM did not run."))
                else:
                    st.dataframe(res.lstm["metrics"], use_container_width=True)
                    lstm_plot = pd.concat([res.lstm["true"].rename("True"), res.lstm["pred"].rename("LSTM")], axis=1)
                    st.line_chart(lstm_plot, use_container_width=True)


# -----------------------------
# Volatility Models
# -----------------------------
elif page == "Volatility Models":
    st.header("Volatility Forecasting Lab (ARIMA / GARCH / GBM / Monte Carlo / LSTM)")
    if prices is None or prices.empty:
        need_data()
    else:
        st.sidebar.subheader("Volatility settings")
        freq = st.sidebar.selectbox("Aggregation frequency", ["W-FRI", "W-MON"], index=0)
        train_frac = st.sidebar.slider("Training fraction (OOS split)", 0.50, 0.90, 0.80, 0.01)
        refit_every = st.sidebar.selectbox("Refit ARIMA/GARCH every (weeks)", [4, 8, 12, 26], index=1)
        rolling_window = st.sidebar.selectbox("Rolling window (weeks) for GBM/MonteCarlo", [52, 104, 156], index=1)

        st.sidebar.markdown("---")
        st.sidebar.subheader("LSTM in volatility comparison")
        include_lstm = st.sidebar.checkbox("Include LSTM model in comparison", value=False)
        lstm_arch = st.sidebar.selectbox(
            "LSTM architecture",
            [
                "Vanilla LSTM",
                "Stacked (Deep) LSTM",
                "Bidirectional LSTM (Bi-LSTM)",
                "Encoder–Decoder LSTM (Seq2Seq-lite)",
                "LSTM with Attention",
                "CNN-LSTM",
            ],
            index=0,
            disabled=not include_lstm,
        )
        lstm_lookback = st.sidebar.slider("Lookback (timesteps)", 8, 60, 20, 1, disabled=not include_lstm)
        lstm_epochs = st.sidebar.slider("Epochs", 5, 50, 15, 1, disabled=not include_lstm)
        lstm_units = st.sidebar.select_slider("Hidden units", options=[16, 32, 64, 128], value=32, disabled=not include_lstm)
        # Advanced / heavy options (kept safe for Render)
        advanced_mode = st.sidebar.checkbox(
            "Advanced (Slow) options",
            value=False,
            help="Enables optional heavy features. Keep OFF on Render to avoid timeouts.",
        )
        advanced_max_steps = st.sidebar.slider(
            "Advanced step limit (safety)",
            min_value=50,
            max_value=800,
            value=200,
            step=50,
            disabled=not advanced_mode,
            help="Hard cap for heavy routines (safety).",
        )
        include_hybrids = st.sidebar.checkbox(
            "Enable hybrids (ARIMA–LSTM / GARCH–LSTM)",
            value=False,
            disabled=not advanced_mode,
        )
        include_stl_wavelet = st.sidebar.checkbox(
            "Enable STL/Wavelet options",
            value=False,
            disabled=not advanced_mode,
        )
        include_autoencoder = st.sidebar.checkbox(
            "Enable Autoencoder anomaly framework",
            value=False,
            disabled=not advanced_mode,
        )
        include_rl = st.sidebar.checkbox(
            "Enable RL+LSTM (experimental)",
            value=False,
            disabled=not advanced_mode,
        )


        run = st.sidebar.button("Run model comparison", type="primary")

        if run:
            with st.spinner("Running volatility model comparison..."):
                out = compare_vol_models(
                    prices=prices,
                    freq=freq,
                    train_frac=train_frac,
                    refit_every=refit_every,
                    rolling_window_gbm=rolling_window,
                    include_lstm=include_lstm,
                    lstm_arch=lstm_arch,
                    lstm_lookback=lstm_lookback,
                    lstm_epochs=lstm_epochs,
                    lstm_units=lstm_units,
                    advanced_mode=advanced_mode,
                    include_hybrids=include_hybrids,
                    advanced_max_steps=int(advanced_max_steps),
                    include_autoencoder=include_autoencoder,
                )
            st.session_state["vol_res"] = out

        out = _ss_get("vol_res", None)
        if out is None:
            st.info("Click **Run model comparison** to generate volatility forecasts and tests.")
        elif not out.get("ok"):
            st.error(out.get("error", "Unknown error"))
        else:
            chart_df = out["chart_df"]
            metrics_df = out["metrics_df"]
            dm_p = out["dm_pvalues"]
            robust_df = out["robust_df"]

            st.subheader("Forecast chart (Realized vs model forecasts)")
            st.line_chart(chart_df.dropna(how="all"), use_container_width=True)

            st.subheader("Forecast accuracy (Out-of-sample)")
            st.dataframe(metrics_df, use_container_width=True)

            cols = st.columns(2)
            with cols[0]:
                st.subheader("Robustness tests (summary)")
                st.dataframe(robust_df, use_container_width=True)
            with cols[1]:
                st.subheader("Diebold–Mariano pairwise p-values")
                st.dataframe(dm_p, use_container_width=True)

            st.subheader("Plain-English interpretation")
            st.markdown(interpret_vol_models(metrics_df, dm_p))

            if out.get("lstm_fit") is not None and out["lstm_fit"].get("ok"):
                st.subheader("LSTM accuracy metrics (RMSE, MAE, MAPE, R²)")
                st.dataframe(out["lstm_fit"]["metrics"], use_container_width=True)
            # Download bundle (CSV + plain-English report)
            try:
                files = {}
                files["volatility/forecasts.csv"] = out["forecasts"].to_csv(index=True)
                files["volatility/metrics.csv"] = out["metrics"].to_csv(index=True)
                if out.get("dm_pvalues") is not None:
                    files["volatility/diebold_mariano_pvalues.csv"] = out["dm_pvalues"].to_csv(index=True)
                if out.get("robustness") is not None:
                    files["volatility/robustness_tests.csv"] = out["robustness"].to_csv(index=True)
                # Plain-English interpretation
                report = interpret_vol_models(out["metrics"], out.get("dm_pvalues"), out.get("robustness"))
                files["volatility/interpretation.md"] = report

                bundle = _zip_bytes(files)
                zip_name = f"finmetrix_volatility_outputs_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.zip"
                # Make available globally (sidebar download button)
                st.session_state["zip_bytes"] = bundle
                st.session_state["zip_name"] = zip_name

                st.download_button(
                    "Download outputs bundle (ZIP)",
                    data=bundle,
                    file_name=zip_name,
                    mime="application/zip",
                    use_container_width=True,
                )
            except Exception:
                pass


# -----------------------------
# Market Terminal
# -----------------------------
elif page == "Market Terminal":
    st.header("Market Terminal (Technical Indicators)")
    if prices is None or prices.empty:
        need_data()
    else:
        st.sidebar.subheader("Terminal settings")
        series = st.sidebar.selectbox("Select series", options=list(prices.columns), index=0)
        show_indicators = st.sidebar.multiselect(
            "Indicators to display",
            ["SMA_20", "SMA_50", "EMA_20", "RSI_14", "MACD", "MACD_Signal", "BB_Lower", "BB_Mid", "BB_Upper"],
            default=["SMA_20", "SMA_50", "RSI_14"],
        )
        run = st.sidebar.button("Render terminal", type="primary")
        if run:
            st.session_state["mt_series"] = series
            st.session_state["mt_ind"] = show_indicators

        series = _ss_get("mt_series", series)
        show_indicators = _ss_get("mt_ind", show_indicators)

        price = prices[series].dropna()
        st.subheader(f"Price: {series}")
        st.line_chart(price, use_container_width=True)

        pack = build_indicator_pack(price)
        ind_df = pd.DataFrame({k: v for k, v in pack.items() if k in show_indicators}).dropna(how="all")
        if not ind_df.empty:
            st.subheader("Indicators")
            st.line_chart(ind_df, use_container_width=True)
            st.dataframe(ind_df.tail(30), use_container_width=True)


# -----------------------------
# Strategy Lab
# -----------------------------
elif page == "Strategy Lab":
    st.header("Strategy Lab (Backtests)")
    if prices is None or prices.empty:
        need_data()
    else:
        st.sidebar.subheader("Backtest settings")
        freq = st.sidebar.selectbox("Backtest frequency", ["W-FRI", "W-MON"], index=0)
        r = _safe_returns(prices)
        rw = _to_weekly(r, freq=freq)
        if rw.empty:
            st.error("Could not compute weekly returns from this upload.")
        else:
            strat = st.sidebar.selectbox("Strategy", ["Momentum", "Mean Reversion", "Sector Rotation"], index=0)

            if strat == "Momentum":
                lookback = st.sidebar.slider("Lookback (weeks)", 4, 52, 12, 1)
                top_n = st.sidebar.slider("Top N sectors", 1, min(6, rw.shape[1]), 1, 1)
            elif strat == "Mean Reversion":
                lookback = st.sidebar.slider("Lookback (weeks)", 8, 104, 26, 1)
                z_entry = st.sidebar.slider("Z-score entry threshold", 0.5, 3.0, 1.0, 0.1)
            else:
                lookback = st.sidebar.slider("Lookback (weeks)", 4, 52, 12, 1)
                top_n = st.sidebar.slider("Top N sectors", 1, min(6, rw.shape[1]), 2, 1)

            run = st.sidebar.button("Run backtest", type="primary")

            if run:
                with st.spinner("Running backtest..."):
                    if strat == "Momentum":
                        bt = momentum_strategy(rw, lookback=lookback, top_n=top_n)
                    elif strat == "Mean Reversion":
                        bt = mean_reversion_strategy(rw, lookback=lookback, z_entry=z_entry)
                    else:
                        bt = sector_rotation_strategy(rw, lookback=lookback, top_n=top_n)
                st.session_state["bt_res"] = (strat, bt)

            bt_pack = _ss_get("bt_res", None)
            if bt_pack is None:
                st.info("Click **Run backtest** to generate strategy performance.")
            else:
                strat_name, bt = bt_pack
                st.subheader(f"{strat_name} — Metrics (includes VaR/ES)")
                st.dataframe(bt.metrics.to_frame("Value"), use_container_width=True)

                st.subheader("Cumulative returns")
                st.line_chart(bt.equity, use_container_width=True)

                st.subheader("Drawdown")
                st.line_chart(bt.drawdown, use_container_width=True)

                st.subheader("Rolling Sharpe ratio")
                st.line_chart(bt.rolling_sharpe, use_container_width=True)

                st.subheader("Plain-English interpretation")
                st.markdown(interpret_backtest(bt.metrics, strat_name))


# -----------------------------
elif page == "Regression Models":
    uf = st.session_state.get("uploaded_file")
    if uf is None:
        st.info("Upload an XLSX/XLS/CSV in the sidebar to use Regression Models.")
    else:
        render_yomiannixs_lab(uf)

# About
# -----------------------------
else:
    st.header("About / Help")
    st.markdown(
        """
This build focuses on reliability on Render:

- **Single app.py** (no Streamlit multi-page folder issues).
- **Cached file loading** to speed up reloads.
- **Optional LSTM** (can be turned on/off in the sidebar).
- **Volatility robustness + Diebold–Mariano** tests shown side-by-side.

If something doesn’t run:
1. Confirm your upload has a valid **Date** column or date-like first column.
2. Ensure each sheet/column is **numeric price levels** (not returns).
3. Try weekly mode first (faster).

If you want deeper econometrics (more models, more diagnostics), you can add them in a modular way without breaking the UI.
        """
    )