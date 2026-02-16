
import io
from typing import Dict, Tuple, Optional

import numpy as np
import pandas as pd


def _read_csv_bytes(file_bytes: bytes) -> pd.DataFrame:
    return pd.read_csv(io.BytesIO(file_bytes))


def _read_xlsx_bytes(file_bytes: bytes, sheet_name=None) -> pd.DataFrame:
    return pd.read_excel(io.BytesIO(file_bytes), sheet_name=sheet_name)


def infer_wide_price_table(df: pd.DataFrame) -> pd.DataFrame:
    """
    Expect: a Date column (or first column), and many numeric price columns.
    Returns DataFrame indexed by datetime, numeric columns only.
    """
    df = df.copy()
    # find date col
    date_col = None
    for c in df.columns:
        if str(c).lower() in ("date", "time", "datetime", "timestamp"):
            date_col = c
            break
    if date_col is None:
        date_col = df.columns[0]
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df = df.dropna(subset=[date_col]).set_index(date_col).sort_index()
    # keep numeric cols
    out = df.apply(pd.to_numeric, errors="coerce")
    out = out.dropna(axis=1, how="all")
    return out


def _infer_single_sheet_series(df: pd.DataFrame, sheet_name: str) -> pd.Series:
    df = df.copy()
    if df.shape[1] < 2:
        raise ValueError(f"Sheet '{sheet_name}' must have at least 2 columns (Date, Price).")
    df.iloc[:, 0] = pd.to_datetime(df.iloc[:, 0], errors="coerce")
    df = df.dropna(subset=[df.columns[0]])
    s = pd.to_numeric(df.iloc[:, 1], errors="coerce")
    s.index = pd.to_datetime(df.iloc[:, 0])
    s.name = str(sheet_name).strip() or "Series"
    return s.sort_index()


def load_prices_from_upload(file_bytes: bytes, filename: str) -> pd.DataFrame:
    """
    Accepts:
    - multi-sheet XLSX: each sheet is a series (Date, Price)
    - wide CSV/XLSX: Date + many columns
    """
    name = filename.lower()
    if name.endswith(".csv"):
        df = _read_csv_bytes(file_bytes)
        return infer_wide_price_table(df)

    if name.endswith(".xlsx") or name.endswith(".xls"):
        # try multi-sheet
        try:
            book = pd.ExcelFile(io.BytesIO(file_bytes))
            sheets = book.sheet_names
        except Exception:
            sheets = None

        if sheets and len(sheets) > 1:
            series = []
            for sh in sheets:
                sdf = pd.read_excel(io.BytesIO(file_bytes), sheet_name=sh)
                s = _infer_single_sheet_series(sdf, sh)
                series.append(s)
            prices = pd.concat(series, axis=1)
            prices = prices.dropna(axis=1, how="all")
            return prices
        else:
            df = _read_xlsx_bytes(file_bytes, sheet_name=0)
            return infer_wide_price_table(df)

    raise ValueError("Unsupported file type. Upload XLSX/XLS/CSV.")


def load_price_data(file_bytes: bytes, filename: str) -> pd.DataFrame:
    """Backward-compatible alias for older builds."""
    return load_prices_from_upload(file_bytes=file_bytes, filename=filename)

# -----------------------------------------------------------------------------
# Compatibility helpers
# Some optional modules (e.g., yomiannixs_app.py) reference these names.
# Provide thin wrappers so the app doesn't crash on import.
# -----------------------------------------------------------------------------


def infer_date_column(df: pd.DataFrame) -> Optional[str]:
    """Infer the most likely date/time column in a wide table."""
    if df is None or df.empty:
        return None

    cols = list(df.columns)
    for c in cols:
        if isinstance(c, str) and c.strip().lower() in {"date", "datetime", "time", "timestamp"}:
            return c
    for c in cols:
        if isinstance(c, str) and "date" in c.strip().lower():
            return c

    best_col, best_score = None, 0.0
    for c in cols:
        try:
            parsed = pd.to_datetime(df[c], errors="coerce")
            score = float(parsed.notna().mean())
            if score > best_score:
                best_score, best_col = score, c
        except Exception:
            continue
    return best_col if best_score >= 0.7 else None


def wide_prices_to_long(df: pd.DataFrame, date_col: Optional[str] = None) -> pd.DataFrame:
    """Convert wide prices to long format (Date, Ticker, Price)."""
    if df is None or df.empty:
        return pd.DataFrame(columns=["Date", "Ticker", "Price"])

    out = df.copy()
    if date_col is None:
        date_col = infer_date_column(out)

    if date_col is not None and date_col in out.columns:
        out[date_col] = pd.to_datetime(out[date_col], errors="coerce")
        out = out.dropna(subset=[date_col]).set_index(date_col)
    else:
        out.index = pd.to_datetime(out.index, errors="coerce")
        out = out.dropna(axis=0, how="all")

    out = out.sort_index()
    idx_name = out.index.name or "Date"
    long_df = (
        out.reset_index()
        .melt(id_vars=[idx_name], var_name="Ticker", value_name="Price")
        .rename(columns={idx_name: "Date"})
        .dropna(subset=["Price"])
    )
    return long_df


def read_any_prices(file_or_bytes, filename: str | None = None):
    """Read CSV/XLS/XLSX into a DataFrame (wide).

    Supports both calling styles:
      1) read_any_prices(file_bytes, filename)
      2) read_any_prices(uploaded_file)  # Streamlit UploadedFile

    The app historically mixed these styles, which caused repeated Render
    crashes like: "missing 1 required positional argument: 'filename'".
    """

    # Streamlit UploadedFile support
    if filename is None and hasattr(file_or_bytes, "read") and hasattr(file_or_bytes, "name"):
        uploaded = file_or_bytes
        filename = str(uploaded.name)
        file_or_bytes = uploaded.getvalue() if hasattr(uploaded, "getvalue") else uploaded.read()

    if filename is None:
        raise TypeError("read_any_prices() requires a filename when passing raw bytes")

    name = (filename or "").lower()
    if name.endswith(".csv"):
        return _read_csv_bytes(file_or_bytes)
    if name.endswith(".xlsx") or name.endswith(".xls"):
        return _read_xlsx_bytes(file_or_bytes, sheet_name=0)
    return _read_csv_bytes(file_or_bytes)


# ---------------- Backward-compatible aliases ----------------
def read_any_price_file(uploaded_file):
    """Backward-compatible alias."""
    return read_any_prices(uploaded_file)
