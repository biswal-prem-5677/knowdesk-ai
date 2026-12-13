"""Safe file loading: size/type limits, encoding and delimiter sniffing. Never executes file content."""
from __future__ import annotations

import csv
import io
from pathlib import Path

import pandas as pd

from .config import LIMITS

NA_VALUES = ["", " ", "NA", "N/A", "n/a", "NULL", "null", "None", "none", "#N/A", "nan", "NaN"]


class IngestError(ValueError):
    pass


def _read_bytes(source) -> bytes:
    if isinstance(source, (str, Path)):
        return Path(source).read_bytes()
    if hasattr(source, "getvalue"):
        return source.getvalue()
    if hasattr(source, "read"):
        return source.read()
    return bytes(source)


def load_file(source, filename: str | None = None, sheet: int | str = 0) -> tuple[pd.DataFrame, list[str]]:
    name = (filename or (str(source) if isinstance(source, (str, Path)) else getattr(source, "name", "")) or "").lower()
    raw = _read_bytes(source)
    if len(raw) > LIMITS.max_upload_mb * 1024 * 1024:
        raise IngestError(f"File is larger than {LIMITS.max_upload_mb} MB. Export a smaller date range or split it.")
    ext = Path(name).suffix
    notes: list[str] = []
    if ext in (".xlsx", ".xlsm"):
        try:
            df = pd.read_excel(io.BytesIO(raw), sheet_name=sheet, dtype=object)
        except Exception as e:  # noqa: BLE001 - surface a readable message
            raise IngestError(f"Could not read the Excel file: {e}") from e
    elif ext in (".csv", ".tsv", ".txt", ""):
        text = None
        for enc in ("utf-8-sig", "latin-1"):
            try:
                text = raw.decode(enc)
                break
            except UnicodeDecodeError:
                continue
        if text is None:
            raise IngestError("Could not decode the file. Save it as UTF-8 CSV and try again.")
        try:
            delim = csv.Sniffer().sniff(text[:5000], delimiters=",;\t|").delimiter
        except csv.Error:
            delim = ","
        if delim != ",":
            notes.append(f"Detected '{delim}' as the delimiter.")
        try:
            df = pd.read_csv(io.StringIO(text), sep=delim, dtype=str, keep_default_na=False, na_values=NA_VALUES,
                             skipinitialspace=True)
        except Exception as e:  # noqa: BLE001
            raise IngestError(f"Could not parse the CSV: {e}") from e
    else:
        raise IngestError("Unsupported file type. Upload a .csv, .tsv or .xlsx file.")

    df.columns = _unique([str(c).strip() for c in df.columns])
    empty_cols = [c for c in df.columns if c.lower().startswith("unnamed") and df[c].isna().all()]
    if empty_cols:
        df = df.drop(columns=empty_cols)
        notes.append(f"Ignored {len(empty_cols)} empty unnamed column(s).")
    before = len(df)
    df = df.dropna(how="all").reset_index(drop=True)
    if len(df) < before:
        notes.append(f"Ignored {before - len(df):,} completely empty row(s).")
    if len(df) > LIMITS.max_rows:
        raise IngestError(f"More than {LIMITS.max_rows:,} rows. Export a smaller date range.")
    if df.empty or df.shape[1] < 2:
        raise IngestError("The file has no usable rows or fewer than two columns.")
    return df, notes


def _unique(cols: list[str]) -> list[str]:
    seen: dict[str, int] = {}
    out = []
    for c in cols:
        if c in seen:
            seen[c] += 1
            out.append(f"{c}_{seen[c]}")
        else:
            seen[c] = 1
            out.append(c)
    return out
