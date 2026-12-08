"""Import SteamDB marker tables into data/peak_annotations.csv (first 180 days only).

SteamDB's charts page shows a marker table at the bottom with columns:
    Date    Label    30-day peak
    6 December 2024    Steam Release    480,990
    10 January 2025    Season 1         644,269

To import a game's SteamDB markers without overwriting custom annotations:
1. Copy the marker rows from SteamDB and save them as:
       data/raw/steamdb/steamdb_markers_<appid>.txt
   (data/raw/ is git-ignored.)
2. Run:
       python build_peak_annotations.py

Only markers inside a game's first 180 days (from processed/launch_daily.parquet)
are kept, and "Steam Release" is skipped by default since day 0 is already launch.
Newly imported rows start with isHumanVerified=False (hidden on the UI until
verified). Custom rows and hand-filled columns (reason, source, snap_days,
isHumanVerified) in data/peak_annotations.csv are always preserved.
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from build_launch_data import DAYS, OUT_PATH as LAUNCH_PATH, RAW_DIR

ROOT = Path(__file__).resolve().parent
PEAKS_PATH = ROOT / "data" / "peak_annotations.csv"
COLUMNS = ["appid", "date", "day", "snap_days", "peak_30d", "label", "reason", "source", "isHumanVerified"]
SKIP_LABELS = {"steam release"}


def parse_marker_date(value: object) -> pd.Timestamp:
    """Parse ISO ('2025-01-10') or SteamDB ('10 January 2025', '10 Jan 2025') dates."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return pd.NaT
    text = str(value).strip()
    if not text:
        return pd.NaT
    for fmt in ("%Y-%m-%d", "%d %B %Y", "%d %b %Y"):
        ts = pd.to_datetime(text, format=fmt, errors="coerce")
        if pd.notna(ts):
            return ts
    return pd.NaT


def parse_steamdb_markers(text: str, appid: int, include_release: bool = False) -> pd.DataFrame:
    """Parse copy-pasted SteamDB marker rows (tab- or multi-space-separated)."""
    rows = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = [p.strip() for p in re.split(r"\t+|\s{2,}", line) if p.strip()]
        if len(parts) < 2:
            continue
        ts = parse_marker_date(parts[0])
        if pd.isna(ts):
            continue  # header line such as "Date  Label  30-day peak"
        label = parts[1]
        if not include_release and label.casefold() in SKIP_LABELS:
            continue
        peak_30d = parts[2] if len(parts) >= 3 else None
        rows.append({
            "appid": int(appid),
            "date": parts[0],
            "day": None,
            "snap_days": None,
            "peak_30d": peak_30d,
            "label": label,
        })
    return pd.DataFrame(rows, columns=COLUMNS[:6])


def filter_to_launch_window(markers: pd.DataFrame, launch_data: pd.DataFrame,
                            days: int = DAYS) -> pd.DataFrame:
    """Keep only markers falling inside [day 0, day `days - 1`] of each game."""
    if markers.empty:
        return markers
    start = launch_data.loc[launch_data["day"].eq(0)].set_index("appid")["date"]
    parsed = markers["date"].map(parse_marker_date)
    rel_day = (parsed - markers["appid"].map(start)).dt.days
    return markers.loc[rel_day.between(0, days - 1)].reset_index(drop=True)


def merge_annotations(existing: pd.DataFrame | None, imported: pd.DataFrame) -> pd.DataFrame:
    """Merge imported SteamDB markers into existing annotations without losing hand edits."""
    base = existing.copy() if existing is not None and not existing.empty else pd.DataFrame(columns=COLUMNS)
    for col in COLUMNS:
        if col not in base.columns:
            base[col] = None
    if imported.empty:
        return base[COLUMNS]

    def norm_key(df: pd.DataFrame) -> pd.Series:
        dates = df["date"].map(lambda v: f"{parse_marker_date(v):%Y-%m-%d}" if pd.notna(parse_marker_date(v)) else str(v))
        return df["appid"].astype(str) + "|" + dates + "|" + df["label"].astype(str).str.strip().str.casefold()

    existing_keys = set(norm_key(base)) if len(base) else set()
    new_rows = imported.loc[~norm_key(imported).isin(existing_keys)].copy()
    for col in COLUMNS:
        if col not in new_rows.columns:
            new_rows[col] = False if col == "isHumanVerified" else None
    return pd.concat([base[COLUMNS], new_rows[COLUMNS]], ignore_index=True)


if __name__ == "__main__":
    launch = pd.read_parquet(LAUNCH_PATH, columns=["appid", "day", "date"])
    imported_frames = []
    for path in sorted(RAW_DIR.glob("steamdb_markers_*.txt")):
        m = re.search(r"steamdb_markers_(\d+)\.txt$", path.name)
        if not m:
            continue
        appid = int(m.group(1))
        parsed = parse_steamdb_markers(path.read_text(encoding="utf-8"), appid)
        kept = filter_to_launch_window(parsed, launch)
        print(f"  appid {appid}: kept {len(kept)} of {len(parsed)} SteamDB markers inside {DAYS} days")
        imported_frames.append(kept)

    existing = pd.read_csv(PEAKS_PATH) if PEAKS_PATH.is_file() else None
    imported_all = pd.concat(imported_frames, ignore_index=True) if imported_frames else pd.DataFrame(columns=COLUMNS[:6])
    merged = merge_annotations(existing, imported_all)
    PEAKS_PATH.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(PEAKS_PATH, index=False)
    print(f"Wrote {len(merged)} peak annotations to {PEAKS_PATH.relative_to(ROOT)}")
