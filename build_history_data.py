"""Build processed/history.parquet: long-run player counts for the Data Story's deep dives.

Unlike launch_daily.parquet (the first 180 days of each game), this keeps each
game's whole history, one row per period with the highest number of concurrent
players in it. Each game comes from the best source available:

  1. A SteamDB chart export, if you saved one: daily values.
     Download it by hand (SteamDB does not allow scraping or automated
     downloads) from https://steamdb.info/app/<appid>/charts/ with the range set
     to "All", and save it as data/raw/steamdb/steamdb_chart_<appid>.csv.
  2. Otherwise data/steamcharts_monthly.csv: each month's peak, copied from the
     game's page on https://steamcharts.com/app/<appid>.

To add a game, put it in HISTORY_GAMES below, supply one of those two sources, and run:
    python build_history_data.py
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from build_launch_data import RAW_DIR, read_steamdb_export

ROOT = Path(__file__).resolve().parent
MONTHLY_PATH = ROOT / "data" / "steamcharts_monthly.csv"
OUT_PATH = ROOT / "processed" / "history.parquet"
DAILY, MONTHLY = "daily", "monthly"

# AppID -> (display name, first date to keep: when the game could first be played on Steam).
HISTORY_GAMES = {
    72850: ("The Elder Scrolls V: Skyrim", "2011-11-11"),
    1151340: ("Fallout 76", "2020-04-14"),                  # its Steam launch; it came out elsewhere in 2018
    275850: ("No Man's Sky", "2016-08-12"),
    319510: ("Five Nights at Freddy's", "2014-08-18"),
    # Red Dead Online's own Steam app, sold separately from Red Dead Redemption 2.
    # It only counts people who bought that app; its players on RDR2 (appid 1174180) are not in it.
    1404210: ("Red Dead Online", "2020-12-01"),
}


def monthly_rows(table: pd.DataFrame, appid: int, start: str) -> pd.DataFrame:
    """One row per month (dated the 1st) with that month's peak, from the SteamCharts table."""
    rows = table[table["appid"].eq(appid)]
    month = pd.to_datetime(rows["month"], format="%Y-%m")
    out = pd.DataFrame({"date": month, "players": rows["peak_players"].astype(float)})
    first = pd.Timestamp(start).to_period("M").to_timestamp()
    return out[out["date"] >= first].sort_values("date").reset_index(drop=True)


def daily_rows(path: Path, start: str) -> pd.DataFrame:
    daily = read_steamdb_export(path)
    daily = daily[daily.index >= pd.Timestamp(start)]
    return pd.DataFrame({"date": daily.index, "players": daily.to_numpy(dtype=float)})


def build() -> pd.DataFrame:
    table = pd.read_csv(MONTHLY_PATH) if MONTHLY_PATH.is_file() else pd.DataFrame(columns=["appid"])
    frames, skipped = [], []
    for appid, (name, start) in HISTORY_GAMES.items():
        export = RAW_DIR / f"steamdb_chart_{appid}.csv"
        if export.is_file():
            rows, how = daily_rows(export, start), DAILY
        else:
            rows, how = monthly_rows(table, appid, start), MONTHLY
        if rows.empty:
            skipped.append((name, f"no {export.relative_to(ROOT)} and no rows in {MONTHLY_PATH.relative_to(ROOT)}"))
            continue
        print(f"  {name:32s} {how:8s} {rows['date'].min():%Y-%m-%d} to {rows['date'].max():%Y-%m-%d}  "
              f"{len(rows):5d} rows  highest {rows['players'].max():>9,.0f}")
        frames.append(rows.assign(appid=appid, game=name, granularity=how))
    if skipped:
        print("\nSkipped:")
        for name, why in skipped:
            print(f"  {name:32s} {why}")
    if not frames:
        raise SystemExit("No usable games.")
    out = pd.concat(frames, ignore_index=True)[["appid", "game", "date", "players", "granularity"]]
    out["appid"] = out["appid"].astype("int32")
    return out


if __name__ == "__main__":
    print("Included:")
    data = build()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    data.to_parquet(OUT_PATH, index=False)
    print(f"\nWrote {data['appid'].nunique()} games, {len(data):,} rows to "
          f"{OUT_PATH.relative_to(ROOT)} ({OUT_PATH.stat().st_size / 1024:.0f} KB)")
