"""Find each game's biggest comebacks, as starting points for peak flags.

    python find_peak_candidates.py 1966720 739630        # print candidates for these games
    python find_peak_candidates.py --all                 # every game
    python find_peak_candidates.py 1966720 --write       # also add them to data/peak_annotations.csv

A comeback is a rise in the 7-day average after launch week: from its lowest
point so far to a new high, of at least MIN_RISE. Weekend bumps (+20-40% on a
single day) don't count, since the 7-day average smooths them out. Up to
MAX_PER_GAME comebacks per game, at least MIN_GAP days apart, biggest first.

--write adds each one as a draft row (label "TODO", isHumanVerified False, so
it's hidden on the app) on the busiest single day of the comeback. Rows already
in the file within MIN_GAP days are skipped. Someone then researches what
happened (Steam news, patch notes, SteamDB's markers) and fills in label,
reason and source; see "Creating and evaluating peak flags" in the README.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from build_launch_data import OUT_PATH as LAUNCH_PATH

ROOT = Path(__file__).resolve().parent
PEAKS_PATH = ROOT / "data" / "peak_annotations.csv"
START_DAY = 7          # ignore launch week: everything moves then
MIN_RISE = 0.25        # +25% on the 7-day average
MIN_GAP = 14           # days between two comebacks of the same game
MAX_PER_GAME = 3


def comebacks(game: pd.DataFrame, min_rise: float = MIN_RISE, min_gap: int = MIN_GAP,
              limit: int = MAX_PER_GAME) -> pd.DataFrame:
    """The biggest rises of the 7-day average after launch week, for one game
    (rows: day, date, players). Columns: low_day, day (the busiest single day
    of the rise), date, rise (0.6 = +60%), players."""
    g = game.sort_values("day").reset_index(drop=True)
    smooth = g["players"].rolling(7, center=True, min_periods=3).mean()
    found = []
    low = START_DAY
    for i in range(START_DAY + 1, len(g)):
        if pd.isna(smooth[i]):
            continue
        if pd.isna(smooth[low]) or smooth[i] < smooth[low]:
            low = i
            continue
        rise = smooth[i] / smooth[low] - 1
        # A local top of the 7-day average, high enough above the low before it.
        nxt = smooth[i + 1] if i + 1 < len(g) else None
        if rise >= min_rise and (nxt is None or pd.isna(nxt) or smooth[i] >= nxt):
            window = g.loc[max(low, i - 6):min(len(g) - 1, i + 6), "players"]
            busiest = int(window.idxmax())
            found.append(dict(low_day=int(g.loc[low, "day"]), day=int(g.loc[busiest, "day"]),
                              date=g.loc[busiest, "date"], rise=float(rise),
                              players=float(g.loc[busiest, "players"])))
            low = i   # the next comeback is measured from here on
    if not found:
        return pd.DataFrame(columns=["low_day", "day", "date", "rise", "players"])
    picked = []
    for c in sorted(found, key=lambda c: -c["rise"]):
        if all(abs(c["day"] - p["day"]) >= min_gap for p in picked):
            picked.append(c)
        if len(picked) == limit:
            break
    return pd.DataFrame(picked).sort_values("day").reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("appids", nargs="*", type=int)
    parser.add_argument("--all", action="store_true", help="every game in the app")
    parser.add_argument("--write", action="store_true",
                        help="add the candidates to data/peak_annotations.csv as hidden drafts")
    args = parser.parse_args()

    data = pd.read_parquet(LAUNCH_PATH)
    appids = sorted(data["appid"].unique()) if args.all else args.appids
    if not appids:
        parser.error("give some AppIDs, or --all")
    existing = pd.read_csv(PEAKS_PATH) if PEAKS_PATH.is_file() else pd.DataFrame()
    starts = data.loc[data["day"].eq(0)].set_index("appid")["date"]
    new_rows = []
    for appid in appids:
        game = data.loc[data["appid"].eq(appid)]
        if game.empty:
            print(f"{appid}: not in {LAUNCH_PATH.name}")
            continue
        print(f"\n{game['game'].iloc[0]} ({appid})")
        found = comebacks(game)
        if found.empty:
            print("  no comeback of +25% or more after launch week")
        taken = []
        if len(existing):
            rows = existing.loc[existing["appid"].eq(appid)]
            for r in rows.itertuples():
                when = pd.to_datetime(r.date, errors="coerce", format="mixed")
                taken.append((when - starts[appid]).days if pd.notna(when) else r.day)
        for c in found.itertuples():
            print(f"  day {c.day:3d}  {c.date:%Y-%m-%d}  +{c.rise * 100:.0f}% "
                  f"(from day {c.low_day})  {c.players:,.0f} players")
            if args.write and all(pd.isna(t) or abs(c.day - t) >= MIN_GAP for t in taken):
                new_rows.append(dict(appid=appid, date=f"{c.date:%Y-%m-%d}", label="TODO",
                                     isHumanVerified=False))
    if args.write and new_rows:
        out = pd.concat([existing, pd.DataFrame(new_rows)], ignore_index=True)
        out.to_csv(PEAKS_PATH, index=False)
        print(f"\nAdded {len(new_rows)} draft rows to {PEAKS_PATH.relative_to(ROOT)} "
              f"(hidden until isHumanVerified is True).")


if __name__ == "__main__":
    main()
