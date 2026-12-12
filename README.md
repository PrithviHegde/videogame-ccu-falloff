# Video Game Player Falloff

**How fast do players leave a big game after launch?**

### ▶ Live app: https://videogame-ccu-falloff.streamlit.app/

An interactive look at the first 180 days after release for well-known Steam games: how many people were playing at once each day, how quickly that number fell, and where it settled. DATA 511 (Data Visualization) final project, University of Washington.

## What it shows

- **Players over time.** Each day's peak number of people playing the game at the same time (peak concurrent players, or CCU), from launch day to day 180, with a 7-day average to smooth out weekend bumps.
- **Three stages for each game.**
  1. **Launch:** the most players at once.
  2. **Falloff:** how much of that the game lost before the decline levels off, e.g. "lost 81% in 56 days".
  3. **Settled:** where it ends up (average of the last 30 days).
- **Comparisons.** Pick several games and view them on one chart (as % of each game's own peak, so big and small games share a scale) or side by side. A strip under the chart lines up each game's stages.
- **Controls.** Zoom from 14 to 180 days, switch between % of peak and player counts, and between days since release and calendar dates.
- **Picking games and filters.** Search for games above the chart. The filters in the left panel (launch price, release year, genre, game type, publisher) narrow that list, and when you pick games they move to frame them, so the list shows similar games: picking Elden Ring suggests the other single-player RPGs from 2020–2024. A red dot marks any filter that's in use; *Clear filters* shows every game again.
- **Data Story tab.** Choose one of five scrolling articles with charts and writeups.
  1. **Singleplayer Top 5** compares launch size, falloff, and where each game settles.
  2. **What Makes Multiplayer Games Last?** explores long-term player activity across five multiplayer games.
  3. **Peaks + Falloffs** follows the full Steam histories of five games, marks major events on their curves, and compares each game against its best month.
  4. **Friendslop** compares the first 180 days of five co-op games.
  5. **Free Games Falloff** compares launch and falloff patterns for free-to-play games.

Games currently included: see `GAMES` in `build_launch_data.py` (19 games at the moment, from Skyrim in 2011 to Oblivion Remastered in 2025).

> CCU counts people playing at the same moment. It is not the number of different players, and not retention.

## How the falloff stages are found

- **Day 0** is the game's official release date on its Steam store page. SteamDB counts days in UTC, so when nothing (or almost nothing) was recorded on that date because the game unlocked after midnight UTC, day 0 is the next day.
- Games are skipped if their SteamDB history starts after the release date, or more than 10 of their first 180 days have no data. `build_launch_data.py` prints which games were skipped and why.
- **The leveling-off point** is where the decline flattens out: on the 7-day average, the day that sits furthest below a straight line from the peak to day 180 (the "knee" of the curve). Changing the smoothing from 5 to 14 days moves it by a few days at most.
- Stages are always computed on all 180 days, so they don't move when you zoom.

## Run it locally

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt pytest
streamlit run app.py      # opens http://localhost:8501
pytest                    # runs the tests (a few seconds)
```

## Multiplayer Longevity dataset

Story 2 reads `processed/multiplayer_monthly.parquet` on a clean checkout. The file is
a fixed monthly [SteamCharts](https://steamcharts.com/about) snapshot through **November 2026**.
Its 655 rows contain App ID, calendar month, monthly average CCU, monthly peak CCU, and
the source label. These are Steam observations, including for New World after its console launch.

| Game | App ID | Coverage | Rows |
| --- | ---: | --- | ---: |
| CS:GO / CS2 | 730 | Jul 2012–Nov 2026 | 173 |
| Dota 2 | 570 | Jul 2012–Nov 2026 | 173 |
| PUBG | 578080 | Mar 2017–Nov 2026 | 117 |
| H1Z1 | 433850 | Feb 2016–Nov 2026 | 130 |
| New World | 1063730 | Oct 2021–Nov 2026 | 62 |

To reproduce the deploy copy, use the finalized local `data/multiplayer_monthly.csv`
with SHA-256 `582e69bd6f6bd54908ceae3bfaa241faa7c2737c60810fd0cb89e1a32539763a`.
Run from the repository root with the existing pandas and pyarrow dependencies:

```python
import hashlib
from pathlib import Path

import pandas as pd

source = Path("data/multiplayer_monthly.csv")
assert hashlib.sha256(source.read_bytes()).hexdigest() == (
    "582e69bd6f6bd54908ceae3bfaa241faa7c2737c60810fd0cb89e1a32539763a"
)
snapshot = pd.read_csv(source)
assert len(snapshot) == 655 and snapshot["year_month"].max() == "2026-11"
output = Path("processed/multiplayer_monthly.parquet")
snapshot.to_parquet(output, engine="pyarrow", index=False)
pd.testing.assert_frame_equal(snapshot, pd.read_parquet(output), check_exact=True)
```

The conversion preserves row order, source labels, and missing values. The original
CSV and raw downloads stay local. Confirm applicable data redistribution terms
before publishing the snapshot.

## Editing the Data Story

- **Which games a story covers:** edit the `games` list of that story in `stories.py` (`AppID: name`). The list sets the chart order. Ranking stories read `processed/launch_daily.parquet`. Peaks + Falloffs reads `processed/history.parquet`. Missing games appear in a warning until their data is available.
- **Games waiting for data:** Hogwarts Legacy, PUBG: Battlegrounds, Counter-Strike 2 and Battlefield 6 are already in `GAMES` in `build_launch_data.py`. Download their SteamDB exports (the steps below) and run `python build_launch_data.py`, then `python build_game_info.py`. Counter-Strike 2 starts on its 2023-09-27 launch, not the 2012 date on the shared Steam page.
- **Events (story 3, Peaks + Falloffs):** one row per event in `data/story_events.csv`, drawn as a ⚑ flag on the game's chart (like the peak flags in stories 1 and 2) and listed under "Key moments" in its writeup: `appid`, `date` (`2022-03-17`), `type` (`Update`, `DLC`, `Edition`, `Mods`, `Sale`, `Media` or `Event`), `title`, `caption` (the 1–4 word flag label), `reason` (one short line for the hover box and the writeup; it must fit in two lines of 64 characters), `source` (a link), `notes`, and **Looks Good?** once someone has checked the date against the source. Only add events that clearly matter to the story: big expansions, new editions, launches, outside moments like a TV show. Leave out patches and minor updates; the writeup's trend points can mention smaller events without a flag.
- **Peak flags (`data/peak_annotations.csv`):** adds compact `⚑ Label` flags above notable player spikes across both Data Story and Interactive charts, with hover explanations on the curves. Only rows marked `isHumanVerified=True` are shown on the UI (see *Creating and evaluating peak flags* below).
- **Customizing chart writeups (`stories.py`):** by default (`concise_writeups=True`), each chart shows a short 1-paragraph takeaway underneath while `⚑` flag explanations stay in hover tooltips; set `concise_writeups=False` (as on Story 3) to keep full multi-part writeups and `⚑` bullet lists below the charts. To override or extend individual chart boxes, set `writeups={...}` on any `Story` in `stories.py`—keyed by `"launches"`, `"same_scale"`, `"falloff"`, `"settled"`, or `"one_by_one"` on `RANKING` stories, or by integer `appid` / `"compare"` on `HISTORY` stories. Include `"{auto}"` in your string to keep the autogenerated text and add bespoke commentary, or set a key to `""` to hide that chart's text box.
- **Story conclusions (`stories.py`):** set `conclusion="..."` (and optional `conclusion_title="..."`, defaulting to `"Conclusion"`) on any `Story` in `stories.py` to append a closing takeaway section at the bottom of its article; leave `conclusion` blank to omit it.
- **A new story:** add a `Story` to `STORIES` in `stories.py`. `RANKING` compares launch and falloff, `HISTORY` uses the full-history dataset and events file, `MONTHLY` renders the multiplayer longevity analysis, and `SOON` is a placeholder.

## Deep-dive data

Peaks + Falloffs uses the committed `processed/history.parquet`. To update it, run `python build_history_data.py`. The builder uses daily peaks from a manually downloaded full-history SteamDB export when available, and monthly peaks from `data/steamcharts_monthly.csv` otherwise. The game's default chart scale is set by `log_games` in `stories.py`.

## Adding a game

1. On SteamDB, open the game's charts page (`https://steamdb.info/app/<appid>/charts/`), set the range to **All**, and export the data. **Download it by hand:** SteamDB does not allow scraping or automated downloads.
2. Save it as `data/raw/steamdb/steamdb_chart_<appid>.csv` (the default file name). `data/raw/` is ignored by git, so raw downloads are never committed.
3. Add the game to `GAMES` at the top of `build_launch_data.py`, with its official release date from its Steam store page, then run:
   ```bash
   python build_launch_data.py
   ```
   This rewrites `processed/launch_daily.parquet`, which keeps only the first 180 days per game. The app picks it up automatically.
4. Fetch the game's details from the Steam store for the filters:
   ```bash
   python build_game_info.py
   ```
   This updates `data/game_info.csv`. Then fill in the new row's hand-checked columns (any spreadsheet app works):
   - `launch_price_usd`: the base-edition price on Steam at release, `0` for free to play
   - `main_mode`: `Single-player`, `Multiplayer` or `Both` (Steam tags many single-player games as multiplayer, so this is checked by hand)
   - `genres_override` (optional): replaces Steam's genres when they're misleading
   - `notes`: where the values came from

   Re-running the script refreshes the Steam columns but never overwrites these.

## Reviewing game details

Launch prices and single/multiplayer in `data/game_info.csv` are checked by hand. The team reviews them in a shared Google Sheet with the same columns, plus **Looks Good?** and **Reviewer Notes**:

1. In the sheet, check each value against a source (Wikipedia, launch-week press, SteamDB price history), fix it if needed, put the source in `notes`, and mark **Looks Good?** as `Yes`.
2. Only edit `launch_price_usd`, `main_mode`, `genres_override`, `notes`, **Looks Good?** and **Reviewer Notes**. Don't rename, reorder or delete columns.
3. One person downloads the sheet as CSV (File → Download → CSV), saves it over `data/game_info.csv`, runs `python build_game_info.py` and `pytest`, and opens a pull request.

Until every game is marked **Looks Good?**, the app's filter panel shows a warning that these values are drafts. `tests/test_game_info.py` fails the pull request if the CSV has a value the app can't read, such as a price written as `$59.99`.

## Creating and evaluating peak flags

Peak flags (`⚑ Label`) sit above notable concurrent-player spikes during a game's first 180 days on both the **Interactive** and **Data Story** charts, showing a short badge on the curve and a full explanation on hover and in the story **Highlights**. All flags live in `data/peak_annotations.csv`, and **any row where `isHumanVerified` is `False` or blank stays hidden on the UI** until reviewed.

### Creating peak flags

1. **Identify a post-launch spike (days 0–179):**
   - Pick the game in the **Interactive** tab (set *Values as* to `Players`) to find prominent spikes and their dates/counts, **or** open `https://steamdb.info/app/<appid>/charts/` and scroll to the **Markers** table at the bottom (`Date`, `Label`, `30-day peak`).
2. **Add the row(s) to `data/peak_annotations.csv`** (choose either workflow):
   - **Import from SteamDB's Markers table:** copy the marker rows from the bottom of the game's SteamDB charts page into `data/raw/steamdb/steamdb_markers_<appid>.txt` (`data/raw/` is git-ignored) and run:
     ```bash
     python build_peak_annotations.py
     ```
     This keeps only markers inside the game's first 180 days, skips `"Steam Release"`, preserves existing custom rows/notes, and sets `isHumanVerified=False` on newly added rows.
   - **Add a custom flag by hand:** add a row directly to `data/peak_annotations.csv` in any spreadsheet app or text editor using these columns:
     - `appid`: Steam AppID (must exist in `GAMES` in `build_launch_data.py`)
     - `date` (`2025-01-10` or `10 January 2025`) **or** `day` (`0`–`179`)
     - `snap_days` (optional, e.g. `3`): snaps an update's release date onto the highest-CCU day within `±snap_days` (for example, a Friday update whose player count peaks on Saturday)
     - `peak_30d` (optional): SteamDB's 30-day peak count, which snaps directly onto the matching peak day
     - `label`: compact badge title (1–3 words, e.g. `Season 1`, `Patch 1.2`, `Free Weekend`)
     - `isHumanVerified`: start as `False` (or blank) while drafting
3. **Research and write `reason` and `source`:**
   - Check the game's official Steam news feed (`https://store.steampowered.com/news/app/<appid>`), patch notes, Wikipedia, or gaming press around the spike date to confirm what triggered the surge.
   - Write a one-sentence `reason` pairing *what launched* with *how player counts moved*, **at most about 115 characters** so it fits in two lines of the hover box (`pytest` checks this). Wrap text containing commas in `"double quotes"`, and paste the reference URL in `source`.

### Evaluating and verifying peak flags

Before flipping `isHumanVerified` to `True` so a flag appears on the live app, a teammate should verify:

1. **Source accuracy:** Open the `source` link and confirm the season, patch, DLC, or event actually released on (or immediately before) the spike date.
2. **Curve alignment:** Set `isHumanVerified` to `True` locally, run `streamlit run app.py`, and inspect the game in both the **Interactive** tab (`% of peak` and `Players`, `One chart` and `Side by side`) and any **Data Story** pages that include it to confirm the flag pointer lands cleanly on the peak crest.
3. **Badge & writeup clarity:** Keep `label` brief (1–3 words) so badges don't crowd multi-game charts, and check that `reason` reads naturally in both the hover card and the story **Highlights** bullet.
4. **Automated checks:** Run `pytest` (`tests/test_story.py` validates every row's `appid`, date/day range, `source` URL format, and `isHumanVerified` column) before opening or merging your pull request.

## Repository layout

```
app.py                         the Streamlit app: tabs, and the dashboard (data prep, charts, page)
storyboard.py                  the Data Story tab: pages, charts and generated writeups
stories.py                     the stories and which games each one covers (edit this)
build_launch_data.py           SteamDB exports -> processed/launch_daily.parquet
build_game_info.py             Steam store details -> data/game_info.csv
build_peak_annotations.py      SteamDB marker tables -> data/peak_annotations.csv
processed/launch_daily.parquet player counts the app uses (first 180 days per game)
data/game_info.csv             genres, publishers, launch price, single/multiplayer (team-reviewed)
data/peak_annotations.csv      peak flags shown on Interactive and Data Story charts
data/story_events.csv          updates, DLC and mod releases marked in story 3 (team-reviewed)
tests/                         smoke tests (app loads) and unit tests (calculations)
.streamlit/config.toml         theme
```

`processed/steam_*.parquet` and `prepare_for_cloud.py` belong to the earlier monthly version of the app and are no longer used.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md): work on a branch, open a pull request, get one teammate's review, then merge. Every merge to `main` redeploys the live app.

## Team

Nate Aune, Cade Teets, Haoye Zhang, Prithvi Hegde, Meg Kaki.

## Data and credits

- Player counts: [SteamDB](https://steamdb.info), daily peak concurrent players, downloaded manually per game. Only the first 180 days after launch are kept here.
- Genres, publishers and developers: the Steam store. Launch prices and main play mode: checked by the team.
- Not affiliated with Valve or SteamDB. Game names are trademarks of their owners.
