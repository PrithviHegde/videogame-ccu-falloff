"""The writeup for each deep dive in Story 3 (Peaks + Falloffs).

A writeup has three parts, so a reader can skim it:
  - In short: one sentence with the game's story.
  - Key moments: one line per flag on the chart, built by `moment` from
    data/story_events.csv (its caption and reason) and the player data.
  - The trend: a few short points, each with its numbers.

Each writer here takes a Run (one game's peak players per month) and returns a
Writeup with the first and last parts. Every player count comes from the data, so
the text stays right when the data is refreshed. Only the explanations are written
by hand; a few facts that are not in the data come from articles, listed in
SOURCES and shown under the text. A point whose numbers can't be found (say, a
month missing from the data) is left out instead of guessed.

To add a game, write a function like the ones below and register it in WRITERS.
A game without one gets a short generic writeup.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import pandas as pd


class Run:
    """One game's highest concurrent players in each month."""

    def __init__(self, history: pd.DataFrame):
        s = history.set_index("date")["players"].sort_index()
        self.monthly = s.groupby(s.index.to_period("M").to_timestamp()).max()

    def get(self, month: str) -> float | None:
        s = self.monthly.loc[month:month]
        return float(s.iloc[0]) if len(s) else None

    def top(self, start: str | None = None, end: str | None = None):
        s = self.monthly.loc[start:end]
        return (float(s.max()), s.idxmax()) if len(s) else None

    def low(self, start: str | None = None, end: str | None = None):
        s = self.monthly.loc[start:end]
        return (float(s.min()), s.idxmin()) if len(s) else None

    def latest(self) -> tuple[float, pd.Timestamp]:
        return float(self.monthly.iloc[-1]), self.monthly.index[-1]

    def first_month(self) -> pd.Timestamp:
        return self.monthly.index[0]


def n(x: float) -> str:
    return f"{x:,.0f}"


def bold(x: float) -> str:
    return f"**{n(x)}**"


def month(ts: pd.Timestamp) -> str:
    return f"{ts:%B %Y}"


def pct(part: float, whole: float) -> float:
    return 100 * part / whole


def times(a: float, b: float) -> str:
    """'6×' for 5.97, '1.6×' for 1.6."""
    x = a / b
    return f"{x:.0f}×" if x >= 9.5 else f"{x:.1f}×"


def join(parts: list[str]) -> str:
    """Sentences that exist, joined into one point."""
    return " ".join(p.strip() for p in parts if p and p.strip())


def list_of(items: list[str]) -> str:
    """['a', 'b', 'c'] -> 'a, b and c'."""
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + f" and {items[-1]}"


LATE_IN_MONTH = 20        # an event from this day on is measured into the next month


@dataclass
class Writeup:
    summary: str                                     # "In short": one sentence
    trend: list[str] = field(default_factory=list)   # short points under `trend_label`
    trend_label: str = "The trend"

    def __post_init__(self):
        self.trend = [t for t in self.trend if t and t.strip()]


def event_month(r: Run, when: pd.Timestamp) -> tuple[pd.Timestamp, float] | None:
    """The month whose peak an event is measured by, and that peak: the event's own
    month, or the next one if it is higher and the event fell in the last third of
    the month (an event late in a month mostly shows up in the next)."""
    when = pd.Timestamp(when)
    m0 = when.to_period("M").to_timestamp()
    window = r.monthly.loc[m0:m0 + pd.DateOffset(months=1 if when.day >= LATE_IN_MONTH else 0)]
    return (window.idxmax(), float(window.max())) if len(window) else None


def moment(r: Run, e: Any) -> str:
    """One key-moment line for an event flag, in the same form as the peak flags
    in Stories 1 and 2: '**⚑ Label** (date · numbers): reason [source]'. The
    numbers are the peak of `event_month`, against the month before the event."""
    when = pd.Timestamp(e.date)
    m0 = when.to_period("M").to_timestamp()
    numbers = ""
    measured = event_month(r, when)
    if measured:
        peak_month, peak = measured
        numbers = f" · {peak_month:%b} peak {bold(peak)}"
        before = r.get(f"{m0 - pd.DateOffset(months=1):%Y-%m}")
        if before:
            ratio = peak / before
            change = (times(peak, before) if ratio >= 2 else f"{100 * (ratio - 1):+.0f}%".replace("-", "−"))
            numbers += f", {change} vs. {m0 - pd.DateOffset(months=1):%b}"
    reason = str(e.reason).strip() if isinstance(e.reason, str) else ""
    link = f" [source]({e.source})" if str(e.source).startswith("http") else ""
    return f"**⚑ {e.caption}** ({when:%b} {when.day}, {when.year}{numbers})" + (f": {reason}" if reason else ".") + link


# ------------------------------- Skyrim -------------------------------

def skyrim(r: Run) -> Writeup:
    summary = ("Skyrim never had a simple launch-and-fade: expansions and new editions kept "
               "bringing players back for a decade.")
    early, early_low = r.top("2012-07", "2016-09"), r.low("2012-07", "2016-09")
    steady = ""
    if early and early_low:
        steady = (f"**A long plateau.** From mid-2012 to autumn 2016 the monthly peak stayed between "
                  f"{bold(early_low[0])} and {bold(early[0])} players, with the record in {month(early[1])}"
                  + (", when it was free to play for a weekend and $5 to buy." if early[1] == pd.Timestamp("2015-04-01")
                     else "."))
    if r.first_month() > pd.Timestamp("2011-12-01"):
        steady += (f" The chart starts in {month(r.first_month())}, so it misses launch: the all-time "
                   "peak was 287,411 on 13 November 2011.")
    nov16, latest = r.get("2016-11"), r.latest()
    handoff = ""
    if nov16:
        handoff = (f"**A hand-off, not a collapse.** After the Special Edition this page slid from "
                   f"{bold(nov16)} (November 2016) to {bold(latest[0])} ({month(latest[1])}). Players "
                   "moved to the Special Edition's own page, which still averaged about 27,000 players "
                   "in November 2026.")
    mods = ("**Mods keep it alive, editions make it jump.** Skyrim accounts for about 5.7 billion of "
            "Nexus Mods' 10 billion downloads, but the clear jumps on the chart line up with "
            "expansions, editions, sales and free weekends, not with any single mod.")
    summary = join([
        summary,
        "This chart follows the original 2011 release, which stayed busy for years until the "
        "Special Edition came out in 2016.",
        "After that, players moved to the new version, so the slow slide since is a hand-off, "
        "not a loss of interest.",
    ])
    return Writeup(summary, [steady, handoff, mods])


# ----------------------------- Fallout 76 -----------------------------

def fallout_76(r: Run) -> Writeup:
    summary = ("Fallout 76's spikes came from free access and the TV show, not from new content.")
    may20, jun20 = r.get("2020-05"), r.get("2020-06")
    free = ""
    if may20 and jun20:
        novs = [(y, r.get(f"{y}-11")) for y in (2021, 2022, 2023)]
        novs = [(y, v) for y, v in novs if v]
        free = (f"**Every free week: a bump, then back to normal.** The first free weekend's "
                f"{bold(may20)} was down to {bold(jun20)} a month later.")
        if novs:
            free += (" The October free weeks gave smaller bumps, and each fell back the next "
                     "month, to " + list_of([f"{bold(v)} in November {y}" for y, v in novs]) + ".")
    exp = [r.get("2020-11"), r.get("2021-04"), r.get("2022-09")]
    mid = r.monthly.loc["2021-01":"2022-12"]
    content = ""
    if all(exp) and len(mid):
        content = (f"**Updates barely move the line.** Steel Dawn, Locked & Loaded (Daily Ops) and The "
                   f"Pitt peaked at {list_of([bold(v) for v in exp])}, against a typical "
                   f"{n(mid.median())} in 2021–2022, so they aren't flagged on the chart. Group modes "
                   "shape how people play, but we found no source tying them to player counts.")
    apr, aug = r.get("2024-04"), r.get("2024-08")
    before = r.top("2021-01", "2024-03")
    show = ""
    if apr and aug:
        show = (f"**The TV show's lift faded too.** April 2024's {bold(apr)} was down to {bold(aug)} by "
                "August" + (", still above any month from 2021 to early 2024."
                            if before and aug > before[0] else "."))
    best = r.top()
    summary = join([
        summary,
        "Every free week brought a short bump, and the TV show"
        + (f" drew its busiest month on Steam, {bold(best[0])} in {month(best[1])}."
           if best and best[1] == pd.Timestamp("2024-04-01") else " brought its biggest jump."),
        "Between those moments the count held steady, and new expansions barely moved it.",
    ])
    return Writeup(summary, [free, content, show])


# ----------------------------- No Man's Sky -----------------------------

def no_mans_sky(r: Run) -> Writeup:
    summary = ("No Man's Sky collapsed right after launch, then climbed back one big update at a time.")
    launch, sep = r.get("2016-08"), r.get("2016-09")
    floor = r.low("2016-11", "2018-06")
    fall = ""
    if launch and sep:
        fall = (f"**The sharpest falloff in this story.** From **{n(launch)}** in August 2016 to "
                f"{bold(sep)} in September, down {100 - pct(sep, launch):.0f}%"
                + (f", and as low as {bold(floor[0])} in {month(floor[1])}." if floor else "."))
    later = r.top("2016-09")
    climb = ""
    if later and launch:
        climb = (f"**Each update spikes, then settles higher.** The busiest month since launch was "
                 f"{month(later[1])}, at {bold(later[0])} ({pct(later[0], launch):.0f}% of launch).")
    newest = r.latest()
    reviews = ""
    if launch:
        reviews = (f"**Reviews followed the updates**, from Mostly Negative in late 2016 to Very Positive "
                   f"by November 2024. The latest month's peak is {bold(newest[0])}, "
                   f"{pct(newest[0], launch):.0f}% of launch.")
    nxt, voy = r.get("2018-07"), r.top("2025-08", "2025-09")
    summary = join([
        summary,
        f"It lost {100 - pct(sep, launch):.0f}% of its players within a month, as people found "
        "features shown before release were missing." if launch and sep else "",
        "Hello Games kept shipping free updates for years"
        + (f", and the biggest, NEXT in 2018 and Voyagers in 2025, brought back "
           f"{pct(nxt, launch):.0f}% and {pct(voy[0], launch):.0f}% of the launch crowd."
           if launch and nxt and voy else "."),
    ])
    return Writeup(summary, [fall, climb, reviews])


# ------------------------------- FNAF -------------------------------

def fnaf(r: Run) -> Writeup:
    summary = ("Five Nights at Freddy's took off on YouTube; years later, new games and the movies "
               "brought players back.")
    pairs = [(y, r.get(f"{y}-10"), r.get(f"{y}-09")) for y in range(2014, 2027)]
    pairs = [p for p in pairs if p[1] and p[2]]
    ups = sum(1 for _, o, s in pairs if o > s)
    quiet = r.low("2015-01", "2022-12")
    decline = ""
    if pairs and quiet:
        decline = (f"**A long decline with a Halloween bump.** It fell as low as {bold(quiet[0])} "
                   f"({month(quiet[1])}), and October beat September in {ups} of {len(pairs)} years.")
    record = r.top()
    movie = ""
    if record:
        movie = (f"**The movie set the record.** The busiest month ever was {month(record[1])}, at "
                 f"{bold(record[0])}. The timing is strong evidence, but no source measures the film's "
                 "effect on Steam.")
    summary = join([
        summary,
        "After the 2014 boom the original faded to a few hundred players or fewer, with a small "
        "bump every Halloween.",
        "Then a new game in 2021 and the films in 2023 and 2025 sent people back to where it "
        "started" + (", and the first movie set its all-time record."
                     if record and record[1] == pd.Timestamp("2023-11-01") else "."),
    ])
    return Writeup(summary, [decline, movie])


# --------------------------- Red Dead Online ---------------------------

def red_dead_online(r: Run) -> Writeup:
    dec20, apr = r.get("2020-12"), r.get("2021-04")
    jun21, jul22 = r.get("2021-06"), r.get("2022-07")
    rebound = r.top("2021-07", "2021-12")
    latest, low = r.latest(), r.low()
    is_low = bool(low and low[1] == latest[1])
    summary = join([
        "Red Dead Online lost most of its players early, and Rockstar's shift to the next Grand "
        "Theft Auto made that falloff stick.",
        "Blood Money in July 2021 was its last major update; a year later Rockstar stopped major "
        "updates and shifted its resources to GTA.",
        "With no new content and only small seasonal events since, nothing has brought players back"
        + (": the latest month is the lowest on record." if is_low else "."),
    ])
    early = ""
    if dec20 and apr:
        early = (f"**A fast early falloff.** The standalone launch at $4.99 peaked at **{n(dec20)}** "
                 f"in December 2020, and by April 2021 it was down to {bold(apr)} "
                 f"({100 - pct(apr, dec20):.0f}% lower). Many games lose players this fast; what "
                 "matters is what came next.")
    pivot = ""
    if jun21 and rebound and jul22:
        pivot = (f"**The last update, then the pivot to GTA.** Blood Money lifted the peak from "
                 f"{bold(jun21)} in June 2021 to as high as {bold(rebound[0])} that autumn, its last "
                 f"real rebound. By July 2022, when Rockstar said it would focus on the next Grand "
                 f"Theft Auto, the peak was {bold(jul22)}.")
    after = r.top("2022-08", "2023-12"), r.low("2022-08", "2023-12")
    stuck = ""
    if dec20 and all(after):
        stuck = (f"**No new content, no comeback.** After that, monthly peaks drifted between "
                 f"{bold(after[1][0])} and {bold(after[0][0])} through 2023, and the latest, "
                 f"{bold(latest[0])} in {month(latest[1])}, is {pct(latest[0], dec20):.0f}% of launch. "
                 "This page only counts the standalone app: Red Dead Redemption 2, which includes "
                 "Online, hit a record 105,033 players in November 2026.")
    return Writeup(summary, [early, pivot, stuck])


def generic(name: str):
    def write(r: Run) -> Writeup:
        top, latest = r.top(), r.latest()
        return Writeup(
            f"{name}'s busiest month was {month(top[1])}, with a peak of {bold(top[0])} players at once.",
            [f"The latest month's peak, {bold(latest[0])} in {month(latest[1])}, is "
             f"{pct(latest[0], top[0]):.0f}% of that."])
    return write


WRITERS: dict[int, Callable[[Run], Writeup]] = {
    72850: skyrim,
    1151340: fallout_76,
    275850: no_mans_sky,
    319510: fnaf,
    1404210: red_dead_online,
}

# Articles behind facts that are in the text but not in the player data.
SOURCES: dict[int, list[tuple[str, str]]] = {
    72850: [
        ("Launch peak (SteamDB)", "https://steamdb.info/app/72850/charts/"),
        ("Special Edition players (SteamCharts)", "https://steamcharts.com/app/489830"),
        ("Nexus Mods downloads (Destructoid)",
         "https://www.destructoid.com/nexus-mods-10-billion-downloads-almost-are-skyrim-mods/"),
    ],
    1151340: [
        ("Free week and 80% off (Bethesda)",
         "https://fallout.bethesda.net/en-US/news/fallout-76-free-play-week-starts-today"),
        ("Online-only game (Wikipedia)", "https://en.wikipedia.org/wiki/Fallout_76"),
    ],
    275850: [
        ("What was missing at launch (Polygon)",
         "http://www.polygon.com/2016/8/9/12417202/no-mans-sky-no-multiplayer-twitch-stream"),
        ("Highest since launch (GameSpot)",
         "https://www.gamespot.com/articles/no-mans-sky-sees-its-highest-steam-player-count-since-launch-following-latest-update/1100-6534402/"),
    ],
    319510: [
        ("Markiplier's video (Syfy)",
         "https://www.syfy.com/syfy-wire/markiplier-link-to-five-nights-at-freddys-explained"),
        ("Movie opening weekend (Variety)",
         "https://variety.com/2023/film/news/box-office-five-nights-at-freddys-opening-weekend-shatters-expectations-1235772316/"),
    ],
    1404210: [
        ("What Rockstar said (Game Developer)",
         "https://www.gamedeveloper.com/business/rockstar-halting-major-red-dead-online-updates-to-focus-on-the-next-grand-theft-auto"),
        ("Red Dead Redemption 2 record (SteamDB blog)",
         "https://steamdb.com/steam/red-dead-redemption-2-100000-steam-players"),
        ("Red Dead Redemption 2 record (TechSpot)",
         "https://www.techspot.com/news/114756-red-dead-redemption-2-reaches-all-time-peak.html"),
    ],
}


def write(appid: int, name: str, run: Run) -> Writeup:
    """The writeup for one game's section (without its key moments)."""
    return WRITERS.get(appid, generic(name))(run)


TITLES = {
    72850: "Skyrim: a long tail built on editions and mods",
    1151340: "Fallout 76: free weekends and a TV show",
    275850: "No Man's Sky: a collapse, then the features arrive",
    319510: "Five Nights at Freddy's: YouTube first, then the movie",
    1404210: "Red Dead Online: Rockstar moves on to GTA, and the falloff sticks",
}


def compare(runs: dict[str, Run]) -> Writeup:
    """The writeup for the section that sets every game against its own best month."""
    rows = []
    for name, r in runs.items():
        peak, when = r.top()
        latest, _ = r.latest()
        years = (when.year - r.first_month().year) + (when.month - r.first_month().month) / 12
        rows.append((name, pct(latest, peak), years, when))
    by_hold = sorted(rows, key=lambda x: -x[1])
    best, worst = by_hold[0], by_hold[-1]
    summary = (f"Against each game's own best month, **{best[0]}** has held up the most "
               f"({best[1]:.0f}% today) and **{worst[0]}** the least ({worst[1]:.0f}%).")
    trend = [f"**{name}**: {held:.0f}% of its best month ({when:%B %Y}"
             + (", in its first year on the chart)" if years < 1 else f", {years:.0f} years in)")
             for name, held, years, when in by_hold]
    early = [r[0] for r in rows if r[2] < 1]
    late = [r[0] for r in rows if r[2] >= 1]
    if early and late:
        summary = join([
            summary,
            f"{list_of(early)} {'was' if len(early) == 1 else 'were'} never busier than in "
            "the first months of the chart.",
            f"{list_of(late)} set their records years later, often for reasons outside the game, "
            "like a TV series or a film.",
        ])
    return Writeup(summary, trend, "Where each game stands today")
