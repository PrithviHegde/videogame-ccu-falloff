"""The stories on the Data Story tab: which games each one covers.

To change a story's games, edit its `games` below ({AppID: name}). The name is
used while a game's player data is missing, so the tab can say what it is
waiting for; once a game is in processed/launch_daily.parquet (see "Adding a
game" in the README), it appears automatically. Order here = order on the charts.

Story kinds:
  RANKING  compares a handful of games over their first 180 days: launch size,
           falloff, where they settle
  HISTORY  one deep dive per game over its whole history (processed/history.parquet),
           with the events from data/story_events.csv marked on its curve
  MONTHLY  explores long-term multiplayer activity using monthly SteamCharts data
  SOON     a placeholder page, until the story has a definition
"""
from __future__ import annotations

from dataclasses import dataclass, field

RANKING, HISTORY, MONTHLY, SOON = "ranking", "history", "monthly", "soon"
# Allowed in story_events.csv. Minor patches and hotfixes are left out on purpose.
EVENT_TYPES = ["Update", "DLC", "Edition", "Mods", "Sale", "Media", "Event"]


@dataclass(frozen=True)
class Story:
    id: str
    label: str                  # the story's button
    title: str
    intro: str
    kind: str
    games: dict[int, str] = field(default_factory=dict)
    log_games: frozenset = frozenset()   # HISTORY: games whose chart opens on a log scale


STORIES = [
    Story(
        id="singleplayer",
        label="Story 1 · Singleplayer Top 5",
        title="Singleplayer Top 5",
        intro="Five single-player games with huge launches on Steam. How big were they at "
              "their busiest, how fast did players leave, and where did each one settle?",
        kind=RANKING,
        games={
            2358720: "Black Myth: Wukong",
            1091500: "Cyberpunk 2077",
            1245620: "Elden Ring",
            990080: "Hogwarts Legacy",
            1086940: "Baldur's Gate 3",
        },
    ),
    Story(
        id="multiplayer",
        label="Story 2 · Multiplayer Top 5",
        title="Multiplayer Top 5",
        intro="Five live-supported multiplayer games. Players of these games keep coming "
              "back for new seasons and updates, so how do their first six months compare?",
        kind=RANKING,
        games={
            578080: "PUBG: Battlegrounds",
            730: "Counter-Strike 2",
            2807960: "Battlefield 6",
            2767030: "Marvel Rivals",
            1172470: "Apex Legends",
        },
    ),
    Story(
        id="peaks",
        label="Story 3 · Peaks + Falloffs",
        title="Peaks and falloffs: five long stories",
        intro="Some games peak late, fall hard, or come back years after launch. Five games "
              "whose player counts tell a story: Skyrim, Fallout 76, No Man's Sky, Five Nights "
              "at Freddy's and Red Dead Online. ⚑ Flags mark the events behind the "
              "bumps and drops.",
        kind=HISTORY,
        games={
            72850: "The Elder Scrolls V: Skyrim",
            1151340: "Fallout 76",
            275850: "No Man's Sky",
            319510: "Five Nights at Freddy's",
            1404210: "Red Dead Online",
        },
        log_games=frozenset({275850}),   # No Man's Sky falls from 212k to ~1k: only a log scale shows its steps
    ),
    Story(
        id="friendslop",
        label="Story 4 · Friendslop",
        title="Friendslop: five co-op breakouts",
        intro="R.E.P.O., Lethal Company, Meccha Chameleon, Phasmophobia and Peak bring "
              "friends together for chaotic co-op runs. Compare their first 180 days on "
              "Steam: which drew the biggest crowd, which fell off fastest, and where "
              "did each game's player curve settle?",
        kind=RANKING,
        games={
            3241660: "R.E.P.O.",
            1966720: "Lethal Company",
            4704690: "Meccha Chameleon",
            739630: "Phasmophobia",
            3527290: "Peak",
        },
    ),
    Story(
        id="free",
        label="Story 5 · Free Games Falloff",
        title="Free Games and their CCU Falloff",
        intro="Free games are more accessible to try due to their pricepoint. "
              "Players can try without buying which makes them more enticing to try without "
              "buyers remorse.",
        kind=RANKING,
        games={
            2767030: "Marvel Rivals",
            1172470: "Apex Legends",
            1599340: "Lost Ark",
            2074920: "The First Descendant",
            2139460: "Once Human",
            2429640: "Throne and Liberty",
        },
    ),
    Story(
        id="multiplayer_longevity",
        label="Story 6 · Multiplayer Longevity",
        title="What Makes Multiplayer Games Last?",
        intro="Beyond the initial hype: five games, different paths to longevity.",
        kind=MONTHLY,
    ),
]
