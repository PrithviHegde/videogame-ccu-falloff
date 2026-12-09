"""The stories on the Data Story tab: which games each one covers.

To change a story's games, edit its `games` below ({AppID: name}). The name is
used while a game's player data is missing, so the tab can say what it is
waiting for; once a game is in processed/launch_daily.parquet (see "Adding a
game" in the README), it appears automatically. Order here = order on the charts.

Story kinds:
  RANKING  compares a handful of games: launch size, falloff, where they settle
  EVENTS   marks updates, DLC and mod releases (data/story_events.csv) on each
           game's curve and compares the 7 days before and after
  MONTHLY  explores long-term multiplayer activity using monthly SteamCharts data
  SOON     a placeholder page, until the story has a definition
"""
from __future__ import annotations

from dataclasses import dataclass, field

RANKING, EVENTS, MONTHLY, SOON = "ranking", "events", "monthly", "soon"
EVENT_TYPES = ["Update", "DLC", "Mods", "Season", "Event"]   # allowed in story_events.csv


@dataclass(frozen=True)
class Story:
    id: str
    label: str                  # the story's button
    title: str
    intro: str
    kind: str
    games: dict[int, str] = field(default_factory=dict)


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
        id="updates",
        label="Story 3 · Peaks + Falloffs",
        title="Mods, updates and the player curve",
        intro="Do updates, DLC and mod support bring players back? For each game, the events "
              "from data/story_events.csv are marked on its first 180 days, with the "
              "average players in the 7 days before and after.",
        kind=EVENTS,
        games={
            72850: "The Elder Scrolls V: Skyrim",
            377160: "Fallout 4",
            1716740: "Starfield",
            1091500: "Cyberpunk 2077",
            1245620: "Elden Ring",
            1151340: "Fallout 76",
        },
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
