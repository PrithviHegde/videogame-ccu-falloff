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

Any story can optionally set `conclusion="..."` (and `conclusion_title="..."`,
defaulting to "Conclusion") to append a closing takeaway section at the bottom.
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
    conclusion: str = ""                 # optional closing section at the bottom of the article
    conclusion_title: str = "Conclusion"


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
        id="multiplayer_longevity",
        label="Story 2 · Multiplayer Longevity",
        title="Beyond the Peak",
        intro="The Long-Term Journey of Multiplayer Games",
        kind=MONTHLY,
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
        conclusion=(
            "“Friendslop” titles are built around cooperation among friends, punctuated by "
            "moments of horror or hilarity. With little marketing-driven hype, their peaks come "
            "from virality: word of mouth and coverage by major content creators. That’s why all "
            "five of these games, **MECCHA CHAMELEON**, **R.E.P.O.**, **Lethal Company**, **PEAK** "
            "and **Phasmophobia**, didn’t hit their busiest day until after launch week. "
            "**Lethal Company** peaked at 240,817 players on day 41, over 50× its first week. "
            "**R.E.P.O.** reached 271,571 on day 25, weeks after launch, once streamers picked it "
            "up. **PEAK** peaked at 170,759 on day 62, after its Mesa update.\n\n"
            "The scale varies widely: **MECCHA CHAMELEON** topped the group at 340,534 on day 11, "
            "3.0× **Phasmophobia**’s 113k, the smallest peak. The same virality that makes these "
            "games spike also makes them fade quickly. Months later, **Lethal Company**’s v50 "
            "update brought only 53,155 players (22% of its peak), and **R.E.P.O.**’s Museum "
            "update drew 69,974 (26%)."
        ),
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
            1599340: "Lost Ark",
            2074920: "The First Descendant",
            2139460: "Once Human",
            2429640: "Throne and Liberty",
        },
        conclusion=(
            "Removing the upfront price tag invites huge launch-week curiosity: **Lost Ark** "
            "cleared 1.3 million concurrent players and newer releases like **Throne and Liberty**, "
            "**The First Descendant**, and **Once Human** each drew over 230,000, but zero "
            "financial commitment also makes walking away effortless. With no purchase cost "
            "anchoring players in, four of these five free-to-play launches shed 66% to 80% of "
            "their peak crowd within two to three months as casual samplers moved on.\n\n"
            "What separates lasting free-to-play titles from brief launch spikes is live-service "
            "momentum after week one. Unlike the other four launches, **Marvel Rivals** used major "
            "season drops to surge past its initial release high before settling near 147,000 "
            "daily peak players. Free entry opens the door to massive crowds, but regular content "
            "updates decide how many stay."

        ),
    ),
]
