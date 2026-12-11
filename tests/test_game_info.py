"""Checks on data/game_info.csv, the table the team edits by hand.

If a spreadsheet export changes a value into something the app can't read
(a price as "$59.99", a typo in main_mode, a missing game), this fails the
pull request's check before the change reaches the live app.
"""
from pathlib import Path

import pandas as pd
import pytest

import build_launch_data

ROOT = Path(__file__).resolve().parent.parent
INFO = ROOT / "data" / "game_info.csv"
LAUNCH = ROOT / "processed" / "launch_daily.parquet"


@pytest.fixture(scope="module")
def info():
    return pd.read_csv(INFO)


def test_every_game_in_the_app_has_one_row(info):
    games = set(pd.read_parquet(LAUNCH, columns=["appid"])["appid"])
    assert set(info["appid"]) == games, "game_info.csv and launch_daily.parquet list different games"
    assert not info["appid"].duplicated().any()


def test_main_mode_values(info):
    allowed = {"Single-player", "Multiplayer", "Both"}
    bad = info.loc[~info["main_mode"].isin(allowed), ["game", "main_mode"]]
    assert bad.empty, f"main_mode must be one of {sorted(allowed)}:\n{bad}"


def test_launch_prices_are_plain_numbers(info):
    price = pd.to_numeric(info["launch_price_usd"], errors="coerce")
    bad = info.loc[price.isna() | ~price.between(0, 100), ["game", "launch_price_usd"]]
    assert bad.empty, f"launch_price_usd must be a number from 0 to 100 (no $ sign):\n{bad}"


def test_release_dates_are_iso(info):
    parsed = pd.to_datetime(info["release_date"], format="%Y-%m-%d", errors="coerce")
    bad = info.loc[parsed.isna(), ["game", "release_date"]]
    assert bad.empty, f"release_date must look like 2022-02-24:\n{bad}"


def test_multiplayer_game_launch_windows(info):
    launches = pd.read_parquet(LAUNCH)
    assert list(launches.columns) == ["appid", "game", "day", "date", "players"]
    assert pd.api.types.is_string_dtype(launches["game"])
    assert launches.drop(columns="game").dtypes.astype(str).tolist() == [
        "int32", "int16", "datetime64[ns]", "float64"
    ]
    assert not launches.duplicated(["appid", "day"]).any()
    metadata = info.set_index("appid")
    expected = {
        570: ("Dota 2", "2013-07-09", 707938, 0, True, "Strategy"),
        433850: ("H1Z1 / Z1 Battle Royale", "2018-02-28", 42231, 19.99, True, "Action"),
        1063730: ("New World", "2021-09-28", 913634, 39.99, False, "RPG"),
    }
    for appid, (name, release, peak, price, free_now, genre) in expected.items():
        series = launches.loc[launches["appid"].eq(appid)]
        assert build_launch_data.GAMES[appid] == (name, release)
        assert series["game"].unique().tolist() == [name]
        assert series["day"].tolist() == list(range(build_launch_data.DAYS))
        assert series["date"].tolist() == list(pd.date_range(release, periods=build_launch_data.DAYS))
        assert series["players"].notna().all() and series["players"].ge(0).all()
        assert series["players"].max() == peak
        row = metadata.loc[appid]
        assert (row["game"], row["release_date"], row["launch_price_usd"], row["free_now"]) == (
            name, release, price, free_now
        )
        assert genre in row["genres"].split("|") and row["main_mode"] == "Multiplayer"


def test_selected_launch_build_keeps_other_games(monkeypatch, tmp_path):
    monkeypatch.setattr(build_launch_data, "RAW_DIR", tmp_path)
    dates = pd.date_range("2013-07-09", periods=build_launch_data.DAYS)
    pd.DataFrame({"DateTime": dates, "Players": 25}).to_csv(tmp_path / "steamdb_chart_570.csv", index=False)
    (tmp_path / "steamdb_chart_1245620.csv").write_text("unrelated,export\n", encoding="utf-8")
    new_data = build_launch_data.build([570])
    assert new_data["appid"].unique().tolist() == [570]
    launches = pd.read_parquet(LAUNCH)
    result = build_launch_data.update_selected(launches, new_data)
    pd.testing.assert_frame_equal(
        result.loc[result["appid"].ne(570)].reset_index(drop=True),
        launches.loc[launches["appid"].ne(570)].reset_index(drop=True),
    )
    assert result.loc[result["appid"].eq(570), "players"].eq(25).all()
