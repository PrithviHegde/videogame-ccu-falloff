"""Shared test setup.

app.py is a single Streamlit script, so importing it runs the whole page once
(Streamlit calls this "bare mode"; it logs warnings but works). That takes a
few seconds, so we do it once per test session and share the module.
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="session")
def app():
    import app as app_module

    return app_module


def send_chart_event(at, event: str, value, *, chart_index: int = 0) -> None:
    """Send an event from the line chart (the comparison component in
    comparison_chart.py), as the browser would: "interval" (a drag), "reset"
    (a double-click) or "focus" (a click on a line or the background).

    AppTest can't click custom components, so this uses its private internals;
    if a Streamlit upgrade breaks it, this is the one place to fix.
    """
    import json

    chart = at.get("bidi_component")[chart_index].proto
    widgets = at._tree.get_widget_states()
    widgets.widgets.add(id=f"$$STREAMLIT_INTERNAL_KEY_{chart.id}__events",
                        json_trigger_value=json.dumps([{"event": event, "value": value}]))
    at._run(widgets)


def switch_primary_tab(at, label: str) -> None:
    """Send a native tab event so Streamlit runs its on-change callback."""
    tab_id = at.get("tab_container")[0].proto.tab_container.id
    widgets = at._tree.get_widget_states()
    widgets.widgets.add(id=tab_id, string_value=label)
    at._run(widgets)
