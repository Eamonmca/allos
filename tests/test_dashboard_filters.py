"""The sidebar keeps explicit group selections independent of additional filters."""

import pandas as pd
import pytest

pytest.importorskip("streamlit", minversion="1.56")
AppTest = pytest.importorskip("streamlit.testing.v1").AppTest


def _sidebar(config):
    import pandas as pd
    import streamlit as st

    from allos.dashboard._workspace import cohort

    obs = pd.DataFrame(
        {"site": ["north", "south", "south"], "cell_type": ["A", "B", None], "donor": [1, 2, 3]}
    )
    state = {"unit": "Cells"}
    mask = cohort("demo", obs, config, state, "cell_type", "donor")
    st.session_state["result"] = (state, obs.index[mask].tolist())


def _start(**profile):
    app = AppTest.from_function(_sidebar, args=(profile,), default_timeout=20).run()
    assert not app.exception
    return app


def test_filters_do_not_reset_visible_groups(monkeypatch):
    from allos.dashboard import _workspace

    calls = []
    monkeypatch.setattr(_workspace, "_group_dialog", lambda *args: calls.append(args))
    app = _start()
    app.session_state["groups_demo_cell_type"] = ["A"]
    app.multiselect(key="filters_demo").select("site").run()
    app.multiselect(key="cohort_demo_site").select("south").run()
    state, rows = app.session_state["result"]
    assert state["groups"] == ["A"] and rows == []
    assert "0 of 3 cells" in [c.value for c in app.caption]
    app.button(key="pick_demo").click().run()
    field, choices, selected, *_ = calls[-1]
    assert field == "groups_demo_cell_type" and selected == ["A"]
    assert [(r["label"], r["n"]) for r in choices] == [("A", 0), ("B", 1)]
    app.multiselect(key="cohort_demo_site").set_value(["north"]).run()
    assert app.session_state["result"][1] == [0]


@pytest.mark.parametrize("groups", [["A"], ["unavailable"]])
def test_clear_saved_filters(groups):
    app = _start(groups=groups, filters={"site": ["north"]})
    assert app.session_state["result"][1] == ([0] if groups == ["A"] else [])
    app.button(key="clear_filters_demo").click().run()
    state, rows = app.session_state["result"]
    assert rows == [0, 1] and state["groups"] == [] and state["filters"] == {}
    app.multiselect(key="filters_demo").select("site").run()
    assert app.multiselect(key="cohort_demo_site").value == []


def test_missing_profile_fields():
    app = _start(groupby="gone", replicate="gone", filters={"missing": ["A"]})
    state, rows = app.session_state["result"]
    assert state["groupby"] == "cell_type" and state["replicate"] is None
    assert rows == [] and len(app.warning) == 3
    app.button(key="clear_filters_demo").click().run()
    assert app.session_state["result"][1] == [0, 1]


def test_group_counts_and_annotations():
    from allos.dashboard._group_picker import _group_rows

    obs = pd.DataFrame(
        {
            "type": ["Astrocyte", "Progenitor", "Astrocyte", "Progenitor", "Neuron", "Astrocyte"],
            "class": ["Glia", "Glia", "Glia", "Neural", "Neural", "Glia"],
            "mouse": [1, 1, 1, 2, 2, 2],
        },
        index=list("abcdef"),
    )
    labels = ["Neuron", "Progenitor", "Astrocyte"]
    mask = obs.index.isin(list("abcf"))
    rows = _group_rows(
        obs, mask, "type", labels, "mouse", parent="class", colors={"Astrocyte": "#778899"}
    )
    # Progenitors have conflicting parents, even if only one remains in this cohort.
    assert [(r["label"], r["n"], r["rep"], r["parent"], r["color"]) for r in rows] == [
        ("Neuron", 0, 0, "Neural", ""),
        ("Progenitor", 1, 1, "", ""),
        ("Astrocyte", 3, 2, "Glia", "#778899"),
    ]


def test_picker_validates_indices_and_preserves_group_order():
    from allos.dashboard._group_picker import _selection

    rows = [{"label": label, "n": count} for label, count in [("B", 0), ("C", 4), ("A", 1)]]
    assert _selection(rows, [2, 1, 2]) == ["C", "A"]
    assert _selection(rows, [2, 0, 1]) == []  # Empty profile selection means all groups.
    with pytest.raises(ValueError, match="No matching observations"):
        _selection(rows, [0])
    for invalid in ([], [-1], [3], [True], [1.0], ["1"], None):
        with pytest.raises(ValueError, match="Select one or more groups"):
            _selection(rows, invalid)


def test_all_groups_off_stays_empty_in_dialog(monkeypatch):
    from allos.dashboard import _workspace
    from allos.dashboard._group_picker import _selected_indices

    calls = []
    monkeypatch.setattr(_workspace, "_group_dialog", lambda *args: calls.append(args))
    app = _start()
    app.session_state["groups_demo_cell_type"] = None
    app.button(key="pick_demo").click().run()
    _, rows, selected, *_ = calls[-1]
    assert app.session_state["result"][1] == []
    assert _selected_indices(rows, selected) == []
    assert _selected_indices(rows, ["B"]) == [1]
    assert _selected_indices(rows, []) == [0, 1]
    app.button(key="clear_filters_demo").click().run()
    assert app.session_state["result"][1] == [0, 1]
