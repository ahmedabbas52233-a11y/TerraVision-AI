"""
tests/test_agent.py
Offline tests for the agent layer: argument validation, tool dispatch and the
conversation loop, using a fake LLM client (no Groq key or network needed).
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

pytest.importorskip("groq")

from agent import loop  # noqa: E402


class TestValidation:
    def test_valid_args(self):
        assert (
            loop._validate_predict_args({"lat": 31.5, "lon": 74.3, "crop": "Wheat"})
            is None
        )

    @pytest.mark.parametrize(
        "args",
        [
            {"lat": 95, "lon": 0, "crop": "Wheat"},
            {"lat": 0, "lon": 200, "crop": "Wheat"},
            {"lat": 0, "lon": 0, "crop": "Cotton"},
            {"lat": 0, "crop": "Wheat"},
        ],
    )
    def test_invalid_args_rejected(self, args):
        assert loop._validate_predict_args(args)

    @pytest.mark.parametrize("month", [0, 13, 4.5, "April"])
    def test_invalid_harvest_month_rejected(self, month):
        args = {"lat": 31.5, "lon": 74.3, "crop": "Wheat", "harvest_month": month}
        assert "harvest_month" in loop._validate_predict_args(args)

    def test_valid_harvest_month_accepted(self):
        args = {"lat": 31.5, "lon": 74.3, "crop": "Wheat", "harvest_month": 4}
        assert loop._validate_predict_args(args) is None

    def test_non_numeric_coordinates_do_not_crash(self):
        err = loop._validate_predict_args({"lat": "north", "lon": "74", "crop": "Wheat"})
        assert "must be numbers" in err

    def test_empty_place_rejected(self):
        assert loop._validate_geocode_args({"place_name": "  "})

    def test_definitional_question_detected(self):
        assert not loop._looks_like_yield_question("What is NDVI?")
        assert loop._looks_like_yield_question("Wheat yield near Multan")


def test_import_needs_no_groq_key(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setattr(loop, "_client", None)
    with pytest.raises(RuntimeError, match="GROQ_API_KEY"):
        loop._get_client()


# ── Conversation loop with a scripted fake client ────────────────────────────
def _tool_call(name: str, args: dict, call_id: str = "c1"):
    fn = SimpleNamespace(name=name, arguments=json.dumps(args))
    tc = SimpleNamespace(id=call_id, function=fn)
    tc.model_dump = lambda: {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(args)},
    }
    return tc


def _reply(content=None, tool_calls=None):
    msg = SimpleNamespace(content=content, tool_calls=tool_calls)
    return SimpleNamespace(choices=[SimpleNamespace(message=msg)])


class _FakeClient:
    def __init__(self, replies):
        self._replies = list(replies)
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **_kwargs):
        return self._replies.pop(0)


@pytest.fixture
def fake_tools(monkeypatch):
    calls: list[tuple[str, dict]] = []

    def geocode(place_name):
        calls.append(("geocode_location", {"place_name": place_name}))
        return {"lat": 30.2, "lon": 71.5, "display_name": place_name}

    def predict(lat, lon, crop, include_report=False):
        calls.append(("predict_crop_yield", {"lat": lat, "lon": lon, "crop": crop}))
        return {"yield_adj_t_ha": 3.1, "model_mode": "trained"}

    monkeypatch.setitem(loop.TOOL_FUNCTIONS, "geocode_location", geocode)
    monkeypatch.setitem(loop.TOOL_FUNCTIONS, "predict_crop_yield", predict)
    return calls


def test_geocode_then_predict(monkeypatch, fake_tools):
    replies = [
        _reply(tool_calls=[_tool_call("geocode_location", {"place_name": "Multan"})]),
        _reply(
            tool_calls=[
                _tool_call(
                    "predict_crop_yield", {"lat": 30.2, "lon": 71.5, "crop": "Wheat"}
                )
            ]
        ),
        _reply(content="Wheat near Multan: about 3.1 t/ha."),
    ]
    monkeypatch.setattr(loop, "_client", _FakeClient(replies))
    out = loop.run_agent("Wheat yield near Multan?")
    assert out["answer"].startswith("Wheat near Multan")
    assert [c[0] for c in fake_tools] == ["geocode_location", "predict_crop_yield"]


def test_extra_tool_arguments_are_dropped(monkeypatch, fake_tools):
    args = {"lat": 30.2, "lon": 71.5, "crop": "Wheat", "units": "imperial"}
    replies = [
        _reply(tool_calls=[_tool_call("predict_crop_yield", args)]),
        _reply(content="done"),
    ]
    monkeypatch.setattr(loop, "_client", _FakeClient(replies))
    out = loop.run_agent("Wheat yield at 30.2, 71.5")
    assert out["answer"] == "done"
    assert "error" not in out["trace"][0]["result"]


def test_invalid_crop_never_reaches_the_api(monkeypatch, fake_tools):
    replies = [
        _reply(
            tool_calls=[
                _tool_call(
                    "predict_crop_yield", {"lat": 30.2, "lon": 71.5, "crop": "Cotton"}
                )
            ]
        ),
        _reply(content="Cotton isn't supported."),
    ]
    monkeypatch.setattr(loop, "_client", _FakeClient(replies))
    out = loop.run_agent("Cotton yield at 30.2, 71.5")
    assert fake_tools == []
    assert "error" in out["trace"][0]["result"]
