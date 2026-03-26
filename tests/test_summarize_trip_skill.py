from __future__ import annotations

import importlib.util
from pathlib import Path

from nanobot.agent.skills import SkillsLoader


def _load_module():
    script_path = (
        Path(__file__).resolve().parents[1]
        / "nanobot"
        / "skills"
        / "summarize_trip"
        / "scripts"
        / "summarize_trip.py"
    )
    spec = importlib.util.spec_from_file_location("summarize_trip_script", script_path)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_summarize_trip_returns_empty_context_when_no_trip() -> None:
    module = _load_module()
    payload = module.SummarizeTripInput(user_id="missing-user")
    result = module.summarize_trip(payload)

    assert result.selected_memory == []
    assert result.context == "当前没有可用于总结的行程数据。"


def test_summarize_trip_returns_ranked_memories_for_demo_user() -> None:
    module = _load_module()
    payload = module.SummarizeTripInput(user_id="demo-user")
    result = module.summarize_trip(payload)

    assert result.selected_memory
    assert result.context
    assert "杭州2天" in result.context
    assert result.selected_memory == sorted(
        result.selected_memory, key=lambda item: (item.score, item.id), reverse=True
    )


def test_skills_loader_discovers_summarize_trip(tmp_path) -> None:
    loader = SkillsLoader(tmp_path)
    names = [item["name"] for item in loader.list_skills(filter_unavailable=False)]
    assert "summarize_trip" in names
