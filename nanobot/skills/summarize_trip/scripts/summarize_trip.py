#!/usr/bin/env python3
"""Summarize a user's active trip from mock trip + memory context.

This script is intentionally self-contained so the summarize_trip skill does not
affect startup or require external services. It can be executed directly by the
agent via the existing exec tool.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Iterable

from pydantic import BaseModel, Field


class SummarizeTripInput(BaseModel):
    user_id: str = Field(min_length=1, description="User identifier")


class SelectedMemory(BaseModel):
    id: str
    source: str
    content: str
    score: float


class SummarizeTripOutput(BaseModel):
    selected_memory: list[SelectedMemory] = Field(default_factory=list)
    context: str


class TripRecord(BaseModel):
    trip_id: str
    user_id: str
    destination: str
    duration_days: int
    travel_style: str
    travelers_count: int
    budget_label: str
    highlights: list[str] = Field(default_factory=list)


class MemoryRecord(BaseModel):
    id: str
    user_id: str
    source: str
    content: str


SummarizeTripInput.model_rebuild()
SelectedMemory.model_rebuild()
SummarizeTripOutput.model_rebuild()
TripRecord.model_rebuild()
MemoryRecord.model_rebuild()


MOCK_TRIPS: dict[str, TripRecord] = {
    "demo-user": TripRecord(
        trip_id="trip-hz-001",
        user_id="demo-user",
        destination="杭州",
        duration_days=2,
        travel_style="亲子轻松型",
        travelers_count=3,
        budget_label="1000-1500元",
        highlights=["西湖", "灵隐寺", "河坊街", "亲子节奏不要太高"],
    ),
    "hangzhou-demo": TripRecord(
        trip_id="trip-hz-002",
        user_id="hangzhou-demo",
        destination="杭州",
        duration_days=3,
        travel_style="深度文化型",
        travelers_count=2,
        budget_label="1500-2200元",
        highlights=["西湖", "雷峰塔", "中国丝绸博物馆", "河坊街"],
    ),
}


MOCK_MEMORIES: list[MemoryRecord] = [
    MemoryRecord(
        id="mem-001",
        user_id="demo-user",
        source="chat",
        content="用户想在杭州安排2天亲子游，强度不要太高。",
    ),
    MemoryRecord(
        id="mem-002",
        user_id="demo-user",
        source="chat",
        content="一共3个人同行，预算大概1000到1500元。",
    ),
    MemoryRecord(
        id="mem-003",
        user_id="demo-user",
        source="route",
        content="推荐路线包括西湖、灵隐寺、河坊街，适合轻松节奏。",
    ),
    MemoryRecord(
        id="mem-004",
        user_id="demo-user",
        source="suggestion",
        content="建议中午在西湖周边先休息和吃饭，再去灵隐寺，避免孩子太累。",
    ),
    MemoryRecord(
        id="mem-005",
        user_id="hangzhou-demo",
        source="chat",
        content="用户偏深度文化型，希望两个人一起走杭州的人文路线。",
    ),
    MemoryRecord(
        id="mem-006",
        user_id="hangzhou-demo",
        source="route",
        content="方案强调雷峰塔、中国丝绸博物馆、河坊街和西湖夜景。",
    ),
]


def tokenize(value: str) -> list[str]:
    normalized = re.sub(r"[^\w\u4e00-\u9fff]+", " ", str(value or "").lower())
    return [item for item in normalized.split() if item]


def get_active_trip_by_user_id(user_id: str) -> TripRecord | None:
    """Return the active trip for a user.

    TODO: Replace mock lookup with a real database or session-state query.
    """

    return MOCK_TRIPS.get(user_id)


def build_retrieval_query(trip: TripRecord) -> str:
    """Build a lightweight retrieval query from trip fields."""

    parts = [
        trip.destination,
        f"{trip.duration_days}天",
        trip.travel_style,
        f"{trip.travelers_count}人",
        trip.budget_label,
        *trip.highlights,
    ]
    return " ".join(part for part in parts if part).strip()


def search_user_memories(user_id: str, query: str) -> list[SelectedMemory]:
    """Return scored memories for a user from mock memory data.

    TODO: Replace with real vector retrieval / hybrid search over user memories.
    """

    query_tokens = set(tokenize(query))
    if not query_tokens:
        return []

    results: list[SelectedMemory] = []
    for memory in MOCK_MEMORIES:
        if memory.user_id != user_id:
            continue

        content_tokens = set(tokenize(memory.content))
        overlap = len(query_tokens & content_tokens)
        source_bonus = 0.15 if memory.source == "route" else 0.1 if memory.source == "chat" else 0.05
        score = round(min(0.99, overlap / max(len(query_tokens), 1) + source_bonus), 4)
        if score <= 0.05:
            continue

        results.append(
            SelectedMemory(
                id=memory.id,
                source=memory.source,
                content=memory.content,
                score=score,
            )
        )

    return results


def dedup_and_rank_memories(memories: Iterable[SelectedMemory], limit: int = 5) -> list[SelectedMemory]:
    """Deduplicate similar memories and keep the top scored items."""

    best_by_key: dict[tuple[str, str], SelectedMemory] = {}
    for memory in memories:
        key = (memory.source, re.sub(r"\s+", "", memory.content))
        current = best_by_key.get(key)
        if current is None or memory.score > current.score:
            best_by_key[key] = memory

    ranked = sorted(best_by_key.values(), key=lambda item: (item.score, item.id), reverse=True)
    return ranked[:limit]


def build_summary_prompt(trip: TripRecord, memories: list[SelectedMemory]) -> str:
    """Build a prompt-like context block for future LLM integration.

    TODO: Replace this string prompt with the project's real provider call format
    when a dedicated LLM backend is ready for summarize_trip.
    """

    memory_lines = "\n".join(f"- [{memory.source}] {memory.content}" for memory in memories) or "- 无可用记忆"
    return (
        "请基于以下活跃行程和历史记忆，总结出一段适合继续规划或写游记的旅行上下文。\n"
        f"目的地：{trip.destination}\n"
        f"天数：{trip.duration_days}天\n"
        f"人数：{trip.travelers_count}人\n"
        f"风格：{trip.travel_style}\n"
        f"预算：{trip.budget_label}\n"
        f"亮点：{'、'.join(trip.highlights)}\n"
        f"候选记忆：\n{memory_lines}"
    )


def call_llm(prompt: str, trip: TripRecord, memories: list[SelectedMemory]) -> str:
    """Return a summary string.

    TODO: Replace fallback synthesis with a real LLM call when model access is
    available. Keep this function self-contained so missing dependencies never
    affect startup.
    """

    if memories:
        top_sources = "、".join(memory.source for memory in memories[:3])
        top_facts = "；".join(memory.content for memory in memories[:3])
    else:
        top_sources = "暂无记忆来源"
        top_facts = "目前只有基础行程信息。"

    return (
        f"用户当前活跃行程为{trip.destination}{trip.duration_days}天，"
        f"{trip.travelers_count}人同行，偏{trip.travel_style}，预算约{trip.budget_label}。"
        f"当前可用记忆主要来自{top_sources}，重点提到：{top_facts}"
        f" 建议后续继续围绕{'、'.join(trip.highlights[:3])}展开。"
    )


def summarize_trip(payload: SummarizeTripInput) -> SummarizeTripOutput:
    trip = get_active_trip_by_user_id(payload.user_id)
    if not trip:
        return SummarizeTripOutput(
            selected_memory=[],
            context="当前没有可用于总结的行程数据。",
        )

    retrieval_query = build_retrieval_query(trip)
    raw_memories = search_user_memories(payload.user_id, retrieval_query)
    selected_memories = dedup_and_rank_memories(raw_memories)
    prompt = build_summary_prompt(trip, selected_memories)
    context = call_llm(prompt, trip, selected_memories)
    return SummarizeTripOutput(selected_memory=selected_memories, context=context)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize a user's active trip")
    parser.add_argument("--user-id", required=True, help="User identifier")
    parser.add_argument("--pretty", action="store_true", help="Pretty-print JSON")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    payload = SummarizeTripInput(user_id=args.user_id)
    result = summarize_trip(payload)
    dump = result.model_dump()
    print(json.dumps(dump, ensure_ascii=False, indent=2 if args.pretty else None))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
