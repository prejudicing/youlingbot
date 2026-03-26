---
name: summarize_trip
description: Summarize a user's active trip into compact trip context using mock trip data and memory retrieval. Use when you need travel-context grounding for itinerary follow-up, recap, or downstream trip-note generation.
metadata: {"nanobot":{"emoji":"🧳"}}
---

# Summarize Trip

Use this skill when you need a compact trip summary for a specific user ID.

This skill ships with a standalone Python script that:
- validates input/output with pydantic
- finds a mock active trip by `user_id`
- retrieves mock memories with simple scoring
- deduplicates and ranks selected memories
- builds a summary context string

## Run

From the repo root:

```bash
python nanobot/skills/summarize_trip/scripts/summarize_trip.py --user-id demo-user
```

## Input

```json
{ "user_id": "demo-user" }
```

## Output

```json
{
  "selected_memory": [
    {
      "id": "mem-1",
      "source": "chat",
      "content": "用户想在杭州安排两天亲子游，强度不要太高。",
      "score": 0.93
    }
  ],
  "context": "用户当前活跃行程为杭州两天亲子游，预算约 1000-1500 元，偏轻松节奏。..."
}
```

## Notes

- If no active trip is found, the script returns:

```json
{
  "selected_memory": [],
  "context": "当前没有可用于总结的行程数据。"
}
```

- Current implementation uses mock trip data, mock memories, and a fallback summary builder.
- TODO markers are left in the script where real DB / retrieval / LLM integrations can be connected later.
