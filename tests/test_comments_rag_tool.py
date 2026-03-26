from pathlib import Path

import pytest

from nanobot.agent.loop import AgentLoop
from nanobot.agent.tools.comments_rag import CommentsRAGTool
from nanobot.bus.queue import MessageBus
from nanobot.config.schema import CommentsRAGConfig
from nanobot.providers.base import LLMProvider, LLMResponse


class DummyProvider(LLMProvider):
    async def chat(self, *args, **kwargs) -> LLMResponse:  # type: ignore[override]
        return LLMResponse(content="ok")

    def get_default_model(self) -> str:
        return "dummy-model"


def _write_json(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _build_comments_fixture(base_dir: Path) -> Path:
    data_dir = base_dir / "comments_data"
    _write_json(
        data_dir / "bili" / "json" / "search_contents_2026-03-10.json",
        """[
  {
    \"video_id\": \"b1\",
    \"video_type\": \"video\",
    \"title\": \"杭州西湖醋鱼探店\",
    \"desc\": \"看看本地人怎么聊西湖醋鱼\",
    \"video_url\": \"https://www.bilibili.com/video/b1\",
    \"nickname\": \"章鱼飞\",
    \"source_keyword\": \"杭州美食\"
  }
]""",
    )
    _write_json(
        data_dir / "bili" / "json" / "search_comments_2026-03-10.json",
        """[
  {
    \"comment_id\": \"c1\",
    \"parent_comment_id\": \"0\",
    \"create_time\": 1759413848,
    \"video_id\": \"b1\",
    \"content\": \"西湖醋鱼其实做好了很好吃\",
    \"user_id\": \"u1\",
    \"nickname\": \"霸龙破天\",
    \"sub_comment_count\": \"8\",
    \"like_count\": 232
  }
]""",
    )
    _write_json(
        data_dir / "xhs" / "json" / "search_contents_2026-03-10.json",
        """[
  {
    \"note_id\": \"x1\",
    \"type\": \"video\",
    \"title\": \"杭州 hello kitty 烧肉店\",
    \"desc\": \"少女心烤肉店\",
    \"note_url\": \"https://www.xiaohongshu.com/explore/x1\",
    \"nickname\": \"千叶川子\",
    \"source_keyword\": \"杭州美食\",
    \"tag_list\": \"杭州美食,烤肉\"
  }
]""",
    )
    _write_json(
        data_dir / "xhs" / "json" / "search_comments_2026-03-10.json",
        """[
  {
    \"comment_id\": \"xc1\",
    \"create_time\": 1755493135000,
    \"ip_location\": \"江苏\",
    \"note_id\": \"x1\",
    \"content\": \"这家 hello kitty 烧肉店看起来很可爱\",
    \"user_id\": \"xu1\",
    \"nickname\": \"Rainbow\",
    \"sub_comment_count\": \"4\",
    \"parent_comment_id\": 0,
    \"like_count\": \"30\"
  }
]""",
    )
    return data_dir


@pytest.mark.asyncio
async def test_comments_rag_tool_searches_across_platforms(tmp_path: Path) -> None:
    data_dir = _build_comments_fixture(tmp_path)
    tool = CommentsRAGTool(data_dir=data_dir)

    result = await tool.execute(query="西湖醋鱼", limit=2)

    assert "Found 1 relevant comments" in result
    assert "[bili] 杭州西湖醋鱼探店" in result
    assert "西湖醋鱼其实做好了很好吃" in result


@pytest.mark.asyncio
async def test_comments_rag_tool_respects_platform_filter(tmp_path: Path) -> None:
    data_dir = _build_comments_fixture(tmp_path)
    tool = CommentsRAGTool(data_dir=data_dir)

    result = await tool.execute(query="hello kitty", platform="xhs", limit=2)

    assert "[xhs] 杭州 hello kitty 烧肉店" in result
    assert "[bili]" not in result


def test_agent_loop_registers_comments_rag_tool(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    data_dir = _build_comments_fixture(tmp_path)

    loop = AgentLoop(
        bus=MessageBus(),
        provider=DummyProvider(),
        workspace=workspace,
        comments_rag_config=CommentsRAGConfig(enabled=True, data_dir=str(data_dir)),
    )

    assert loop.tools.has("comments_rag")
