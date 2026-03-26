"""Local RAG tool for retrieving comments from heterogeneous platform dumps."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from nanobot.agent.tools.base import Tool


_CJK_RE = re.compile(r"[\u4e00-\u9fff]+")
_WORD_RE = re.compile(r"[a-z0-9]+", re.IGNORECASE)


@dataclass(slots=True)
class CommentDocument:
    """Normalized comment document used for local retrieval."""

    platform: str
    comment_id: str
    content_id: str
    content_type: str
    content_title: str
    content_desc: str
    content_url: str
    source_keyword: str
    author_id: str
    author_name: str
    parent_comment_id: str
    text: str
    like_count: int
    reply_count: int
    created_at: int
    extra_meta: dict[str, str]
    search_text: str
    term_freq: Counter[str]
    doc_len: int


class CommentsRAGTool(Tool):
    """Search local comments from multiple platforms with a unified schema."""

    def __init__(self, data_dir: Path):
        self.data_dir = data_dir
        self._documents: list[CommentDocument] | None = None
        self._avg_doc_len = 0.0
        self._doc_freq: Counter[str] = Counter()

    @property
    def name(self) -> str:
        return "comments_rag"

    @property
    def description(self) -> str:
        return (
            "Search local comments from comments_data across supported platforms "
            "and return the most relevant matched comments with source metadata."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "minLength": 1,
                    "description": "What to search for in local comments.",
                },
                "platform": {
                    "type": "string",
                    "enum": ["all", "bili", "xhs"],
                    "description": "Optional platform filter.",
                },
                "content_id": {
                    "type": "string",
                    "description": "Optional video_id or note_id filter.",
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 10,
                    "description": "Maximum number of matches to return.",
                },
            },
            "required": ["query"],
        }

    async def execute(
        self,
        query: str,
        platform: str = "all",
        content_id: str = "",
        limit: int = 5,
    ) -> str:
        docs = self._ensure_loaded()
        if not docs:
            return f"Error: No comment documents found under {self.data_dir}"

        query = query.strip()
        content_id = content_id.strip()
        if not query:
            return "Error: query cannot be empty"

        query_terms = self._tokenize(query)
        if not query_terms:
            return "Error: query did not contain searchable text"

        matches = []
        for doc in docs:
            if platform != "all" and doc.platform != platform:
                continue
            if content_id and doc.content_id != content_id:
                continue
            score = self._score(query_terms, doc)
            if score <= 0:
                continue
            matches.append((score, doc))

        if not matches:
            filters = []
            if platform != "all":
                filters.append(f"platform={platform}")
            if content_id:
                filters.append(f"content_id={content_id}")
            suffix = f" with filters ({', '.join(filters)})" if filters else ""
            return f"No matching comments found for query={query!r}{suffix}."

        matches.sort(
            key=lambda item: (
                item[0],
                item[1].like_count,
                item[1].reply_count,
                item[1].created_at,
            ),
            reverse=True,
        )
        top_matches = matches[:limit]
        lines = [
            f"Found {len(top_matches)} relevant comments for query={query!r} "
            f"(searched {len(matches)} matches across {len(docs)} indexed comments)."
        ]
        for index, (score, doc) in enumerate(top_matches, start=1):
            lines.extend(
                [
                    "",
                    f"{index}. [{doc.platform}] {doc.content_title or '(untitled)'}",
                    f"   score={score:.3f} likes={doc.like_count} replies={doc.reply_count}",
                    f"   author={doc.author_name or doc.author_id} content_id={doc.content_id} comment_id={doc.comment_id}",
                    f"   text={self._truncate(doc.text, 280)}",
                    f"   url={doc.content_url or 'N/A'}",
                ]
            )
            if doc.source_keyword:
                lines.append(f"   source_keyword={doc.source_keyword}")
            if tag_text := doc.extra_meta.get("tag_list"):
                lines.append(f"   tags={self._truncate(tag_text, 120)}")
        return "\n".join(lines)

    def _ensure_loaded(self) -> list[CommentDocument]:
        if self._documents is not None:
            return self._documents

        documents: list[CommentDocument] = []
        doc_freq: Counter[str] = Counter()

        for platform in ("bili", "xhs"):
            documents.extend(self._load_platform_documents(platform))

        total_len = 0
        for doc in documents:
            total_len += doc.doc_len
            doc_freq.update(doc.term_freq.keys())

        self._documents = documents
        self._doc_freq = doc_freq
        self._avg_doc_len = (total_len / len(documents)) if documents else 0.0
        return documents

    def _load_platform_documents(self, platform: str) -> list[CommentDocument]:
        content_items = self._load_json_list(platform, "search_contents")
        comments = self._load_json_list(platform, "search_comments")
        if not comments:
            return []

        if platform == "bili":
            content_lookup = {str(item.get("video_id", "")): item for item in content_items}
        else:
            content_lookup = {str(item.get("note_id", "")): item for item in content_items}

        docs = []
        for item in comments:
            doc = self._normalize_comment(platform, item, content_lookup)
            if doc:
                docs.append(doc)
        return docs

    def _load_json_list(self, platform: str, prefix: str) -> list[dict[str, Any]]:
        platform_dir = self.data_dir / platform / "json"
        if not platform_dir.exists():
            return []
        matches = sorted(platform_dir.glob(f"{prefix}_*.json"))
        if not matches:
            return []
        try:
            raw = json.loads(matches[-1].read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return []
        return raw if isinstance(raw, list) else []

    def _normalize_comment(
        self,
        platform: str,
        comment: dict[str, Any],
        content_lookup: dict[str, dict[str, Any]],
    ) -> CommentDocument | None:
        if platform == "bili":
            content_id = str(comment.get("video_id", "")).strip()
            content = content_lookup.get(content_id, {})
            content_title = str(content.get("title", "")).strip()
            content_desc = str(content.get("desc", "")).strip()
            content_url = str(content.get("video_url", "")).strip()
            source_keyword = str(content.get("source_keyword", "")).strip()
            content_type = str(content.get("video_type", "video")).strip() or "video"
            extra_meta = {
                "content_author": str(content.get("nickname", "")).strip(),
            }
        else:
            content_id = str(comment.get("note_id", "")).strip()
            content = content_lookup.get(content_id, {})
            content_title = str(content.get("title", "")).strip()
            content_desc = str(content.get("desc", "")).strip()
            content_url = str(content.get("note_url", "")).strip()
            source_keyword = str(content.get("source_keyword", "")).strip()
            content_type = str(content.get("type", "note")).strip() or "note"
            extra_meta = {
                "content_author": str(content.get("nickname", "")).strip(),
                "tag_list": str(content.get("tag_list", "")).strip(),
                "ip_location": str(comment.get("ip_location", "")).strip(),
            }

        text = str(comment.get("content", "")).strip()
        if not text or not content_id:
            return None

        search_parts = [
            text,
            content_title,
            content_desc,
            source_keyword,
            extra_meta.get("tag_list", ""),
            str(comment.get("nickname", "")).strip(),
            extra_meta.get("content_author", ""),
        ]
        search_text = "\n".join(part for part in search_parts if part).strip()
        term_freq = Counter(self._tokenize(search_text))
        if not term_freq:
            return None

        return CommentDocument(
            platform=platform,
            comment_id=str(comment.get("comment_id", "")).strip(),
            content_id=content_id,
            content_type=content_type,
            content_title=content_title,
            content_desc=content_desc,
            content_url=content_url,
            source_keyword=source_keyword,
            author_id=str(comment.get("user_id", "")).strip(),
            author_name=str(comment.get("nickname", "")).strip(),
            parent_comment_id=str(comment.get("parent_comment_id", "")).strip(),
            text=text,
            like_count=self._parse_int(comment.get("like_count")),
            reply_count=self._parse_int(comment.get("sub_comment_count")),
            created_at=self._parse_int(comment.get("create_time")),
            extra_meta=extra_meta,
            search_text=search_text,
            term_freq=term_freq,
            doc_len=sum(term_freq.values()),
        )

    def _score(self, query_terms: list[str], doc: CommentDocument) -> float:
        if not query_terms or not self._documents:
            return 0.0

        score = 0.0
        avg_doc_len = self._avg_doc_len or 1.0
        num_docs = len(self._documents)
        for term in query_terms:
            tf = doc.term_freq.get(term, 0)
            if not tf:
                continue
            df = self._doc_freq.get(term, 0)
            idf = math.log(1 + (num_docs - df + 0.5) / (df + 0.5))
            denom = tf + 1.2 * (1 - 0.75 + 0.75 * (doc.doc_len / avg_doc_len))
            score += idf * (tf * 2.2 / denom)

        text_lower = doc.text.lower()
        title_lower = doc.content_title.lower()
        for token in query_terms:
            if len(token) >= 2 and token in title_lower:
                score += 0.35
            if len(token) >= 2 and token in text_lower:
                score += 0.15

        score += min(math.log1p(doc.like_count) * 0.03, 0.35)
        score += min(math.log1p(doc.reply_count) * 0.02, 0.2)
        return score

    @classmethod
    def _tokenize(cls, text: str) -> list[str]:
        if not text:
            return []

        normalized = text.lower()
        tokens: list[str] = []
        tokens.extend(_WORD_RE.findall(normalized))

        for chunk in _CJK_RE.findall(normalized):
            if not chunk:
                continue
            tokens.extend(chunk)
            if len(chunk) >= 2:
                tokens.extend(chunk[i : i + 2] for i in range(len(chunk) - 1))
            if len(chunk) >= 3:
                tokens.extend(chunk[i : i + 3] for i in range(len(chunk) - 2))
        return tokens

    @staticmethod
    def _parse_int(value: Any) -> int:
        if isinstance(value, bool):
            return int(value)
        if isinstance(value, int):
            return value
        if isinstance(value, float):
            return int(value)
        if value is None:
            return 0

        text = str(value).strip().lower().replace(",", "")
        if not text:
            return 0

        multiplier = 1
        if text.endswith("万"):
            multiplier = 10_000
            text = text[:-1]
        elif text.endswith("k"):
            multiplier = 1_000
            text = text[:-1]

        try:
            return int(float(text) * multiplier)
        except ValueError:
            return 0

    @staticmethod
    def _truncate(text: str, max_chars: int) -> str:
        if len(text) <= max_chars:
            return text
        return text[: max_chars - 1].rstrip() + "…"
