"""检索结果与来源引用的通用数据结构。

来源在 RAG 与 Agent 两个模式下复用同一套「按文件名 + 页码去重」逻辑，
确保界面展示与模型看到的引用口径一致。
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

SNIPPET_LIMIT = 280


def clean_text(text: str) -> str:
    """压缩换行与多余空白，便于来源片段展示。"""

    return re.sub(r"\s+", " ", (text or "")).strip()


def _plain_snippet_text(text: str) -> str:
    """把 Markdown 片段整理成适合来源卡片阅读的纯文本。

    去掉标题标记、加粗标记和表格分隔行；表格行转为「单元格；单元格」，
    保留换行以提升表格类制度的可读性。这里只做展示层清理，不改动原始文档。
    """

    lines: list[str] = []
    for raw_line in (text or "").replace("\r\n", "\n").replace("\r", "\n").splitlines():
        line = re.sub(r"[ \t]+", " ", raw_line.strip())
        if not line:
            continue
        # 跳过 Markdown 表格的 | --- | --- | 分隔行
        if "-" in line and re.fullmatch(r"\|?[\s:|-]+\|?", line):
            continue
        line = re.sub(r"^#{1,6}\s*", "", line)
        line = re.sub(r"^>\s*", "", line)
        line = line.replace("**", "").replace("__", "")
        if line.startswith("|") and line.endswith("|") and line.count("|") >= 2:
            cells = [cell.strip() for cell in line.strip("|").split("|")]
            line = "；".join(cell for cell in cells if cell)
        if line:
            lines.append(line)
    return "\n".join(lines)


def truncate_text(text: str, limit: int = SNIPPET_LIMIT) -> str:
    """按字符数截断文本，超长时追加省略号。"""

    cleaned = clean_text(text)
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: max(0, limit - 1)].rstrip() + "…"


def _query_terms(query: str) -> list[str]:
    """从查询中提取用于片段定位的词项（中文 bigram + 英文/数字词）。"""

    compact = re.sub(r"\s+", "", query or "")
    terms: set[str] = set()
    for index in range(max(0, len(compact) - 1)):
        pair = compact[index : index + 2]
        # 纯标点/符号的 bigram 没有定位价值
        if re.search(r"[\u4e00-\u9fffA-Za-z0-9]", pair):
            terms.add(pair.lower())
    for word in re.findall(r"[A-Za-z0-9_]{2,}", (query or "").lower()):
        terms.add(word)
    return sorted(terms, key=len, reverse=True)


def focus_snippet(text: str, query: str = "", limit: int = SNIPPET_LIMIT) -> str:
    """在长文本中选取与查询最相关的一段窗口作为来源片段。

    普通截断只取开头，遇到「工作时间 + 年假标准」在同一块里的文本时，
    用户看到的片段可能完全没覆盖问题主题。这里在候选窗口中挑选包含
    查询词项最多的窗口，并用省略号标出截断；窗口无法覆盖查询时退回普通截断。
    """

    cleaned = _plain_snippet_text(text)
    if not cleaned or len(cleaned) <= limit:
        return cleaned
    if not query:
        return cleaned[: max(0, limit - 1)].rstrip() + "…"

    terms = _query_terms(query)
    if not terms:
        return cleaned[: max(0, limit - 1)].rstrip() + "…"

    lowered = cleaned.lower()
    max_start = len(cleaned) - limit
    candidates: set[int] = {0, max_start}
    for term in terms:
        search_from = 0
        found = 0
        while found < 4:
            position = lowered.find(term, search_from)
            if position < 0:
                break
            center = position + len(term) // 2
            candidates.add(max(0, min(max_start, center - limit // 3)))
            search_from = position + max(1, len(term))
            found += 1

    def score(start: int) -> tuple[int, int]:
        """(窗口包含的词项数, 词项出现总次数)，优先覆盖更多不同词项。"""

        window = lowered[start : start + limit]
        distinct = sum(1 for term in terms if term in window)
        occurrences = sum(window.count(term) for term in terms)
        return distinct, occurrences

    best_start = max(candidates, key=lambda start: (score(start), -start))
    prefix = "…" if best_start > 0 else ""
    raw_end = min(len(cleaned), best_start + limit)
    suffix = "…" if raw_end < len(cleaned) else ""
    # 省略号占用预算，确保最终长度不超过 limit
    budget = max(1, limit - len(prefix) - len(suffix))
    end = min(len(cleaned), best_start + budget)
    body = cleaned[best_start:end].strip()
    return f"{prefix}{body}{suffix}"


def page_label(page: int) -> str:
    """把页码转成中文展示；``0`` 表示该文件没有物理页码（如 DOCX/TXT/MD）。"""

    if page and page > 0:
        return f"第 {page} 页"
    return "未分页"


@dataclass(frozen=True)
class RetrievedChunk:
    """向量库返回的一条文本块。"""

    source: str
    page: int
    text: str
    score: float = 0.0
    chunk_id: str = ""

    @property
    def page_text(self) -> str:
        """中文页码描述。"""

        return page_label(self.page)


@dataclass(frozen=True)
class SourceRef:
    """展示给用户的来源引用，固定包含 source / page / snippet 三个字段。"""

    source: str
    page: int
    snippet: str
    score: float | None = None

    @property
    def page_text(self) -> str:
        """中文页码描述。"""

        return page_label(self.page)

    def to_dict(self) -> dict[str, object]:
        """序列化为可存入 Streamlit session_state 的字典。"""

        return {
            "source": self.source,
            "page": self.page,
            "snippet": self.snippet,
            "score": self.score,
        }


def dedupe_sources(
    chunks: Iterable[RetrievedChunk],
    *,
    limit: int | None = None,
    query: str = "",
) -> list[SourceRef]:
    """把文本块转换为来源，并按「文件名 + 页码」去重。

    - 同一页命中多个文本块时，保留相似度最高的一块作为代表片段；
    - 结果按相似度从高到低排序，相似度相同则保持首次出现的顺序；
    - ``limit`` 用于限制来源数量，避免 Agent 多次检索后来源爆炸；
    - ``query`` 非空时，片段会围绕查询词项选取窗口，而不是机械取文本块开头。
    """

    best: dict[tuple[str, int], RetrievedChunk] = {}
    order: dict[tuple[str, int], int] = {}
    for index, chunk in enumerate(chunks):
        key = (chunk.source, int(chunk.page or 0))
        previous = best.get(key)
        if previous is None:
            best[key] = chunk
            order[key] = index
        elif (chunk.score or 0.0) > (previous.score or 0.0):
            best[key] = chunk

    keys = list(best.keys())
    keys.sort(key=lambda key: (-(best[key].score or 0.0), order[key]))
    if limit is not None and limit >= 0:
        keys = keys[:limit]

    return [
        SourceRef(
            source=best[key].source,
            page=int(best[key].page or 0),
            snippet=focus_snippet(best[key].text, query),
            score=round(float(best[key].score or 0.0), 4),
        )
        for key in keys
    ]


class SourceCollector:
    """收集 Agent 在一次回答中通过知识库工具命中的资料。

    每个 Agent 会话持有独立实例，调用前 ``clear()``，因此不会串会话。
    """

    def __init__(self) -> None:
        self._chunks: list[RetrievedChunk] = []

    def clear(self) -> None:
        """清空当前这一轮的来源记录。"""

        self._chunks.clear()

    def add(self, chunks: Iterable[RetrievedChunk]) -> None:
        """追加一批检索结果。"""

        self._chunks.extend(chunks)

    def sources(self, *, limit: int | None = None) -> list[SourceRef]:
        """返回去重、按相关度排序后的来源列表。"""

        return dedupe_sources(self._chunks, limit=limit)

    def __len__(self) -> int:
        return len(self._chunks)
