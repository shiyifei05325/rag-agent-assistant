"""来源去重、片段截断与收集器测试。"""

from __future__ import annotations

from core.sources import (
    RetrievedChunk,
    SourceCollector,
    SourceRef,
    clean_text,
    dedupe_sources,
    focus_snippet,
    page_label,
    truncate_text,
)


def _chunk(source: str, page: int, score: float, text: str = "内容") -> RetrievedChunk:
    return RetrievedChunk(source=source, page=page, text=text, score=score)


def test_clean_and_truncate_text() -> None:
    """空白压缩与截断长度符合预期。"""

    assert clean_text("  a\n\n b\t c  ") == "a b c"
    text = truncate_text("春" * 20, limit=10)
    assert len(text) == 10
    assert text.endswith("…")
    assert truncate_text("短文本", limit=10) == "短文本"


def test_page_label() -> None:
    """0 表示未分页，正数显示为第 x 页。"""

    assert page_label(0) == "未分页"
    assert page_label(-1) == "未分页"
    assert page_label(3) == "第 3 页"


def test_dedupe_by_source_and_page_keeps_best_score() -> None:
    """同一文件同一页只保留分数最高的片段，并按分数降序。"""

    chunks = [
        _chunk("员工手册.md", 0, 0.60, "低分片段"),
        _chunk("差旅制度.md", 2, 0.95, "高分片段"),
        _chunk("员工手册.md", 0, 0.90, "同一页更高分片段"),
        _chunk("员工手册.md", 3, 0.75, "第三页片段"),
        _chunk("差旅制度.md", 2, 0.50, "重复页低分"),
    ]
    sources = dedupe_sources(chunks)
    assert [(item.source, item.page) for item in sources] == [
        ("差旅制度.md", 2),
        ("员工手册.md", 0),
        ("员工手册.md", 3),
    ]
    assert sources[0].snippet == "高分片段"
    assert sources[1].snippet == "同一页更高分片段"
    assert all(isinstance(item, SourceRef) for item in sources)


def test_dedupe_limit_and_to_dict() -> None:
    """limit 生效，to_dict 固定包含 source/page/snippet/score。"""

    chunks = [_chunk(f"file{i}.md", 0, i / 10) for i in range(1, 5)]
    sources = dedupe_sources(chunks, limit=2)
    assert len(sources) == 2
    assert sources[0].source == "file4.md"
    data = sources[0].to_dict()
    assert set(data) == {"source", "page", "snippet", "score"}
    assert data["source"] == "file4.md"
    assert data["page"] == 0
    assert data["snippet"] == "内容"


def test_dedupe_keeps_empty_text_key() -> None:
    """空文本仍可生成来源（由调用方过滤），去重键保持稳定。"""

    sources = dedupe_sources([_chunk("a.md", 0, 0.1, "")])
    assert len(sources) == 1
    assert sources[0].snippet == ""


def test_source_collector_add_clear_and_sources() -> None:
    """收集器支持多轮追加、清空与去重排序。"""

    collector = SourceCollector()
    collector.add([_chunk("A.pdf", 1, 0.8, "A1"), _chunk("A.pdf", 1, 0.9, "A1-best")])
    collector.add([_chunk("B.pdf", 2, 0.7, "B2")])
    assert len(collector) == 3
    sources = collector.sources()
    assert [item.snippet for item in sources] == ["A1-best", "B2"]
    assert collector.sources(limit=1)[0].snippet == "A1-best"
    collector.clear()
    assert len(collector) == 0
    assert collector.sources() == []


def test_focus_snippet_moves_window_to_query_topic() -> None:
    """长文本中间才出现主题时，片段应围绕查询词项而非总是从开头截取。"""

    text = (
        "第 4 条 工作时间：工作日 9:00 至 18:00，午休 1 小时。"
        "第 5 条 打卡：每日上下班各打卡一次，忘记打卡每月可补卡 3 次。"
        "第 6 条 年假标准：入职满 1 年不满 3 年 5 天，满 3 年不满 5 年 8 天，"
        "满 5 年不满 10 年 10 天，满 10 年及以上 15 天。"
        "第 7 条 年假申请：提前 3 个工作日在 OA 提交。"
    )
    snippet = focus_snippet(text, "入职满 3 年的员工有几天年假？", limit=100)
    assert len(snippet) <= 100
    assert "年假" in snippet
    assert "5 天" in snippet or "8 天" in snippet
    # 无查询或短文本时保持原行为
    assert focus_snippet("短文本", "年假", limit=100) == "短文本"
    assert focus_snippet(text, "", limit=100) == truncate_text(text, 100)
    # 查询词项位于末尾时，片段以省略号开头
    tail_snippet = focus_snippet("无关内容" * 40 + "年假标准如下。", "年假", limit=50)
    assert tail_snippet.startswith("…")
    assert len(tail_snippet) <= 50
    assert "年假" in tail_snippet
