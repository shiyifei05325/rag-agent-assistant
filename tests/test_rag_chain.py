"""RAG 问答链测试：来源去重、上下文、查询改写与降级。"""

from __future__ import annotations

from typing import Any

import pytest
from langchain_core.messages import AIMessage

from config import Settings
from core.exceptions import RAGError, VectorStoreError
from core.rag_chain import answer_with_sources, build_context
from core.sources import RetrievedChunk


class FakeRetriever:
    """记录查询参数并返回预设文本块的假检索器。"""

    def __init__(
        self,
        chunks: list[RetrievedChunk] | None = None,
        error: Exception | None = None,
    ) -> None:
        self.chunks = chunks or []
        self.error = error
        self.queries: list[str] = []
        self.top_ks: list[int | None] = []

    def search(self, query: str, top_k: int | None = None) -> list[RetrievedChunk]:
        self.queries.append(query)
        self.top_ks.append(top_k)
        if self.error is not None:
            raise self.error
        return self.chunks


class FakeLLM:
    """按顺序返回预设内容，或抛出预设异常的假模型。"""

    def __init__(self, responses: list[Any]) -> None:
        self.responses = list(responses)
        self.calls: list[list[Any]] = []

    def invoke(self, messages: list[Any]) -> AIMessage:
        self.calls.append(messages)
        if not self.responses:
            return AIMessage(content="默认回答")
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        if isinstance(response, AIMessage):
            return response
        return AIMessage(content=str(response))


def _config() -> Settings:
    return Settings(MAX_HISTORY_TURNS=2, TOP_K=2)


def _chunks() -> list[RetrievedChunk]:
    return [
        RetrievedChunk("员工手册.md", 0, "年假按司龄分档。", score=0.88),
        RetrievedChunk("员工手册.md", 0, "满 3 年不满 5 年有 8 天年假。", score=0.95),
        RetrievedChunk("差旅制度.md", 2, "上海住宿上限 600 元。", score=0.72),
    ]


def test_answer_with_sources_and_prompt() -> None:
    """首轮不调用改写；来源按文件+页码去重；提示词包含资料与问题。"""

    retriever = FakeRetriever(_chunks())
    llm = FakeLLM(["入职满 3 年有 8 天年假。[来源: 员工手册.md]"])
    answer, sources = answer_with_sources(
        "满 3 年有几天年假？", retriever, config=_config(), llm=llm
    )

    assert "8 天" in answer
    assert [(item.source, item.page) for item in sources] == [
        ("员工手册.md", 0),
        ("差旅制度.md", 2),
    ]
    assert sources[0].snippet.startswith("满 3 年")
    assert retriever.queries == ["满 3 年有几天年假？"]
    assert retriever.top_ks == [2]
    assert len(llm.calls) == 1
    prompt_text = "\n".join(str(message.content) for message in llm.calls[0])
    assert "【检索资料】" in prompt_text
    assert "差旅制度.md" in prompt_text
    assert "满 3 年有几天年假？" in prompt_text
    assert "只依据" in prompt_text


def test_build_context_formats_source_page_and_score() -> None:
    """上下文包含来源、页码、相关度与正文。"""

    context = build_context(
        [
            RetrievedChunk("员工手册.md", 0, "未分页内容", score=0.9),
            RetrievedChunk("制度.pdf", 3, "第三页内容", score=0.51),
        ]
    )
    assert "来源：员工手册.md（未分页）" in context
    assert "来源：制度.pdf（第 3 页）" in context
    assert "相关度：90%" in context
    assert "[资料 2]" in context
    assert build_context([]) == "（未检索到资料）"


def test_multi_turn_rewrites_query_and_includes_history() -> None:
    """有历史时先改写查询，再把最近历史与资料一起送给模型。"""

    retriever = FakeRetriever(_chunks())
    llm = FakeLLM(
        [
            "满 5 年的员工有几天年假？",
            "入职满 5 年有 10 天年假。[来源: 员工手册.md]",
        ]
    )
    history = [
        {"role": "user", "content": "第一轮问题：旧问题"},
        {"role": "assistant", "content": "第一轮回答"},
        {"role": "user", "content": "第二轮问题：年假怎么算？"},
        {"role": "assistant", "content": "年假按司龄分档。"},
        {"role": "user", "content": "满 3 年有几天年假？"},
        {"role": "assistant", "content": "8 天"},
    ]
    answer, sources = answer_with_sources(
        "那满 5 年呢？", retriever, chat_history=history, config=_config(), llm=llm
    )

    assert "10 天" in answer
    assert retriever.queries == ["满 5 年的员工有几天年假？"]
    assert len(llm.calls) == 2
    rewrite_prompt = "\n".join(str(message.content) for message in llm.calls[0])
    assert "检索查询改写助手" in rewrite_prompt
    answer_prompt = "\n".join(str(message.content) for message in llm.calls[1])
    assert "【对话历史】" in answer_prompt
    assert "满 3 年有几天年假？" in answer_prompt
    # 仅保留最近 MAX_HISTORY_TURNS=2 轮（4 条），最早一轮被裁剪
    assert "第一轮问题" not in answer_prompt
    assert sources


def test_rewrite_failure_falls_back_to_original_question() -> None:
    """查询改写失败不阻断问答，检索使用原问题。"""

    retriever = FakeRetriever(_chunks())
    llm = FakeLLM([RuntimeError("rewrite failed"), "最终回答"])
    history = [{"role": "user", "content": "上一轮"}, {"role": "assistant", "content": "上一轮回答"}]
    answer, _ = answer_with_sources(
        "那满 5 年呢？", retriever, chat_history=history, config=_config(), llm=llm
    )
    assert answer == "最终回答"
    assert retriever.queries == ["那满 5 年呢？"]
    assert len(llm.calls) == 2


def test_error_messages_are_excluded_from_history() -> None:
    """带 error 标记的历史不进入模型上下文。"""

    retriever = FakeRetriever(_chunks())
    llm = FakeLLM(["回答"])
    history = [
        {"role": "assistant", "content": "敏感错误内容", "error": True},
        {"role": "system", "content": "非法角色"},
        {"role": "user", "content": "正常历史问题"},
    ]
    answer_with_sources(
        "当前问题", retriever, chat_history=history, config=_config(), llm=llm
    )
    prompt_text = "\n".join(str(message.content) for message in llm.calls[1])
    assert "敏感错误内容" not in prompt_text
    assert "非法角色" not in prompt_text
    assert "正常历史问题" in prompt_text


def test_content_blocks_are_supported() -> None:
    """模型返回 content blocks 时也能正确提取文本。"""

    retriever = FakeRetriever(_chunks())
    llm = FakeLLM(
        [
            AIMessage(
                content=[
                    {"type": "text", "text": "第一段"},
                    {"type": "text", "text": "第二段"},
                ]
            )
        ]
    )
    answer, _ = answer_with_sources("问题", retriever, config=_config(), llm=llm)
    assert answer == "第一段\n第二段"


def test_empty_knowledge_base_returns_friendly_answer_without_llm() -> None:
    """无检索结果时直接拒答，不调用模型。"""

    retriever = FakeRetriever([])
    llm = FakeLLM(["不应被调用"])
    answer, sources = answer_with_sources("问题", retriever, config=_config(), llm=llm)
    assert "无法回答" in answer
    assert sources == []
    assert llm.calls == []


def test_none_retriever_and_empty_question() -> None:
    """未初始化检索器与空问题都有明确提示。"""

    answer, sources = answer_with_sources("问题", None, config=_config())
    assert "尚未初始化" in answer
    assert sources == []

    retriever = FakeRetriever(_chunks())
    answer, sources = answer_with_sources("   ", retriever, config=_config())
    assert "请输入" in answer
    assert sources == []
    assert retriever.queries == []


def test_retrieval_errors_are_wrapped_or_propagated() -> None:
    """业务异常原样传播；未知异常包装为 RAGError。"""

    with pytest.raises(VectorStoreError, match="向量服务不可用"):
        answer_with_sources(
            "问题",
            FakeRetriever(error=VectorStoreError("向量服务不可用")),
            config=_config(),
            llm=FakeLLM(["回答"]),
        )

    with pytest.raises(RAGError, match="知识库检索失败"):
        answer_with_sources(
            "问题",
            FakeRetriever(error=RuntimeError("boom")),
            config=_config(),
            llm=FakeLLM(["回答"]),
        )


def test_model_errors_and_empty_answer_raise_rag_error() -> None:
    """模型异常与空回答都转为中文 RAGError。"""

    retriever = FakeRetriever(_chunks())
    with pytest.raises(RAGError, match="生成回答失败"):
        answer_with_sources(
            "问题", retriever, config=_config(), llm=FakeLLM([RuntimeError("api down")])
        )

    with pytest.raises(RAGError, match="没有返回有效回答"):
        answer_with_sources("问题", retriever, config=_config(), llm=FakeLLM([""]))
