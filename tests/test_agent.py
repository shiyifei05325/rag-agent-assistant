"""core/agent.py 单元测试。

约束：
- 不访问真实 API 与真实网络：
  * 大部分用例 monkeypatch ``core.agent.create_agent`` 返回替身执行图；
  * 另有真实 ``create_agent`` + 本地假 ChatModel 的端到端用例，验证工具执行、
    消息结构、历史显式传入与递归上限；
- 覆盖：系统提示词逐字一致、构造参数、工具调用记录、来源收集与清理、
  历史过滤/截断、空问题、空回答、异常翻译、返回结构异常与参数安全序列化。
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import Any

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.errors import GraphRecursionError
from pydantic import Field

import core.agent as agent_module
from config import Settings
from core.agent import (
    AGENT_SYSTEM_PROMPT,
    AgentResult,
    OfficeAgent,
    ToolCallRecord,
    build_agent,
    serialize_tool_args,
)
from core.exceptions import AgentError, ConfigError, VectorStoreError
from core.sources import RetrievedChunk, SourceCollector, SourceRef

# 从「项目一键生成提示词.md」第六节逐字复制的期望值，防止提示词被误改
EXPECTED_SYSTEM_PROMPT = """# 角色
你是「智办公」，一名企业级智能办公助手，通过调用工具完成知识查询、联网检索、数值计算和时间查询，不依赖记忆猜测事实。
# 工具选择规则
- 公司内部信息优先用 knowledge_base，内部资料能回答就不联网；
- 知识库没有或需要实时外部信息时用 web_search；
- 任何精确计算必须用 calculator，禁止心算；
- 需要当前时间、日期、星期或天数计算时用 current_time；
- 复杂任务先拆解再按顺序调用，允许连续多次调用。
# 回答规范
- 只依据工具返回的事实作答，不编造，信息不足时明确说明；
- 引用知识库内容时末尾标注来源文件名；
- 先结论后依据，中文回答，条理清晰；
- 与办公无关或违法违规请求礼貌拒绝。"""

ANNUAL_LEAVE_TEXT = "入职满 3 年的员工每年享有 10 天年假。"
HOTEL_TEXT = "上海出差住宿费上限为 600 元/晚。"


# ---------------------------------------------------------------------------
# 测试替身与工厂
# ---------------------------------------------------------------------------
def make_settings(**overrides: Any) -> Settings:
    """构造隔离的测试配置（不读取 .env，避免受本机环境影响）。"""

    return Settings(**overrides)


def ai_tool_call(name: str, args: dict[str, Any], call_id: str) -> AIMessage:
    """构造一条只包含工具调用的 AIMessage。"""

    return AIMessage(
        content="",
        tool_calls=[
            {"name": name, "args": args, "id": call_id, "type": "tool_call"}
        ],
    )


def tool_result(call_id: str, name: str, output: Any) -> ToolMessage:
    """构造一条工具返回的 ToolMessage。"""

    return ToolMessage(content=output, tool_call_id=call_id, name=name)


class FakeGraph:
    """替身执行图：记录 invoke 入参，并按配置返回预设结果或抛出预设异常。"""

    def __init__(
        self,
        response: Any = None,
        *,
        error: BaseException | None = None,
        on_invoke: Any = None,
    ) -> None:
        self.response = response
        self.error = error
        self.on_invoke = on_invoke
        self.calls: list[dict[str, Any]] = []

    def invoke(
        self,
        inputs: Any,
        config: Any = None,
        **kwargs: Any,
    ) -> Any:
        """记录入参；可先执行回调（模拟工具写入来源），再返回或抛异常。"""

        self.calls.append({"inputs": inputs, "config": config, "kwargs": kwargs})
        if self.on_invoke is not None:
            self.on_invoke()
        if self.error is not None:
            raise self.error
        return self.response


def install_fake_create_agent(
    monkeypatch: pytest.MonkeyPatch,
    graph: FakeGraph,
) -> dict[str, Any]:
    """用替身替换 core.agent.create_agent，并记录构造参数。"""

    captured: dict[str, Any] = {}

    def fake_create_agent(
        model: Any,
        tools: Any = None,
        *,
        system_prompt: Any = None,
        **kwargs: Any,
    ) -> FakeGraph:
        captured["model"] = model
        captured["tools"] = list(tools or [])
        captured["system_prompt"] = system_prompt
        captured["kwargs"] = kwargs
        return graph

    monkeypatch.setattr(agent_module, "create_agent", fake_create_agent)
    return captured


class FakeRetriever:
    """知识库检索器替身：返回预设文本块并记录检索参数。"""

    def __init__(self, chunks: list[RetrievedChunk] | None = None) -> None:
        self.chunks = list(chunks or [])
        self.calls: list[dict[str, Any]] = []

    def search(self, query: str, top_k: int | None = None) -> list[RetrievedChunk]:
        """记录参数并返回预设文本块。"""

        self.calls.append({"query": query, "top_k": top_k})
        return list(self.chunks)


class RecordingFakeChatModel(GenericFakeChatModel):
    """真实 create_agent 使用的假对话模型。

    按顺序弹出预设的 AIMessage；记录每次收到的消息列表与 bind_tools 绑定的工具名。
    """

    seen_messages: list[Any] = Field(default_factory=list)
    bound_tools: list[str] = Field(default_factory=list)

    def bind_tools(self, tools: Any, **kwargs: Any) -> "RecordingFakeChatModel":
        """记录被绑定的工具并返回自身，满足 create_agent 的模型绑定流程。"""

        self.bound_tools = [getattr(item, "name", str(item)) for item in tools]
        return self

    def _generate(
        self,
        messages: Any,
        stop: Any = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> Any:
        """记录本次模型调用收到的完整消息列表，再交给父类弹出下一条预设回复。"""

        self.seen_messages.append(list(messages))
        return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


# 本地定义与真实 SDK 同名的异常类，验证分类逻辑不依赖导入 openai 异常类型
class AuthenticationError(Exception):
    """模拟鉴权异常。"""


class RateLimitError(Exception):
    """模拟限流异常。"""


def sample_chunks() -> list[RetrievedChunk]:
    """两条示例命中文本块。"""

    return [
        RetrievedChunk(source="员工手册.md", page=3, text=ANNUAL_LEAVE_TEXT, score=0.873),
        RetrievedChunk(
            source="差旅与费用报销制度.docx", page=0, text=HOTEL_TEXT, score=0.512
        ),
    ]


# ===========================================================================
# 一、系统提示词：逐字一致
# ===========================================================================
def test_agent_system_prompt_is_exact() -> None:
    """AGENT_SYSTEM_PROMPT 与第六节原文逐字一致，且没有多余的首尾空白。"""

    assert AGENT_SYSTEM_PROMPT == EXPECTED_SYSTEM_PROMPT
    assert AGENT_SYSTEM_PROMPT.startswith("# 角色\n")
    assert AGENT_SYSTEM_PROMPT.endswith("与办公无关或违法违规请求礼貌拒绝。")
    assert not AGENT_SYSTEM_PROMPT.startswith("\n")
    assert not AGENT_SYSTEM_PROMPT.endswith("\n")


def test_agent_system_prompt_matches_markdown_source() -> None:
    """若项目上一级目录仍保留提示词文档，则与其中第六节做逐字比对。"""

    markdown_path = Path(__file__).resolve().parents[2] / "项目一键生成提示词.md"
    if not markdown_path.exists():
        pytest.skip("提示词文档不在项目目录中，跳过与原文的逐字比对")
    lines = markdown_path.read_text(encoding="utf-8").splitlines()
    start = next(
        index for index, line in enumerate(lines) if line.startswith("【六、")
    ) + 1
    end = next(index for index, line in enumerate(lines) if line.startswith("【七、"))
    section = lines[start:end]
    while section and not section[-1].strip():
        section.pop()
    assert AGENT_SYSTEM_PROMPT == "\n".join(section)


# ===========================================================================
# 二、构造：create_agent 参数、模型工厂、工具顺序、初始化失败延迟报告
# ===========================================================================
def test_office_agent_builds_graph_without_checkpointer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """构造时用 create_agent 构建立图：默认模型来自工厂，不传 checkpointer。"""

    graph = FakeGraph(response={"messages": [AIMessage(content="不应被调用")]})
    captured = install_fake_create_agent(monkeypatch, graph)
    sentinel_model = object()
    monkeypatch.setattr(agent_module, "get_chat_model", lambda config: sentinel_model)
    retriever = FakeRetriever(sample_chunks())
    collector = SourceCollector()

    agent = OfficeAgent(retriever, settings=Settings(), collector=collector)

    assert captured["model"] is sentinel_model
    assert captured["system_prompt"] is AGENT_SYSTEM_PROMPT
    assert [item.name for item in captured["tools"]] == [
        "knowledge_base",
        "web_search",
        "calculator",
        "current_time",
    ]
    assert captured["kwargs"] == {}
    assert "checkpointer" not in captured["kwargs"]
    assert agent.collector is collector
    assert agent.retriever is retriever
    assert graph.calls == []


def test_office_agent_uses_injected_llm_without_factory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """注入 llm 时不再调用 get_chat_model，并把它传给 create_agent。"""

    graph = FakeGraph(
        response={"messages": [HumanMessage(content="你好"), AIMessage(content="你好，我是智办公。")]}
    )
    captured = install_fake_create_agent(monkeypatch, graph)

    def fail_factory(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("注入 llm 时不应调用 get_chat_model")

    monkeypatch.setattr(agent_module, "get_chat_model", fail_factory)
    llm = object()
    agent = OfficeAgent(None, settings=Settings(), llm=llm)

    assert captured["model"] is llm
    assert agent.run("你好").answer == "你好，我是智办公。"


def test_build_agent_factory_returns_office_agent(monkeypatch: pytest.MonkeyPatch) -> None:
    """模块级工厂 build_agent 返回 OfficeAgent，并透传递归步数配置。"""

    graph = FakeGraph(
        response={"messages": [HumanMessage(content="问题"), AIMessage(content="工厂回答")]}
    )
    install_fake_create_agent(monkeypatch, graph)

    agent = build_agent(
        None,
        settings=make_settings(AGENT_RECURSION_LIMIT=7),
        llm=object(),
    )

    assert isinstance(agent, OfficeAgent)
    result = agent.run("问题")
    assert isinstance(result, AgentResult)
    assert result.answer == "工厂回答"
    assert graph.calls[0]["config"] == {"recursion_limit": 7}


def test_config_error_during_initialization_is_deferred_to_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """配置缺失：构造不抛异常，run() 时抛带中文原因与建议的 AgentError。"""

    called = {"create_agent": False}

    def fake_create_agent(**kwargs: Any) -> FakeGraph:
        called["create_agent"] = True
        return FakeGraph()

    def broken_model(config: Any) -> Any:
        raise ConfigError(
            "大语言模型配置不完整，缺少：LLM_API_KEY",
            hint="请检查 .env 后重启应用。",
        )

    monkeypatch.setattr(agent_module, "create_agent", fake_create_agent)
    monkeypatch.setattr(agent_module, "get_chat_model", broken_model)

    agent = OfficeAgent(None, settings=Settings(), llm=None)  # 构造阶段不应抛异常
    assert called["create_agent"] is False

    with pytest.raises(AgentError) as excinfo:
        agent.run("你好")
    error = excinfo.value
    assert "智能体初始化失败" in error.message
    assert "LLM_API_KEY" in error.message
    assert "请检查 .env 后重启应用" in (error.hint or "")


def test_generic_initialization_failure_is_sanitized(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """初始化阶段未知异常：run() 抛中文 AgentError，不泄漏密钥或底层报错。"""

    def broken_create_agent(**kwargs: Any) -> FakeGraph:
        raise RuntimeError("secret-init-detail sk-very-secret-key")

    monkeypatch.setattr(agent_module, "create_agent", broken_create_agent)
    agent = OfficeAgent(None, settings=Settings(), llm=object())

    with pytest.raises(AgentError) as excinfo:
        agent.run("你好")
    error = excinfo.value
    visible = f"{error.message}\n{error.hint or ''}"
    assert "智能体初始化失败" in error.message
    assert "secret-init-detail" not in visible
    assert "sk-very-secret-key" not in visible
    assert "RuntimeError" not in visible


# ===========================================================================
# 三、消息解析：工具调用记录、顺序、content blocks、仅解析最后一条 Human 之后
# ===========================================================================
def test_run_parses_tool_calls_in_call_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """多个工具调用：记录顺序以模型发起调用顺序为准，输出按 tool_call_id 回填。"""

    graph = FakeGraph(
        response={
            "messages": [
                HumanMessage(content="帮我算 10*2 并查年假"),
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "knowledge_base",
                            "args": {"query": "年假", "extra": {"k": [1, 2]}},
                            "id": "call_kb",
                            "type": "tool_call",
                        },
                        {
                            "name": "calculator",
                            "args": {"expression": "10*2"},
                            "id": "call_calc",
                            "type": "tool_call",
                        },
                    ],
                ),
                # 故意让工具结果乱序返回，验证仍按调用顺序记录、按 id 回填输出
                tool_result("call_calc", "calculator", "计算结果：20"),
                tool_result(
                    "call_kb",
                    "knowledge_base",
                    [{"type": "text", "text": "知识库命中：10 天年假"}],
                ),
                AIMessage(content="根据知识库，入职满 3 年有 10 天年假。"),
            ]
        }
    )
    install_fake_create_agent(monkeypatch, graph)
    agent = OfficeAgent(None, settings=Settings(), llm=object())

    result = agent.run("帮我算 10*2 并查年假")

    assert result.answer == "根据知识库，入职满 3 年有 10 天年假。"
    assert [record.name for record in result.tool_calls] == ["knowledge_base", "calculator"]
    assert result.tool_calls[0].args == {"query": "年假", "extra": {"k": [1, 2]}}
    assert result.tool_calls[0].output == "知识库命中：10 天年假"
    assert result.tool_calls[1].args == {"expression": "10*2"}
    assert result.tool_calls[1].output == "计算结果：20"
    assert result.tool_call_count == 2
    assert result.sources == []


def test_run_matches_tool_message_by_name_when_id_differs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ToolMessage 的 id 与调用不一致时，按工具名回退匹配，避免记录丢失输出。"""

    graph = FakeGraph(
        response={
            "messages": [
                HumanMessage(content="1+1"),
                ai_tool_call("calculator", {"expression": "1+1"}, "call_1"),
                tool_result("not-matching-id", "calculator", "计算结果：2"),
                AIMessage(content="等于 2。"),
            ]
        }
    )
    install_fake_create_agent(monkeypatch, graph)
    agent = OfficeAgent(None, settings=Settings(), llm=object())

    result = agent.run("1+1")

    assert len(result.tool_calls) == 1
    assert result.tool_calls[0].name == "calculator"
    assert result.tool_calls[0].output == "计算结果：2"
    assert result.answer == "等于 2。"


def test_run_only_parses_messages_after_last_human(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """历史消息中的工具调用不计入本轮；只解析最后一个 HumanMessage 之后的新消息。"""

    graph = FakeGraph(
        response={
            "messages": [
                HumanMessage(content="旧问题"),
                ai_tool_call("calculator", {"expression": "1+1"}, "old_call"),
                tool_result("old_call", "calculator", "计算结果：2"),
                AIMessage(content="旧回答：2"),
                HumanMessage(content="新问题"),
                ai_tool_call("calculator", {"expression": "2+2"}, "new_call"),
                tool_result("new_call", "calculator", "计算结果：4"),
                AIMessage(content="新回答：4"),
            ]
        }
    )
    install_fake_create_agent(monkeypatch, graph)
    agent = OfficeAgent(None, settings=Settings(), llm=object())

    result = agent.run("新问题")

    assert len(result.tool_calls) == 1
    assert result.tool_calls[0].args == {"expression": "2+2"}
    assert result.tool_calls[0].output == "计算结果：4"
    assert result.answer == "新回答：4"


def test_run_extracts_answer_from_content_blocks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """AIMessage.content 为 content blocks 时只拼接文本块，忽略推理块。"""

    graph = FakeGraph(
        response={
            "messages": [
                HumanMessage(content="问题"),
                AIMessage(
                    content=[
                        {"type": "reasoning", "text": "内部推理，不应展示"},
                        {"type": "text", "text": "第一段结论"},
                        {"type": "text", "text": "第二段依据"},
                    ]
                ),
            ]
        }
    )
    install_fake_create_agent(monkeypatch, graph)
    agent = OfficeAgent(None, settings=Settings(), llm=object())

    result = agent.run("问题")

    assert result.answer == "第一段结论\n第二段依据"
    assert "内部推理" not in result.answer


@pytest.mark.parametrize(
    "final_message",
    [
        AIMessage(content=""),
        AIMessage(content="   \n  "),
        AIMessage(content=[{"type": "reasoning", "text": "只有推理块，没有正文"}]),
    ],
)
def test_run_empty_answer_raises_agent_error(
    monkeypatch: pytest.MonkeyPatch,
    final_message: AIMessage,
) -> None:
    """模型没有有效文本回答时抛中文 AgentError，并提示可切换 RAG 模式。"""

    graph = FakeGraph(
        response={"messages": [HumanMessage(content="问题"), final_message]}
    )
    install_fake_create_agent(monkeypatch, graph)
    agent = OfficeAgent(None, settings=Settings(), llm=object())

    with pytest.raises(AgentError) as excinfo:
        agent.run("问题")
    error = excinfo.value
    assert "没有返回有效回答" in error.message
    assert "RAG" in (error.hint or "")


@pytest.mark.parametrize(
    "response",
    [
        None,
        {},
        {"messages": None},
        {"messages": "oops"},
        {"messages": 123},
        {"messages": {"a": 1}},
        [],
        "not-a-dict",
    ],
)
def test_run_abnormal_output_structure_raises_agent_error(
    monkeypatch: pytest.MonkeyPatch,
    response: Any,
) -> None:
    """执行图返回结构异常时抛中文 AgentError，而不是 KeyError/TypeError。"""

    graph = FakeGraph(response=response)
    install_fake_create_agent(monkeypatch, graph)
    agent = OfficeAgent(None, settings=Settings(), llm=object())

    with pytest.raises(AgentError) as excinfo:
        agent.run("问题")
    assert "返回结果格式异常" in excinfo.value.message


# ===========================================================================
# 四、历史与问题截断
# ===========================================================================
def test_run_keeps_only_recent_history_turns(monkeypatch: pytest.MonkeyPatch) -> None:
    """只保留最近 MAX_HISTORY_TURNS 轮历史，且 role 正确映射为消息类型。"""

    graph = FakeGraph(
        response={"messages": [HumanMessage(content="当前问题"), AIMessage(content="回答")]}
    )
    install_fake_create_agent(monkeypatch, graph)
    agent = OfficeAgent(
        None, settings=make_settings(MAX_HISTORY_TURNS=2), llm=object()
    )
    history = [
        {"role": "user", "content": "u1"},
        {"role": "assistant", "content": "a1"},
        {"role": "user", "content": "u2"},
        {"role": "assistant", "content": "a2"},
        {"role": "user", "content": "u3"},
        {"role": "assistant", "content": "a3"},
    ]

    result = agent.run("当前问题", history=history)

    assert result.answer == "回答"
    sent = graph.calls[0]["inputs"]["messages"]
    assert [type(item).__name__ for item in sent] == [
        "HumanMessage",
        "AIMessage",
        "HumanMessage",
        "AIMessage",
        "HumanMessage",
    ]
    assert [item.content for item in sent] == ["u2", "a2", "u3", "a3", "当前问题"]


def test_run_filters_history_and_truncates_long_messages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """过滤非法角色、错误消息、空内容与孤立助手消息；单条超长历史被截断。"""

    graph = FakeGraph(
        response={"messages": [HumanMessage(content="当前问题"), AIMessage(content="回答")]}
    )
    install_fake_create_agent(monkeypatch, graph)
    agent = OfficeAgent(None, settings=make_settings(MAX_HISTORY_TURNS=6), llm=object())
    history: list[Any] = [
        {"role": "system", "content": "系统提示不应进入"},
        {"role": "tool", "content": "工具消息不应进入"},
        {"role": "assistant", "content": "孤立回答"},
        {"role": "user", "content": "   "},
        {"role": "assistant", "content": ""},
        {"role": "user", "content": "错误问题", "error": True},
        {"role": "assistant", "content": "错误回答", "error": True},
        "not-a-dict",
        {"role": "user", "content": "正常问题"},
        {"role": "assistant", "content": "长" * 1500},
        {"role": "user", "content": "最终问题"},
    ]

    result = agent.run("当前问题", history=history)

    assert result.answer == "回答"
    sent = graph.calls[0]["inputs"]["messages"]
    assert [type(item).__name__ for item in sent] == [
        "HumanMessage",
        "AIMessage",
        "HumanMessage",
        "HumanMessage",
    ]
    assert sent[0].content == "正常问题"
    assert sent[1].content == "长" * 999 + "…"
    assert len(sent[1].content) == 1000
    assert sent[2].content == "最终问题"
    assert sent[3].content == "当前问题"

    visible = "\n".join(item.content for item in sent)
    for marker in (
        "系统提示不应进入",
        "工具消息不应进入",
        "孤立回答",
        "错误问题",
        "错误回答",
        "not-a-dict",
    ):
        assert marker not in visible


def test_run_with_zero_history_turns_ignores_history(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """MAX_HISTORY_TURNS=0 时不带入任何历史消息。"""

    graph = FakeGraph(
        response={"messages": [HumanMessage(content="问题"), AIMessage(content="回答")]}
    )
    install_fake_create_agent(monkeypatch, graph)
    agent = OfficeAgent(None, settings=make_settings(MAX_HISTORY_TURNS=0), llm=object())

    agent.run(
        "问题",
        history=[{"role": "user", "content": "u1"}, {"role": "assistant", "content": "a1"}],
    )

    sent = graph.calls[0]["inputs"]["messages"]
    assert [item.content for item in sent] == ["问题"]


def test_run_truncates_overlong_question(monkeypatch: pytest.MonkeyPatch) -> None:
    """超长问题被截断到 2000 字符以内，避免上下文无限增长。"""

    graph = FakeGraph(
        response={"messages": [HumanMessage(content="问题"), AIMessage(content="回答")]}
    )
    install_fake_create_agent(monkeypatch, graph)
    agent = OfficeAgent(None, settings=Settings(), llm=object())
    long_question = "问" * 3000

    result = agent.run(long_question)

    assert result.answer == "回答"
    sent = graph.calls[0]["inputs"]["messages"]
    assert len(sent) == 1
    assert sent[0].content == "问" * 1999 + "…"
    assert len(sent[0].content) == 2000


@pytest.mark.parametrize("question", ["", "   ", "\n\t", None])
def test_run_empty_question_raises_without_invoking_graph(
    monkeypatch: pytest.MonkeyPatch,
    question: Any,
) -> None:
    """空问题（含纯空白与 None）在调用执行图前就抛出中文 AgentError。"""

    graph = FakeGraph(response={"messages": [AIMessage(content="不应出现")]})
    install_fake_create_agent(monkeypatch, graph)
    agent = OfficeAgent(None, settings=Settings(), llm=object())

    with pytest.raises(AgentError) as excinfo:
        agent.run(question)
    assert "请输入" in excinfo.value.message
    assert graph.calls == []


# ===========================================================================
# 五、异常处理：步数超限、鉴权、限流、超时、网络、不支持工具调用与未知异常
# ===========================================================================
def test_run_handles_graph_recursion_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """GraphRecursionError 转为中文步数超限提示，且不泄漏英文原始报错。"""

    graph = FakeGraph(
        error=GraphRecursionError(
            "Recursion limit of 5 reached without hitting a stop condition."
        )
    )
    install_fake_create_agent(monkeypatch, graph)
    agent = OfficeAgent(
        None, settings=make_settings(AGENT_RECURSION_LIMIT=5), llm=object()
    )

    with pytest.raises(AgentError) as excinfo:
        agent.run("复杂问题")

    error = excinfo.value
    assert "步数超过上限" in error.message
    assert "5" in error.message
    assert "AGENT_RECURSION_LIMIT" in (error.hint or "")
    visible = f"{error.message}\n{error.hint or ''}"
    assert "Recursion limit" not in visible
    assert isinstance(error.__cause__, GraphRecursionError)
    assert graph.calls[0]["config"] == {"recursion_limit": 5}


def test_run_converts_app_error_without_losing_message(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """执行阶段抛出的 AppError 转为 AgentError，保留中文原因与建议。"""

    graph = FakeGraph(
        error=VectorStoreError("向量库检索失败。", hint="请稍后重试或重建索引。")
    )
    install_fake_create_agent(monkeypatch, graph)
    agent = OfficeAgent(None, settings=Settings(), llm=object())

    with pytest.raises(AgentError) as excinfo:
        agent.run("问题")
    error = excinfo.value
    assert "智能体执行失败：向量库检索失败。" == error.message
    assert error.hint == "请稍后重试或重建索引。"


@pytest.mark.parametrize(
    ("exception", "expected_message", "hint_keyword", "forbidden"),
    [
        (
            RuntimeError(
                "Error code: 401 - {'error': {'message': 'Incorrect API key provided: "
                "sk-super-secret-123'}}"
            ),
            "鉴权失败",
            "LLM_API_KEY",
            "sk-super-secret-123",
        ),
        (
            AuthenticationError("invalid credentials for this account"),
            "鉴权失败",
            "LLM_API_KEY",
            "invalid credentials",
        ),
        (
            RuntimeError("This model does not support tools"),
            "不支持工具调用",
            "模型",
            "does not support tools",
        ),
        (
            RateLimitError("Rate limit reached for requests"),
            "繁忙",
            "余额",
            "Rate limit reached",
        ),
        (
            TimeoutError("Request timed out after 60s"),
            "超时",
            "LLM_TIMEOUT",
            "Request timed out",
        ),
        (
            RuntimeError(
                "Connection error: failed to establish a new connection to "
                "https://api.example.com/v1/chat"
            ),
            "无法连接",
            "LLM_BASE_URL",
            "api.example.com",
        ),
        (
            RuntimeError("some internal failure at secret-internal-host"),
            "智能体执行失败",
            "LLM_BASE_URL",
            "secret-internal-host",
        ),
    ],
)
def test_run_classifies_runtime_errors_and_hides_details(
    monkeypatch: pytest.MonkeyPatch,
    exception: BaseException,
    expected_message: str,
    hint_keyword: str,
    forbidden: str,
) -> None:
    """模型/网络/鉴权等异常翻译为中文 AgentError，且不泄漏密钥、URL 与原始报错。"""

    graph = FakeGraph(error=exception)
    install_fake_create_agent(monkeypatch, graph)
    agent = OfficeAgent(None, settings=Settings(), llm=object())

    with pytest.raises(AgentError) as excinfo:
        agent.run("问题")

    error = excinfo.value
    visible = f"{error.message}\n{error.hint or ''}"
    assert expected_message in error.message
    assert hint_keyword in (error.hint or "")
    assert forbidden not in visible
    assert "Traceback" not in visible
    assert error.__cause__ is exception


# ===========================================================================
# 六、来源收集：本轮清空、去重排序、失败不返回旧来源
# ===========================================================================
def test_run_clears_collector_and_returns_deduped_sources(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """每轮开始前清空 collector；来源按「文件 + 页码」去重并按相关度排序。"""

    collector = SourceCollector()
    collector.add(
        [
            RetrievedChunk(
                source="旧文档.md", page=1, text="上一轮遗留来源", score=0.99
            )
        ]
    )
    chunk_a = RetrievedChunk(
        source="员工手册.md", page=3, text=ANNUAL_LEAVE_TEXT, score=0.873
    )
    chunk_a_low = RetrievedChunk(
        source="员工手册.md", page=3, text="同页低分片段", score=0.300
    )
    chunk_b = RetrievedChunk(
        source="差旅与费用报销制度.docx", page=0, text=HOTEL_TEXT, score=0.612
    )
    additions: list[list[RetrievedChunk]] = [[chunk_a, chunk_a_low, chunk_b], []]
    counter = {"index": 0}

    def on_invoke() -> None:
        """模拟工具执行：在 invoke 期间把命中块写入 collector。"""

        collector.add(additions[counter["index"]])
        counter["index"] += 1

    graph = FakeGraph(
        response={
            "messages": [HumanMessage(content="问题"), AIMessage(content="回答")]
        },
        on_invoke=on_invoke,
    )
    install_fake_create_agent(monkeypatch, graph)
    agent = OfficeAgent(
        None, settings=Settings(), llm=object(), collector=collector
    )

    first = agent.run("年假规定是什么？")

    assert [source.source for source in first.sources] == [
        "员工手册.md",
        "差旅与费用报销制度.docx",
    ]
    assert first.sources[0].page == 3
    assert first.sources[0].score == 0.873
    assert first.sources[0].snippet == ANNUAL_LEAVE_TEXT
    assert first.sources[1].page == 0
    assert first.sources[1].page_text == "未分页"
    assert first.sources[1].snippet == HOTEL_TEXT
    assert all(source.source != "旧文档.md" for source in first.sources)
    assert "同页低分片段" not in first.sources[0].snippet

    # 第二轮不再产生新来源：上一轮来源必须已被清空
    second = agent.run("再问一次")
    assert second.sources == []
    assert len(collector) == 0
    assert second.tool_calls == []


def test_run_does_not_return_stale_sources_when_run_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """执行失败时抛 AgentError，不返回上一轮遗留来源。"""

    collector = SourceCollector()
    collector.add(
        [RetrievedChunk(source="旧文档.md", page=1, text="旧内容", score=0.9)]
    )
    graph = FakeGraph(error=RuntimeError("模型服务异常"))
    install_fake_create_agent(monkeypatch, graph)
    agent = OfficeAgent(
        None, settings=Settings(), llm=object(), collector=collector
    )

    with pytest.raises(AgentError):
        agent.run("问题")
    assert len(collector) == 0


# ===========================================================================
# 七、工具参数安全序列化与数据结构
# ===========================================================================
def test_serialize_tool_args_normal_and_raw_inputs() -> None:
    """常规 dict 原样保留；None/空串为空 dict；JSON 字符串解析；其他类型放入 raw。"""

    args = {"query": "年假", "nested": {"a": 1, "b": [1, 2]}, "flag": True, "ratio": 0.5}
    assert serialize_tool_args(args) == args
    assert serialize_tool_args(None) == {}
    assert serialize_tool_args({}) == {}
    assert serialize_tool_args("") == {}
    assert serialize_tool_args('{"query": "年假"}') == {"query": "年假"}
    assert serialize_tool_args("not json") == {"raw": "not json"}
    assert serialize_tool_args([1, 2]) == {"raw": [1, 2]}


def test_serialize_tool_args_is_json_safe_and_bounded() -> None:
    """非有限浮点数、未知对象、超长字符串、超多元素与超深嵌套都被安全处理。"""

    safe = serialize_tool_args(
        {
            "long": "长" * 800,
            "nan": float("nan"),
            "inf": float("inf"),
            "obj": object(),
            "deep": {"a": {"b": {"c": {"d": {"e": 1}}}}},
            "many": list(range(30)),
        }
    )

    # 结果必须可被 JSON 序列化（界面展示 / 日志记录都依赖这一点）
    dumped = json.dumps(safe, ensure_ascii=False)
    assert "长" in dumped

    assert safe["long"] == "长" * 499 + "…"
    assert len(safe["long"]) == 500
    assert safe["nan"] == "nan"
    assert safe["inf"] == "inf"
    assert safe["obj"] == "<object>"
    assert len(safe["many"]) == 20
    assert safe["deep"] == {"a": {"b": {"c": {"d": "<dict>"}}}}

    wide = serialize_tool_args({f"k{index}": index for index in range(25)})
    assert len(wide) == 20
    assert list(wide)[0] == "k0"
    assert list(wide)[-1] == "k19"


def test_result_dataclasses_defaults_and_helpers() -> None:
    """AgentResult / ToolCallRecord 字段与辅助属性符合约定。"""

    record = ToolCallRecord(name="calculator", args={"expression": "1+1"}, output="计算结果：2")
    minimal = AgentResult(answer="答案")
    assert minimal.tool_calls == []
    assert minimal.sources == []
    assert minimal.tool_call_count == 0

    full = AgentResult(
        answer="答案",
        tool_calls=[record],
        sources=[SourceRef(source="员工手册.md", page=3, snippet="片段", score=0.8)],
    )
    assert full.tool_call_count == 1
    assert full.tool_calls[0] is record
    assert full.sources[0].source == "员工手册.md"
    assert full.sources[0].page_text == "第 3 页"


# ===========================================================================
# 八、真实 create_agent + 本地假 ChatModel 的端到端验证（不访问外网）
# ===========================================================================
def test_real_agent_executes_tools_and_collects_sources() -> None:
    """真实 create_agent 走通工具循环：多工具调用、来源收集、系统提示词传递。"""

    retriever = FakeRetriever(sample_chunks())
    first_reply = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "knowledge_base",
                "args": {"query": "年假"},
                "id": "call_kb",
                "type": "tool_call",
            },
            {
                "name": "calculator",
                "args": {"expression": "10 * 2"},
                "id": "call_calc",
                "type": "tool_call",
            },
        ],
    )
    model = RecordingFakeChatModel(
        messages=iter(
            [first_reply, AIMessage(content="根据员工手册，入职满 3 年有 10 天年假。")]
        )
    )
    agent = OfficeAgent(retriever, settings=Settings(), llm=model)

    result = agent.run("入职满 3 年的员工有几天年假？")

    assert result.answer == "根据员工手册，入职满 3 年有 10 天年假。"
    assert [record.name for record in result.tool_calls] == ["knowledge_base", "calculator"]

    kb_record = result.tool_calls[0]
    assert kb_record.args == {"query": "年假"}
    assert "知识库检索结果" in kb_record.output
    assert "来源：员工手册.md（第 3 页）" in kb_record.output
    assert "相关度：87%" in kb_record.output
    assert ANNUAL_LEAVE_TEXT in kb_record.output

    calc_record = result.tool_calls[1]
    assert calc_record.args == {"expression": "10 * 2"}
    assert calc_record.output == "计算结果：20"

    # 检索器返回两条命中：来源按相关度排序，页码与未分页信息均被保留
    assert [source.source for source in result.sources] == [
        "员工手册.md",
        "差旅与费用报销制度.docx",
    ]
    assert result.sources[0].page == 3
    assert result.sources[0].score == 0.873
    assert result.sources[0].snippet == ANNUAL_LEAVE_TEXT
    assert result.sources[1].page == 0
    assert result.sources[1].page_text == "未分页"
    assert result.sources[1].snippet == HOTEL_TEXT
    assert retriever.calls == [{"query": "年假", "top_k": 4}]

    # 真实 create_agent 的 bind_tools 收到了全部 4 个工具，模型看到了系统提示词
    assert model.bound_tools == [
        "knowledge_base",
        "web_search",
        "calculator",
        "current_time",
    ]
    assert len(model.seen_messages) == 2
    first_call = model.seen_messages[0]
    assert isinstance(first_call[0], SystemMessage)
    assert first_call[0].content == AGENT_SYSTEM_PROMPT
    assert isinstance(first_call[1], HumanMessage)
    assert first_call[1].content == "入职满 3 年的员工有几天年假？"
    second_call = model.seen_messages[1]
    tool_outputs = [
        message.content for message in second_call if isinstance(message, ToolMessage)
    ]
    assert "计算结果：20" in tool_outputs
    assert any("来源：员工手册.md（第 3 页）" in text for text in tool_outputs)


def test_real_agent_passes_history_explicitly_without_checkpointer_state() -> None:
    """真实 create_agent 无 checkpointer：第二轮只看到显式传入的历史，不残留上一轮工具消息。"""

    model = RecordingFakeChatModel(
        messages=iter(
            [
                ai_tool_call("calculator", {"expression": "6*7"}, "call_1"),
                AIMessage(content="等于 42。"),
                AIMessage(content="等于 64。"),
            ]
        )
    )
    agent = OfficeAgent(None, settings=Settings(), llm=model)

    first = agent.run("6*7 等于多少？")

    assert first.answer == "等于 42。"
    assert len(first.tool_calls) == 1
    assert first.tool_calls[0].output == "计算结果：42"
    assert len(model.seen_messages) == 2
    assert [type(item).__name__ for item in model.seen_messages[0]] == [
        "SystemMessage",
        "HumanMessage",
    ]

    second = agent.run(
        "那 8*8 呢？",
        history=[
            {"role": "user", "content": "6*7 等于多少？"},
            {"role": "assistant", "content": "等于 42。"},
        ],
    )

    assert second.answer == "等于 64。"
    assert second.tool_calls == []
    assert second.sources == []
    # 第二轮首次模型调用：系统提示词 + 显式历史 + 当前问题；不含上一轮 ToolMessage
    assert len(model.seen_messages) == 3
    third_call = model.seen_messages[2]
    assert [type(item).__name__ for item in third_call] == [
        "SystemMessage",
        "HumanMessage",
        "AIMessage",
        "HumanMessage",
    ]
    assert [item.content for item in third_call[1:]] == [
        "6*7 等于多少？",
        "等于 42。",
        "那 8*8 呢？",
    ]
    assert not any(isinstance(item, ToolMessage) for item in third_call)


def test_real_agent_recursion_limit_raises_agent_error() -> None:
    """真实 create_agent 持续调用工具时触发 GraphRecursionError，转为中文 AgentError。"""

    looping_calls = (
        ai_tool_call("calculator", {"expression": "1+1"}, f"call_{index}")
        for index in itertools.count()
    )
    model = RecordingFakeChatModel(messages=looping_calls)
    agent = OfficeAgent(
        None, settings=make_settings(AGENT_RECURSION_LIMIT=5), llm=model
    )

    with pytest.raises(AgentError) as excinfo:
        agent.run("无限调用工具")

    error = excinfo.value
    assert "步数超过上限" in error.message
    assert "5" in error.message
    assert "AGENT_RECURSION_LIMIT" in (error.hint or "")
    assert "Recursion limit" not in f"{error.message}\n{error.hint or ''}"


def test_real_agent_empty_final_answer_raises_agent_error() -> None:
    """真实 create_agent 返回空文本回答时，run() 抛中文 AgentError。"""

    model = RecordingFakeChatModel(messages=iter([AIMessage(content="")]))
    agent = OfficeAgent(None, settings=Settings(), llm=model)

    with pytest.raises(AgentError) as excinfo:
        agent.run("你好")
    assert "没有返回有效回答" in excinfo.value.message
