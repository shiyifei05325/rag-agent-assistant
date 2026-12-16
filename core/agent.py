"""Agent 构建与执行：基于 LangGraph 的工具调用智能体。

设计要点：
1. 使用现代 LangChain 1.x 的 ``langchain.agents.create_agent`` 构建工具调用循环，
   不使用已过时的 ``create_tool_calling_agent`` / ``AgentExecutor``；
2. **不传 checkpointer**：多轮上下文由调用方通过 ``history`` 显式传入，
   保证 RAG 与 Agent 两种模式共用同一份会话历史，服务端不保存会话状态；
3. 只解析「最后一个 HumanMessage 之后」的新消息，避免历史消息中的工具调用
   被重复计入本轮工具记录；
4. 所有失败（步数超限、鉴权、限流、网络、模型不支持工具调用、空回答等）
   都转换为面向用户的中文 ``AgentError``，不向页面泄漏密钥或底层报错细节。
"""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langgraph.errors import GraphRecursionError

from config import Settings, settings
from core.exceptions import AgentError, AppError
from core.llm import get_chat_model
from core.sources import SourceCollector, SourceRef
from core.tools import build_tools

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Agent 系统提示词：必须与「项目一键生成提示词.md」第六节完全一致（含所有标点与换行）
# ---------------------------------------------------------------------------
AGENT_SYSTEM_PROMPT = """# 角色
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

# ---------------------------------------------------------------------------
# 上下文与记录限制
# ---------------------------------------------------------------------------
# 单次问题最大字符数，超长时截断，避免上下文无限增长
MAX_QUESTION_CHARS = 2000
# 历史单条消息最大字符数，超长时截断
MAX_HISTORY_MESSAGE_CHARS = 1000
# 单次回答最多返回的知识库来源条数（按文件 + 页码去重后）
MAX_SOURCES = 20
# 递归步数上限的兜底默认值（与 Settings 默认值保持一致）
DEFAULT_RECURSION_LIMIT = 25
# 工具调用参数序列化的安全限制
MAX_ARG_STRING_CHARS = 500
MAX_ARG_ITEMS = 20
MAX_ARG_DEPTH = 4
# 作为最终回答文本提取的 content block 类型
_TEXT_BLOCK_TYPES = frozenset({"text", "text_delta", "output_text", "input_text"})


# ---------------------------------------------------------------------------
# 结果数据结构
# ---------------------------------------------------------------------------
@dataclass
class ToolCallRecord:
    """一次工具调用的记录，供界面展示 Agent 的推理与执行过程。"""

    name: str
    args: dict[str, Any]
    output: str


@dataclass
class AgentResult:
    """Agent 一次回答的完整结果。"""

    answer: str
    tool_calls: list[ToolCallRecord] = field(default_factory=list)
    sources: list[SourceRef] = field(default_factory=list)

    @property
    def tool_call_count(self) -> int:
        """本轮工具调用次数，便于界面与日志统计。"""

        return len(self.tool_calls)


# ---------------------------------------------------------------------------
# 文本与消息处理
# ---------------------------------------------------------------------------
def _clip_text(text: str, limit: int) -> str:
    """按字符数截断文本（保留原有换行），超长时追加省略号。"""

    value = (text or "").strip()
    if limit <= 0:
        return ""
    if len(value) <= limit:
        return value
    return value[: limit - 1].rstrip() + "…"


def _message_text(message: Any) -> str:
    """提取消息纯文本，兼容 ``content`` 为字符串或 content blocks 列表。

    content blocks 只提取文本块（``type`` 为 text / text_delta / output_text 等），
    忽略工具调用块、推理块等非回答内容，避免把推理过程当作最终答案。
    """

    content = getattr(message, "content", "")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                text = block.strip()
                if text:
                    parts.append(text)
                continue
            if isinstance(block, Mapping):
                block_type = str(block.get("type") or "").strip().lower()
                if block_type and block_type not in _TEXT_BLOCK_TYPES:
                    continue
                text = block.get("text")
                if isinstance(text, str) and text.strip():
                    parts.append(text.strip())
        return "\n".join(parts)
    if content is None:
        return ""
    return str(content).strip()


def _messages_after_last_human(messages: Sequence[Any]) -> list[Any]:
    """只返回最后一个 HumanMessage 之后的新消息。

    ``create_agent`` 返回的 ``messages`` 包含本次传入的全部历史消息与当前问题；
    历史里可能带有上一轮的工具调用，若全部解析会污染本轮工具记录。
    """

    last_human_index = -1
    for index, message in enumerate(messages):
        if isinstance(message, HumanMessage):
            last_human_index = index
    return list(messages[last_human_index + 1 :])


# ---------------------------------------------------------------------------
# 工具调用参数的安全序列化
# ---------------------------------------------------------------------------
def _json_safe(value: Any, *, depth: int = 0) -> Any:
    """把任意对象转换为可 JSON 序列化的安全值。

    限制嵌套深度、容器元素数量与字符串长度，避免模型传入异常参数时
    造成界面渲染缓慢或记录体积失控。
    """

    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if isinstance(value, str):
        return _clip_text(value, MAX_ARG_STRING_CHARS)
    if depth >= MAX_ARG_DEPTH:
        return f"<{type(value).__name__}>"
    if isinstance(value, Mapping):
        result: dict[str, Any] = {}
        for index, (key, item) in enumerate(value.items()):
            if index >= MAX_ARG_ITEMS:
                break
            result[str(key)] = _json_safe(item, depth=depth + 1)
        return result
    if isinstance(value, (list, tuple, set, frozenset)):
        items = list(value)
        return [_json_safe(item, depth=depth + 1) for item in items[:MAX_ARG_ITEMS]]
    return f"<{type(value).__name__}>"


def serialize_tool_args(args: Any) -> dict[str, Any]:
    """把工具调用参数整理为可 JSON 序列化的 dict。

    - 正常情况（dict）逐项安全转换；
    - 少数模型会把参数序列化成 JSON 字符串，这里尝试解析为 dict；
    - 其他异常类型统一放入 ``{"raw": ...}``，保证记录可展示、可序列化。
    """

    if args is None:
        return {}
    if isinstance(args, Mapping):
        result: dict[str, Any] = {}
        for index, (key, item) in enumerate(args.items()):
            if index >= MAX_ARG_ITEMS:
                break
            result[str(key)] = _json_safe(item)
        return result
    if isinstance(args, str):
        text = args.strip()
        if not text:
            return {}
        try:
            parsed = json.loads(text)
        except (TypeError, ValueError):
            return {"raw": _clip_text(text, MAX_ARG_STRING_CHARS)}
        if isinstance(parsed, Mapping):
            result = {}
            for index, (key, item) in enumerate(parsed.items()):
                if index >= MAX_ARG_ITEMS:
                    break
                result[str(key)] = _json_safe(item)
            return result
        return {"raw": _json_safe(parsed)}
    return {"raw": _json_safe(args)}


def _collect_tool_calls(messages: Sequence[Any]) -> list[ToolCallRecord]:
    """从本轮新消息中组装工具调用记录。

    - 以 ``AIMessage.tool_calls`` 的顺序建立记录，保证与模型发起调用的顺序一致；
    - 用 ``ToolMessage.tool_call_id`` 回填对应输出；缺失 id 时按工具名顺序匹配；
    - 找不到对应调用的 ``ToolMessage`` 会单独追加一条记录，避免丢失执行信息。
    """

    records: list[ToolCallRecord] = []
    by_id: dict[str, ToolCallRecord] = {}
    by_name: dict[str, list[ToolCallRecord]] = {}
    filled: set[int] = set()

    for message in messages:
        if isinstance(message, AIMessage):
            for call in message.tool_calls or []:
                if not isinstance(call, Mapping):
                    continue
                name = str(call.get("name") or "未知工具")
                record = ToolCallRecord(
                    name=name,
                    args=serialize_tool_args(call.get("args")),
                    output="",
                )
                records.append(record)
                by_name.setdefault(name, []).append(record)
                call_id = call.get("id")
                if call_id:
                    by_id[str(call_id)] = record
            continue

        if isinstance(message, ToolMessage):
            output = _message_text(message)
            call_id = str(getattr(message, "tool_call_id", "") or "")
            name = str(getattr(message, "name", "") or "未知工具")
            record = by_id.get(call_id) if call_id else None
            if record is None:
                # 兼容缺少 id 或顺序异常的情况：取同名且尚未回填输出的第一条记录
                for candidate in by_name.get(name, []):
                    if id(candidate) not in filled:
                        record = candidate
                        break
            if record is None:
                record = ToolCallRecord(name=name, args={}, output=output)
                records.append(record)
                by_name.setdefault(name, []).append(record)
            else:
                record.output = output
            filled.add(id(record))

    return records


def _extract_answer(messages: Sequence[Any]) -> str:
    """取最后一条非空 AIMessage 的文本作为最终回答；没有则返回空字符串。"""

    for message in reversed(messages):
        if isinstance(message, AIMessage):
            text = _message_text(message)
            if text:
                return text
    return ""


# ---------------------------------------------------------------------------
# 历史消息整理
# ---------------------------------------------------------------------------
def _normalize_history(
    history: Any,
    config: Settings,
) -> list[tuple[str, str]]:
    """过滤并截取最近若干轮对话历史，返回 ``(role, content)`` 列表。

    规则：
    - 只保留 role 为 user / assistant 的消息，跳过 system、tool、未知角色；
    - 跳过带 ``error=True`` 标记的消息（界面错误提示不能当作事实带入模型）；
    - 跳过空内容消息；单条消息超长时截断为 ``MAX_HISTORY_MESSAGE_CHARS``；
    - 只保留最近 ``MAX_HISTORY_TURNS`` 轮（每轮按「用户 + 助手」两条消息估算）；
    - 截取后若以助手消息开头，说明该轮缺少对应用户问题，丢弃这条孤立回答。
    """

    if history is None or isinstance(history, (str, bytes)):
        return []
    try:
        items = list(history)
    except TypeError:
        return []
    try:
        max_turns = max(0, int(getattr(config, "MAX_HISTORY_TURNS", 0) or 0))
    except (TypeError, ValueError):
        max_turns = 0
    if max_turns <= 0:
        return []

    cleaned: list[tuple[str, str]] = []
    for item in items:
        if not isinstance(item, Mapping):
            continue
        role = str(item.get("role", "") or "").strip().lower()
        if role not in {"user", "assistant"}:
            continue
        if item.get("error"):
            continue
        content = item.get("content", "")
        if not isinstance(content, str):
            content = "" if content is None else str(content)
        content = _clip_text(content, MAX_HISTORY_MESSAGE_CHARS)
        if not content:
            continue
        cleaned.append((role, content))

    if not cleaned:
        return []
    kept = cleaned[-(max_turns * 2) :]
    while kept and kept[0][0] != "user":
        kept.pop(0)
    return kept


def _build_history_messages(history: Any, config: Settings) -> list[BaseMessage]:
    """把会话历史转换为 LangChain 消息对象，供本次 Agent 调用使用。"""

    messages: list[BaseMessage] = []
    for role, content in _normalize_history(history, config):
        if role == "user":
            messages.append(HumanMessage(content=content))
        else:
            messages.append(AIMessage(content=content))
    return messages


# ---------------------------------------------------------------------------
# 异常翻译
# ---------------------------------------------------------------------------
def _recursion_limit(config: Settings) -> int:
    """读取递归步数上限；非法或过小的值回退为默认值。"""

    try:
        value = int(getattr(config, "AGENT_RECURSION_LIMIT", DEFAULT_RECURSION_LIMIT))
    except (TypeError, ValueError):
        return DEFAULT_RECURSION_LIMIT
    if value < 2:
        return DEFAULT_RECURSION_LIMIT
    return value


def _describe_runtime_error(exc: BaseException) -> tuple[str, str]:
    """把模型/网络/鉴权等底层异常翻译为中文提示与排查建议。

    只依据异常类型名与关键字做分类，不把原始异常文本拼进返回值，
    避免把 API Key、请求 URL 等敏感信息带到页面。
    """

    name = type(exc).__name__.lower()
    text = str(exc).lower()
    combined = f"{name} {text}"

    # 1) 模型不支持工具调用（Function Calling）
    tool_keywords = (
        "does not support tool",
        "doesn't support tool",
        "not support tool",
        "tools are not supported",
        "tools is not supported",
        "tools not supported",
        "tool calls are not supported",
        "tool calling is not supported",
        "tool_choice",
        "tool choice",
        "function calling is not supported",
        "does not support function calling",
        "unsupported tool",
        "model does not support tools",
    )
    if any(keyword in combined for keyword in tool_keywords):
        return (
            "当前模型不支持工具调用（Function Calling），无法执行 Agent 任务。",
            "请更换支持工具调用的模型（如 DeepSeek-Chat、通义千问、智谱 GLM 等），"
            "或在 RAG 模式下提问。",
        )

    # 2) 鉴权失败
    auth_keywords = (
        "invalid api key",
        "incorrect api key",
        "invalid_api_key",
        "missing api key",
        "no api key",
        "api key is required",
        "authentication",
        "unauthorized",
        "permission denied",
        "permissiondenied",
        "invalid token",
        "access denied",
        "401 unauthorized",
        "status code: 401",
        "error code: 401",
    )
    if name in {"authenticationerror", "permissiondeniederror", "unauthorizederror"} or any(
        keyword in combined for keyword in auth_keywords
    ):
        return (
            "模型服务鉴权失败：API Key 无效或没有访问权限。",
            "请检查 .env 中的 LLM_API_KEY 是否有效、账户是否有权限调用该模型，"
            "修改后重启应用。",
        )

    # 3) 限流或额度不足
    rate_keywords = (
        "rate limit",
        "rate_limit",
        "ratelimit",
        "too many requests",
        "429",
        "quota",
        "insufficient balance",
        "insufficient_quota",
        "余额不足",
        "billing",
        "overloaded",
    )
    if name == "ratelimiterror" or any(
        keyword in combined for keyword in rate_keywords
    ):
        return (
            "模型服务繁忙或额度不足，请稍后重试。",
            "请稍后重试，并检查模型账户余额、配额与并发限制。",
        )

    # 4) 超时
    if isinstance(exc, TimeoutError) or any(
        keyword in combined for keyword in ("timeout", "timed out", "deadline exceeded")
    ):
        return (
            "模型响应超时，请稍后重试。",
            "请稍后重试，或检查网络连接、代理设置与 .env 中的 LLM_TIMEOUT 配置。",
        )

    # 5) 连接失败 / 网络不可用
    connection_keywords = (
        "connection",
        "connecterror",
        "failed to establish",
        "max retries exceeded",
        "network",
        "unreachable",
        "name or service not known",
        "getaddrinfo",
        "dns",
        "ssl",
        "proxy",
        "connection reset",
        "broken pipe",
    )
    if name in {"apiconnectionerror", "connectionerror", "connectionreseterror"} or any(
        keyword in combined for keyword in connection_keywords
    ):
        return (
            "无法连接模型服务，请检查网络后重试。",
            "请检查网络连接、代理设置与 .env 中的 LLM_BASE_URL 是否正确。",
        )

    # 6) 其他未知异常
    return (
        "智能体执行失败，请稍后重试。",
        "请检查 LLM_BASE_URL、LLM_API_KEY、LLM_MODEL 是否正确，账户是否有余额，"
        "以及网络是否可用；若问题持续出现，可切换到 RAG 模式。",
    )


# ---------------------------------------------------------------------------
# 智能体
# ---------------------------------------------------------------------------
class OfficeAgent:
    """Office Agent：封装 LangGraph 工具调用循环、历史管理与结果解析。

    构造时即尝试通过 ``create_agent`` 构建执行图；若配置缺失或构建失败，
    构造不会抛出异常，而是在 ``run()`` 时抛出中文 ``AgentError``，
    方便 Streamlit 页面在任意时机创建实例而不崩溃。
    """

    def __init__(
        self,
        retriever: Any = None,
        *,
        settings: Settings = settings,
        llm: Any = None,
        collector: SourceCollector | None = None,
    ) -> None:
        """初始化智能体。

        参数：
            retriever: 知识库检索器（需提供 ``search(query, top_k=...)``）；可为 None。
            settings: 配置；决定递归步数上限、历史轮数与工具参数。
            llm: 可注入的对话模型（测试用）；默认按配置构造 ChatOpenAI。
            collector: 来源收集器；默认新建独立实例，同一实例跨轮复用。
        """

        self.settings = settings
        self.retriever = retriever
        self.collector = collector if collector is not None else SourceCollector()
        self._llm = llm
        self._graph: Any = None
        self._init_error: Exception | None = None
        try:
            self._graph = self._create_graph()
        except Exception as exc:  # noqa: BLE001 - 初始化失败延迟到 run() 报告
            self._init_error = exc
            logger.warning(
                "智能体初始化失败，将在提问时向用户报告（%s）",
                type(exc).__name__,
                exc_info=True,
            )

    # -- 构建 ---------------------------------------------------------------
    def _create_graph(self) -> Any:
        """构建 LangGraph 执行图：不传 checkpointer，历史完全由调用方显式传入。"""

        model = self._llm if self._llm is not None else get_chat_model(self.settings)
        tools = build_tools(self.retriever, self.collector, config=self.settings)
        return create_agent(
            model=model,
            tools=tools,
            system_prompt=AGENT_SYSTEM_PROMPT,
        )

    def _initialization_error(self, exc: Exception) -> AgentError:
        """把初始化阶段的异常转换为中文 AgentError，不泄漏底层细节。"""

        if isinstance(exc, AgentError):
            return exc
        if isinstance(exc, AppError):
            # ConfigError 等自带面向用户的中文提示，可安全展示
            hint = exc.hint or (
                "请检查项目根目录下的 .env 配置（LLM_BASE_URL、LLM_API_KEY、LLM_MODEL）"
                "后重启应用。"
            )
            return AgentError(f"智能体初始化失败：{exc.message}", hint=hint)
        return AgentError(
            "智能体初始化失败，请检查模型配置与运行环境后重试。",
            hint="请确认 .env 中 LLM_BASE_URL、LLM_API_KEY、LLM_MODEL 配置正确，"
            "并已安装 requirements.txt 中的依赖。",
        )

    def _ensure_graph(self) -> Any:
        """返回已构建的执行图；初始化失败时抛出中文 AgentError。"""

        if self._init_error is not None:
            raise self._initialization_error(self._init_error)
        if self._graph is None:
            raise AgentError(
                "智能体尚未完成初始化，请稍后重试。",
                hint="请检查 .env 中的 LLM_* 配置后重启应用。",
            )
        return self._graph

    # -- 对外主入口 ---------------------------------------------------------
    def run(
        self,
        question: str,
        history: Sequence[Mapping[str, str]] | None = None,
    ) -> AgentResult:
        """执行一次 Agent 问答。

        参数：
            question: 用户当前问题（不含历史）。
            history: 之前的会话历史（**不含当前问题**），元素形如
                ``{"role": "user"|"assistant", "content": "..."}``；
                非法角色与错误消息会被过滤，只保留最近 ``MAX_HISTORY_TURNS`` 轮。

        返回：
            ``AgentResult``：最终回答、按调用顺序排列的工具调用记录、
            本轮通过 knowledge_base 命中的来源列表。

        异常：
            ``AgentError``：问题为空、初始化失败、步数超限、模型/网络/鉴权异常、
            返回结构异常或没有有效回答时抛出；消息均为中文且不包含密钥。
        """

        raw_question = question if isinstance(question, str) else ""
        question_text = _clip_text(raw_question, MAX_QUESTION_CHARS)
        if not question_text:
            raise AgentError(
                "请输入您想咨询的问题后再发送。",
                hint="例如：「入职满 3 年的员工有几天年假？」或「帮我计算 550*2+100*3」。",
            )

        # 本轮开始前清空来源收集器，保证 sources 只包含本轮检索结果
        self.collector.clear()
        graph = self._ensure_graph()

        # 历史 + 当前问题显式传入；不依赖 checkpointer，服务端不保留会话状态
        history_messages = _build_history_messages(history, self.settings)
        messages: list[BaseMessage] = [*history_messages, HumanMessage(content=question_text)]
        recursion_limit = _recursion_limit(self.settings)

        try:
            output = graph.invoke(
                {"messages": messages},
                config={"recursion_limit": recursion_limit},
            )
        except AgentError:
            raise
        except GraphRecursionError as exc:
            logger.warning("Agent 达到递归步数上限 %s，已停止本次执行", recursion_limit)
            raise AgentError(
                f"智能体执行步数超过上限（{recursion_limit} 步），已停止本次任务。",
                hint="请把问题拆解成更小的子问题后重试，或在 .env 中适当调大 "
                "AGENT_RECURSION_LIMIT。",
            ) from exc
        except AppError as exc:
            logger.warning("Agent 执行中断（已知错误）：%s", exc.message)
            raise AgentError(
                f"智能体执行失败：{exc.message}",
                hint=exc.hint or "请稍后重试，或检查配置后重试。",
            ) from exc
        except Exception as exc:  # noqa: BLE001 - 统一转为中文 AgentError，页面不崩溃
            logger.exception("Agent 执行失败")
            message, hint = _describe_runtime_error(exc)
            raise AgentError(message, hint=hint) from exc

        # 校验返回结构：正常应为 {"messages": [...]}
        raw_messages = output.get("messages") if isinstance(output, Mapping) else None
        if raw_messages is None or isinstance(raw_messages, (str, bytes, Mapping)):
            logger.warning("Agent 返回了无法识别的结果结构（%s）", type(output).__name__)
            raise AgentError(
                "智能体返回结果格式异常，暂时无法展示回答。",
                hint="请稍后重试；若问题持续出现，请检查模型与 LangGraph 版本是否符合 "
                "requirements.txt。",
            )
        try:
            message_list = list(raw_messages)
        except TypeError:
            logger.warning("Agent 返回的 messages 字段不可遍历（%s）", type(raw_messages).__name__)
            raise AgentError(
                "智能体返回结果格式异常，暂时无法展示回答。",
                hint="请稍后重试；若问题持续出现，请检查模型与 LangGraph 版本是否符合 "
                "requirements.txt。",
            ) from None

        # 只解析最后一个 HumanMessage 之后的新消息，避免历史工具调用混入本轮
        new_messages = _messages_after_last_human(message_list)
        tool_calls = _collect_tool_calls(new_messages)
        answer = _extract_answer(new_messages)
        if not answer:
            logger.warning(
                "Agent 未返回有效回答：本轮新消息 %d 条，工具调用 %d 次",
                len(new_messages),
                len(tool_calls),
            )
            raise AgentError(
                "模型没有返回有效回答，请稍后重试。",
                hint="可能是模型响应异常、上下文过长或模型不支持工具调用；"
                "可尝试缩短问题、更换模型，或切换到 RAG 模式。",
            )

        sources = self.collector.sources(limit=MAX_SOURCES)
        logger.info(
            "Agent 回答完成：工具调用 %d 次，来源 %d 条", len(tool_calls), len(sources)
        )
        return AgentResult(answer=answer, tool_calls=tool_calls, sources=sources)


def build_agent(
    retriever: Any = None,
    *,
    settings: Settings = settings,
    llm: Any = None,
    collector: SourceCollector | None = None,
) -> OfficeAgent:
    """模块级工厂：构造 OfficeAgent。

    参数：
        retriever: 知识库检索器；可为 None。
        settings: 配置，默认使用全局 settings。
        llm: 可注入的对话模型（测试用）；默认按配置构造 ChatOpenAI。
        collector: 可选的来源收集器；默认由 OfficeAgent 新建。

    返回：
        OfficeAgent 实例。配置缺失时不会在此抛异常，而是在 ``run()`` 时
        以中文 ``AgentError`` 报告。
    """

    return OfficeAgent(
        retriever,
        settings=settings,
        llm=llm,
        collector=collector,
    )


__all__ = [
    "AGENT_SYSTEM_PROMPT",
    "AgentResult",
    "OfficeAgent",
    "ToolCallRecord",
    "build_agent",
    "serialize_tool_args",
]
