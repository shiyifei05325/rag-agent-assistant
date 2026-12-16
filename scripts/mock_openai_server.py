"""本地 OpenAI 兼容 Mock 服务（仅用于离线联调、自动化测试与界面截图）。

重要说明：
- 这不是大模型，只根据脚本规则返回固定话术与哈希向量，**不代表真实 AI 能力**；
- 生产使用请把 .env 指向 DeepSeek / 硅基流动 / 智谱等真实服务；
- 它实现了两个最小接口：
    POST /v1/chat/completions  —— 支持 tool_calls，用于验证 Agent 多步工具循环；
    POST /v1/embeddings        —— 字符 bigram 哈希向量，用于验证 RAG 检索链路。

用法：
    python scripts/mock_openai_server.py --port 8765
然后把 .env 中 LLM_BASE_URL 与 EMBED_BASE_URL 都改为 http://127.0.0.1:8765/v1，
LLM_API_KEY / EMBED_API_KEY 填任意非占位字符串（例如 mock-key），即可离线体验界面。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import re
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlparse

logger = logging.getLogger("mock_openai_server")

EMBED_DIM = 128
_CALL_SEQ = 0

# 少量主题关键词占用独立维度，让离线演示的检索结果与问题主题一致。
# 真实语义检索由生产 Embedding 模型完成，这里只是 Mock 的近似实现。
_TOPIC_KEYWORDS = (
    "年假",
    "司龄",
    "入职",
    "试用",
    "转正",
    "病假",
    "事假",
    "加班",
    "考勤",
    "离职",
    "工资",
    "住宿",
    "差旅",
    "出差",
    "报销",
    "伙食",
    "市内交通",
    "补贴",
    "发票",
    "超标",
    "上海",
    "北京",
    "广州",
    "深圳",
    "AI",
    "人工智能",
    "VPN",
    "密码",
    "数据",
    "信息安全",
    "报修",
    "工单",
    "保密",
    "材料",
    "时限",
)
_TOPIC_DIM = len(_TOPIC_KEYWORDS)
_HASH_DIM = EMBED_DIM - _TOPIC_DIM


# ---------------------------------------------------------------------------
# 确定性向量：中文按字符 bigram 哈希，英文/数字按单词哈希，再做 L2 归一化
# 目的只是让同主题文本在余弦相似度下更接近，从而跑通检索链路。
# ---------------------------------------------------------------------------
def embed_text(text: str) -> list[float]:
    """生成确定性的 128 维向量。"""

    vector = [0.0] * EMBED_DIM
    raw = text or ""
    compact = re.sub(r"\s+", "", raw)
    lowered = raw.lower()

    # 主题词加权：同一主题的查询与文档块会在相同维度上得到较高点积
    for position, keyword in enumerate(_TOPIC_KEYWORDS):
        needle = keyword.lower()
        count = lowered.count(needle) if needle.isascii() else compact.count(keyword)
        if count:
            vector[position] += 3.5 * min(count, 3)

    tokens = [compact[i : i + 2] for i in range(max(0, len(compact) - 1))]
    tokens.extend(re.findall(r"[a-zA-Z0-9_]+", raw.lower()))
    if not tokens:
        tokens = [compact or "empty"]
    for token in tokens:
        digest = hashlib.sha1(token.encode("utf-8")).digest()
        index = _TOPIC_DIM + int.from_bytes(digest[:4], "big") % _HASH_DIM
        sign = 1.0 if digest[4] & 1 else -1.0
        # 单字权重低一些，避免过长文本互相稀释主题词
        weight = 1.0 if len(token) >= 2 else 0.35
        vector[index] += sign * weight
    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0:
        return [0.0] * EMBED_DIM
    return [value / norm for value in vector]


# ---------------------------------------------------------------------------
# 消息解析工具
# ---------------------------------------------------------------------------
def _text_of(content: Any) -> str:
    """提取 OpenAI content 中的纯文本。"""

    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                text = block.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "\n".join(parts)
    return str(content or "")


def _system_text(messages: list[dict[str, Any]]) -> str:
    """拼接所有 system 消息。"""

    return "\n".join(
        _text_of(message.get("content"))
        for message in messages
        if message.get("role") in {"system", "developer"}
    )


def _last_user_text(messages: list[dict[str, Any]]) -> str:
    """取最后一条 user 消息文本。"""

    for message in reversed(messages):
        if message.get("role") == "user":
            return _text_of(message.get("content"))
    return ""


def _tool_names(tools: Any) -> list[str]:
    """从请求 tools 中提取工具名。"""

    names: list[str] = []
    if not isinstance(tools, list):
        return names
    for tool in tools:
        if not isinstance(tool, dict):
            continue
        function = tool.get("function")
        if isinstance(function, dict) and isinstance(function.get("name"), str):
            names.append(function["name"])
    return names


def _called_tools(messages: list[dict[str, Any]]) -> list[str]:
    """按顺序收集已经调用过的工具名。"""

    names: list[str] = []
    for message in messages:
        if message.get("role") == "assistant" and isinstance(message.get("tool_calls"), list):
            for call in message["tool_calls"]:
                function = call.get("function") if isinstance(call, dict) else None
                if isinstance(function, dict) and isinstance(function.get("name"), str):
                    names.append(function["name"])
    return names


def _last_tool_output(messages: list[dict[str, Any]], name: str) -> str:
    """取最近一次指定工具调用的返回文本。

    OpenAI Chat Completions 的 tool 消息通常只有 ``tool_call_id``、没有 ``name``，
    因此需要先从 assistant.tool_calls 建立 id → 工具名映射。
    """

    call_names: dict[str, str] = {}
    for message in messages:
        if message.get("role") != "assistant" or not isinstance(message.get("tool_calls"), list):
            continue
        for call in message["tool_calls"]:
            if not isinstance(call, dict):
                continue
            function = call.get("function")
            call_id = call.get("id")
            if isinstance(function, dict) and isinstance(call_id, str):
                call_names[call_id] = str(function.get("name", ""))

    for message in reversed(messages):
        if message.get("role") != "tool":
            continue
        if message.get("name") == name or call_names.get(str(message.get("tool_call_id"))) == name:
            return _text_of(message.get("content"))
    return ""


def _prior_user_text(messages: list[dict[str, Any]]) -> str:
    """取当前问题之前的历史 user 消息，用于模拟多轮追问的工具选择。"""

    last_user_index = -1
    for index, message in enumerate(messages):
        if message.get("role") == "user":
            last_user_index = index
    if last_user_index <= 0:
        return ""
    return "\n".join(
        _text_of(message.get("content"))
        for message in messages[:last_user_index]
        if message.get("role") == "user"
    )


def _section(text: str, start: str, ends: tuple[str, ...]) -> str:
    """截取标记之间的内容，用于解析 RAG 提示词。"""

    if start not in text:
        return ""
    tail = text.split(start, 1)[1]
    positions = [tail.find(end) for end in ends if end in tail]
    if positions:
        tail = tail[: min(positions)]
    return tail.strip()


def _next_call_id() -> str:
    """生成唯一 tool_call id。"""

    global _CALL_SEQ
    _CALL_SEQ += 1
    return f"call_mock_{_CALL_SEQ}_{uuid.uuid4().hex[:8]}"


def _tool_call_message(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """构造 OpenAI 格式的 assistant tool_calls 消息。"""

    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": _next_call_id(),
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": json.dumps(arguments, ensure_ascii=False),
                },
            }
        ],
    }


# ---------------------------------------------------------------------------
# 脚本化回答：仅用于验证链路，不代表真实模型能力
# ---------------------------------------------------------------------------
def _extract_expression(question: str) -> str | None:
    """从自然语言中提取一段算术表达式。"""

    candidates = re.findall(r"[0-9(][0-9\s+\-*/().%]*", question)
    valid = [
        candidate.strip().rstrip("。，；;,")
        for candidate in candidates
        if re.search(r"[+\-*/%]", candidate)
    ]
    if not valid:
        return None
    return max(valid, key=len).strip()


def _rag_answer(question: str, context: str = "", history: str = "") -> str:
    """根据示例制度文档的关键词生成可验证的回答。"""

    q = question.replace(" ", "")
    combined = f"{history}{question}".replace(" ", "")
    topic_words = ("年假", "司龄", "住宿", "报销", "AI", "人工智能", "VPN", "密码", "病假", "试用", "报修", "差旅", "出差", "远程办公")
    topic_text = q if any(word in q for word in topic_words) else combined

    if "年假" in topic_text or "司龄" in topic_text:
        if any(key in q for key in ("10年", "十年")) or ("10年" in combined and not q):
            return "入职满 10 年及以上的员工每年享有 15 天带薪年假。[来源: 员工手册.md]"
        if any(key in q for key in ("5年", "五年")):
            return "入职满 5 年不满 10 年的员工每年享有 10 天带薪年假。[来源: 员工手册.md]"
        if any(key in q for key in ("3年", "三年")):
            return "入职满 3 年不满 5 年的员工每年享有 8 天带薪年假。[来源: 员工手册.md]"
        if any(key in q for key in ("1年", "一年")):
            return "入职满 1 年不满 3 年的员工每年享有 5 天带薪年假。[来源: 员工手册.md]"
        return (
            "年假按司龄分档：入职满 1 年不满 3 年为 5 天；满 3 年不满 5 年为 8 天；"
            "满 5 年不满 10 年为 10 天；满 10 年及以上为 15 天。[来源: 员工手册.md]"
        )

    if ("住宿" in topic_text) or ("上海" in topic_text and "报销" in topic_text):
        return (
            "上海属于一线城市，住宿费每人每晚上限 600 元，按实际入住晚数凭合规发票报销，"
            "超出上限部分由个人自理。因展会等原因确需超标的，须事前取得分管领导书面批准。"
            "[来源: 差旅与费用报销制度.md]"
        )

    if "报销" in topic_text and any(key in topic_text for key in ("时限", "多久", "材料", "工作日", "几天")):
        return (
            "员工应在出差结束后 10 个工作日内在 OA 提交报销申请。材料包括：经审批的《出差申请单》、"
            "住宿费发票、城际交通票据、OA 生成的《差旅费报销单》，以及超标或行程变更的书面审批说明等。"
            "[来源: 差旅与费用报销制度.md]"
        )

    if "AI" in topic_text or "人工智能" in topic_text:
        return (
            "公司统一采购或内部部署的 AI 服务可直接使用；外部公共 AI 工具仅限处理公开级信息，"
            "须经部门负责人批准并确认其数据留存与隐私政策。严禁向外部 AI 工具输入秘密级、机密级数据，"
            "包括客户个人信息、合同、薪酬、财务数据、源代码、账号密码及 API Key；使用前应脱敏，"
            "AI 生成内容须经人工核实。[来源: IT服务与信息安全指南.md]"
        )

    if "VPN" in topic_text or "远程办公" in topic_text:
        return (
            "在家办公、出差或客户现场访问 OA、财务系统、代码仓库、内部知识库时，必须先连接公司 VPN；"
            "禁止在公共 Wi-Fi 下不连 VPN 直接访问内部系统。离开座位或结束办公应主动断开，"
            "连续 30 分钟无操作会自动断开。[来源: IT服务与信息安全指南.md]"
        )

    if "密码" in topic_text:
        return (
            "密码不少于 12 位，须包含大写字母、小写字母、数字、特殊字符中的至少三类；"
            "每 180 天更换一次，不得通过聊天工具或邮件发送密码；关键系统启用多因素认证（MFA）。"
            "[来源: IT服务与信息安全指南.md]"
        )

    if "病假" in topic_text or "事假" in topic_text:
        return (
            "病假 1 天以上须提供二级及以上医院证明；事假按日扣薪，全年一般不超过 15 天。"
            "[来源: 员工手册.md]"
        )

    if "试用" in topic_text or "转正" in topic_text:
        return (
            "试用期一般为 3 个月，最长不超过 6 个月；员工应在试用期届满前 5 个工作日通过 OA "
            "提交转正申请，由直属上级和人力资源部在 3 个工作日内评估。[来源: 员工手册.md]"
        )

    if "报修" in topic_text or "工单" in topic_text:
        return (
            "员工通过 OA 首页「IT 服务 → 提交工单」报修，紧急情况可致电 IT 服务台内线 8000；"
            "P1 紧急故障 15 分钟内响应、4 小时内恢复或提供临时方案。[来源: IT服务与信息安全指南.md]"
        )

    if "差旅" in topic_text or "出差" in topic_text or "报销" in topic_text:
        return (
            "差旅报销遵循「事前审批、据实报销、超标自理、一事一单」；住宿费一线城市上限 600 元/晚、"
            "其他城市上限 400 元/晚；伙食补助 100 元/天、市内交通补助 80 元/天、出差补贴 120 元/天；"
            "出差结束后 10 个工作日内提交报销。[来源: 差旅与费用报销制度.md]"
        )

    # 兜底：从上下文中提取来源并摘录，避免编造
    match = re.search(r"来源：([^\n（(]+)", context)
    citation = f"[来源: {match.group(1).strip()}]" if match else ""
    excerpt = re.sub(r"\s+", " ", context).strip()[:600]
    return f"根据检索到的资料，相关内容如下：{excerpt} {citation}".strip()


def _rewrite_query(latest: str, history: str) -> str:
    """用简单规则演示查询改写；真实项目由 LLM 完成。"""

    combined = f"{history}{latest}"
    q = latest.replace(" ", "")
    if "年假" in combined:
        if "10年" in q or "十年" in q:
            return "入职满 10 年的员工有几天年假？"
        if "5年" in q or "五年" in q:
            return "入职满 5 年的员工有几天年假？"
        if "3年" in q or "三年" in q:
            return "入职满 3 年的员工有几天年假？"
        if any(key in q for key in ("呢", "那", "多少", "几天")):
            return "年假天数如何按司龄计算？"
    if ("住宿" in combined or "上海" in combined) and any(
        key in q for key in ("上限", "标准", "多少", "呢")
    ):
        return "上海出差住宿费每晚最多能报销多少？"
    if "报销" in combined and ("材料" in q or "要什么" in q):
        return "出差报销需要准备哪些材料？"
    if "报销" in combined and ("多久" in q or "时限" in q):
        return "出差结束后多久内要提交报销？"
    return latest.strip()


def _agent_decision(
    question: str,
    messages: list[dict[str, Any]],
    tool_names: list[str],
) -> tuple[dict[str, Any], str]:
    """决定下一步：调用哪个工具，或直接给出最终回答。"""

    tools = set(tool_names)
    called = _called_tools(messages)
    q = question.replace(" ", "")
    prior_text = _prior_user_text(messages)
    prior_compact = prior_text.replace(" ", "")

    # 1) 多步：知识库检索 + 计算器 + 制度引用
    travel_calc = ("出差" in q or "差旅" in q) and any(
        key in q for key in ("算", "合计", "计算", "可报销")
    )
    if travel_calc and "knowledge_base" in tools:
        if "knowledge_base" not in called:
            return (
                _tool_call_message(
                    "knowledge_base",
                    {
                        "query": "上海出差 3 天 住宿 2 晚 550 元 住宿标准 伙食补助 市内交通 出差补贴 报销"
                    },
                ),
                "tool_calls",
            )
        kb_output = _last_tool_output(messages, "knowledge_base")
        if kb_output and any(
            key in kb_output for key in ("尚未构建", "暂无", "没有检索到", "为空", "失败")
        ):
            return (
                {
                    "role": "assistant",
                    "content": (
                        "知识库当前尚无可用资料，我无法依据内部差旅制度核算报销金额。"
                        "请先上传文档并重建索引后再试。"
                    ),
                },
                "stop",
            )
        if "calculator" in tools and "calculator" not in called:
            return (
                _tool_call_message(
                    "calculator",
                    {"expression": "550*2 + 100*3 + 80*3 + 120*3"},
                ),
                "tool_calls",
            )
        return (
            {
                "role": "assistant",
                "content": (
                    "根据《差旅与费用报销制度》，上海属于一线城市，住宿费上限 600 元/晚，"
                    "550 元/晚未超标，2 晚共 1100 元；伙食补助 100 元/天、市内交通补助 80 元/天、"
                    "出差补贴 120 元/天，均按 3 天计，分别为 300 元、240 元、360 元。"
                    "合计：550×2 + 100×3 + 80×3 + 120×3 = 2000 元。[来源: 差旅与费用报销制度.md]"
                ),
            },
            "stop",
        )

    # 2) 联网搜索
    if ("联网" in q or "搜索" in q) and "web_search" in tools:
        if "web_search" not in called:
            query = re.sub(r"^(请|帮我|麻烦)?(联网)?(搜索|检索|查一下|查询)", "", question).strip()
            return (
                _tool_call_message("web_search", {"query": query[:120] or question}),
                "tool_calls",
            )
        output = _last_tool_output(messages, "web_search")
        if any(key in output for key in ("不可用", "失败", "超时", "未找到", "无法")):
            return (
                {
                    "role": "assistant",
                    "content": (
                        "联网搜索暂时不可用，我无法核实最新外部信息。\n\n"
                        f"工具返回：{output[:400]}"
                    ),
                },
                "stop",
            )
        return (
            {
                "role": "assistant",
                "content": "已通过 DuckDuckGo 获取以下外部信息，供参考：\n\n" + output[:1200],
            },
            "stop",
        )

    # 3) 当前时间
    if any(key in q for key in ("现在", "几点", "几号", "几月", "星期", "周几", "当前时间")) and "current_time" in tools:
        if "current_time" not in called:
            return (
                _tool_call_message("current_time", {"timezone": "Asia/Shanghai"}),
                "tool_calls",
            )
        output = _last_tool_output(messages, "current_time")
        return (
            {"role": "assistant", "content": f"当前时间如下：\n\n{output}"},
            "stop",
        )

    # 4) 纯计算
    expression = _extract_expression(question)
    if "calculator" in tools and expression and any(
        key in q for key in ("计算", "算", "等于", "结果")
    ):
        if "calculator" not in called:
            return (
                _tool_call_message("calculator", {"expression": expression}),
                "tool_calls",
            )
        output = _last_tool_output(messages, "calculator")
        return (
            {"role": "assistant", "content": f"计算完成：\n\n{output}"},
            "stop",
        )

    # 5) 知识库单工具问答
    kb_topics = ("年假", "住宿", "报销", "制度", "AI", "人工智能", "VPN", "密码", "病假", "试用", "报修", "差旅", "出差")
    kb_detect_text = q + prior_compact
    if "knowledge_base" in tools and any(key in kb_detect_text for key in kb_topics):
        if "knowledge_base" not in called:
            query = question
            if not any(key in q for key in kb_topics):
                # 多轮追问：当前句缺少主题词时，结合上一轮问题构造检索查询
                query = _rewrite_query(question, prior_text)
            return (
                _tool_call_message("knowledge_base", {"query": query}),
                "tool_calls",
            )
        output = _last_tool_output(messages, "knowledge_base")
        if output and any(key in output for key in ("尚未构建", "尚未初始化", "暂无", "没有检索到", "为空")):
            return (
                {
                    "role": "assistant",
                    "content": "知识库当前尚无可用资料，无法依据内部制度回答。请先上传文档并重建索引。",
                },
                "stop",
            )
        return (
            {
                "role": "assistant",
                "content": _rag_answer(question, context=output, history=prior_text),
            },
            "stop",
        )

    # 6) 默认回答
    return (
        {
            "role": "assistant",
            "content": (
                "你好，我是「智办公」。我可以查询公司知识库、联网搜索、执行精确计算以及查询当前时间。"
                "请告诉我你想完成的具体任务。"
            ),
        },
        "stop",
    )


def _mock_rag_chat(messages: list[dict[str, Any]]) -> str:
    """处理 RAG 问答请求：解析提示词并生成脚本化答案。"""

    user_text = _last_user_text(messages)
    question = _section(user_text, "【用户问题】", ("请严格依据",))
    context = _section(user_text, "【检索资料】", ("【用户问题】",))
    history = _section(user_text, "【对话历史】", ("【检索资料】",))
    if not context and "【检索资料】" not in user_text:
        # 不是标准 RAG 模板，直接当作普通问题
        return _rag_answer(question or user_text)
    if not context or context == "（未检索到资料）":
        return "根据当前知识库资料无法回答该问题：没有检索到相关资料。"
    answer = _rag_answer(question, context=context, history=history)
    # 让脚本化答案的引用与实际检索到的第一来源一致（例如上传 PDF 后引用真实页码）
    match = re.search(r"来源：([^\n（]+)（([^）]+)）", context)
    if match:
        source = match.group(1).strip()
        page_text = match.group(2).strip()
        if page_text.startswith("第"):
            citation = f"[来源: {source} {page_text}]"
        else:
            citation = f"[来源: {source}]"
        if re.search(r"\[来源: [^\]]+\]", answer):
            answer = re.sub(r"\[来源: [^\]]+\]", citation, answer)
        else:
            answer = f"{answer} {citation}".strip()
    return answer


def build_chat_response(body: dict[str, Any]) -> dict[str, Any]:
    """根据请求体生成 OpenAI Chat Completions 响应。"""

    messages = body.get("messages") or []
    if not isinstance(messages, list):
        messages = []
    tools = _tool_names(body.get("tools"))
    system = _system_text(messages)
    model = str(body.get("model") or "mock-model")

    if tools:
        question = _last_user_text(messages)
        message, finish_reason = _agent_decision(question, messages, tools)
    elif "检索查询改写助手" in system:
        user_text = _last_user_text(messages)
        latest = _section(user_text, "【最新问题】", ("请输出改写后的检索查询",))
        history = _section(user_text, "【对话历史】", ("【最新问题】",))
        message = {
            "role": "assistant",
            "content": _rewrite_query(latest or user_text, history),
        }
        finish_reason = "stop"
    elif "知识库问答助手" in system or "【检索资料】" in _last_user_text(messages):
        message = {"role": "assistant", "content": _mock_rag_chat(messages)}
        finish_reason = "stop"
    else:
        message = {
            "role": "assistant",
            "content": "这是本地 Mock 服务。请把问题发给我，我会尽量给出可验证的示例回答。",
        }
        finish_reason = "stop"

    return {
        "id": f"chatcmpl-mock-{uuid.uuid4().hex[:16]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": finish_reason,
            }
        ],
        "usage": {
            "prompt_tokens": max(1, len(json.dumps(messages, ensure_ascii=False)) // 4),
            "completion_tokens": max(1, len(json.dumps(message, ensure_ascii=False)) // 4),
            "total_tokens": (
                max(1, len(json.dumps(messages, ensure_ascii=False)) // 4)
                + max(1, len(json.dumps(message, ensure_ascii=False)) // 4)
            ),
        },
    }


def build_embeddings_response(body: dict[str, Any]) -> dict[str, Any]:
    """根据请求体生成 OpenAI Embeddings 响应。"""

    raw_input = body.get("input", [])
    if isinstance(raw_input, str):
        inputs = [raw_input]
    elif isinstance(raw_input, list):
        inputs = [str(item) for item in raw_input]
    else:
        inputs = [str(raw_input)]
    data = []
    for index, text in enumerate(inputs):
        data.append(
            {
                "object": "embedding",
                "index": index,
                "embedding": embed_text(text),
            }
        )
    return {
        "object": "list",
        "data": data,
        "model": str(body.get("model") or "mock-embedding"),
        "usage": {
            "prompt_tokens": max(1, sum(len(text) for text in inputs) // 2),
            "total_tokens": max(1, sum(len(text) for text in inputs) // 2),
        },
    }


# ---------------------------------------------------------------------------
# HTTP 服务
# ---------------------------------------------------------------------------
class MockOpenAIHandler(BaseHTTPRequestHandler):
    """最小 OpenAI 兼容 HTTP 处理器。"""

    server_version = "MockOpenAI/1.0"

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        """发送 JSON 响应。"""

        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _send_error(self, status: int, message: str) -> None:
        """按 OpenAI 错误格式返回错误。"""

        self._send_json(
            status,
            {
                "error": {
                    "message": message,
                    "type": "invalid_request_error",
                    "param": None,
                    "code": None,
                }
            },
        )

    def _read_json(self) -> dict[str, Any] | None:
        """读取并解析 JSON 请求体。"""

        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._send_error(400, "Invalid Content-Length")
            return None
        if length <= 0 or length > 20 * 1024 * 1024:
            self._send_error(400, "Request body is empty or too large")
            return None
        try:
            raw = self.rfile.read(length).decode("utf-8")
            data = json.loads(raw)
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._send_error(400, "Request body must be valid UTF-8 JSON")
            return None
        if not isinstance(data, dict):
            self._send_error(400, "Request body must be a JSON object")
            return None
        return data

    def do_GET(self) -> None:
        """提供健康检查与模型列表，便于排查联通性。"""

        path = urlparse(self.path).path.rstrip("/")
        if path in {"/health", "/healthz"}:
            self._send_json(
                200,
                {
                    "status": "ok",
                    "service": "mock-openai",
                    "embedding_dim": EMBED_DIM,
                    "note": "仅用于离线联调与测试，不代表真实模型能力",
                },
            )
            return
        if path in {"/v1/models", "/models"}:
            self._send_json(
                200,
                {
                    "object": "list",
                    "data": [
                        {"id": "mock-chat", "object": "model", "owned_by": "mock"},
                        {"id": "mock-embedding", "object": "model", "owned_by": "mock"},
                    ],
                },
            )
            return
        self._send_error(404, f"Unknown path: {path}")

    def do_POST(self) -> None:
        """处理 chat/completions 与 embeddings。"""

        path = urlparse(self.path).path.rstrip("/")
        body = self._read_json()
        if body is None:
            return
        try:
            if path in {"/v1/chat/completions", "/chat/completions"}:
                if body.get("stream"):
                    self._send_error(400, "Mock server does not support streaming")
                    return
                response = build_chat_response(body)
                if logger.isEnabledFor(logging.DEBUG):
                    logger.debug(
                        "chat request: tools=%s messages=%s",
                        _tool_names(body.get("tools")),
                        [m.get("role") for m in body.get("messages", []) if isinstance(m, dict)],
                    )
                self._send_json(200, response)
                return
            if path in {"/v1/embeddings", "/embeddings"}:
                self._send_json(200, build_embeddings_response(body))
                return
            self._send_error(404, f"Unknown endpoint: {path}")
        except Exception as exc:
            logger.exception("Mock 服务处理请求失败")
            self._send_error(500, f"Mock server internal error: {type(exc).__name__}: {exc}")

    def log_message(self, format: str, *args: Any) -> None:
        """降低默认访问日志噪音。"""

        logger.debug("%s - %s", self.address_string(), format % args)


class MockOpenAIServer(ThreadingHTTPServer):
    """支持并发请求、可复用端口的 Mock 服务。"""

    daemon_threads = True
    allow_reuse_address = True


def create_server(host: str = "127.0.0.1", port: int = 8765) -> MockOpenAIServer:
    """创建并返回服务实例；port=0 时由系统分配空闲端口。"""

    return MockOpenAIServer((host, port), MockOpenAIHandler)


def main(argv: list[str] | None = None) -> int:
    """命令行启动 Mock 服务。"""

    parser = argparse.ArgumentParser(description="智办公本地 OpenAI 兼容 Mock 服务（仅用于测试/离线演示）")
    parser.add_argument("--host", default="127.0.0.1", help="监听地址，默认 127.0.0.1")
    parser.add_argument("--port", type=int, default=8765, help="监听端口，默认 8765")
    parser.add_argument("--verbose", action="store_true", help="打印调试日志")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    server = create_server(args.host, args.port)
    host, port = server.server_address[:2]
    print(f"Mock OpenAI 服务已启动：http://{host}:{port}/v1")
    print(f"健康检查：http://{host}:{port}/health")
    print("仅用于离线联调/自动化测试，不代表真实大模型能力。按 Ctrl+C 停止。")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n正在停止 Mock 服务…")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
