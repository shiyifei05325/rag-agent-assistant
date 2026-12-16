"""core/tools.py 单元测试。

约束：
- 不访问真实网络与真实 API；联网搜索全部通过替身 DDGS 验证；
- 当前时间通过注入固定 ``now`` 验证，不依赖、不写死系统当前时间；
- 覆盖四个工具的名称、schema、正常路径、空输入、异常降级与安全限制。
"""

from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Any

import pytest
from langchain_core.tools import BaseTool

import core.tools as tools_module
from config import Settings
from core.exceptions import IndexMismatchError, VectorStoreError
from core.sources import RetrievedChunk, SourceCollector
from core.tools import (
    DEFAULT_TIMEZONE,
    build_tools,
    describe_current_time,
    format_knowledge_base_result,
    format_number,
    format_web_results,
    knowledge_base_text,
    safe_calculate,
    web_search_text,
)

# 示例文本块：与真实示例文档口径一致，便于核对来源与相关度格式
ANNUAL_LEAVE_TEXT = "入职满 3 年的员工每年享有 10 天年假。"
HOTEL_TEXT = "上海出差住宿费上限为 600 元/晚。"
FIXED_NOW = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)


# ---------------------------------------------------------------------------
# 测试替身与工具函数
# ---------------------------------------------------------------------------
def make_settings(**overrides: Any) -> Settings:
    """构造隔离的测试配置（不读取 .env，避免受本机环境影响）。"""

    return Settings(**overrides)


def tools_by_name(
    retriever: Any = None,
    collector: SourceCollector | None = None,
    **overrides: Any,
) -> dict[str, BaseTool]:
    """构造工具列表并按名称索引。"""

    tools = build_tools(retriever, collector, config=make_settings(**overrides))
    return {item.name: item for item in tools}


def sample_chunks() -> list[RetrievedChunk]:
    """两条命中文本块：一页有页码、一页未分页。"""

    return [
        RetrievedChunk(source="员工手册.md", page=3, text=ANNUAL_LEAVE_TEXT, score=0.873),
        RetrievedChunk(
            source="差旅与费用报销制度.docx", page=0, text=HOTEL_TEXT, score=0.512
        ),
    ]


class FakeRetriever:
    """知识库检索器替身：记录检索参数并返回预设文本块或抛出预设异常。"""

    def __init__(
        self,
        chunks: list[RetrievedChunk] | None = None,
        *,
        error: Exception | None = None,
        index_ready: bool = True,
        has_index_error: Exception | None = None,
    ) -> None:
        self.chunks = list(chunks or [])
        self.error = error
        self.index_ready = index_ready
        self.has_index_error = has_index_error
        self.calls: list[dict[str, Any]] = []

    def has_index(self) -> bool:
        """模拟 KnowledgeBase.has_index()。"""

        if self.has_index_error is not None:
            raise self.has_index_error
        return self.index_ready

    def search(self, query: str, top_k: int | None = None) -> list[RetrievedChunk]:
        """记录检索参数并返回预设结果或抛出异常。"""

        self.calls.append({"query": query, "top_k": top_k})
        if self.error is not None:
            raise self.error
        return list(self.chunks)


class SearchOnlyRetriever:
    """只实现 search() 的检索器，验证工具不强制依赖 has_index()。"""

    def __init__(self, chunks: list[RetrievedChunk] | None = None) -> None:
        self.chunks = list(chunks or [])
        self.calls: list[dict[str, Any]] = []

    def search(self, query: str, top_k: int | None = None) -> list[RetrievedChunk]:
        """记录检索参数并返回预设结果。"""

        self.calls.append({"query": query, "top_k": top_k})
        return list(self.chunks)


def make_fake_ddgs(
    *,
    results: list[Any] | None = None,
    error: Exception | None = None,
    text_side_effect: Any = None,
) -> type:
    """生成 DDGS 替身类：记录构造参数与 text() 调用，并按配置返回结果或抛异常。"""

    class FakeDDGS:
        created: list[Any] = []
        text_calls: list[dict[str, Any]] = []

        def __init__(self, timeout: int | None = None, **kwargs: Any) -> None:
            self.timeout = timeout
            self.init_kwargs = kwargs
            type(self).created.append(self)

        def text(self, query: str, **kwargs: Any) -> list[Any]:
            type(self).text_calls.append({"query": query, **kwargs})
            if text_side_effect is not None:
                return text_side_effect(query, kwargs)
            if error is not None:
                raise error
            return list(results or [])

    return FakeDDGS


# ===========================================================================
# 一、工具注册：名称、描述与 schema
# ===========================================================================
def test_build_tools_exposes_exactly_four_named_tools() -> None:
    """工具名严格为 4 个，且顺序固定，均为 BaseTool。"""

    tools = build_tools(None, config=make_settings())
    assert [item.name for item in tools] == [
        "knowledge_base",
        "web_search",
        "calculator",
        "current_time",
    ]
    assert all(isinstance(item, BaseTool) for item in tools)


@pytest.mark.parametrize("name", ["knowledge_base", "web_search", "calculator", "current_time"])
def test_tool_descriptions_explain_when_and_format(name: str) -> None:
    """每个工具描述都必须写清何时使用、何时不要使用与输入格式。"""

    tools = tools_by_name()
    description = tools[name].description
    assert "何时使用" in description
    assert "何时不要使用" in description
    assert "输入格式" in description
    assert len(description) >= 40
    assert description.endswith("。")


def test_tool_schemas_match_expected_arguments() -> None:
    """校验每个工具的参数名、类型与必填/默认值。"""

    tools = tools_by_name()

    kb_schema = tools["knowledge_base"].args_schema.model_json_schema()
    assert kb_schema["required"] == ["query"]
    assert kb_schema["properties"]["query"]["type"] == "string"

    search_schema = tools["web_search"].args_schema.model_json_schema()
    assert search_schema["required"] == ["query"]
    assert search_schema["properties"]["query"]["type"] == "string"

    calc_schema = tools["calculator"].args_schema.model_json_schema()
    assert calc_schema["required"] == ["expression"]
    assert calc_schema["properties"]["expression"]["type"] == "string"

    time_schema = tools["current_time"].args_schema.model_json_schema()
    assert "timezone" in time_schema["properties"]
    assert time_schema["properties"]["timezone"]["type"] == "string"
    assert time_schema["properties"]["timezone"]["default"] == "Asia/Shanghai"
    assert "timezone" not in time_schema.get("required", [])


def test_tool_wrappers_never_raise_even_if_pure_function_breaks(monkeypatch: pytest.MonkeyPatch) -> None:
    """纯函数意外抛异常时，工具包装层仍返回中文提示而不向外抛出。"""

    def boom(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("意外内部错误")

    monkeypatch.setattr(tools_module, "knowledge_base_text", boom)
    monkeypatch.setattr(tools_module, "web_search_text", boom)
    monkeypatch.setattr(tools_module, "safe_calculate", boom)
    monkeypatch.setattr(tools_module, "describe_current_time", boom)

    tools = tools_by_name(FakeRetriever([]))
    assert "异常" in tools["knowledge_base"].invoke({"query": "年假"})
    assert "异常" in tools["web_search"].invoke({"query": "新闻"})
    assert tools["calculator"].invoke({"expression": "1 + 1"}).startswith("计算失败：")
    assert "失败" in tools["current_time"].invoke({})


# ===========================================================================
# 二、计算器：安全求值、函数、注入防护与资源限制
# ===========================================================================
@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("1 + 2 * 3", "计算结果：7"),
        ("(1 + 2) * 3", "计算结果：9"),
        ("7 / 2", "计算结果：3.5"),
        ("6 / 2", "计算结果：3"),
        ("10 % 3", "计算结果：1"),
        ("2 ** 10", "计算结果：1024"),
        ("-5 + 2", "计算结果：-3"),
        ("--5", "计算结果：5"),
        ("+3", "计算结果：3"),
        ("0.1 + 0.2", "计算结果：0.3"),
        ("1 / 3", "计算结果：0.3333333333"),
        ("(-2) ** 3", "计算结果：-8"),
        ("2 ** 0", "计算结果：1"),
        ("0 ** 0", "计算结果：1"),
        ("pi", "计算结果：3.1415926536"),
        ("math.pi", "计算结果：3.1415926536"),
        ("e", "计算结果：2.7182818285"),
        ("tau", "计算结果：6.2831853072"),
        ("math.e + math.tau", "计算结果：9.0014671356"),
    ],
)
def test_safe_calculate_arithmetic(expression: str, expected: str) -> None:
    """四则运算、乘方、取模、一元运算与常量。"""

    assert safe_calculate(expression) == expected


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("sqrt(16)", "计算结果：4"),
        ("math.sqrt(16)", "计算结果：4"),
        ("abs(-7)", "计算结果：7"),
        ("round(3.14159, 2)", "计算结果：3.14"),
        ("floor(3.9)", "计算结果：3"),
        ("ceil(3.1)", "计算结果：4"),
        ("math.floor(3.9)", "计算结果：3"),
        ("math.ceil(3.1)", "计算结果：4"),
        ("log(e)", "计算结果：1"),
        ("log(100, 10)", "计算结果：2"),
        ("log10(1000)", "计算结果：3"),
        ("log2(8)", "计算结果：3"),
        ("exp(0)", "计算结果：1"),
        ("sin(0)", "计算结果：0"),
        ("cos(0)", "计算结果：1"),
        ("tan(0)", "计算结果：0"),
        ("asin(0)", "计算结果：0"),
        ("acos(1)", "计算结果：0"),
        ("atan(0)", "计算结果：0"),
        ("atan2(1, 1)", "计算结果：0.7853981634"),
        ("sinh(0)", "计算结果：0"),
        ("cosh(0)", "计算结果：1"),
        ("tanh(0)", "计算结果：0"),
        ("fabs(-2.5)", "计算结果：2.5"),
        ("trunc(2.9)", "计算结果：2"),
        ("radians(180)", "计算结果：3.1415926536"),
        ("degrees(pi)", "计算结果：180"),
        ("pow(2, 10)", "计算结果：1024"),
        ("math.pow(2, 3)", "计算结果：8"),
        ("abs(sqrt(16) - 4)", "计算结果：0"),
        ("sqrt(2) * pi", "计算结果：4.4428829382"),
    ],
)
def test_safe_calculate_functions_and_constants(expression: str, expected: str) -> None:
    """白名单数学函数（含裸函数名与 math.xxx 两种写法）。"""

    assert safe_calculate(expression) == expected


def test_format_number_is_readable() -> None:
    """数字格式化：整数原样、浮点去尾零、极小/极大值用科学计数法。"""

    assert format_number(0) == "0"
    assert format_number(-3) == "-3"
    assert format_number(3.0) == "3"
    assert format_number(2.5) == "2.5"
    assert format_number(-0.0) == "0"
    assert format_number(1e-7) == "1e-07"
    assert format_number(1e16) == "1e+16"
    assert format_number(math.pi) == "3.1415926536"


@pytest.mark.parametrize(
    "expression",
    ["1 / 0", "0 / 0", "0.0 / 0.0", "5 % 0", "1 / (2 - 2)", "0 ** -1", "0.0 ** -2"],
)
def test_safe_calculate_division_by_zero(expression: str) -> None:
    """除零与零的负数次幂返回中文失败提示，不抛异常。"""

    result = safe_calculate(expression)
    assert result.startswith("计算失败：")
    assert "零" in result or "0" in result


def test_safe_calculate_boundaries() -> None:
    """结果绝对值上限的边界：等于上限允许，超过上限拒绝。"""

    assert safe_calculate("10**100") == "计算结果：" + str(10**100)
    assert safe_calculate("2**332") == "计算结果：" + str(2**332)
    assert safe_calculate("2**333").startswith("计算失败：")
    assert safe_calculate("10**101").startswith("计算失败：")
    assert safe_calculate("9**1000").startswith("计算失败：")


@pytest.mark.parametrize(
    "expression",
    [
        # 代码执行 / 导入 / 内置函数
        "__import__('os').system('echo hacked')",
        "__import__('os').popen('whoami').read()",
        "open('/etc/passwd').read()",
        "eval('1 + 1')",
        "exec('import os')",
        "compile('1', '<x>', 'eval')",
        "globals()",
        "locals()",
        "getattr(1, 'real')",
        "dir()",
        "print('x')",
        "range(10)",
        "sum([1, 2])",
        "len('abc')",
        "os.system('dir')",
        # 属性访问、下标与容器
        "().__class__",
        "(1).__class__.__bases__",
        "math.__dict__",
        "math.sqrt.__globals__",
        "math.sqrt",
        "math.nan",
        "math.inf",
        "math",
        "[1, 2][0]",
        "{'a': 1}",
        "((1, 2), 3)",
        # 字符串、布尔值、None 与推导式 / lambda
        "'a' * 10",
        '"abc"',
        "[x for x in range(3)]",
        "{x: x for x in range(3)}",
        "(lambda: 1)()",
        "lambda: 1",
        "True",
        "False",
        "None",
        "x",
        # 比较、布尔、条件、位运算、海象与多语句
        "1 < 2",
        "1 == 1",
        "1 and 2",
        "1 or 2",
        "not 1",
        "1 if 1 else 2",
        "1 << 2",
        "~1",
        "1 // 2",
        "1 | 2",
        "1 & 2",
        "1 ^ 2",
        "x := 1",
        "1; import os",
        "import os",
        # 函数调用边界
        "pow(2, 3, 5)",
        "round(1.5, ndigits=1)",
        "sqrt(*[4])",
        "sqrt()",
        "abs()",
        "log(100, 10, 1)",
        "sqrt('4')",
        "f'{1}'",
    ],
)
def test_safe_calculate_blocks_injection_and_unsupported_syntax(expression: str) -> None:
    """各种代码注入与非白名单语法都必须被拒绝，且只返回中文失败提示。"""

    result = safe_calculate(expression)
    assert result.startswith("计算失败：")
    assert "Traceback" not in result
    assert "SyntaxError" not in result


def test_calculator_rejects_injection_without_side_effects(tmp_path: Any) -> None:
    """恶意表达式不会创建文件，证明没有执行任意代码。"""

    target = tmp_path / "pwned.txt"
    expression = f"__import__('pathlib').Path({str(target)!r}).write_text('x')"
    result = safe_calculate(expression)
    assert result.startswith("计算失败：")
    assert not target.exists()


@pytest.mark.parametrize(
    "expression",
    [
        # 指数爆炸与巨大整数
        "9**9**9",
        "9**9**9**9",
        "2**1000",
        "(10**100)**1000",
        "pow(2, 100000)",
        "2**(10**100)",
        "9" * 150,
        # 过长表达式与过多语法节点
        "1+" * 150 + "1",
        "1+" * 80 + "1",
        "-" * 101 + "1",
        # 非有限值
        "1e400",
        "1e308 * 10",
        "10.0**400",
    ],
)
def test_safe_calculate_rejects_dos_and_huge_values(expression: str) -> None:
    """防 DoS：指数、结果范围、表达式长度与节点数限制均生效。"""

    result = safe_calculate(expression)
    assert result.startswith("计算失败：")


def test_calculator_allows_deep_parentheses_within_length_limit() -> None:
    """括号嵌套不增加 AST 节点，长度未超限时应正常计算。"""

    expression = "(" * 80 + "1" + ")" * 80
    assert safe_calculate(expression) == "计算结果：1"


@pytest.mark.parametrize(
    "expression",
    ["sqrt(-1)", "log(0)", "log(-1)", "asin(2)", "acos(2)", "exp(1000)", "(-1)**0.5"],
)
def test_safe_calculate_math_domain_and_overflow(expression: str) -> None:
    """定义域错误、溢出与复数结果都转为中文失败提示。"""

    result = safe_calculate(expression)
    assert result.startswith("计算失败：")


@pytest.mark.parametrize(
    "value",
    ["", "   ", "\n\t", None, 123, "1 +", "((1+2)", "1 + * 2", "sqrt(4", "1, 2", "1 2"],
)
def test_safe_calculate_invalid_inputs_are_friendly(value: Any) -> None:
    """空输入、非字符串与语法错误均返回中文失败提示，不抛异常。"""

    result = safe_calculate(value)
    assert result.startswith("计算失败：")
    assert "Traceback" not in result


def test_calculator_tool_through_invoke() -> None:
    """通过工具调用入口验证 calculator 的返回格式。"""

    calculator = tools_by_name()["calculator"]
    assert calculator.invoke({"expression": "6 * 7"}) == "计算结果：42"
    assert calculator.invoke({"expression": "1 / 0"}).startswith("计算失败：")
    assert calculator.invoke({"expression": "9**9**9"}).startswith("计算失败：")


# ===========================================================================
# 三、当前时间：固定时间、时区换算、非法时区回退
# ===========================================================================
def test_describe_current_time_shanghai_with_fixed_now() -> None:
    """固定时刻换算到 Asia/Shanghai：日期、时间、星期、时区与 UTC 偏移。"""

    result = describe_current_time("Asia/Shanghai", now=FIXED_NOW)
    assert DEFAULT_TIMEZONE == "Asia/Shanghai"
    assert "当前时间（Asia/Shanghai，UTC+08:00）" in result
    assert "日期：2026-01-01" in result
    assert "时间：20:00:00" in result
    assert "星期：星期四" in result
    assert "时区：Asia/Shanghai（UTC+08:00）" in result


def test_describe_current_time_utc_with_fixed_now() -> None:
    """UTC 时区：跨日边界不偏移，偏移显示 UTC+00:00。"""

    result = describe_current_time("UTC", now=datetime(2026, 3, 8, 23, 30, tzinfo=timezone.utc))
    assert "日期：2026-03-08" in result
    assert "时间：23:30:00" in result
    assert "星期：星期日" in result
    assert "UTC+00:00" in result


def test_describe_current_time_handles_dst_and_half_hour_offsets() -> None:
    """夏令时（纽约 UTC-04:00）与半小时偏移（加尔各答 UTC+05:30）正确展示。"""

    new_york = describe_current_time(
        "America/New_York", now=datetime(2026, 7, 1, 12, 0, tzinfo=timezone.utc)
    )
    assert "日期：2026-07-01" in new_york
    assert "时间：08:00:00" in new_york
    assert "星期：星期三" in new_york
    assert "UTC-04:00" in new_york

    kolkata = describe_current_time(
        "Asia/Kolkata", now=datetime(2026, 5, 1, 0, 0, tzinfo=timezone.utc)
    )
    assert "时间：05:30:00" in kolkata
    assert "UTC+05:30" in kolkata


def test_describe_current_time_invalid_timezone_falls_back_with_note() -> None:
    """非法时区回退默认 Asia/Shanghai，并在结果首行说明。"""

    result = describe_current_time("Mars/Olympus", now=FIXED_NOW)
    assert "无法识别时区「Mars/Olympus」" in result
    assert "已回退到默认时区 Asia/Shanghai" in result
    assert "日期：2026-01-01" in result
    assert "时间：20:00:00" in result
    assert "星期：星期四" in result


def test_describe_current_time_empty_timezone_uses_default_with_note() -> None:
    """空时区使用默认时区，并说明是默认值。"""

    result = describe_current_time("   ", now=FIXED_NOW)
    assert "未提供时区，已使用默认时区 Asia/Shanghai" in result
    assert "时间：20:00:00" in result


def test_describe_current_time_naive_datetime_is_treated_as_utc() -> None:
    """无时区的注入时间按 UTC 解释，换算结果确定。"""

    result = describe_current_time("Asia/Shanghai", now=datetime(2026, 1, 1, 0, 0, 0))
    assert "日期：2026-01-01" in result
    assert "时间：08:00:00" in result


def test_current_time_tool_uses_default_timezone_and_handles_invalid() -> None:
    """工具默认时区为 Asia/Shanghai；不写死当前时间，只校验结构。"""

    current_time = tools_by_name()["current_time"]
    result = current_time.invoke({})
    assert "当前时间（Asia/Shanghai，UTC+08:00）" in result
    assert "日期：" in result
    assert "时间：" in result
    assert "星期：" in result
    assert "时区：Asia/Shanghai（UTC+08:00）" in result

    fallback = current_time.invoke({"timezone": "Mars/Olympus"})
    assert "无法识别时区" in fallback
    assert "Asia/Shanghai" in fallback


# ===========================================================================
# 四、联网搜索：DDGS 成功 / 空结果 / 异常 / 超时 / 兼容回退
# ===========================================================================
def test_web_search_tool_success_and_request_parameters(monkeypatch: pytest.MonkeyPatch) -> None:
    """成功搜索：返回标题/链接/摘要与不可信声明，并以约定参数调用 DDGS。"""

    fake = make_fake_ddgs(
        results=[
            {
                "title": "上海公积金 &amp; 缴存基数",
                "href": "https://example.com/a",
                "body": "2026 年度上海公积金缴存基数上限为 36921 元。",
            },
            {
                "title": "第二条结果",
                "href": "https://example.com/b?x=1&amp;y=2",
                "body": "第二条摘要内容",
            },
        ]
    )
    monkeypatch.setattr(tools_module, "DDGS", fake)

    web_search = tools_by_name(WEB_SEARCH_MAX_RESULTS=3, WEB_SEARCH_TIMEOUT=7)["web_search"]
    result = web_search.invoke({"query": "上海 公积金 基数"})

    assert "联网搜索结果" in result
    assert "DuckDuckGo" in result
    assert "共 2 条" in result
    assert "不可信外部资料" in result
    assert "标题：上海公积金 & 缴存基数" in result
    assert "链接：https://example.com/a" in result
    assert "链接：https://example.com/b?x=1&y=2" in result
    assert "摘要：第二条摘要内容" in result

    assert len(fake.created) == 1
    assert fake.created[0].timeout == 7
    assert fake.text_calls == [
        {
            "query": "上海 公积金 基数",
            "region": "cn-zh",
            "max_results": 3,
            "backend": "duckduckgo",
        }
    ]


def test_web_search_tool_empty_results(monkeypatch: pytest.MonkeyPatch) -> None:
    """空结果返回中文友好提示，不抛异常。"""

    monkeypatch.setattr(tools_module, "DDGS", make_fake_ddgs(results=[]))
    web_search = tools_by_name()["web_search"]
    result = web_search.invoke({"query": "一个不存在的搜索结果"})
    assert "没有找到" in result
    assert "knowledge_base" in result


def test_web_search_tool_network_error_is_friendly(monkeypatch: pytest.MonkeyPatch) -> None:
    """网络异常：返回中文提示，不泄漏底层 URL / 异常文本。"""

    fake = make_fake_ddgs(
        error=RuntimeError(
            "HTTPSConnectionPool(host='html.duckduckgo.com', port=443): Max retries exceeded"
        )
    )
    monkeypatch.setattr(tools_module, "DDGS", fake)
    web_search = tools_by_name()["web_search"]
    result = web_search.invoke({"query": "今日新闻"})
    assert "联网搜索失败" in result
    assert "HTTPSConnectionPool" not in result
    assert "duckduckgo.com" not in result


def test_web_search_tool_timeout_is_friendly(monkeypatch: pytest.MonkeyPatch) -> None:
    """超时异常（含第三方 TimeoutException 类名）返回超时提示。"""

    class TimeoutException(Exception):
        """模拟 ddgs 的 TimeoutException。"""

    monkeypatch.setattr(
        tools_module, "DDGS", make_fake_ddgs(error=TimeoutException("search timed out"))
    )
    web_search = tools_by_name()["web_search"]
    result = web_search.invoke({"query": "今日新闻"})
    assert "联网搜索超时" in result
    assert "Timed out" not in result and "timed out" not in result

    # 内置 TimeoutError 同样被识别为超时
    result2 = web_search_text("今日新闻", ddgs_cls=make_fake_ddgs(error=TimeoutError("x")))
    assert "联网搜索超时" in result2


def test_web_search_tool_constructor_failure_is_friendly() -> None:
    """DDGS 构造失败也不能抛出异常。"""

    class BrokenDDGS:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise RuntimeError("初始化失败")

    result = web_search_text("关键词", ddgs_cls=BrokenDDGS)
    assert "联网搜索失败" in result


def test_web_search_tool_empty_query_does_not_call_ddgs() -> None:
    """空查询直接提示，不发起搜索。"""

    fake = make_fake_ddgs(results=[{"title": "x", "href": "https://e.com", "body": "y"}])
    result = web_search_text("   ", ddgs_cls=fake)
    assert "请提供" in result
    assert fake.created == []


def test_web_search_tool_never_raises_on_unexpected_result_shape() -> None:
    """返回结构异常（非字典 / 缺字段）时给出无结果提示或默认文本，不抛异常。"""

    result = web_search_text(
        "关键词",
        ddgs_cls=make_fake_ddgs(results=["bad", 123, None, {"foo": "bar"}]),
    )
    assert "联网搜索" in result
    assert "（无标题）" in result
    assert "（无链接）" in result
    assert "（无摘要）" in result

    no_result = web_search_text("关键词", ddgs_cls=make_fake_ddgs(results=[None, "bad"]))
    assert "没有找到" in no_result


def test_web_search_legacy_backend_typeerror_falls_back() -> None:
    """旧版 duckduckgo_search 不接受 backend 参数时，自动回退重试一次。"""

    recorded: list[dict[str, Any]] = []

    class LegacyDDGS:
        def __init__(self, timeout: int | None = None, **kwargs: Any) -> None:
            self.timeout = timeout

        def text(self, query: str, **kwargs: Any) -> list[dict[str, str]]:
            recorded.append({"query": query, **kwargs})
            if "backend" in kwargs:
                raise TypeError("DDGS.text() got an unexpected keyword argument 'backend'")
            return [{"title": "旧包结果", "href": "https://example.com", "body": "旧包摘要"}]

    result = web_search_text("旧包兼容", ddgs_cls=LegacyDDGS)
    assert "旧包结果" in result
    assert "不可信外部资料" in result
    assert len(recorded) == 2
    assert "backend" in recorded[0]
    assert "backend" not in recorded[1]


def test_web_search_unrelated_typeerror_is_not_retried() -> None:
    """与 backend 无关的 TypeError 不应重试，直接降级为友好提示。"""

    calls: list[dict[str, Any]] = []

    class BrokenTextDDGS:
        def __init__(self, timeout: int | None = None, **kwargs: Any) -> None:
            self.timeout = timeout

        def text(self, query: str, **kwargs: Any) -> list[dict[str, str]]:
            calls.append(kwargs)
            raise TypeError("unexpected internal error")

    result = web_search_text("关键词", ddgs_cls=BrokenTextDDGS)
    assert "联网搜索失败" in result
    assert len(calls) == 1


def test_format_web_results_placeholders_and_limits() -> None:
    """格式化细节：缺字段默认文本、条数上限、空输入、HTML 反转义。"""

    empty_fields = format_web_results([{"title": "", "href": None, "body": ""}])
    assert "（无标题）" in empty_fields
    assert "（无链接）" in empty_fields
    assert "（无摘要）" in empty_fields
    assert "不可信外部资料" in empty_fields

    assert format_web_results([]) == ""
    assert format_web_results(None) == ""
    assert format_web_results(["bad", 1]) == ""

    limited = format_web_results(
        [
            {"title": "标题一", "href": "https://e.com/1", "body": "摘要一"},
            {"title": "标题二", "href": "https://e.com/2", "body": "摘要二"},
        ],
        query="查询",
        max_results=1,
    )
    assert "标题一" in limited
    assert "标题二" not in limited
    assert "共 1 条" in limited
    assert "查询" in limited


# ===========================================================================
# 五、知识库检索：命中、来源收集、空库/None/异常降级
# ===========================================================================
def test_knowledge_base_tool_hits_and_collects_sources() -> None:
    """命中时返回来源、页码、相关度与内容，并把命中块写入 collector。"""

    retriever = FakeRetriever(sample_chunks())
    collector = SourceCollector()
    knowledge_base = tools_by_name(retriever, collector, TOP_K=3)["knowledge_base"]

    result = knowledge_base.invoke({"query": "年假"})

    assert "知识库检索结果（按相关度从高到低）" in result
    assert "来源：员工手册.md（第 3 页）" in result
    assert "来源：差旅与费用报销制度.docx（未分页）" in result
    assert "相关度：87%" in result
    assert "相关度：51%" in result
    assert f"内容：{ANNUAL_LEAVE_TEXT}" in result
    assert f"内容：{HOTEL_TEXT}" in result

    assert retriever.calls == [{"query": "年假", "top_k": 3}]
    assert len(collector) == 2
    sources = collector.sources()
    assert [item.source for item in sources] == ["员工手册.md", "差旅与费用报销制度.docx"]
    assert sources[0].page == 3
    assert sources[0].score == 0.873
    assert sources[1].page == 0
    assert sources[1].page_text == "未分页"


def test_knowledge_base_tool_respects_top_k() -> None:
    """top_k 生效：检索参数与返回条数均受配置限制。"""

    retriever = FakeRetriever(sample_chunks())
    collector = SourceCollector()
    knowledge_base = tools_by_name(retriever, collector, TOP_K=1)["knowledge_base"]
    result = knowledge_base.invoke({"query": "年假"})
    assert retriever.calls == [{"query": "年假", "top_k": 1}]
    assert "员工手册.md" in result
    assert "差旅与费用报销制度.docx" not in result
    assert len(collector) == 1


def test_knowledge_base_tool_without_retriever_is_friendly() -> None:
    """未初始化的检索器（None）返回友好提示，不抛异常。"""

    knowledge_base = tools_by_name(None)["knowledge_base"]
    result = knowledge_base.invoke({"query": "年假"})
    assert "尚未初始化" in result
    assert "web_search" in result


def test_knowledge_base_tool_empty_query_does_not_search() -> None:
    """空查询直接提示，不调用检索器，也不写入来源。"""

    retriever = FakeRetriever(sample_chunks())
    collector = SourceCollector()
    knowledge_base = tools_by_name(retriever, collector)["knowledge_base"]
    result = knowledge_base.invoke({"query": "   "})
    assert "请提供" in result
    assert retriever.calls == []
    assert len(collector) == 0


def test_knowledge_base_tool_empty_index_is_friendly() -> None:
    """空库（has_index() 为 False）给出明确的空库提示。"""

    retriever = FakeRetriever([], index_ready=False)
    collector = SourceCollector()
    knowledge_base = tools_by_name(retriever, collector)["knowledge_base"]
    result = knowledge_base.invoke({"query": "年假"})
    assert "知识库当前为空" in result
    assert "重建知识库索引" in result
    assert retriever.calls == []
    assert len(collector) == 0


def test_knowledge_base_tool_no_hits_without_has_index() -> None:
    """检索器没有 has_index() 且返回空列表时，同样返回友好提示。"""

    retriever = SearchOnlyRetriever([])
    collector = SourceCollector()
    knowledge_base = tools_by_name(retriever, collector)["knowledge_base"]
    result = knowledge_base.invoke({"query": "不存在的主题"})
    assert "没有检索到" in result
    assert "不存在的主题" in result
    assert retriever.calls == [{"query": "不存在的主题", "top_k": 4}]
    assert len(collector) == 0


def test_knowledge_base_tool_continues_when_has_index_check_fails() -> None:
    """has_index() 异常不阻断检索，继续调用 search() 并返回结果。"""

    retriever = FakeRetriever(sample_chunks(), has_index_error=RuntimeError("状态检查失败"))
    knowledge_base = tools_by_name(retriever)["knowledge_base"]
    result = knowledge_base.invoke({"query": "年假"})
    assert "员工手册.md" in result
    assert retriever.calls == [{"query": "年假", "top_k": 4}]


def test_knowledge_base_tool_search_exception_is_friendly() -> None:
    """检索抛未知异常：返回中文提示，不泄漏底层异常文本，不写入来源。"""

    retriever = FakeRetriever(sample_chunks(), error=RuntimeError("sqlite disk I/O error"))
    collector = SourceCollector()
    knowledge_base = tools_by_name(retriever, collector)["knowledge_base"]
    result = knowledge_base.invoke({"query": "年假"})
    assert "知识库检索失败" in result
    assert "检索服务暂时不可用" in result
    assert "sqlite" not in result
    assert len(collector) == 0


def test_knowledge_base_tool_known_app_error_message_is_shown() -> None:
    """AppError（如索引与 Embedding 模型不一致）自带的中文提示与建议可展示。"""

    retriever = FakeRetriever(
        sample_chunks(),
        error=IndexMismatchError(
            "当前索引与 Embedding 模型不一致。",
            hint="请点击「重建知识库索引」后重试。",
        ),
    )
    knowledge_base = tools_by_name(retriever)["knowledge_base"]
    result = knowledge_base.invoke({"query": "年假"})
    assert "知识库检索失败" in result
    assert "当前索引与 Embedding 模型不一致" in result
    assert "请点击「重建知识库索引」后重试" in result


def test_knowledge_base_tool_handles_vector_store_error() -> None:
    """VectorStoreError 同样转为友好提示，不抛出。"""

    retriever = FakeRetriever(
        error=VectorStoreError("向量库暂时不可用。", hint="请稍后重试。")
    )
    knowledge_base = tools_by_name(retriever)["knowledge_base"]
    result = knowledge_base.invoke({"query": "年假"})
    assert "知识库检索失败" in result
    assert "向量库暂时不可用" in result
    assert "请稍后重试" in result


def test_knowledge_base_tool_filters_blank_and_malformed_chunks() -> None:
    """空白文本块被过滤；字典形式的检索结果也能被兼容处理。"""

    retriever = SearchOnlyRetriever(
        [
            RetrievedChunk(source="空文本.md", page=1, text="   ", score=0.9),
            RetrievedChunk(source="员工手册.md", page=2, text=ANNUAL_LEAVE_TEXT, score=0.8),
        ]
    )
    collector = SourceCollector()
    knowledge_base = tools_by_name(retriever, collector)["knowledge_base"]
    result = knowledge_base.invoke({"query": "年假"})
    assert "空文本.md" not in result
    assert "来源：员工手册.md（第 2 页）" in result
    assert len(collector) == 1

    # 兼容返回字典的第三方检索器
    class DictRetriever:
        def search(self, query: str, top_k: int | None = None) -> list[dict[str, Any]]:
            return [{"source": "制度.md", "page": 2, "text": "制度内容", "score": 0.6}]

    text = knowledge_base_text("制度", DictRetriever(), top_k=2)
    assert "来源：制度.md（第 2 页）" in text
    assert "相关度：60%" in text


def test_format_knowledge_base_result_limits_content_length() -> None:
    """单条资料过长时按 content_limit 截断并追加省略号；空列表返回空字符串。"""

    chunk = RetrievedChunk(source="长文档.md", page=1, text="甲" * 300, score=0.5)
    text = format_knowledge_base_result([chunk], content_limit=50)
    assert "来源：长文档.md（第 1 页）" in text
    assert "甲" * 50 not in text
    assert "…" in text
    assert format_knowledge_base_result([]) == ""
