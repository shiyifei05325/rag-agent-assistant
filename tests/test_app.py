"""Streamlit 页面测试：缺配置引导、上传文件名安全与完整 UI 交互。

AppTest 会在子进程中运行，避免全局 ``settings`` / ``.env`` 污染测试；
完整交互测试把项目复制到临时目录，用本地 Mock 服务跑通建索引、RAG 与 Agent。
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from app import _human_size, _safe_upload_name
from core.exceptions import DocumentLoadError
from scripts.mock_openai_server import create_server

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_safe_upload_name_blocks_traversal_and_invalid_chars() -> None:
    """上传文件名不能带路径、非法字符或 Windows 保留名。"""

    assert _safe_upload_name("差旅制度.pdf") == "差旅制度.pdf"
    assert _safe_upload_name("../../evil.md") == "evil.md"
    assert _safe_upload_name("..\\..\\secret.md") == "secret.md"
    assert _safe_upload_name('a<b>:c?.md') == "a_b__c_.md"
    assert _safe_upload_name("CON.pdf") == "_CON.pdf"
    assert _safe_upload_name("  report .PDF  ") == "report.pdf"


def test_safe_upload_name_rejects_unsupported_and_empty() -> None:
    """不支持的后缀与空内容文件名直接拒绝。"""

    for name in ("run.exe", "notes", ".env", "script.py", "archive.zip"):
        with pytest.raises(DocumentLoadError):
            _safe_upload_name(name)


def test_human_size() -> None:
    """字节数展示格式。"""

    assert _human_size(512) == "512 B"
    assert _human_size(2048) == "2.0 KB"
    assert _human_size(3 * 1024 * 1024) == "3.0 MB"


def _missing_config_env() -> dict[str, str]:
    """强制清空必填配置，确保测试不读取开发机上的真实 .env。"""

    env = os.environ.copy()
    for key in (
        "LLM_BASE_URL",
        "LLM_API_KEY",
        "LLM_MODEL",
        "EMBED_BASE_URL",
        "EMBED_API_KEY",
        "EMBED_MODEL",
    ):
        env[key] = ""
    env["PYTHONUTF8"] = "1"
    return env


def test_app_missing_config_shows_guidance() -> None:
    """未配置时页面可正常渲染，给出配置引导并禁用聊天/重建。"""

    script = """
from streamlit.testing.v1 import AppTest

at = AppTest.from_file("app.py", default_timeout=60)
at.run()
assert not at.exception, at.exception
warnings = " ".join(item.value for item in at.warning)
assert "尚未完成模型配置" in warnings, warnings
assert at.radio[0].options == ["RAG 知识库问答", "Agent 智能体"]
assert at.chat_input[0].disabled is True
buttons = {button.label: button for button in at.button}
assert buttons["重建知识库索引"].disabled is True
assert buttons["年假天数怎么算？"].disabled is True
print("OK")
"""
    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(PROJECT_ROOT),
        env=_missing_config_env(),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
        check=False,
    )
    assert completed.returncode == 0, (
        f"STDOUT:\n{completed.stdout[-2000:]}\nSTDERR:\n{completed.stderr[-2000:]}"
    )
    assert "OK" in completed.stdout


@pytest.mark.integration
def test_app_full_ui_flow_with_mock_openai(tmp_path: Path) -> None:
    """真实 Streamlit 事件循环：重建索引 → RAG → Agent 多工具 → 多轮追问 → 清空。"""

    server = create_server(host="127.0.0.1", port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{port}/v1"

    app_dir = tmp_path / "app"
    try:
        shutil.copytree(
            PROJECT_ROOT,
            app_dir,
            ignore=shutil.ignore_patterns(
                "__pycache__",
                ".pytest_cache",
                "storage",
                "tests",
                "scripts",
                ".git",
                "*.pyc",
                ".env",
            ),
        )
        env = os.environ.copy()
        env.update(
            {
                "LLM_BASE_URL": base_url,
                "LLM_API_KEY": "mock-key-for-test",
                "LLM_MODEL": "mock-chat",
                "EMBED_BASE_URL": base_url,
                "EMBED_API_KEY": "mock-key-for-test",
                "EMBED_MODEL": "mock-embedding",
                "TOP_K": "4",
                "MAX_HISTORY_TURNS": "3",
                "PYTHONUTF8": "1",
                "PYTHONPATH": str(app_dir),
            }
        )
        script = r"""
import json
from streamlit.testing.v1 import AppTest

at = AppTest.from_file("app.py", default_timeout=90)
at.run()
assert not at.exception, at.exception
assert at.chat_input[0].disabled is True

rebuild = next(button for button in at.button if button.label == "重建知识库索引")
assert rebuild.disabled is False
rebuild.click().run()
assert not at.exception, at.exception
info = at.session_state["index_info"]
assert info is not None and info.chunk_count > 0 and info.doc_count == 3
assert any("知识库索引已更新" in item.value for item in at.success)
assert at.chat_input[0].disabled is False

# RAG 问答 + 来源
at.chat_input[0].set_value("入职满 3 年的员工有几天年假？").run()
assert not at.exception, at.exception
messages = at.session_state["messages"]
assert messages[-1]["role"] == "assistant", messages[-1]
assert "8 天" in messages[-1]["content"], messages[-1]["content"]
assert messages[-1]["sources"], "RAG 回答应带来源"
assert any(item["source"] == "员工手册.md" for item in messages[-1]["sources"])
assert "page" in messages[-1]["sources"][0] and "snippet" in messages[-1]["sources"][0]

# 切换 Agent 模式并执行 知识库 + 计算器 多步任务
at.radio[0].set_value("Agent 智能体").run()
assert not at.exception, at.exception
complex_question = (
    "我下周一去上海出差 3 天，住 2 晚，每晚 550 元。"
    "请结合差旅制度，用计算器算一下住宿费、伙食补助、市内交通补贴和出差补贴合计能报销多少。"
)
at.chat_input[0].set_value(complex_question).run()
assert not at.exception, at.exception
messages = at.session_state["messages"]
last = messages[-1]
assert last["mode"] == "agent", last
tool_names = [call["name"] for call in last["tool_calls"]]
assert tool_names == ["knowledge_base", "calculator"], tool_names
assert "2000" in last["content"], last["content"]
assert last["sources"], "Agent 应展示知识库来源"

# Agent 多轮追问：省略“年假”主题词，仍结合历史检索
at.chat_input[0].set_value("那满 5 年呢？").run()
assert not at.exception, at.exception
messages = at.session_state["messages"]
last = messages[-1]
assert [call["name"] for call in last["tool_calls"]] == ["knowledge_base"], last["tool_calls"]
assert "10 天" in last["content"], last["content"]

# 清空对话
clear = next(button for button in at.button if button.label == "清空对话")
clear.click().run()
assert not at.exception, at.exception
assert at.session_state["messages"] == []
print(json.dumps({"ok": True, "chunks": info.chunk_count}, ensure_ascii=False))
"""
        completed = subprocess.run(
            [sys.executable, "-c", script],
            cwd=str(app_dir),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=240,
            check=False,
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    assert completed.returncode == 0, (
        "Streamlit UI 流程失败\n"
        f"STDOUT:\n{completed.stdout[-4000:]}\n"
        f"STDERR:\n{completed.stderr[-4000:]}"
    )
    lines = [line.strip() for line in completed.stdout.splitlines() if line.strip()]
    payload = json.loads(lines[-1])
    assert payload["ok"] is True
    assert payload["chunks"] > 0
