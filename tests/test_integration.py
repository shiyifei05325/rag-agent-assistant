"""端到端集成测试：真实 LangChain / Chroma / 工具链路 + 本地 Mock OpenAI 服务。

不访问真实 API 与真实网络；用独立临时索引目录，避免污染项目 storage。
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
import threading
from pathlib import Path

import pytest

from scripts.mock_openai_server import create_server

PROJECT_ROOT = Path(__file__).resolve().parents[1]

_E2E_SCRIPT = textwrap.dedent(
    r"""
    import json
    import shutil
    import tempfile

    from config import DATA_DIR, settings
    from core.agent import build_agent
    from core.document_loader import load_all_documents, split_documents
    from core.rag_chain import answer_with_sources
    from core.vector_store import KnowledgeBase

    tmpdir = tempfile.mkdtemp(prefix="office_kb_e2e_")
    try:
        documents = load_all_documents(DATA_DIR)
        assert len(documents) >= 3, "示例文档应至少 3 份"
        chunks = split_documents(documents)
        assert chunks, "切分后应有文本块"

        store = KnowledgeBase(settings=settings, persist_dir=tmpdir)
        info = store.build_index(chunks)
        assert info.chunk_count == len(chunks)
        assert info.doc_count == 3
        assert store.has_index() and store.count() == len(chunks)

        # 1) RAG：答案 + 来源（文件名 / 页码 / 片段），且按文件+页码去重
        answer, sources = answer_with_sources("入职满 3 年的员工有几天年假？", store)
        assert "8 天" in answer, answer
        assert sources, "RAG 应返回来源"
        assert any(item.source == "员工手册.md" for item in sources), [
            (item.source, item.page) for item in sources
        ]
        keys = [(item.source, item.page) for item in sources]
        assert len(keys) == len(set(keys)), "来源必须按文件名+页码去重"
        assert all(item.snippet for item in sources)

        # 2) RAG 多轮：查询改写 + 历史参与回答，追问仍命中知识库
        followup, followup_sources = answer_with_sources(
            "那满 5 年呢？",
            store,
            chat_history=[
                {"role": "user", "content": "入职满 3 年的员工有几天年假？"},
                {
                    "role": "assistant",
                    "content": "入职满 3 年不满 5 年的员工每年享有 8 天带薪年假。[来源: 员工手册.md]",
                },
            ],
        )
        assert "10 天" in followup, followup
        assert followup_sources

        # 3) Agent 多步：先检索知识库，再调用计算器；答案与来源可追溯
        agent = build_agent(store)
        complex_question = (
            "我下周一去上海出差 3 天，住 2 晚，每晚 550 元。"
            "请结合差旅制度，用计算器算一下住宿费、伙食补助、市内交通补贴和出差补贴合计能报销多少。"
        )
        result = agent.run(complex_question)
        tool_names = [call.name for call in result.tool_calls]
        assert tool_names == ["knowledge_base", "calculator"], tool_names
        assert "2000" in result.answer, result.answer
        assert "2000" in result.tool_calls[1].output, result.tool_calls[1].output
        assert any(item.source == "差旅与费用报销制度.md" for item in result.sources), [
            item.source for item in result.sources
        ]

        # 4) Agent 时间工具
        time_result = agent.run("现在是几月几日、星期几？")
        assert [call.name for call in time_result.tool_calls] == ["current_time"]
        assert "星期" in time_result.answer
        assert "日期" in time_result.tool_calls[0].output

        # 5) Agent 多轮：当前句省略主题，仍能结合历史检索并回答
        multi_result = agent.run(
            "那满 5 年呢？",
            history=[
                {"role": "user", "content": "入职满 3 年的员工有几天年假？"},
                {"role": "assistant", "content": "8 天。"},
            ],
        )
        assert [call.name for call in multi_result.tool_calls] == ["knowledge_base"]
        assert "10 天" in multi_result.answer, multi_result.answer

        print(
            json.dumps(
                {
                    "ok": True,
                    "chunks": info.chunk_count,
                    "rag_sources": len(sources),
                    "agent_tools": tool_names,
                    "time_tools": [call.name for call in time_result.tool_calls],
                    "multi_turn_tools": [call.name for call in multi_result.tool_calls],
                },
                ensure_ascii=False,
            )
        )
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
    """
)


@pytest.mark.integration
def test_end_to_end_rag_and_agent_with_mock_openai() -> None:
    """启动本地 Mock 服务，在子进程中跑通建索引、RAG、Agent 与多轮记忆。"""

    server = create_server(host="127.0.0.1", port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    base_url = f"http://127.0.0.1:{port}/v1"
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
            "CHUNK_SIZE": "500",
            "CHUNK_OVERLAP": "80",
            "PYTHONUTF8": "1",
        }
    )
    try:
        completed = subprocess.run(
            [sys.executable, "-c", _E2E_SCRIPT],
            cwd=str(PROJECT_ROOT),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=180,
            check=False,
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    assert completed.returncode == 0, (
        "端到端脚本失败\n"
        f"STDOUT:\n{completed.stdout[-3000:]}\n"
        f"STDERR:\n{completed.stderr[-3000:]}"
    )
    lines = [line.strip() for line in completed.stdout.splitlines() if line.strip()]
    assert lines, "端到端脚本应输出 JSON 结果"
    payload = json.loads(lines[-1])
    assert payload["ok"] is True
    assert payload["chunks"] > 0
    assert payload["agent_tools"] == ["knowledge_base", "calculator"]
    assert payload["multi_turn_tools"] == ["knowledge_base"]
