"""智办公 · RAG + Agent 智能办公助手（Streamlit 入口）。

页面能力：
- RAG 知识库问答：严格依据检索资料作答，展示文件名、页码与片段来源；
- Agent 智能体：模型自主选择知识库检索、DuckDuckGo 联网搜索、安全计算器、当前时间；
- 多轮对话记忆：同一会话内的历史会传给 RAG / Agent（最近若干轮）；
- 文档上传、索引重建、索引状态与模型配置展示。
"""

from __future__ import annotations

import hashlib
import html
import json
import logging
import re
import time
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import streamlit as st

from config import DATA_DIR, ENV_FILE, mask_secret, settings
from core.agent import AgentResult, OfficeAgent, build_agent
from core.document_loader import (
    SUPPORTED_EXTENSIONS,
    list_document_files,
    load_all_documents,
    split_documents,
)
from core.exceptions import AppError, DocumentLoadError
from core.rag_chain import answer_with_sources
from core.sources import page_label
from core.vector_store import IndexInfo, get_vector_store

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)

# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------
MODE_RAG = "RAG 知识库问答"
MODE_AGENT = "Agent 智能体"
MODE_OPTIONS = [MODE_RAG, MODE_AGENT]
MODE_KEYS = {MODE_RAG: "rag", MODE_AGENT: "agent"}

TOOL_NAMES = ("knowledge_base", "web_search", "calculator", "current_time")
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
ALLOWED_UPLOAD_TYPES = ["pdf", "docx", "txt", "md"]

SAMPLE_QUESTIONS: dict[str, list[dict[str, str]]] = {
    "rag": [
        {
            "label": "年假天数怎么算？",
            "hint": "入职满 3 年有几天年假",
            "prompt": "入职满 3 年的员工有几天年假？",
        },
        {
            "label": "上海住宿上限？",
            "hint": "一线城市差旅住宿标准",
            "prompt": "上海出差住宿费每晚最多能报销多少？",
        },
        {
            "label": "报销时限与材料",
            "hint": "出差回来后多久内提交报销",
            "prompt": "出差回来后多久内要提交报销？需要准备哪些材料？",
        },
        {
            "label": "AI 工具使用规范",
            "hint": "公司对员工使用 AI 工具的要求",
            "prompt": "公司对员工使用 AI 工具有哪些规定？",
        },
    ],
    "agent": [
        {
            "label": "多步：差旅报销计算",
            "hint": "查制度 + 用计算器算出合计",
            "prompt": (
                "我下周一去上海出差 3 天，住 2 晚，每晚 550 元。"
                "请结合差旅制度，用计算器算一下住宿费、伙食补助、市内交通补贴和出差补贴合计能报销多少。"
            ),
        },
        {
            "label": "安全计算器",
            "hint": "精确计算，不心算",
            "prompt": "请用计算器计算 (1280 + 360) * 0.85 - 200。",
        },
        {
            "label": "当前时间",
            "hint": "日期、时间与星期",
            "prompt": "现在是几月几日、星期几？",
        },
        {
            "label": "联网搜索",
            "hint": "DuckDuckGo 实时检索",
            "prompt": "请联网搜索 2026 年 AI Agent 领域的最新进展，并总结 3 条要点。",
        },
    ],
}


# ---------------------------------------------------------------------------
# 样式：蓝白主视觉 + 卡片化内容，全部内联，无外部资源依赖
# ---------------------------------------------------------------------------
CSS_STYLE = """
<style>
:root {
  --ink: #0f172a;
  --muted: #64748b;
  --blue: #2563eb;
  --blue-deep: #1d4ed8;
  --line: #e2e8f0;
  --soft: #f8fafc;
}
.stApp {
  background:
    radial-gradient(1100px 560px at 88% -8%, #dbeafe 0%, transparent 62%),
    radial-gradient(900px 520px at -12% 28%, #e0e7ff 0%, transparent 58%),
    #f6f8fc;
  color: var(--ink);
}
[data-testid="stHeader"] { background: transparent; }
#MainMenu, footer { visibility: hidden; }
/* 隐藏 Streamlit 开发工具条（Stop / Deploy 等），避免干扰产品界面与截图 */
[data-testid="stToolbar"],
[data-testid="stToolbarActions"],
[data-testid="stAppDeployButton"],
[data-testid="stMainMenu"],
[data-testid="stStatusWidget"] { display: none !important; }
.block-container {
  max-width: 1120px;
  padding-top: 1.7rem;
  padding-bottom: 6.5rem;
}

/* ---------- 侧边栏 ---------- */
[data-testid="stSidebar"] {
  background: #ffffff;
  border-right: 1px solid #e6ebf5;
}
[data-testid="stSidebar"] > div:first-child { padding-top: 1.1rem; }
.brand {
  display: flex;
  align-items: center;
  gap: 12px;
  padding: 13px 14px;
  margin-bottom: 14px;
  border-radius: 16px;
  color: #fff;
  background: linear-gradient(135deg, #0b1f52 0%, #1d4ed8 100%);
  box-shadow: 0 12px 26px rgba(29, 78, 216, 0.22);
}
.brand-mark {
  width: 38px;
  height: 38px;
  border-radius: 11px;
  display: flex;
  align-items: center;
  justify-content: center;
  font-size: 19px;
  font-weight: 800;
  background: rgba(255, 255, 255, 0.16);
  border: 1px solid rgba(255, 255, 255, 0.22);
}
.brand-title { font-size: 17px; font-weight: 700; line-height: 1.2; letter-spacing: 0.2px; }
.brand-sub { margin-top: 3px; font-size: 10.5px; color: #c7d7fb; letter-spacing: 0.5px; }
.side-section {
  margin: 15px 0 7px;
  font-size: 11px;
  font-weight: 700;
  letter-spacing: 1.4px;
  color: #64748b;
  text-transform: uppercase;
}
[data-testid="stSidebar"] div[role="radiogroup"] {
  display: flex;
  flex-direction: column;
  gap: 8px;
}
[data-testid="stSidebar"] div[role="radiogroup"] > label {
  margin: 0;
  padding: 9px 12px;
  border: 1px solid #e2e8f0;
  border-radius: 11px;
  background: #f8fafc;
  transition: border-color 0.15s ease, background 0.15s ease;
}
[data-testid="stSidebar"] div[role="radiogroup"] > label:hover {
  border-color: #93c5fd;
  background: #f0f7ff;
}
[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {
  border-color: #2563eb;
  background: #eff6ff;
  box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.08);
}
.status-card {
  padding: 12px 13px;
  margin: 4px 0 8px;
  border: 1px solid #e5eaf3;
  border-radius: 13px;
  background: #ffffff;
  box-shadow: 0 6px 18px rgba(15, 23, 42, 0.035);
}
.status-top {
  display: flex;
  align-items: center;
  gap: 8px;
  font-size: 13px;
  font-weight: 650;
  color: #0f172a;
}
.status-dot {
  width: 8px;
  height: 8px;
  border-radius: 50%;
  background: #10b981;
  box-shadow: 0 0 0 3px rgba(16, 185, 129, 0.14);
}
.status-dot.idle { background: #94a3b8; box-shadow: 0 0 0 3px rgba(148, 163, 184, 0.14); }
.status-dot.warn { background: #f59e0b; box-shadow: 0 0 0 3px rgba(245, 158, 11, 0.15); }
.status-grid {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 7px;
  margin-top: 10px;
}
.stat {
  padding: 7px 9px;
  border: 1px solid #eef2f7;
  border-radius: 9px;
  background: #f8fafc;
}
.stat-label { font-size: 10px; color: #64748b; letter-spacing: 0.2px; }
.stat-value { margin-top: 1px; font-size: 13.5px; font-weight: 700; color: #0f172a; }
.status-foot {
  margin-top: 9px;
  font-size: 10.5px;
  line-height: 1.65;
  color: #64748b;
  word-break: break-all;
}
.status-hint { margin-top: 7px; font-size: 11.5px; line-height: 1.6; color: #64748b; }
[data-testid="stSidebar"] .stButton > button {
  border-radius: 10px;
  font-weight: 600;
}
[data-testid="stSidebar"] [data-testid="stFileUploader"] {
  padding: 2px 0;
}

/* ---------- Hero ---------- */
.hero {
  position: relative;
  overflow: hidden;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 28px;
  padding: 34px 36px;
  border-radius: 24px;
  color: #fff;
  background: linear-gradient(128deg, #08173d 0%, #122f7f 46%, #1d4ed8 100%);
  box-shadow: 0 24px 60px rgba(15, 42, 107, 0.24);
}
.hero::before {
  content: "";
  position: absolute;
  width: 420px;
  height: 420px;
  right: -130px;
  top: -190px;
  border-radius: 50%;
  background: radial-gradient(circle, rgba(96, 165, 250, 0.48) 0%, rgba(96, 165, 250, 0) 68%);
}
.hero::after {
  content: "";
  position: absolute;
  inset: 0;
  opacity: 0.28;
  background-image:
    linear-gradient(rgba(255, 255, 255, 0.07) 1px, transparent 1px),
    linear-gradient(90deg, rgba(255, 255, 255, 0.07) 1px, transparent 1px);
  background-size: 34px 34px;
  mask-image: linear-gradient(90deg, transparent 18%, #000 80%);
}
.hero-main { position: relative; z-index: 2; min-width: 0; }
.hero-kicker {
  display: flex;
  align-items: center;
  gap: 8px;
  margin-bottom: 11px;
  font-size: 10.5px;
  font-weight: 700;
  letter-spacing: 2.1px;
  color: #bfdbfe;
}
.hero-pulse {
  width: 7px;
  height: 7px;
  border-radius: 50%;
  background: #34d399;
  box-shadow: 0 0 0 4px rgba(52, 211, 153, 0.16);
}
.hero h1 {
  margin: 0;
  padding: 0;
  font-size: 43px;
  line-height: 1.08;
  font-weight: 800;
  letter-spacing: 0.02em;
  color: #ffffff;
}
.hero-subtitle {
  margin-top: 8px;
  font-size: 20px;
  font-weight: 600;
  letter-spacing: 0.01em;
  color: #dbeafe;
}
.hero-desc {
  max-width: 620px;
  margin: 14px 0 18px;
  font-size: 13.5px;
  line-height: 1.85;
  color: #c9d8f7;
}
.hero-tags { display: flex; flex-wrap: wrap; gap: 8px; }
.hero-tag {
  padding: 5px 10px;
  border: 1px solid rgba(255, 255, 255, 0.16);
  border-radius: 999px;
  background: rgba(255, 255, 255, 0.09);
  color: #e4eeff;
  font-size: 11px;
  letter-spacing: 0.2px;
}
.hero-panel {
  position: relative;
  z-index: 2;
  flex: 0 0 308px;
  padding: 18px 18px 14px;
  border: 1px solid rgba(255, 255, 255, 0.16);
  border-radius: 18px;
  background: rgba(255, 255, 255, 0.085);
  backdrop-filter: blur(10px);
  box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.12);
}
.panel-kicker {
  margin-bottom: 12px;
  font-size: 9.5px;
  font-weight: 700;
  letter-spacing: 1.8px;
  color: #a9c4f8;
}
.flow-item {
  display: flex;
  gap: 10px;
  align-items: flex-start;
  padding: 8px 0;
  border-bottom: 1px solid rgba(255, 255, 255, 0.08);
  font-size: 11.5px;
  line-height: 1.65;
  color: #e4eeff;
}
.flow-item:last-child { border-bottom: none; padding-bottom: 2px; }
.flow-no {
  flex: 0 0 auto;
  width: 22px;
  height: 22px;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  border-radius: 7px;
  background: rgba(255, 255, 255, 0.13);
  font-size: 9.5px;
  font-weight: 700;
  color: #dbeafe;
}

/* ---------- 模式条 / 提示 ---------- */
.mode-strip {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 16px;
  margin: 14px 0 6px;
  padding: 14px 17px;
  border: 1px solid #e3e9f4;
  border-radius: 15px;
  background: rgba(255, 255, 255, 0.82);
  box-shadow: 0 6px 20px rgba(15, 23, 42, 0.035);
  backdrop-filter: blur(8px);
}
.mode-left { display: flex; align-items: center; gap: 11px; min-width: 0; }
.mode-icon {
  flex: 0 0 auto;
  width: 36px;
  height: 36px;
  display: flex;
  align-items: center;
  justify-content: center;
  border-radius: 11px;
  background: #eff6ff;
  color: #2563eb;
  font-size: 17px;
}
.mode-kicker { font-size: 9.5px; font-weight: 700; letter-spacing: 1.4px; color: #64748b; }
.mode-title { margin-top: 2px; font-size: 14.5px; font-weight: 700; color: #0f172a; }
.mode-desc { margin-top: 2px; font-size: 11.5px; line-height: 1.55; color: #64748b; }
.mode-right { flex: 0 0 auto; text-align: right; }
.mode-stat { font-size: 12px; font-weight: 650; color: #1d4ed8; }
.mode-tools { margin-top: 4px; font-size: 10px; color: #64748b; }

/* ---------- 欢迎区 ---------- */
.welcome {
  margin-top: 14px;
  padding: 4px 2px 0;
}
.welcome-kicker {
  font-size: 10px;
  font-weight: 700;
  letter-spacing: 1.7px;
  color: #2563eb;
}
.welcome-title {
  margin-top: 5px;
  font-size: 23px;
  font-weight: 760;
  letter-spacing: -0.01em;
  color: #0f172a;
}
.welcome-desc {
  margin-top: 6px;
  max-width: 760px;
  font-size: 13px;
  line-height: 1.75;
  color: #64748b;
}
.feature-grid {
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 10px;
  margin: 14px 0 16px;
}
.feature-card {
  padding: 13px 15px;
  border: 1px solid #e5eaf3;
  border-radius: 14px;
  background: rgba(255, 255, 255, 0.8);
}
.feature-title { font-size: 12.5px; font-weight: 700; color: #0f172a; }
.feature-desc { margin-top: 4px; font-size: 11px; line-height: 1.65; color: #64748b; }

/* ---------- 对话与来源 ---------- */
[data-testid="stChatMessage"] {
  margin-bottom: 2px;
  padding: 15px 18px;
  border: 1px solid #e5eaf3;
  border-radius: 17px;
  background: rgba(255, 255, 255, 0.86);
  box-shadow: 0 5px 20px rgba(15, 23, 42, 0.035);
  backdrop-filter: blur(6px);
}
[data-testid="stChatMessage"] p { line-height: 1.78; }
.msg-meta {
  margin: 9px 0 2px;
  font-size: 10px;
  letter-spacing: 0.25px;
  color: #94a3b8;
}
.source-card {
  margin-bottom: 8px;
  padding: 10px 12px;
  border: 1px solid #e6ecf7;
  border-radius: 11px;
  background: #fbfdff;
}
.source-head {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 7px;
  margin-bottom: 6px;
  font-size: 12px;
}
.source-index {
  width: 20px;
  height: 20px;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  border-radius: 6px;
  background: #e8f0ff;
  color: #2563eb;
  font-size: 10.5px;
  font-weight: 700;
}
.source-name { font-weight: 650; color: #0f172a; word-break: break-all; }
.source-page {
  padding: 1px 7px;
  border-radius: 999px;
  background: #f1f5f9;
  color: #475569;
  font-size: 10.5px;
}
.source-score {
  margin-left: auto;
  padding: 1px 7px;
  border-radius: 999px;
  background: #eff6ff;
  color: #2563eb;
  font-size: 10.5px;
}
.source-snippet {
  font-size: 12px;
  line-height: 1.72;
  color: #475569;
  white-space: pre-wrap;
  word-break: break-word;
}
.welcome-caption {
  margin: 8px 0 12px;
  font-size: 12px;
  color: #64748b;
}

/* ---------- 底部输入框 ---------- */
[data-testid="stChatInput"] {
  border: 1px solid #dbe4f3;
  border-radius: 16px;
  background: #ffffff;
  box-shadow: 0 12px 34px rgba(15, 23, 42, 0.08);
}

@media (max-width: 900px) {
  .hero { padding: 24px 22px; }
  .hero h1 { font-size: 32px; }
  .hero-subtitle { font-size: 17px; }
  .hero-panel { display: none; }
  .feature-grid { grid-template-columns: 1fr; }
  .mode-strip { align-items: flex-start; flex-direction: column; }
  .mode-right { text-align: left; }
}
</style>
"""


# ---------------------------------------------------------------------------
# 基础工具
# ---------------------------------------------------------------------------
def _esc(value: object) -> str:
    """HTML 转义，防止文件名、模型名等动态内容注入页面。"""

    return html.escape(str(value), quote=True)


def _human_size(size: int) -> str:
    """把字节数格式化为易读的 KB / MB。"""

    if size < 1024:
        return f"{size} B"
    if size < 1024 * 1024:
        return f"{size / 1024:.1f} KB"
    return f"{size / (1024 * 1024):.1f} MB"


def _current_mode() -> str:
    """返回当前模式的短标识：rag 或 agent。"""

    label = st.session_state.get("mode", MODE_RAG)
    return MODE_KEYS.get(str(label), "rag")


def _index_mismatch(info: IndexInfo | None) -> bool:
    """索引记录的 Embedding 模型与当前配置是否不一致。"""

    return bool(
        info
        and info.embedding_model
        and settings.EMBED_MODEL
        and info.embedding_model != settings.EMBED_MODEL
    )


def _index_usable(info: IndexInfo | None) -> bool:
    """索引存在、非空且与当前向量模型兼容时，RAG 才可用。"""

    return bool(info and info.chunk_count > 0 and not _index_mismatch(info))


def _local_files() -> list[Path]:
    """安全地列出 data/docs 下的可索引文档。"""

    try:
        return list_document_files(DATA_DIR)
    except Exception:
        logger.exception("读取本地文档列表失败")
        return []


def _safe_upload_name(name: str) -> str:
    """清洗上传文件名，阻止路径穿越、非法字符与 Windows 保留名。"""

    raw = str(name or "").replace("\\", "/")
    base = raw.rsplit("/", 1)[-1].strip()
    base = re.sub(r'[<>:"|?*\x00-\x1f]', "_", base)
    base = re.sub(r"\s+", " ", base).strip(" .")
    if not base:
        base = "未命名文档"
    path = Path(base)
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise DocumentLoadError(
            f"不支持的文件类型「{suffix or '无后缀'}」，仅支持 PDF、DOCX、TXT、MD。"
        )
    stem = path.stem.strip(" .") or "未命名文档"
    reserved = {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
    if stem.upper() in reserved:
        stem = f"_{stem}"
    if len(stem) > 80:
        stem = stem[:80].rstrip(" .") or "未命名文档"
    return f"{stem}{suffix}"


def _save_uploads(uploaded_files: Sequence[Any]) -> None:
    """把上传文件保存到 data/docs。

    - 仅保存文件，不自动重建索引，避免上传多个文件时反复触发昂贵的向量化；
    - 同名文件覆盖，内容完全相同时跳过；
    - 采用临时文件 + 原子替换，避免写入一半的损坏文档；
    - 单文件失败不影响其他文件。
    """

    if not uploaded_files:
        st.session_state.upload_signature = None
        st.session_state.uploaded_files = []
        return

    try:
        entries = []
        for uploaded in uploaded_files:
            data = uploaded.getvalue()
            entries.append(
                (
                    str(uploaded.name),
                    len(data),
                    hashlib.sha1(data).hexdigest(),
                    data,
                )
            )
    except Exception:
        logger.exception("读取上传文件失败")
        st.error("读取上传文件失败，请重新选择文件。")
        return

    signature = tuple((name, size, digest) for name, size, digest, _ in entries)
    if signature == st.session_state.get("upload_signature"):
        return

    saved: list[str] = []
    skipped: list[str] = []
    errors: list[str] = []
    data_dir = DATA_DIR.resolve()
    data_dir.mkdir(parents=True, exist_ok=True)

    for original_name, size, digest, data in entries:
        try:
            safe_name = _safe_upload_name(original_name)
            target = (data_dir / safe_name).resolve()
            if target.parent != data_dir:
                raise DocumentLoadError("文件名包含非法路径。")
            if size == 0:
                raise DocumentLoadError("文件内容为空。")
            if size > MAX_UPLOAD_BYTES:
                raise DocumentLoadError(
                    f"文件过大（{_human_size(size)}），单文件上限为 {_human_size(MAX_UPLOAD_BYTES)}。"
                )
            if target.exists() and target.is_file():
                existing_digest = hashlib.sha1(target.read_bytes()).hexdigest()
                if existing_digest == digest:
                    skipped.append(safe_name)
                    continue
            temp_path = target.with_name(f".{target.name}.{uuid.uuid4().hex}.part")
            try:
                temp_path.write_bytes(data)
                temp_path.replace(target)
            finally:
                if temp_path.exists():
                    temp_path.unlink(missing_ok=True)
            saved.append(safe_name)
        except AppError as exc:
            errors.append(f"{original_name}：{exc}")
        except Exception:
            logger.exception("保存上传文件失败：%s", original_name)
            errors.append(f"{original_name}：保存失败，请检查文件权限或磁盘空间。")

    st.session_state.upload_signature = signature
    st.session_state.uploaded_files = sorted(set(saved + skipped))

    for message in errors:
        st.error(f"未保存：{message}")
    if saved:
        st.toast(f"已保存 {len(saved)} 个文件，请点击「重建知识库索引」", icon="📥")
    if saved or skipped:
        st.caption(
            f"已接收 {len(saved) + len(skipped)} 个文件。"
            "新文档不会自动入库，请点击下方「重建知识库索引」。"
        )


# ---------------------------------------------------------------------------
# 会话状态初始化
# ---------------------------------------------------------------------------
def _init_state() -> None:
    """初始化 session_state，并在首次加载时自动恢复已有索引。"""

    defaults: dict[str, Any] = {
        "messages": [],
        "uploaded_files": [],
        "upload_signature": None,
        "vector_store": None,
        "index_info": None,
        "index_error": None,
        "agent": None,
        "pending_prompt": None,
        "flash": None,
        "initialized": False,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

    if st.session_state.initialized:
        return
    st.session_state.initialized = True

    # 配置缺失时保留上传能力，但不去构造模型客户端
    if settings.check():
        return

    try:
        store = get_vector_store(settings)
        st.session_state.vector_store = store
        info = store.get_index_info()
        st.session_state.index_info = info
        if info is not None:
            logger.info(
                "已自动加载本地索引：%s 个文档 / %s 个文本块",
                info.doc_count,
                info.chunk_count,
            )
    except Exception as exc:
        logger.exception("初始化向量库失败")
        if isinstance(exc, AppError):
            st.session_state.index_error = exc.display()
        else:
            st.session_state.index_error = (
                "向量库初始化失败，请检查 storage/chroma 目录权限；"
                "如索引已损坏，可清理该目录后重新构建。"
            )


# ---------------------------------------------------------------------------
# 渲染：来源与工具调用
# ---------------------------------------------------------------------------
def _render_sources(sources: Sequence[Mapping[str, Any]]) -> None:
    """渲染来源卡片：文件名、页码、相关度和片段，全部做 HTML 转义。"""

    if not sources:
        return
    with st.expander(f"📚 参考来源 · {len(sources)} 处", expanded=False):
        for index, item in enumerate(sources, start=1):
            source = str(item.get("source", "未知文件"))
            try:
                page = int(item.get("page") or 0)
            except (TypeError, ValueError):
                page = 0
            snippet = str(item.get("snippet", "")) or "（无片段）"
            score_value = item.get("score")
            score_html = ""
            if isinstance(score_value, (int, float)):
                clamped = max(0.0, min(1.0, float(score_value)))
                score_html = f'<span class="source-score">相关度 {clamped:.0%}</span>'
            st.markdown(
                (
                    '<div class="source-card">'
                    '<div class="source-head">'
                    f'<span class="source-index">{index}</span>'
                    f'<span class="source-name">{_esc(source)}</span>'
                    f'<span class="source-page">{_esc(page_label(page))}</span>'
                    f"{score_html}"
                    "</div>"
                    f'<div class="source-snippet">{_esc(snippet)}</div>'
                    "</div>"
                ),
                unsafe_allow_html=True,
            )


def _clip_preserve(text: str, limit: int = 450) -> str:
    """保留换行地截断工具输出，便于在界面中观察。"""

    cleaned = (text or "").strip()
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: limit - 1].rstrip() + "…"


def _render_tool_calls(tool_calls: Sequence[Mapping[str, Any]]) -> None:
    """渲染 Agent 的工具调用轨迹（参数 + 返回节选）。"""

    if not tool_calls:
        return
    names: list[str] = []
    for call in tool_calls:
        name = str(call.get("name", "未知工具"))
        names.append(name if name in TOOL_NAMES else "unknown_tool")
    summary = " → ".join(names)
    with st.expander(f"🔧 工具调用 · {len(tool_calls)} 次（{summary}）", expanded=False):
        for index, call in enumerate(tool_calls, start=1):
            name = str(call.get("name", "未知工具"))
            label = name if name in TOOL_NAMES else "未知工具"
            st.markdown(f"**{index}. `{label}`**")
            args = call.get("args", {})
            try:
                args_text = json.dumps(args, ensure_ascii=False, indent=2, default=str)
            except (TypeError, ValueError):
                args_text = str(args)
            st.caption("调用参数")
            st.code(args_text, language="json")
            st.caption("工具返回（节选）")
            st.code(_clip_preserve(str(call.get("output", ""))), language="text")


def _render_assistant_body(message: Mapping[str, Any]) -> None:
    """渲染助手消息正文、元信息、工具轨迹与来源。"""

    content = str(message.get("content", "")).strip() or "（无内容）"
    if message.get("error"):
        st.error(content)
        return

    st.markdown(content)
    meta: list[str] = []
    mode = message.get("mode")
    if mode == "rag":
        meta.append("RAG 模式")
    elif mode == "agent":
        meta.append("Agent 模式")
    tool_calls = message.get("tool_calls") or []
    sources = message.get("sources") or []
    if tool_calls:
        meta.append(f"工具调用 {len(tool_calls)} 次")
    if sources:
        meta.append(f"参考来源 {len(sources)} 处")
    elapsed = message.get("elapsed")
    if isinstance(elapsed, (int, float)):
        meta.append(f"耗时 {elapsed:.1f}s")
    if meta:
        st.markdown(
            f'<div class="msg-meta">{_esc(" · ".join(meta))}</div>',
            unsafe_allow_html=True,
        )
    if tool_calls:
        _render_tool_calls(tool_calls)
    if sources:
        _render_sources(sources)


def _render_message(message: Mapping[str, Any]) -> None:
    """按角色渲染一条聊天消息。"""

    role = str(message.get("role", "assistant"))
    avatar = "🧑‍💼" if role == "user" else "🤖"
    with st.chat_message(role, avatar=avatar):
        if role == "user":
            st.markdown(str(message.get("content", "")))
        else:
            _render_assistant_body(message)


# ---------------------------------------------------------------------------
# 渲染：侧边栏
# ---------------------------------------------------------------------------
def _render_brand() -> None:
    """侧边栏品牌区。"""

    st.markdown(
        """
        <div class="brand">
          <div class="brand-mark">智</div>
          <div>
            <div class="brand-title">智办公</div>
            <div class="brand-sub">RAG + AGENT WORKSPACE</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_sidebar_status() -> None:
    """渲染知识库状态卡，包含索引统计、模型一致性与错误提示。"""

    missing = settings.check()
    error = st.session_state.get("index_error")
    info: IndexInfo | None = st.session_state.get("index_info")

    if error:
        st.markdown(
            '<div class="status-card">'
            '<div class="status-top"><span class="status-dot warn"></span>索引初始化失败</div>'
            f'<div class="status-hint">{_esc(error)}</div>'
            "</div>",
            unsafe_allow_html=True,
        )
        return

    if missing:
        st.markdown(
            '<div class="status-card">'
            '<div class="status-top"><span class="status-dot idle"></span>等待完成配置</div>'
            '<div class="status-hint">请先在 .env 中填写 LLM 与 Embedding 配置并重启应用。</div>'
            "</div>",
            unsafe_allow_html=True,
        )
        return

    if info is None or info.chunk_count <= 0:
        st.markdown(
            '<div class="status-card">'
            '<div class="status-top"><span class="status-dot idle"></span>知识库尚未构建</div>'
            '<div class="status-hint">上传文档后点击「重建知识库索引」，即可开始 RAG 问答。</div>'
            "</div>",
            unsafe_allow_html=True,
        )
        return

    mismatch = _index_mismatch(info)
    dot_class = "warn" if mismatch else ""
    title = "索引与当前向量模型不一致" if mismatch else "知识库已就绪"
    st.markdown(
        (
            '<div class="status-card">'
            f'<div class="status-top"><span class="status-dot {dot_class}"></span>{title}</div>'
            '<div class="status-grid">'
            f'<div class="stat"><div class="stat-label">文档 / 文本块</div><div class="stat-value">{info.doc_count} / {info.chunk_count}</div></div>'
            f'<div class="stat"><div class="stat-label">切分 / 重叠</div><div class="stat-value">{info.chunk_size} / {info.chunk_overlap}</div></div>'
            "</div>"
            f'<div class="status-foot">Embedding：{_esc(info.embedding_model or "未知")}<br/>构建时间：{_esc(info.built_at or "未知")}</div>'
            "</div>"
        ),
        unsafe_allow_html=True,
    )
    if mismatch:
        st.warning(
            f"索引由旧向量模型「{info.embedding_model}」构建，当前配置为"
            f"「{settings.EMBED_MODEL}」。不同模型的向量维度/语义空间不兼容，"
            "请点击下方「重建知识库索引」。"
        )


def _render_config_expander() -> None:
    """展示脱敏后的模型与运行配置。"""

    with st.expander("模型与运行配置", expanded=False):
        lines = [
            f"LLM_MODEL={settings.LLM_MODEL or '未配置'}",
            f"LLM_BASE_URL={settings.LLM_BASE_URL or '未配置'}",
            f"LLM_API_KEY={mask_secret(settings.LLM_API_KEY)}",
            f"EMBED_MODEL={settings.EMBED_MODEL or '未配置'}",
            f"EMBED_BASE_URL={settings.EMBED_BASE_URL or '未配置'}",
            f"EMBED_API_KEY={mask_secret(settings.EMBED_API_KEY)}",
            f"TOP_K={settings.TOP_K}  CHUNK_SIZE={settings.CHUNK_SIZE}  CHUNK_OVERLAP={settings.CHUNK_OVERLAP}",
            f"MAX_HISTORY_TURNS={settings.MAX_HISTORY_TURNS}  AGENT_RECURSION_LIMIT={settings.AGENT_RECURSION_LIMIT}",
        ]
        st.code("\n".join(lines), language="text")
        st.caption("API Key 仅以脱敏形式展示。修改 .env 后需要重启 Streamlit 才会生效。")


def _render_sidebar() -> None:
    """渲染整个侧边栏：模式、知识库、上传、重建、对话与配置。"""

    with st.sidebar:
        _render_brand()

        st.markdown('<div class="side-section">工作模式</div>', unsafe_allow_html=True)
        st.radio(
            "工作模式",
            options=MODE_OPTIONS,
            key="mode",
            label_visibility="collapsed",
        )
        mode = _current_mode()
        if mode == "rag":
            st.caption("严格依据知识库作答，附文件名、页码与片段来源；支持多轮追问。")
        else:
            st.caption("模型自主选择工具并连续调用：知识库、联网搜索、计算器、当前时间。")

        st.markdown('<div class="side-section">知识库</div>', unsafe_allow_html=True)
        _render_sidebar_status()

        st.markdown('<div class="side-section">文档管理</div>', unsafe_allow_html=True)
        uploaded_files = st.file_uploader(
            "上传办公文档",
            type=ALLOWED_UPLOAD_TYPES,
            accept_multiple_files=True,
            key="doc_uploader",
            help="支持 PDF、DOCX、TXT、Markdown；单文件不超过 20MB。扫描版 PDF 无文本层，暂不支持 OCR。",
        )
        _save_uploads(uploaded_files or [])
        if st.session_state.get("uploaded_files"):
            names = "、".join(st.session_state.uploaded_files[:5])
            more = " 等" if len(st.session_state.uploaded_files) > 5 else ""
            st.caption(f"本次会话已上传：{names}{more}")

        local_files = _local_files()
        missing = settings.check()
        rebuild_disabled = bool(missing) or not local_files
        rebuild_help = (
            "请先完成 .env 配置"
            if missing
            else ("data/docs 中暂无可索引文档" if not local_files else "读取 data/docs 下全部文档，重新切分并构建向量索引")
        )
        if st.button(
            "重建知识库索引",
            type="primary",
            use_container_width=True,
            disabled=rebuild_disabled,
            help=rebuild_help,
            key="rebuild_index",
        ):
            _handle_rebuild()

        with st.expander(f"本地文档库（{len(local_files)}）", expanded=False):
            if local_files:
                rows = []
                for file_path in local_files:
                    try:
                        size_text = _human_size(file_path.stat().st_size)
                    except OSError:
                        size_text = "大小未知"
                    rows.append(f"{file_path.name}  ·  {size_text}")
                st.code("\n".join(rows), language="text")
            else:
                st.caption("暂无文档。请上传 PDF / DOCX / TXT / MD 文件。")
            st.caption("重建索引时会读取 data/docs 下的全部可解析文档；示例文档已预置。")

        st.markdown('<div class="side-section">对话</div>', unsafe_allow_html=True)
        if st.button(
            "清空对话",
            use_container_width=True,
            disabled=not bool(st.session_state.get("messages")),
            key="clear_chat",
        ):
            st.session_state.messages = []
            st.session_state.agent = None
            st.session_state.pending_prompt = None
            st.toast("对话已清空", icon="🧹")
            st.rerun()

        st.markdown('<div class="side-section">运行配置</div>', unsafe_allow_html=True)
        _render_config_expander()
        st.caption("数据仅保存在本机 · 智办公 v1.0")


# ---------------------------------------------------------------------------
# 渲染：主区域
# ---------------------------------------------------------------------------
def _render_hero() -> None:
    """页面主视觉。"""

    st.markdown(
        """
        <section class="hero">
          <div class="hero-main">
            <div class="hero-kicker"><span class="hero-pulse"></span>ENTERPRISE AI WORKSPACE</div>
            <h1>智办公</h1>
            <div class="hero-subtitle">RAG + Agent 智能办公助手</div>
            <div class="hero-desc">
              把企业文档变成可追溯的答案，把复杂任务交给会调用工具的智能体。
              先检索、再回答；需要实时信息或精确计算时，自动规划并连续调用工具。
            </div>
            <div class="hero-tags">
              <span class="hero-tag">🔎 页码级来源</span>
              <span class="hero-tag">🛠 Function Calling</span>
              <span class="hero-tag">🧠 多轮记忆</span>
              <span class="hero-tag">🗂 Chroma 本地持久化</span>
              <span class="hero-tag">🇨🇳 中文优先</span>
            </div>
          </div>
          <div class="hero-panel" aria-hidden="true">
            <div class="panel-kicker">HOW IT WORKS</div>
            <div class="flow-item">
              <span class="flow-no">01</span>
              <span>文档入库 · 中文切分 · 向量化 · Chroma 持久化</span>
            </div>
            <div class="flow-item">
              <span class="flow-no">02</span>
              <span>语义检索 · 查询改写 · 来源可追溯</span>
            </div>
            <div class="flow-item">
              <span class="flow-no">03</span>
              <span>Agent 规划 · 工具循环 · 多步结果汇总与引用</span>
            </div>
          </div>
        </section>
        """,
        unsafe_allow_html=True,
    )


def _render_mode_strip(mode: str) -> None:
    """当前模式说明条，展示可用能力与知识库状态。"""

    info: IndexInfo | None = st.session_state.get("index_info")
    if mode == "rag":
        kicker = "MODE 01 · RETRIEVAL AUGMENTED GENERATION"
        title = "RAG 知识库问答"
        desc = "只依据知识库资料作答，资料不足会明确拒答；多轮追问自动改写检索查询。"
        icon = "📚"
        if _index_usable(info) and info is not None:
            stat = f"已索引 {info.chunk_count} 个片段 · TOP_K={settings.TOP_K}"
        elif _index_mismatch(info):
            stat = "索引与当前向量模型不一致"
        elif info is not None and info.chunk_count > 0:
            stat = "知识库已就绪"
        else:
            stat = "知识库尚未构建"
        tools = "knowledge_base → 严格引用来源"
    else:
        kicker = "MODE 02 · TOOL-CALLING AGENT"
        title = "Agent 智能体"
        desc = "模型根据问题自主选择工具、拆解步骤并连续调用，直到给出有依据的答案。"
        icon = "🤖"
        stat = f"最多 {settings.AGENT_RECURSION_LIMIT} 步 · 最近 {settings.MAX_HISTORY_TURNS} 轮记忆"
        tools = "knowledge_base · web_search · calculator · current_time"

    st.markdown(
        (
            '<div class="mode-strip">'
            '<div class="mode-left">'
            f'<div class="mode-icon">{icon}</div>'
            "<div>"
            f'<div class="mode-kicker">{_esc(kicker)}</div>'
            f'<div class="mode-title">{_esc(title)}</div>'
            f'<div class="mode-desc">{_esc(desc)}</div>'
            "</div>"
            "</div>"
            '<div class="mode-right">'
            f'<div class="mode-stat">{_esc(stat)}</div>'
            f'<div class="mode-tools">{_esc(tools)}</div>'
            "</div>"
            "</div>"
        ),
        unsafe_allow_html=True,
    )


def _render_config_banner(missing: Sequence[str]) -> None:
    """配置缺失时的显眼提示与配置步骤。"""

    names = "、".join(f"`{name}`" for name in missing)
    env_state = "已检测到 .env，但以下配置仍缺失或为占位符" if ENV_FILE.exists() else "未检测到 .env 文件"
    st.warning(
        f"尚未完成模型配置：{env_state}，缺少 {names}。完成配置并重启应用后即可使用 RAG 与 Agent。"
    )
    with st.expander("如何完成配置？", expanded=True):
        st.markdown(
            "1. 在项目根目录把 `.env.example` 复制为 `.env`；\n"
            "2. 填写 LLM（对话模型）与 Embedding（向量模型）两组配置。"
            "DeepSeek 不提供 Embedding 接口，默认示例使用硅基流动；\n"
            "3. 保存后重启 `streamlit run app.py`。修改 `.env` 后必须重启才会生效。"
        )
        st.code(
            "Copy-Item .env.example .env\n"
            "notepad .env\n"
            "streamlit run app.py",
            language="powershell",
        )
        st.caption("当前仍可在侧边栏上传文档；索引构建与对话功能会在配置完整并重启后启用。")


def _render_empty_state(mode: str, *, missing: Sequence[str], usable: bool) -> None:
    """空对话时的欢迎区与示例问题按钮。"""

    st.markdown(
        """
        <div class="welcome">
          <div class="welcome-kicker">GET STARTED</div>
          <div class="welcome-title">开始一次有依据的对话</div>
          <div class="welcome-desc">
            选择下面的示例问题，或在底部输入框直接提问。示例文档已预置在
            <code>data/docs</code>：员工手册、差旅与费用报销制度、IT 服务与信息安全指南。
          </div>
          <div class="feature-grid">
            <div class="feature-card">
              <div class="feature-title">📚 可追溯</div>
              <div class="feature-desc">每个回答都附带文件名、页码与原文片段；同一页多次命中自动去重。</div>
            </div>
            <div class="feature-card">
              <div class="feature-title">🛠 会行动</div>
              <div class="feature-desc">4 个工具自主编排；计算器使用 AST 白名单，拒绝任意代码执行。</div>
            </div>
            <div class="feature-card">
              <div class="feature-title">🧠 有记忆</div>
              <div class="feature-desc">多轮追问自动补全指代；RAG 与 Agent 共享会话历史，错误消息不会污染上下文。</div>
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    samples = SAMPLE_QUESTIONS.get(mode, [])
    if not samples:
        return

    if mode == "rag":
        if usable:
            caption = "以下问题均可直接点击，答案会附带知识库来源。"
        elif missing:
            caption = "完成 .env 配置并重启后，即可构建索引并点击示例。"
        else:
            caption = "请先在侧边栏点击「重建知识库索引」，示例问题随后可用。"
    else:
        caption = "Agent 会自动决定调用哪些工具；知识库未构建时仍可使用计算、时间与联网搜索。"
    st.markdown(f'<div class="welcome-caption">{_esc(caption)}</div>', unsafe_allow_html=True)

    disabled = bool(missing) or (mode == "rag" and not usable)
    columns = st.columns(2, gap="medium")
    for index, sample in enumerate(samples):
        with columns[index % 2], st.container(border=True):
            st.caption(sample["hint"])
            if st.button(
                sample["label"],
                key=f"sample_{mode}_{index}",
                use_container_width=True,
                disabled=disabled,
            ):
                # 通过 pending_prompt 在下一轮 rerun 中提交，避免按钮回调里直接调模型
                st.session_state.pending_prompt = sample["prompt"]
                st.rerun()


# ---------------------------------------------------------------------------
# 索引重建
# ---------------------------------------------------------------------------
def _handle_rebuild() -> None:
    """读取文档 → 切分 → 重建 Chroma 索引；过程中展示分阶段进度。"""

    if settings.check():
        st.error("配置不完整，无法构建索引。请先完成 .env 配置并重启应用。")
        return

    info: IndexInfo | None = None
    with st.status("正在重建知识库索引…", expanded=True) as status:
        try:
            st.write("① 读取 data/docs 下的文档…")
            errors: list[str] = []
            documents = load_all_documents(DATA_DIR, errors=errors)
            for message in errors:
                st.warning(message)
            if not documents:
                status.update(label="未找到可索引的文档", state="error")
                st.error(
                    "data/docs 中没有可解析的文档。请上传 PDF / DOCX / TXT / MD 文件后重试；"
                    "若文件已存在，请检查上方的解析错误提示。"
                )
                return

            st.write(f"② 中文切分：{len(documents)} 个文档，chunk_size={settings.CHUNK_SIZE}，overlap={settings.CHUNK_OVERLAP}…")
            chunks = split_documents(documents)
            if not chunks:
                status.update(label="切分后没有有效文本", state="error")
                st.error("文档切分后没有有效文本块，请检查文档内容是否为空。")
                return
            st.write(f"   得到 {len(chunks)} 个文本块，开始向量化并写入 Chroma…")

            store = st.session_state.get("vector_store")
            if store is None:
                store = get_vector_store(settings)
                st.session_state.vector_store = store

            def on_progress(message: str) -> None:
                st.write(message)

            info = store.build_index(chunks, progress=on_progress)
            st.session_state.index_info = info
            # Python 闭包/对象持有旧索引引用时，重建后重新创建智能体，确保使用新集合与来源收集器
            st.session_state.agent = None
            status.update(
                label=f"完成：{info.doc_count} 个文档 → {info.chunk_count} 个文本块",
                state="complete",
                expanded=False,
            )
        except AppError as exc:
            logger.warning("重建索引失败：%s", exc)
            status.update(label="重建索引失败", state="error")
            st.error(exc.display())
            return
        except Exception:
            logger.exception("重建索引出现未预期异常")
            status.update(label="重建索引失败", state="error")
            st.error("重建索引失败，请查看终端日志后重试。")
            return

    if info is None:
        return
    flash_message = f"知识库索引已更新：{info.doc_count} 个文档，{info.chunk_count} 个文本块。"
    if errors:
        flash_message += f" 已跳过 {len(errors)} 个无法解析的文件。"
    st.session_state.flash = ("success", flash_message)
    st.rerun()


# ---------------------------------------------------------------------------
# 对话处理
# ---------------------------------------------------------------------------
def _ensure_agent() -> OfficeAgent:
    """惰性创建会话级 Agent，复用同一个来源收集器。"""

    agent = st.session_state.get("agent")
    if agent is None:
        agent = build_agent(st.session_state.get("vector_store"))
        st.session_state.agent = agent
    return agent


def _history_for_model() -> list[dict[str, str]]:
    """从界面消息中提取历史（排除错误消息），供 RAG 与 Agent 共享。"""

    history: list[dict[str, str]] = []
    for message in st.session_state.get("messages", []):
        if message.get("error"):
            continue
        role = message.get("role")
        if role not in {"user", "assistant"}:
            continue
        content = str(message.get("content", "")).strip()
        if content:
            history.append({"role": role, "content": content})
    max_messages = max(1, settings.MAX_HISTORY_TURNS * 2)
    return history[-max_messages:]


def _friendly_error(exc: Exception) -> str:
    """把异常转为面向用户的中文提示。"""

    if isinstance(exc, AppError):
        return exc.display()
    return "抱歉，处理请求时出现异常，请稍后重试。"


def _append_error(mode: str, content: str) -> dict[str, Any]:
    """构造一条错误消息，错误消息不进入后续模型历史。"""

    return {
        "role": "assistant",
        "content": content,
        "mode": mode,
        "error": True,
        "sources": [],
        "tool_calls": [],
    }


def _handle_prompt(prompt: str) -> None:
    """处理一次用户提问：调用 RAG 或 Agent，实时渲染并写入会话历史。"""

    prompt = (prompt or "").strip()
    if not prompt:
        return
    mode = _current_mode()
    missing = settings.check()

    # 配置缺失时给出明确指引，不写入错误历史
    if missing:
        st.warning("模型配置尚未完成，无法发起对话。请先完成 .env 配置并重启应用。")
        return
    if mode == "rag" and not _index_usable(st.session_state.get("index_info")):
        info = st.session_state.get("index_info")
        if _index_mismatch(info):
            st.warning("索引与当前向量模型不一致，请先在侧边栏重建索引。")
        else:
            st.info("知识库尚未构建，请上传文档并在侧边栏点击「重建知识库索引」。")
        return

    # 先取历史，再追加当前问题，避免把本轮问题重复传给模型
    history = _history_for_model()
    user_message = {"role": "user", "content": prompt, "mode": mode}
    st.session_state.messages.append(user_message)
    _render_message(user_message)

    with st.chat_message("assistant", avatar="🤖"):
        started = time.perf_counter()
        if mode == "rag":
            with st.spinner("正在检索知识库并组织答案…"):
                try:
                    answer, source_refs = answer_with_sources(
                        prompt,
                        st.session_state.get("vector_store"),
                        chat_history=history,
                    )
                    assistant_message: dict[str, Any] = {
                        "role": "assistant",
                        "content": answer,
                        "mode": "rag",
                        "sources": [source.to_dict() for source in source_refs],
                        "tool_calls": [],
                    }
                except AppError as exc:
                    logger.warning("RAG 问答失败：%s", exc)
                    assistant_message = _append_error("rag", exc.display())
                except Exception:
                    logger.exception("RAG 问答出现未预期异常")
                    assistant_message = _append_error(
                        "rag", "抱歉，知识库问答暂时不可用，请稍后重试或查看终端日志。"
                    )
        else:
            with st.spinner("智办公正在分析问题并调用工具…"):
                try:
                    agent = _ensure_agent()
                    result: AgentResult = agent.run(prompt, history=history)
                    assistant_message = {
                        "role": "assistant",
                        "content": result.answer,
                        "mode": "agent",
                        "sources": [source.to_dict() for source in result.sources],
                        "tool_calls": [
                            {
                                "name": call.name,
                                "args": call.args,
                                "output": call.output,
                            }
                            for call in result.tool_calls
                        ],
                    }
                except AppError as exc:
                    logger.warning("Agent 执行失败：%s", exc)
                    assistant_message = _append_error("agent", exc.display())
                except Exception:
                    logger.exception("Agent 执行出现未预期异常")
                    assistant_message = _append_error(
                        "agent", "抱歉，智能体暂时不可用，请稍后重试或查看终端日志。"
                    )
        assistant_message["elapsed"] = time.perf_counter() - started
        _render_assistant_body(assistant_message)
        st.session_state.messages.append(assistant_message)


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def main() -> None:
    """Streamlit 页面主入口。"""

    st.set_page_config(
        page_title="智办公 · RAG + Agent 智能办公助手",
        page_icon="🧭",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(CSS_STYLE, unsafe_allow_html=True)
    _init_state()

    missing = settings.check()
    mode = _current_mode()
    info: IndexInfo | None = st.session_state.get("index_info")
    usable = _index_usable(info)

    # 侧边栏先渲染，保证模式切换、上传与重建按钮在本次运行中生效
    _render_sidebar()
    mode = _current_mode()
    info = st.session_state.get("index_info")
    usable = _index_usable(info)
    missing = settings.check()

    # 顶部一次性提示
    flash = st.session_state.pop("flash", None)
    if flash:
        kind, text = flash
        if kind == "success":
            st.success(text)
        elif kind == "warning":
            st.warning(text)
        else:
            st.info(text)

    _render_hero()
    _render_mode_strip(mode)

    if missing:
        _render_config_banner(missing)
    else:
        if st.session_state.get("index_error"):
            st.error(f"知识库初始化异常：{st.session_state.index_error}")
        elif mode == "rag":
            if _index_mismatch(info):
                st.warning(
                    "当前索引由其他 Embedding 模型构建，与配置不兼容。"
                    "请在侧边栏点击「重建知识库索引」后再提问。"
                )
            elif not usable:
                st.info(
                    "知识库尚未就绪：上传文档并点击「重建知识库索引」后即可开始 RAG 问答；"
                    "也可以切换到 Agent 模式，先体验工具调用。"
                )

    pending_prompt = st.session_state.pop("pending_prompt", None)

    if st.session_state.get("messages"):
        for message in st.session_state.messages:
            _render_message(message)
    elif pending_prompt is None:
        _render_empty_state(mode, missing=missing, usable=usable)

    if pending_prompt:
        _handle_prompt(str(pending_prompt))

    if missing:
        placeholder = "请先完成 .env 配置并重启应用"
    elif mode == "rag":
        if not usable:
            placeholder = "请先上传文档并重建知识库索引"
        else:
            placeholder = "向知识库提问，例如：上海出差住宿标准是多少？支持多轮追问…"
    else:
        placeholder = "交给智办公一个任务，例如：帮我算一下差旅报销…"

    chat_disabled = bool(missing) or (mode == "rag" and not usable)
    chat_prompt = st.chat_input(placeholder, disabled=chat_disabled)
    if chat_prompt:
        _handle_prompt(chat_prompt)


if __name__ == "__main__":
    main()
