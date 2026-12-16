"""命令行重建知识库索引。

用法：
    python scripts/build_index.py
    python scripts/build_index.py --docs-dir data/docs

只需要配置 EMBED_*（向量模型）；LLM 配置不会阻塞建索引。
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

# 允许通过 `python scripts/build_index.py` 直接运行
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import DATA_DIR, is_placeholder, settings
from core.document_loader import load_all_documents, split_documents
from core.exceptions import AppError
from core.vector_store import get_vector_store

logger = logging.getLogger(__name__)


def _embedding_missing() -> list[str]:
    """只校验构建索引所需的 Embedding 配置。"""

    missing: list[str] = []
    if not settings.EMBED_BASE_URL:
        missing.append("EMBED_BASE_URL")
    if is_placeholder(settings.EMBED_API_KEY):
        missing.append("EMBED_API_KEY")
    if not settings.EMBED_MODEL:
        missing.append("EMBED_MODEL")
    return missing


def main(argv: list[str] | None = None) -> int:
    """读取文档、切分、向量化并写入 Chroma；返回进程退出码。"""

    parser = argparse.ArgumentParser(description="重建「智办公」知识库向量索引")
    parser.add_argument(
        "--docs-dir",
        type=Path,
        default=DATA_DIR,
        help=f"文档目录，默认：{DATA_DIR}",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    docs_dir: Path = args.docs_dir

    missing = _embedding_missing()
    if missing:
        print("无法构建索引，缺少 Embedding 配置：" + "、".join(missing))
        print("请复制 .env.example 为 .env 并填写 EMBED_* 后重试。")
        return 1

    if not docs_dir.exists():
        print(f"文档目录不存在：{docs_dir}")
        return 1

    started = time.perf_counter()
    print(f"文档目录：{docs_dir}")
    print(f"读取文档并切分（chunk_size={settings.CHUNK_SIZE}，overlap={settings.CHUNK_OVERLAP}）…")

    errors: list[str] = []
    documents = load_all_documents(docs_dir, errors=errors)
    for message in errors:
        print(f"[跳过] {message}")
    if not documents:
        print("没有可索引的文档。请确认目录中存在 PDF / DOCX / TXT / MD 文件。")
        return 2

    chunks = split_documents(documents)
    if not chunks:
        print("文档切分后没有有效文本块，请检查文档内容。")
        return 2
    print(f"已读取 {len(documents)} 个文档，切分为 {len(chunks)} 个文本块。")

    try:
        store = get_vector_store()
        info = store.build_index(chunks, progress=lambda message: print(f"  · {message}"))
    except AppError as exc:
        print("索引构建失败：" + exc.display())
        return 1
    except Exception:
        logger.exception("索引构建出现未预期异常")
        print("索引构建失败，出现未预期异常，请查看上方日志。")
        return 1

    elapsed = time.perf_counter() - started
    print(
        f"索引构建完成：{info.doc_count} 个文档 / {info.chunk_count} 个文本块，"
        f"Embedding 模型：{info.embedding_model}，耗时 {elapsed:.1f} 秒。"
    )
    print("现在可以运行：streamlit run app.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
