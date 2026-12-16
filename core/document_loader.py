"""文档加载与中文文本切分模块。

职责：
1. 扫描文档目录（默认 ``data/docs``），只挑选受支持的 PDF / DOCX / TXT / Markdown 文件；
2. 把单个文件解析为 LangChain ``Document``：PDF 逐页提取并保留真实页码，
   DOCX 按正文顺序提取段落与表格，TXT / Markdown 优先 UTF-8、失败后回退 GB18030；
3. 用中文优先的分隔符把文档切分为适合向量检索的文本块，并写入全局递增的
   ``chunk_index``，配合 ``start_index`` 可定位回原文；
4. 所有失败场景（空文件、扫描件、加密 PDF、损坏文件、编码无法识别等）都抛出
   项目统一异常体系中的中文异常，不向调用方泄漏 pypdf / python-docx 的裸异常。
"""

from __future__ import annotations

import logging
from collections.abc import Iterator, Sequence
from pathlib import Path

from docx import Document as new_docx_document
from docx.document import Document as DocxDocument
from docx.oxml.ns import qn
from docx.table import Table
from docx.text.paragraph import Paragraph
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from config import DATA_DIR, settings
from core.exceptions import DocumentLoadError, UnsupportedFileTypeError

logger = logging.getLogger(__name__)

# 允许上传/索引的文件后缀（统一小写比较）
SUPPORTED_EXTENSIONS: set[str] = {".pdf", ".docx", ".txt", ".md", ".markdown"}

# 中文优先的切分分隔符：先按段落与换行，再按中文句末标点，最后按英文标点、空格与单字兜底
TEXT_SEPARATORS: list[str] = ["\n\n", "\n", "。", "！", "？", ".", " ", ""]

# 未分页文件（DOCX / TXT / Markdown）统一使用 0 表示没有物理页码
_UNPAGINATED_PAGE = 0


# ---------------------------------------------------------------------------
# 通用文本工具
# ---------------------------------------------------------------------------
def _normalize_text(text: str) -> str:
    """统一换行符、去掉每行行尾空白与首尾空白，避免平台差异影响切分和空内容判断。"""

    if not text:
        return ""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [line.rstrip() for line in normalized.split("\n")]
    return "\n".join(lines).strip()


# ---------------------------------------------------------------------------
# 目录扫描
# ---------------------------------------------------------------------------
def list_document_files(docs_dir: str | Path = DATA_DIR) -> list[Path]:
    """列出文档目录下所有可加载的文件，并按文件名排序。

    跳过规则：
    - 隐藏文件（文件名以 ``.`` 开头，例如 ``.gitkeep``）；
    - Office 临时锁文件（文件名以 ``~$`` 开头，通常是 Word 打开文档时产生的残留）；
    - 后缀不在 :data:`SUPPORTED_EXTENSIONS` 中的文件；
    - 子目录等非普通文件。

    目录不存在时返回空列表（由调用方按「暂无文档」处理）；路径存在但不是目录时
    抛出中文 :class:`DocumentLoadError`，提示检查 ``DATA_DIR`` 配置。
    """

    directory = Path(docs_dir)
    try:
        if not directory.exists():
            logger.info("文档目录不存在，按空目录处理：%s", directory)
            return []
        if not directory.is_dir():
            raise DocumentLoadError(
                f"文档路径不是一个目录：{directory}",
                hint="请检查 config.py 中的 DATA_DIR 配置，确保 data/docs 是一个文件夹。",
            )
        entries = list(directory.iterdir())
    except DocumentLoadError:
        raise
    except OSError as exc:
        raise DocumentLoadError(
            f"无法读取文档目录：{directory}",
            hint=f"请检查目录是否存在以及当前用户是否有读取权限（{type(exc).__name__}）。",
        ) from exc

    files: list[Path] = []
    for entry in entries:
        name = entry.name
        # 跳过隐藏文件与 Office 临时锁文件
        if name.startswith(".") or name.startswith("~$"):
            continue
        if entry.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        try:
            if not entry.is_file():
                continue
        except OSError:
            # 单个条目无法访问时跳过，不阻断其余文件
            logger.warning("无法访问文档目录下的条目，已跳过：%s", entry)
            continue
        files.append(entry)

    # 按文件名排序，保证加载、索引与来源展示顺序稳定；忽略大小写，重名时再用原名区分
    files.sort(key=lambda path: (path.name.lower(), path.name))
    return files


# ---------------------------------------------------------------------------
# 单文件加载入口
# ---------------------------------------------------------------------------
def load_single_file(path: str | Path) -> list[Document]:
    """加载单个文档文件并返回 ``Document`` 列表。

    返回值约定：
    - PDF：每个有文字的页面返回一个 ``Document``，``metadata["page"]`` 为 1-based 真实页码；
      空白页会被跳过，但不会改变其他页的真实页码；
    - DOCX / TXT / Markdown：整篇返回一个 ``Document``，``metadata["page"]`` 固定为 0；
    - 每个 ``Document`` 都包含 ``source``（仅文件名）、``page``、``file_type``、
      ``chunk_index``（原始文档固定为 0，切分后由 :func:`split_documents` 重新编号）。

    异常约定：
    - 不支持的扩展名抛 :class:`UnsupportedFileTypeError`；
    - 文件不存在、空文件、扫描件/无文本、加密 PDF、损坏或编码无法识别等失败
      统一抛中文 :class:`DocumentLoadError`，不会泄漏底层库异常。
    """

    file_path = Path(path)

    # 1) 基本存在性与类型检查
    try:
        if not file_path.exists():
            raise DocumentLoadError(
                f"文件不存在：{file_path.name}",
                hint="请确认文件没有被移动或删除，然后重新上传或重试。",
            )
        if not file_path.is_file():
            raise DocumentLoadError(
                f"路径不是文件：{file_path.name}",
                hint="请选择具体的文档文件，而不是文件夹。",
            )
    except DocumentLoadError:
        raise
    except OSError as exc:
        raise DocumentLoadError(
            f"无法访问文件：{file_path.name}",
            hint=f"请检查文件路径与读取权限（{type(exc).__name__}）。",
        ) from exc

    suffix = file_path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        supported = "、".join(sorted(SUPPORTED_EXTENSIONS))
        raise UnsupportedFileTypeError(
            f"不支持的文件类型：{suffix or '无扩展名'}（{file_path.name}）",
            hint=f"目前仅支持这些格式：{supported}，请转换为受支持的格式后再上传。",
        )

    # 2) 0 字节文件直接拒绝：交给后续解析器只会得到难以理解的底层报错
    try:
        file_size = file_path.stat().st_size
    except OSError as exc:
        raise DocumentLoadError(
            f"无法读取文件信息：{file_path.name}",
            hint="请确认文件没有被其他程序占用，并检查读取权限。",
        ) from exc
    if file_size == 0:
        raise DocumentLoadError(
            f"文件内容为空（0 字节）：{file_path.name}",
            hint="请确认文件已正确保存，或重新导出后再上传。",
        )

    # 3) 按后缀分发；内层已给出具体中文错误，这里再兜底一次，保证不泄漏裸异常
    try:
        if suffix == ".pdf":
            return _load_pdf(file_path)
        if suffix == ".docx":
            return _load_docx(file_path)
        return _load_text(file_path, suffix)
    except DocumentLoadError:
        raise
    except Exception as exc:  # noqa: BLE001 - 解析库可能抛出任意类型异常，统一转换
        logger.exception("加载文件时出现未预期异常：%s", file_path)
        raise DocumentLoadError(
            f"读取文件失败：{file_path.name}",
            hint=f"文件可能已损坏或格式异常（{type(exc).__name__}），请重新导出后再上传。",
        ) from exc


# ---------------------------------------------------------------------------
# PDF 加载
# ---------------------------------------------------------------------------
def _load_pdf(file_path: Path) -> list[Document]:
    """使用 pypdf 逐页提取文本，并保留真实页码（从 1 开始）。"""

    try:
        reader = PdfReader(str(file_path))
    except Exception as exc:  # noqa: BLE001 - 损坏/截断/伪造 PDF 的异常类型不统一
        logger.warning("PDF 解析失败：%s", file_path, exc_info=True)
        raise DocumentLoadError(
            f"PDF 文件解析失败：{file_path.name}",
            hint="文件可能已损坏、被截断或不是真正的 PDF，请重新导出后再上传。",
        ) from exc

    # 加密 PDF：先尝试空密码（部分 PDF 只设置了权限密码，实际可无密码打开）
    if reader.is_encrypted:
        try:
            decrypted = bool(reader.decrypt(""))
        except Exception as exc:  # noqa: BLE001 - 解密失败原因由 pypdf 决定
            raise DocumentLoadError(
                f"PDF 文件已加密，无法读取：{file_path.name}",
                hint="请先用密码打开 PDF 并另存为不加密的副本后再上传。",
            ) from exc
        if not decrypted:
            raise DocumentLoadError(
                f"PDF 文件已加密，无法读取：{file_path.name}",
                hint="请先用密码打开 PDF 并另存为不加密的副本后再上传。",
            )

    try:
        pages = list(reader.pages)
    except Exception as exc:  # noqa: BLE001 - 页结构损坏时 pypdf 会抛多种异常
        raise DocumentLoadError(
            f"PDF 文件页结构损坏，无法读取：{file_path.name}",
            hint="请重新导出 PDF 后再上传。",
        ) from exc
    if not pages:
        raise DocumentLoadError(
            f"PDF 文件中没有任何页面：{file_path.name}",
            hint="请确认 PDF 文件内容完整后重新导出。",
        )

    documents: list[Document] = []
    for page_number, page in enumerate(pages, start=1):
        try:
            raw_text = page.extract_text() or ""
        except Exception as exc:  # noqa: BLE001 - 单页损坏不应泄漏底层异常
            logger.warning("PDF 第 %s 页文本提取失败：%s", page_number, file_path, exc_info=True)
            raise DocumentLoadError(
                f"PDF 第 {page_number} 页文本提取失败：{file_path.name}",
                hint="该页内容可能已损坏，请尝试重新导出 PDF 后再上传。",
            ) from exc
        text = _normalize_text(raw_text)
        if not text:
            # 空白页不生成文档，但页码仍按真实页序计数，因此后续页的真实页码不会错位
            logger.info("PDF 第 %s 页没有可提取文本，已跳过：%s", page_number, file_path)
            continue
        documents.append(
            Document(
                page_content=text,
                metadata={
                    "source": file_path.name,
                    "page": page_number,
                    "file_type": ".pdf",
                    "chunk_index": 0,
                },
            )
        )

    if not documents:
        raise DocumentLoadError(
            f"未能从 PDF 中提取到任何文本：{file_path.name}",
            hint="该文件可能是扫描件/图片型 PDF，请先用 OCR 工具转换为可复制文字的 PDF 或 TXT 后再上传。",
        )
    return documents


# ---------------------------------------------------------------------------
# DOCX 加载
# ---------------------------------------------------------------------------
def _iter_docx_blocks(document: DocxDocument) -> Iterator[Paragraph | Table]:
    """按正文顺序依次产出段落与表格。

    python-docx 的 ``document.paragraphs`` 与 ``document.tables`` 是两个独立列表，
    直接分别遍历会丢失段落与表格的先后顺序；这里遍历正文 XML 子节点来还原原始顺序。
    """

    body = document.element.body
    for child in body.iterchildren():
        if child.tag == qn("w:p"):
            yield Paragraph(child, document)
        elif child.tag == qn("w:tbl"):
            yield Table(child, document)


def _extract_table_lines(table: Table) -> list[str]:
    """把表格按行展开为文本行，单元格之间用 `` | `` 分隔。

    单元格内的多个段落会被拼接；嵌套表格会递归展开后并入所在单元格的文本，
    这样表格内容不会因为 python-docx 的默认 API 而丢失。
    """

    lines: list[str] = []
    for row in table.rows:
        cells: list[str] = []
        for cell in row.cells:
            parts: list[str] = []
            for paragraph in cell.paragraphs:
                text = _normalize_text(paragraph.text)
                if text:
                    parts.append(text)
            for nested_table in cell.tables:
                parts.extend(_extract_table_lines(nested_table))
            cell_text = " ".join(parts).strip()
            if cell_text:
                cells.append(cell_text)
        if cells:
            lines.append(" | ".join(cells))
    return lines


def _load_docx(file_path: Path) -> list[Document]:
    """提取 DOCX 的段落与表格；DOCX 没有物理页码，``page`` 固定为 0。"""

    try:
        docx_document = new_docx_document(str(file_path))
    except Exception as exc:  # noqa: BLE001 - 损坏、加密、非 docx 包都会抛出不同异常
        logger.warning("DOCX 打开失败：%s", file_path, exc_info=True)
        raise DocumentLoadError(
            f"DOCX 文件解析失败：{file_path.name}",
            hint="文件可能已损坏、不是真正的 .docx，或设置了打开密码；请用 Word 重新另存为 .docx 后再上传。",
        ) from exc

    blocks: list[str] = []
    try:
        for block in _iter_docx_blocks(docx_document):
            if isinstance(block, Paragraph):
                text = _normalize_text(block.text)
                if text:
                    blocks.append(text)
            else:
                table_lines = _extract_table_lines(block)
                if table_lines:
                    blocks.append("\n".join(table_lines))
    except DocumentLoadError:
        raise
    except Exception as exc:  # noqa: BLE001 - 文档结构异常时统一转换
        logger.warning("DOCX 内容解析失败：%s", file_path, exc_info=True)
        raise DocumentLoadError(
            f"DOCX 内容解析失败：{file_path.name}",
            hint="文档结构可能已损坏，请用 Word 重新另存为 .docx 后再上传。",
        ) from exc

    # 段落之间用空行分隔，便于切分器优先在段落边界处断开；表格内部仍用换行保留行结构
    content = "\n\n".join(blocks).strip()
    if not content:
        raise DocumentLoadError(
            f"未能从 DOCX 中提取到任何文本：{file_path.name}",
            hint="文档可能是空文档，或文字全部位于图片/文本框中；请补充可复制的文字内容后重新上传。",
        )
    return [
        Document(
            page_content=content,
            metadata={
                "source": file_path.name,
                "page": _UNPAGINATED_PAGE,
                "file_type": ".docx",
                "chunk_index": 0,
            },
        )
    ]


# ---------------------------------------------------------------------------
# TXT / Markdown 加载
# ---------------------------------------------------------------------------
def _load_text(file_path: Path, suffix: str) -> list[Document]:
    """读取 TXT / Markdown：优先 UTF-8（兼容 BOM），失败后回退 GB18030。

    ``utf-8-sig`` 会自动去掉 Windows 记事本常见的 UTF-8 BOM，避免 BOM 进入正文；
    旧版中文 Windows 保存的文本多为 GBK/GB18030 编码，因此作为第二候选编码。
    """

    try:
        raw_bytes = file_path.read_bytes()
    except OSError as exc:
        raise DocumentLoadError(
            f"无法读取文件：{file_path.name}",
            hint=f"请确认文件没有被其他程序占用，并检查读取权限（{type(exc).__name__}）。",
        ) from exc

    try:
        text = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError:
        try:
            text = raw_bytes.decode("gb18030")
            logger.info("文件不是 UTF-8 编码，已回退使用 GB18030 读取：%s", file_path.name)
        except UnicodeDecodeError as exc:
            raise DocumentLoadError(
                f"无法识别文件编码：{file_path.name}",
                hint="请用记事本或代码编辑器把文件另存为 UTF-8 或 GB18030 编码后再上传。",
            ) from exc

    content = _normalize_text(text)
    if not content:
        raise DocumentLoadError(
            f"文件内容为空：{file_path.name}",
            hint="文件只包含空白字符，请补充正文内容后重新上传。",
        )
    return [
        Document(
            page_content=content,
            metadata={
                "source": file_path.name,
                "page": _UNPAGINATED_PAGE,
                "file_type": suffix,
                "chunk_index": 0,
            },
        )
    ]


# ---------------------------------------------------------------------------
# 批量加载
# ---------------------------------------------------------------------------
def load_all_documents(
    docs_dir: str | Path = DATA_DIR,
    *,
    errors: list[str] | None = None,
) -> list[Document]:
    """加载目录下所有受支持的文档；单个文件失败不会打断整体加载。

    参数：
        docs_dir: 文档目录，默认 ``config.DATA_DIR``（``data/docs``）。
        errors: 可选的错误收集列表。传入时，每个失败文件的中文原因会按文件名顺序
            追加进去（列表中原有内容不会被清空）；传 ``None`` 时只记录日志。

    返回：
        按文件名排序、文件内按页码排序的 ``Document`` 列表。目录不存在或没有
        受支持文件时返回空列表；目录本身不是文件夹时会抛出中文 ``DocumentLoadError``。
    """

    # 目录级错误（例如 docs_dir 指向一个文件）直接上抛，由调用方统一提示
    files = list_document_files(docs_dir)
    documents: list[Document] = []

    for file_path in files:
        try:
            documents.extend(load_single_file(file_path))
            logger.info("已加载文档：%s", file_path.name)
        except DocumentLoadError as exc:
            message = exc.message if file_path.name in exc.message else f"{file_path.name}：{exc.message}"
            if errors is not None:
                errors.append(message)
            logger.warning("加载文档失败，已跳过：%s", message)
        except Exception as exc:  # noqa: BLE001 - 兜底：任何未预期错误都不能中断整体加载
            message = f"{file_path.name}：读取失败（{type(exc).__name__}），已跳过该文件。"
            if errors is not None:
                errors.append(message)
            logger.exception("加载文档时出现未预期异常：%s", file_path)

    return documents


# ---------------------------------------------------------------------------
# 中文文本切分
# ---------------------------------------------------------------------------
def split_documents(
    documents: Sequence[Document],
    *,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[Document]:
    """把文档切分为带全局递增 ``chunk_index`` 的文本块。

    切分策略：
    - 使用 ``RecursiveCharacterTextSplitter``，分隔符优先 ``\\n\\n``、``\\n`` 与中文
      句末标点 ``。！？``，再回退英文标点、空格与单字，尽量避免把中文句子拦腰截断；
    - ``keep_separator="end"`` 让句末标点保留在上一块末尾（而不是出现在下一块开头），
      这样每个文本块都是完整的句子，更适合直接拼进提示词；
    - ``length_function=len`` 按字符数控制块大小，``add_start_index=True`` 让每个块
      带上相对原文的 ``start_index``（可直接用于定位原文）；
    - ``chunk_index`` 在全部文档范围内从 0 开始全局递增，作为向量库稳定 ID 的组成部分；
    - 空白文档与仅含空白的块会被跳过，不会写入索引；调用方传入的 ``Document``
      不会被修改（内部先复制 metadata 再切分）。

    参数：
        documents: 待切分的文档序列；为空时返回空列表。
        chunk_size: 每个文本块的最大字符数；``None`` 时使用 ``settings.CHUNK_SIZE``。
        chunk_overlap: 相邻文本块的重叠字符数；``None`` 时使用 ``settings.CHUNK_OVERLAP``。

    异常：
        切分参数非法（非整数、块大小不大于 0、重叠为负、重叠不小于块大小）时抛出
        中文 :class:`DocumentLoadError`，提示检查 ``CHUNK_SIZE`` / ``CHUNK_OVERLAP`` 配置。
    """

    # 1) 解析并校验参数：配置项来自 .env，可能被用户改坏，这里给出可读提示而不是让切分器报错
    effective_size: object = settings.CHUNK_SIZE if chunk_size is None else chunk_size
    effective_overlap: object = settings.CHUNK_OVERLAP if chunk_overlap is None else chunk_overlap
    try:
        size = int(effective_size)  # type: ignore[arg-type]
        overlap = int(effective_overlap)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise DocumentLoadError(
            "切分参数必须是整数。",
            hint="请检查 CHUNK_SIZE 与 CHUNK_OVERLAP 配置，确保填写的是整数。",
        ) from exc
    if size <= 0:
        raise DocumentLoadError(
            f"切分块大小必须大于 0，当前为 {size}。",
            hint="请检查 .env 中的 CHUNK_SIZE 配置，建议使用 300~800 之间的整数。",
        )
    if overlap < 0:
        raise DocumentLoadError(
            f"切分重叠长度不能为负数，当前为 {overlap}。",
            hint="请检查 .env 中的 CHUNK_OVERLAP 配置，建议使用 50~150 之间的整数。",
        )
    if overlap >= size:
        raise DocumentLoadError(
            f"切分重叠长度（{overlap}）必须小于切分块大小（{size}）。",
            hint="请检查 .env 中的 CHUNK_SIZE 与 CHUNK_OVERLAP 配置，确保重叠长度小于块大小。",
        )

    document_list = list(documents)
    if not document_list:
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=size,
        chunk_overlap=overlap,
        separators=TEXT_SEPARATORS,
        length_function=len,
        add_start_index=True,
        keep_separator="end",
    )

    chunks: list[Document] = []
    next_chunk_index = 0
    for document in document_list:
        content = document.page_content or ""
        if not content.strip():
            logger.info(
                "跳过空白文档：%s",
                (document.metadata or {}).get("source", "未知来源"),
            )
            continue

        # 复制一份文档参加切分，避免切分器或 chunk_index 写入影响调用方持有的原对象
        working_document = Document(
            page_content=content,
            metadata=dict(document.metadata or {}),
        )
        for chunk in splitter.split_documents([working_document]):
            chunk_text = chunk.page_content or ""
            if not chunk_text.strip():
                # 极端情况下分隔符本身可能构成空白块，直接丢弃，不占用 chunk_index
                continue
            metadata = dict(chunk.metadata or {})
            metadata["chunk_index"] = next_chunk_index
            next_chunk_index += 1
            chunks.append(Document(page_content=chunk_text, metadata=metadata))

    return chunks
