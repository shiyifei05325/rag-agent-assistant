"""文档加载与中文切分测试。

覆盖范围：
- 目录扫描：排序、隐藏文件、Office 临时锁文件、不支持后缀、目录不存在/不是目录；
- TXT / Markdown：UTF-8（含 BOM）、GB18030 回退、空文件与空白文件、编码无法识别；
- PDF：真实页码保留、空白页跳过、扫描件无文本、加密 PDF、损坏 PDF、扩展名大小写；
- DOCX：段落与表格按文档顺序提取、嵌套表格、空文档与损坏文件；
- 批量加载：单文件失败不中断、中文错误收集、按文件名与页码排序；
- 文本切分：全局 chunk_index、start_index 可回溯原文、中文标点优先、默认参数、非法参数；
- 所有测试都在临时目录内用 reportlab / python-docx 动态生成样本，不访问网络。
"""

from __future__ import annotations

from pathlib import Path

import pytest
from docx import Document as new_docx_document
from langchain_core.documents import Document
from pypdf import PdfReader, PdfWriter
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

import core.document_loader as document_loader
from config import Settings
from core.document_loader import (
    SUPPORTED_EXTENSIONS,
    list_document_files,
    load_all_documents,
    load_single_file,
    split_documents,
)
from core.exceptions import DocumentLoadError, UnsupportedFileTypeError


# ---------------------------------------------------------------------------
# 临时样本生成工具
# ---------------------------------------------------------------------------
def _write_pdf(path: Path, pages: list[str | None]) -> Path:
    """用 reportlab 生成多页 PDF；``None`` 表示该页不写文字（模拟空白页/扫描页）。"""

    pdf = canvas.Canvas(str(path), pagesize=A4)
    for text in pages:
        if text:
            pdf.setFont("Helvetica", 12)
            pdf.drawString(72, 720, text)
        pdf.showPage()
    pdf.save()
    return path


def _encrypt_pdf(source: Path, target: Path, user_password: str) -> Path:
    """用 pypdf 把已有 PDF 重新写出并加密，用于模拟「加密 PDF」场景。"""

    writer = PdfWriter()
    for page in PdfReader(str(source)).pages:
        writer.add_page(page)
    writer.encrypt(user_password, "owner-secret")
    with target.open("wb") as handle:
        writer.write(handle)
    return target


def _write_docx_sample(path: Path) -> Path:
    """生成包含标题、正文段落、表格与后续段落的 DOCX 样本。"""

    docx_document = new_docx_document()
    docx_document.add_heading("员工手册", level=1)
    docx_document.add_paragraph("第一条：入职满一年享受五天年假。")
    table = docx_document.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "项目"
    table.cell(0, 1).text = "标准"
    table.cell(1, 0).text = "年假"
    table.cell(1, 1).text = "5 天"
    docx_document.add_paragraph("表格之后的段落：报销需在三十日内提交。")
    docx_document.save(str(path))
    return path


def _sample_documents() -> list[Document]:
    """返回两份带元数据的示例文档，供切分测试复用。"""

    return [
        Document(
            page_content=(
                "年假政策：入职满一年可享受五天年假。年假需提前三天在系统申请。"
                "\n\n"
                "报销流程：费用发生后三十日内提交申请，逾期不予受理！财务部将在五个工作日内完成审核。"
            ),
            metadata={"source": "员工手册.txt", "page": 0, "file_type": ".txt", "chunk_index": 0},
        ),
        Document(
            page_content=(
                "差旅标准：一线城市住宿每天不超过六百元，餐补每天一百元。"
                "出差结束后请及时整理票据，并在系统中提交报销单。"
            ),
            metadata={"source": "制度.pdf", "page": 3, "file_type": ".pdf", "chunk_index": 0},
        ),
    ]


# ---------------------------------------------------------------------------
# 目录扫描
# ---------------------------------------------------------------------------
def test_supported_extensions_contract() -> None:
    """支持的后缀集合必须与接口约定一致。"""

    assert SUPPORTED_EXTENSIONS == {".pdf", ".docx", ".txt", ".md", ".markdown"}


def test_list_document_files_filters_and_sorts(tmp_path: Path) -> None:
    """只返回受支持的文件，并按文件名排序；隐藏文件/锁文件/不支持后缀/目录都跳过。"""

    (tmp_path / "b.md").write_text("b", encoding="utf-8")
    (tmp_path / "A.txt").write_text("a", encoding="utf-8")
    (tmp_path / "c.PDF").write_bytes(b"not parsed by list")
    (tmp_path / "d.markdown").write_text("d", encoding="utf-8")
    (tmp_path / ".gitkeep").write_text("", encoding="utf-8")
    (tmp_path / ".hidden.md").write_text("隐藏文件", encoding="utf-8")
    (tmp_path / "~$draft.docx").write_bytes(b"office lock file")
    (tmp_path / "notes.csv").write_text("a,b\n1,2", encoding="utf-8")
    (tmp_path / "subdir.pdf").mkdir()

    names = [path.name for path in list_document_files(tmp_path)]

    assert names == ["A.txt", "b.md", "c.PDF", "d.markdown"]


def test_list_document_files_missing_dir_and_file_path(tmp_path: Path) -> None:
    """目录不存在返回空列表；路径存在但不是目录时抛出中文 DocumentLoadError。"""

    assert list_document_files(tmp_path / "missing_dir") == []

    plain_file = tmp_path / "not_a_dir.txt"
    plain_file.write_text("x", encoding="utf-8")
    with pytest.raises(DocumentLoadError) as excinfo:
        list_document_files(plain_file)
    assert "不是一个目录" in excinfo.value.message
    assert excinfo.value.hint


# ---------------------------------------------------------------------------
# TXT / Markdown
# ---------------------------------------------------------------------------
def test_load_txt_utf8_bom_and_metadata(tmp_path: Path) -> None:
    """UTF-8 BOM 会被去掉，换行被统一，元数据符合约定。"""

    path = tmp_path / "员工手册.txt"
    # 用 write_bytes 保留原始 CRLF 与 BOM，避免 Windows 文本模式把 \n 再转换成 \r\n
    path.write_bytes(
        "年假政策：入职满一年可享受五天年假。\r\n\r\n报销时限：三十日内提交。\r\n".encode("utf-8-sig")
    )

    documents = load_single_file(path)

    assert len(documents) == 1
    document = documents[0]
    assert document.metadata == {
        "source": "员工手册.txt",
        "page": 0,
        "file_type": ".txt",
        "chunk_index": 0,
    }
    assert isinstance(document.metadata["page"], int)
    assert document.page_content == "年假政策：入职满一年可享受五天年假。\n\n报销时限：三十日内提交。"
    assert not document.page_content.startswith("\ufeff")


def test_load_txt_gb18030_fallback(tmp_path: Path) -> None:
    """UTF-8 解码失败时回退 GB18030，中文内容保持正确。"""

    path = tmp_path / "旧版说明.txt"
    original = "员工年假政策：入职满一年可享受五天年假，报销请在三十日内提交。"
    raw_bytes = original.encode("gb18030")
    # 先确认这份字节流确实不是合法 UTF-8，否则用例无法真正覆盖回退分支
    with pytest.raises(UnicodeDecodeError):
        raw_bytes.decode("utf-8")
    path.write_bytes(raw_bytes)

    documents = load_single_file(path)

    assert len(documents) == 1
    assert documents[0].page_content == original
    assert documents[0].metadata["source"] == "旧版说明.txt"
    assert documents[0].metadata["page"] == 0


def test_load_text_unknown_encoding_raises_friendly_error(tmp_path: Path) -> None:
    """UTF-8 与 GB18030 都无法解码时，抛出中文 DocumentLoadError。"""

    path = tmp_path / "binary.txt"
    path.write_bytes(b"\xff\xff\xff\x80\x80")

    with pytest.raises(DocumentLoadError) as excinfo:
        load_single_file(path)

    assert "无法识别文件编码" in excinfo.value.message
    assert "UTF-8" in (excinfo.value.hint or "")


@pytest.mark.parametrize("suffix", [".md", ".markdown"])
def test_load_markdown_supported(tmp_path: Path, suffix: str) -> None:
    """Markdown 两种后缀都受支持，按未分页文档处理。"""

    path = tmp_path / f"guide{suffix}"
    path.write_text("# 标题\n\n正文内容。", encoding="utf-8")

    documents = load_single_file(path)

    assert len(documents) == 1
    assert documents[0].metadata["file_type"] == suffix
    assert documents[0].metadata["page"] == 0
    assert "# 标题" in documents[0].page_content


def test_load_empty_txt_and_whitespace_only_raise(tmp_path: Path) -> None:
    """0 字节文件与仅含空白的文件都抛出中文 DocumentLoadError。"""

    zero_byte = tmp_path / "empty.txt"
    zero_byte.write_bytes(b"")
    with pytest.raises(DocumentLoadError) as excinfo:
        load_single_file(zero_byte)
    assert "为空" in excinfo.value.message

    whitespace_only = tmp_path / "blank.md"
    whitespace_only.write_text("   \n\t\n  ", encoding="utf-8")
    with pytest.raises(DocumentLoadError) as excinfo:
        load_single_file(whitespace_only)
    assert "为空" in excinfo.value.message


def test_load_unsupported_missing_and_directory_raise(tmp_path: Path) -> None:
    """不支持的扩展名、不存在的文件、目录路径分别给出对应的中文错误。"""

    csv_file = tmp_path / "data.csv"
    csv_file.write_text("a,b\n1,2", encoding="utf-8")
    with pytest.raises(UnsupportedFileTypeError) as excinfo:
        load_single_file(csv_file)
    assert "不支持" in excinfo.value.message
    assert isinstance(excinfo.value, DocumentLoadError)

    no_extension = tmp_path / "README"
    no_extension.write_text("x", encoding="utf-8")
    with pytest.raises(UnsupportedFileTypeError) as excinfo:
        load_single_file(no_extension)
    assert "无扩展名" in excinfo.value.message

    with pytest.raises(DocumentLoadError) as excinfo:
        load_single_file(tmp_path / "missing.txt")
    assert "不存在" in excinfo.value.message

    folder = tmp_path / "folder.txt"
    folder.mkdir()
    with pytest.raises(DocumentLoadError) as excinfo:
        load_single_file(folder)
    assert "不是文件" in excinfo.value.message


# ---------------------------------------------------------------------------
# PDF
# ---------------------------------------------------------------------------
def test_load_pdf_keeps_real_page_numbers(tmp_path: Path) -> None:
    """PDF 每页一个 Document，页码为 1-based 真实页码。"""

    path = _write_pdf(
        tmp_path / "handbook.pdf",
        ["Alpha page one annual leave.", "Beta page two expense rules.", "Gamma page three travel limits."],
    )

    documents = load_single_file(path)

    assert len(documents) == 3
    assert [document.metadata["page"] for document in documents] == [1, 2, 3]
    for document in documents:
        assert document.metadata["source"] == "handbook.pdf"
        assert document.metadata["file_type"] == ".pdf"
        assert document.metadata["chunk_index"] == 0
        assert isinstance(document.metadata["page"], int)
    assert "Alpha page one" in documents[0].page_content
    assert "Beta page two" in documents[1].page_content
    assert "Gamma page three" in documents[2].page_content


def test_load_pdf_skips_blank_pages_without_shifting_page_numbers(tmp_path: Path) -> None:
    """空白页不产出文档，但后续页仍保留真实页码（不会被重新编号）。"""

    path = _write_pdf(tmp_path / "mixed.pdf", ["First page text.", None, "Third page text."])

    documents = load_single_file(path)

    assert [document.metadata["page"] for document in documents] == [1, 3]
    assert "First page" in documents[0].page_content
    assert "Third page" in documents[1].page_content


def test_load_pdf_without_text_raises_scanned_hint(tmp_path: Path) -> None:
    """扫描件/纯图片 PDF 没有可提取文本时，提示使用 OCR 转换为文字版。"""

    path = _write_pdf(tmp_path / "scan.pdf", [None, None])

    with pytest.raises(DocumentLoadError) as excinfo:
        load_single_file(path)

    assert "未能从 PDF 中提取到任何文本" in excinfo.value.message
    assert "扫描件" in (excinfo.value.hint or "")


def test_load_encrypted_pdf_raises_friendly_error(tmp_path: Path) -> None:
    """设置了用户密码的 PDF 无法读取，给出中文加密提示。"""

    plain = _write_pdf(tmp_path / "plain.pdf", ["Secret content on page one."])
    encrypted = _encrypt_pdf(plain, tmp_path / "secret.pdf", "secret-password")

    with pytest.raises(DocumentLoadError) as excinfo:
        load_single_file(encrypted)

    assert "加密" in excinfo.value.message
    assert "密码" in (excinfo.value.hint or "")


def test_load_pdf_with_empty_user_password_still_works(tmp_path: Path) -> None:
    """只设置权限密码（用户密码为空）的 PDF 可以无密码打开，不应被误判为无法读取。"""

    plain = _write_pdf(tmp_path / "plain_open.pdf", ["Open content on page one."])
    encrypted = _encrypt_pdf(plain, tmp_path / "owner_only.pdf", "")

    documents = load_single_file(encrypted)

    assert [document.metadata["page"] for document in documents] == [1]
    assert "Open content" in documents[0].page_content


def test_load_corrupt_pdf_raises_friendly_error(tmp_path: Path) -> None:
    """损坏/伪造 PDF 不会泄漏 pypdf 的裸异常。"""

    path = tmp_path / "broken.pdf"
    path.write_bytes(b"%PDF-1.4 broken garbage")

    with pytest.raises(DocumentLoadError) as excinfo:
        load_single_file(path)

    message = excinfo.value.message
    assert "PDF" in message
    assert "解析失败" in message or "损坏" in message
    assert excinfo.value.hint


def test_uppercase_pdf_extension_is_supported(tmp_path: Path) -> None:
    """大写扩展名按小写处理，来源仍保留原始文件名。"""

    path = _write_pdf(tmp_path / "REPORT.PDF", ["Uppercase extension test."])

    documents = load_single_file(path)

    assert documents[0].metadata["file_type"] == ".pdf"
    assert documents[0].metadata["source"] == "REPORT.PDF"


# ---------------------------------------------------------------------------
# DOCX
# ---------------------------------------------------------------------------
def test_load_docx_extracts_paragraphs_and_tables_in_order(tmp_path: Path) -> None:
    """段落与表格按正文顺序提取，表格按行展开。"""

    path = _write_docx_sample(tmp_path / "员工手册.docx")

    documents = load_single_file(path)

    assert len(documents) == 1
    document = documents[0]
    assert document.metadata == {
        "source": "员工手册.docx",
        "page": 0,
        "file_type": ".docx",
        "chunk_index": 0,
    }
    content = document.page_content
    markers = ["员工手册", "第一条", "项目 | 标准", "年假 | 5 天", "表格之后的段落"]
    positions = [content.index(marker) for marker in markers]
    assert positions == sorted(positions)
    assert "表格之后的段落" in content


def test_load_docx_nested_table_is_flattened(tmp_path: Path) -> None:
    """单元格内的嵌套表格也会被展开，内容不丢失且保持先后顺序。"""

    path = tmp_path / "nested.docx"
    docx_document = new_docx_document()
    docx_document.add_paragraph("外层段落")
    table = docx_document.add_table(rows=1, cols=1)
    cell = table.cell(0, 0)
    cell.paragraphs[0].text = "单元格文字"
    inner_table = cell.add_table(rows=1, cols=2)
    inner_table.cell(0, 0).text = "内层A"
    inner_table.cell(0, 1).text = "内层B"
    docx_document.save(str(path))

    documents = load_single_file(path)

    content = documents[0].page_content
    assert "外层段落" in content
    assert "单元格文字" in content
    assert "内层A" in content and "内层B" in content
    assert content.index("外层段落") < content.index("单元格文字") < content.index("内层A")


def test_load_docx_empty_and_corrupt_raise(tmp_path: Path) -> None:
    """空 DOCX、损坏 DOCX、0 字节 DOCX 都转换成中文 DocumentLoadError。"""

    empty_path = tmp_path / "empty.docx"
    new_docx_document().save(str(empty_path))
    with pytest.raises(DocumentLoadError) as excinfo:
        load_single_file(empty_path)
    assert "未能从 DOCX 中提取到任何文本" in excinfo.value.message

    corrupt_path = tmp_path / "broken.docx"
    corrupt_path.write_bytes(b"not a real docx package at all")
    with pytest.raises(DocumentLoadError) as excinfo:
        load_single_file(corrupt_path)
    assert "DOCX 文件解析失败" in excinfo.value.message
    assert excinfo.value.hint

    zero_path = tmp_path / "zero.docx"
    zero_path.write_bytes(b"")
    with pytest.raises(DocumentLoadError) as excinfo:
        load_single_file(zero_path)
    assert "为空" in excinfo.value.message


# ---------------------------------------------------------------------------
# 批量加载
# ---------------------------------------------------------------------------
def test_load_all_documents_skips_bad_files_and_collects_chinese_errors(tmp_path: Path) -> None:
    """单个坏文件不打断整体加载；错误按文件名顺序以中文追加进 errors，已有内容保留。"""

    (tmp_path / "a_员工手册.txt").write_text("年假政策：入职满一年五天年假。", encoding="utf-8")
    (tmp_path / "b_broken.pdf").write_bytes(b"%PDF-1.4 broken")
    (tmp_path / "c_empty.txt").write_bytes(b"")
    (tmp_path / "d_报销制度.md").write_text("# 报销制度\n\n三十日内提交。", encoding="utf-8")
    (tmp_path / ".gitkeep").write_text("", encoding="utf-8")
    (tmp_path / ".hidden.md").write_text("隐藏文件不参与索引", encoding="utf-8")
    (tmp_path / "notes.csv").write_text("a,b", encoding="utf-8")

    errors = ["已有错误"]
    documents = load_all_documents(tmp_path, errors=errors)

    assert [document.metadata["source"] for document in documents] == ["a_员工手册.txt", "d_报销制度.md"]
    assert len(errors) == 3
    assert errors[0] == "已有错误"
    assert "b_broken.pdf" in errors[1] and "PDF" in errors[1]
    assert "c_empty.txt" in errors[2] and "为空" in errors[2]

    # 不传 errors 时同样不抛异常，只是不收集错误文本
    documents_without_errors = load_all_documents(tmp_path)
    assert [document.metadata["source"] for document in documents_without_errors] == [
        "a_员工手册.txt",
        "d_报销制度.md",
    ]


def test_load_all_documents_orders_pages_within_file(tmp_path: Path) -> None:
    """同一 PDF 内按页码顺序输出；文件之间按文件名顺序输出。"""

    _write_pdf(tmp_path / "01_policy.pdf", ["First page.", "Second page."])
    (tmp_path / "02_notes.md").write_text("补充说明。", encoding="utf-8")

    documents = load_all_documents(tmp_path)

    assert [(document.metadata["source"], document.metadata["page"]) for document in documents] == [
        ("01_policy.pdf", 1),
        ("01_policy.pdf", 2),
        ("02_notes.md", 0),
    ]


def test_load_all_documents_missing_dir_returns_empty(tmp_path: Path) -> None:
    """文档目录不存在时按空目录处理，不抛异常、不产生错误。"""

    errors: list[str] = []
    assert load_all_documents(tmp_path / "no_such_dir", errors=errors) == []
    assert errors == []


# ---------------------------------------------------------------------------
# 文本切分
# ---------------------------------------------------------------------------
def test_split_documents_assigns_global_chunk_indices_and_preserves_metadata() -> None:
    """chunk_index 在全部文档范围内全局递增，来源/页码/文件类型保持不变，原文档不被修改。"""

    sources = _sample_documents()

    chunks = split_documents(sources, chunk_size=40, chunk_overlap=10)

    assert len(chunks) >= 4
    assert [chunk.metadata["chunk_index"] for chunk in chunks] == list(range(len(chunks)))
    for chunk in chunks:
        assert chunk.metadata["source"] in {"员工手册.txt", "制度.pdf"}
        assert chunk.metadata["page"] in {0, 3}
        assert chunk.metadata["file_type"] in {".txt", ".pdf"}
        assert isinstance(chunk.metadata["start_index"], int)
        assert chunk.metadata["start_index"] >= 0
        assert len(chunk.page_content) <= 40
        assert chunk.page_content.strip()
    # 输出顺序跟随输入文档：先员工手册，再制度.pdf
    assert chunks[0].metadata["source"] == "员工手册.txt"
    assert chunks[-1].metadata["source"] == "制度.pdf"
    # 切分不修改调用方传入的原始文档
    assert sources[0].metadata == {
        "source": "员工手册.txt",
        "page": 0,
        "file_type": ".txt",
        "chunk_index": 0,
    }
    assert "start_index" not in sources[0].metadata


def test_split_documents_start_index_points_back_to_original_text() -> None:
    """每个块的 start_index 都能在原文中定位到对应文本，且同一文档内单调不减。"""

    sources = _sample_documents()
    chunks = split_documents(sources, chunk_size=40, chunk_overlap=10)
    originals = {
        (str(document.metadata["source"]), int(document.metadata["page"])): document.page_content
        for document in sources
    }

    previous_start: dict[tuple[str, int], int] = {}
    for chunk in chunks:
        key = (str(chunk.metadata["source"]), int(chunk.metadata["page"]))
        start = int(chunk.metadata["start_index"])
        original = originals[key]
        assert original[start:].startswith(chunk.page_content)
        assert start >= previous_start.get(key, 0)
        previous_start[key] = start


def test_split_documents_prefers_chinese_sentence_boundaries() -> None:
    """分隔符包含中文句末标点：小块切分时优先在「。！」「？」处断开，而不是把句子截断。"""

    source = Document(
        page_content="年假五天。报销三十日。差旅六百元。",
        metadata={"source": "规则.txt", "page": 0, "file_type": ".txt", "chunk_index": 0},
    )

    chunks = split_documents([source], chunk_size=7, chunk_overlap=0)

    assert [chunk.page_content for chunk in chunks] == ["年假五天。", "报销三十日。", "差旅六百元。"]
    assert [chunk.metadata["chunk_index"] for chunk in chunks] == [0, 1, 2]


def test_split_documents_short_text_returns_single_chunk() -> None:
    """短文本不切分，返回一个完整块。"""

    source = Document(
        page_content="短文本。",
        metadata={"source": "short.txt", "page": 0, "file_type": ".txt", "chunk_index": 0},
    )

    chunks = split_documents([source], chunk_size=100, chunk_overlap=10)

    assert len(chunks) == 1
    assert chunks[0].page_content == "短文本。"
    assert chunks[0].metadata["chunk_index"] == 0
    assert chunks[0].metadata["start_index"] == 0


def test_split_documents_empty_and_blank_inputs() -> None:
    """空输入返回空列表；空白文档被跳过且不占用 chunk_index。"""

    assert split_documents([]) == []

    blank = Document(page_content="  \n\t ", metadata={"source": "blank.txt", "page": 0, "file_type": ".txt"})
    assert split_documents([blank]) == []

    valid = Document(page_content="有效内容。", metadata={"source": "ok.txt", "page": 0, "file_type": ".txt"})
    chunks = split_documents([blank, valid])
    assert len(chunks) == 1
    assert chunks[0].metadata["chunk_index"] == 0
    assert chunks[0].metadata["source"] == "ok.txt"


def test_split_documents_default_uses_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    """不传 chunk_size / chunk_overlap 时使用 Settings 中的值。"""

    custom_settings = Settings(CHUNK_SIZE=30, CHUNK_OVERLAP=5)
    monkeypatch.setattr(document_loader, "settings", custom_settings)

    chunks = split_documents(_sample_documents())

    assert chunks
    assert max(len(chunk.page_content) for chunk in chunks) <= 30
    assert [chunk.metadata["chunk_index"] for chunk in chunks] == list(range(len(chunks)))


@pytest.mark.parametrize(
    ("chunk_size", "chunk_overlap"),
    [
        (0, 0),
        (-10, 0),
        (40, -1),
        (40, 40),
        (40, 50),
        ("abc", 1),
    ],
)
def test_split_documents_invalid_parameters_raise(
    chunk_size: object,
    chunk_overlap: object,
) -> None:
    """非法切分参数抛出中文 DocumentLoadError，而不是让切分器抛裸异常。"""

    with pytest.raises(DocumentLoadError) as excinfo:
        split_documents(
            _sample_documents(),
            chunk_size=chunk_size,  # type: ignore[arg-type]
            chunk_overlap=chunk_overlap,  # type: ignore[arg-type]
        )
    assert excinfo.value.hint
