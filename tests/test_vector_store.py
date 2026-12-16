"""向量库构建、检索与容错测试。

覆盖范围：
- 索引构建：元数据写入、进度回调、分批向量化、稳定 ID、重复块去重、持久化；
- 语义检索：相似度换算与排序、top_k 优先级、空问题/无索引/空库；
- 模型不一致：检索前抛出 IndexMismatchError，重建后恢复；
- 失败处理：Embedding 失败、Chroma 写入失败、集合替换失败（备份恢复）、元数据损坏、
  数量不一致、距离度量非余弦、存储文件损坏；
- 重置索引：清理集合与残留临时集合、幂等、重置后可重建；
- 模块级工厂：get_embeddings / get_vector_store / get_retriever / build_index / reset_index。

全部测试使用注入的确定性哈希 FakeEmbeddings 与临时目录，不访问真实网络，也不触碰
项目真实的 storage/chroma 目录。
"""

from __future__ import annotations

import hashlib
import math
import re
from datetime import datetime
from pathlib import Path

import chromadb
import pytest
from chromadb.api.models.Collection import Collection as ChromaCollection
from chromadb.config import Settings as ChromaSettings
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_openai import OpenAIEmbeddings

import core.vector_store as vector_store
from config import Settings, STORAGE_DIR
from core.exceptions import ConfigError, IndexMismatchError, VectorStoreError
from core.sources import RetrievedChunk
from core.vector_store import (
    IndexInfo,
    KnowledgeBase,
    get_embeddings,
    get_retriever,
    get_vector_store,
)

# ---------------------------------------------------------------------------
# 测试样本与工具
# ---------------------------------------------------------------------------
YEAR_LEAVE_TEXT = "年假政策：员工入职满一年可享受五天年假，年假需提前三天申请。"
EXPENSE_TEXT = "报销流程：费用发生后三十日内提交报销申请，财务部五个工作日内审核。"
TRAVEL_TEXT = "差旅标准：一线城市住宿每天不超过六百元，餐补每天一百元。"


def make_settings(**overrides: object) -> Settings:
    """构造一份隔离的测试配置（不会读取真实 .env 或环境变量）。"""

    values: dict[str, object] = {
        "LLM_BASE_URL": "https://llm.example.invalid/v1",
        "LLM_API_KEY": "test-llm-key",
        "LLM_MODEL": "test-llm-model",
        "EMBED_BASE_URL": "https://embed.example.invalid/v1",
        "EMBED_API_KEY": "test-embed-key",
        "EMBED_MODEL": "fake-embed-model",
        "EMBED_BATCH_SIZE": 2,
        "CHUNK_SIZE": 50,
        "CHUNK_OVERLAP": 10,
        "TOP_K": 3,
    }
    values.update(overrides)
    return Settings(**values)  # type: ignore[arg-type]


def make_chunks() -> list[Document]:
    """三份来源不同的文本块，用于检索排序与元数据校验。"""

    return [
        Document(
            page_content=YEAR_LEAVE_TEXT,
            metadata={"source": "policy.txt", "page": 0, "file_type": ".txt", "chunk_index": 0},
        ),
        Document(
            page_content=EXPENSE_TEXT,
            metadata={"source": "finance.md", "page": 0, "file_type": ".md", "chunk_index": 1},
        ),
        Document(
            page_content=TRAVEL_TEXT,
            metadata={"source": "travel.pdf", "page": 2, "file_type": ".pdf", "chunk_index": 2},
        ),
    ]


def replacement_chunks() -> list[Document]:
    """与默认样本完全不同的一批文本块，用于验证索引替换与回滚。"""

    return [
        Document(
            page_content="新员工手册：试用期三个月，转正后享受年假。",
            metadata={"source": "new_handbook.txt", "page": 0, "file_type": ".txt", "chunk_index": 0},
        ),
        Document(
            page_content="新报销制度：发票需在三十日内提交财务。",
            metadata={"source": "new_finance.md", "page": 0, "file_type": ".md", "chunk_index": 1},
        ),
        Document(
            page_content="新差旅制度：住宿标准调整为每天五百元。",
            metadata={"source": "new_travel.pdf", "page": 1, "file_type": ".pdf", "chunk_index": 2},
        ),
        Document(
            page_content="新考勤制度：迟到三次以上需提交说明。",
            metadata={"source": "new_attendance.txt", "page": 0, "file_type": ".txt", "chunk_index": 3},
        ),
    ]


_TOKEN_PATTERN = re.compile(r"[\u4e00-\u9fff]|[A-Za-z0-9]+")


def _tokenize(text: str) -> list[str]:
    """把文本拆成「单个汉字 + 英文/数字单词」的 token 序列。"""

    return _TOKEN_PATTERN.findall(text.lower())


class FakeEmbeddings(Embeddings):
    """确定性哈希 Fake Embedding：不访问网络，可模拟接口失败。

    每个 token 经 SHA-256 哈希后映射到固定维度并累加计数，再做 L2 归一化。
    这样「共享 token 越多」的文本余弦相似度越高，且同一文本每次得到完全相同的向量，
    适合验证检索排序、稳定 ID 与相似度换算。
    """

    def __init__(self, dimensions: int = 128) -> None:
        self.dimensions = dimensions
        self.document_batches: list[list[str]] = []
        self.query_calls: list[str] = []
        self.fail_documents = False
        self.fail_query = False

    def _hash_vector(self, text: str) -> list[float]:
        """按 token 哈希生成确定性的归一化向量。"""

        vector = [0.0] * self.dimensions
        for token in _tokenize(text):
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            bucket = int.from_bytes(digest[:4], "big") % self.dimensions
            vector[bucket] += 1.0
        norm = math.sqrt(sum(value * value for value in vector))
        if norm == 0.0:
            # 没有任何 token 的文本（理论上不会出现）返回固定单位向量，避免零向量导致余弦距离异常
            vector[0] = 1.0
            return vector
        return [value / norm for value in vector]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """批量向量化文档文本；``fail_documents=True`` 时抛出异常模拟 API 失败。"""

        self.document_batches.append(list(texts))
        if self.fail_documents:
            raise RuntimeError("模拟 Embedding 接口不可用")
        return [self._hash_vector(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        """向量化查询文本；``fail_query=True`` 时抛出异常模拟 API 失败。"""

        self.query_calls.append(text)
        if self.fail_query:
            raise RuntimeError("模拟 Embedding 接口不可用")
        return self._hash_vector(text)


def _expected_chunk_id(source: str, page: int, chunk_index: int, text: str) -> str:
    """按接口约定独立计算稳定 ID，用于校验实现与约定一致。"""

    payload = f"{source}\x1f{page}\x1f{chunk_index}\x1f{text}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _collection_names(persist_dir: Path) -> list[str]:
    """直接通过 Chroma 客户端读取持久化目录中的集合名称（用于断言无残留临时集合）。"""

    client = chromadb.PersistentClient(
        path=str(persist_dir),
        settings=ChromaSettings(anonymized_telemetry=False),
    )
    return sorted(collection.name for collection in client.list_collections())


def _raw_collection(persist_dir: Path, name: str = "office_docs") -> ChromaCollection:
    """读取原始 Chroma 集合，校验落盘后的元数据、ID 与向量。"""

    client = chromadb.PersistentClient(
        path=str(persist_dir),
        settings=ChromaSettings(anonymized_telemetry=False),
    )
    return client.get_collection(name, embedding_function=None)


@pytest.fixture
def persist_dir(tmp_path: Path) -> Path:
    """每个测试独享一个向量库持久化目录。"""

    return tmp_path / "chroma"


@pytest.fixture
def fake_embeddings() -> FakeEmbeddings:
    """每个测试独享一个 FakeEmbeddings，便于统计调用次数与注入失败。"""

    return FakeEmbeddings()


@pytest.fixture
def kb(persist_dir: Path, fake_embeddings: FakeEmbeddings) -> KnowledgeBase:
    """使用测试配置与 FakeEmbeddings 构造的知识库实例。"""

    return KnowledgeBase(
        settings=make_settings(),
        persist_dir=persist_dir,
        collection_name="office_docs",
        embeddings=fake_embeddings,
    )


# ---------------------------------------------------------------------------
# 配置与 Embedding 工厂
# ---------------------------------------------------------------------------
def test_index_info_to_dict_contract() -> None:
    """IndexInfo.to_dict() 的字段与取值必须与接口约定一致。"""

    info = IndexInfo(
        chunk_count=12,
        doc_count=3,
        embedding_model="BAAI/bge-m3",
        chunk_size=500,
        chunk_overlap=80,
        built_at="2026-01-01T08:00:00+08:00",
        collection_name="office_docs",
    )

    assert info.to_dict() == {
        "chunk_count": 12,
        "doc_count": 3,
        "embedding_model": "BAAI/bge-m3",
        "chunk_size": 500,
        "chunk_overlap": 80,
        "built_at": "2026-01-01T08:00:00+08:00",
        "collection_name": "office_docs",
    }


def test_get_embeddings_builds_openai_compatible_client() -> None:
    """get_embeddings 使用 Settings 构造 OpenAIEmbeddings，并固定关闭 context length 检查。"""

    config = make_settings()
    embeddings = get_embeddings(config)

    assert isinstance(embeddings, OpenAIEmbeddings)
    assert embeddings.model == "fake-embed-model"
    assert embeddings.openai_api_base == "https://embed.example.invalid/v1"
    assert embeddings.check_embedding_ctx_length is False
    assert embeddings.chunk_size == 2
    assert embeddings.max_retries == 2
    # 密钥以 SecretStr 保存，明文只应能通过 get_secret_value 取到
    assert str(embeddings.openai_api_key) != "test-embed-key"
    assert embeddings.openai_api_key.get_secret_value() == "test-embed-key"
    # 相同配置复用缓存实例，避免重复构造客户端
    assert get_embeddings(config) is embeddings


@pytest.mark.parametrize(
    ("overrides", "missing_field"),
    [
        ({"EMBED_BASE_URL": ""}, "EMBED_BASE_URL"),
        ({"EMBED_MODEL": ""}, "EMBED_MODEL"),
        ({"EMBED_API_KEY": ""}, "EMBED_API_KEY"),
        ({"EMBED_API_KEY": "sk-请替换为你的Key"}, "EMBED_API_KEY"),
    ],
)
def test_get_embeddings_rejects_missing_or_placeholder_config(
    overrides: dict[str, object],
    missing_field: str,
) -> None:
    """配置缺失或仍是占位符时抛出中文 ConfigError，而不是用无效配置发请求。"""

    config = make_settings(**overrides)

    with pytest.raises(ConfigError) as excinfo:
        get_embeddings(config)

    assert "向量模型配置不完整" in excinfo.value.message
    assert missing_field in excinfo.value.message
    assert "EMBED_" in (excinfo.value.hint or "")


# ---------------------------------------------------------------------------
# 构造校验
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("bad_name", ["", "ab", "office docs", "_office", "office_docs!", "a" * 513])
def test_knowledge_base_rejects_invalid_collection_name(
    tmp_path: Path,
    fake_embeddings: FakeEmbeddings,
    bad_name: str,
) -> None:
    """集合名称不满足 Chroma 规则时在构造阶段就抛出中文错误。"""

    with pytest.raises(VectorStoreError) as excinfo:
        KnowledgeBase(
            settings=make_settings(),
            persist_dir=tmp_path / "chroma",
            collection_name=bad_name,
            embeddings=fake_embeddings,
        )

    assert "集合名称不合法" in excinfo.value.message
    assert excinfo.value.hint


# ---------------------------------------------------------------------------
# 索引构建
# ---------------------------------------------------------------------------
def test_build_index_writes_vectors_metadata_and_progress(
    kb: KnowledgeBase,
    persist_dir: Path,
    fake_embeddings: FakeEmbeddings,
) -> None:
    """构建索引：返回 IndexInfo、按批向量化、发出中文进度、正确落盘 Chroma 元数据。"""

    chunks = make_chunks()
    progress_messages: list[str] = []

    info = kb.build_index(chunks, progress=progress_messages.append)

    # 1) 返回值
    assert isinstance(info, IndexInfo)
    assert info.chunk_count == 3
    assert info.doc_count == 3
    assert info.embedding_model == "fake-embed-model"
    assert info.chunk_size == 50
    assert info.chunk_overlap == 10
    assert info.collection_name == "office_docs"
    assert info.to_dict() == {
        "chunk_count": 3,
        "doc_count": 3,
        "embedding_model": "fake-embed-model",
        "chunk_size": 50,
        "chunk_overlap": 10,
        "built_at": info.built_at,
        "collection_name": "office_docs",
    }
    # built_at 必须是可解析的 ISO 8601 时间
    parsed_built_at = datetime.fromisoformat(info.built_at)
    assert parsed_built_at.tzinfo is not None

    # 2) 分批向量化：3 个块、EMBED_BATCH_SIZE=2 → 2 批
    assert [len(batch) for batch in fake_embeddings.document_batches] == [2, 1]
    assert fake_embeddings.query_calls == []

    # 3) 进度消息：向量化批次、写入、完成
    assert progress_messages
    assert any("正在向量化第 1/2 批" in message for message in progress_messages)
    assert any("正在向量化第 2/2 批" in message for message in progress_messages)
    assert any("正在写入向量库" in message for message in progress_messages)
    assert progress_messages[-1] == "索引构建完成：共 3 个文本块，来自 3 个文件。"

    # 4) 状态查询
    assert kb.has_index() is True
    assert kb.count() == 3
    assert kb.get_index_info() == info

    # 5) 直接检查 Chroma 落盘内容
    raw = _raw_collection(persist_dir)
    metadata = dict(raw.metadata or {})
    assert metadata["embedding_model"] == "fake-embed-model"
    assert metadata["chunk_size"] == 50
    assert metadata["chunk_overlap"] == 10
    assert metadata["doc_count"] == 3
    assert metadata["chunk_count"] == 3
    assert metadata["built_at"] == info.built_at
    assert metadata["hnsw:space"] == "cosine"

    stored = raw.get(include=["metadatas", "documents", "embeddings"])
    expected_ids = {
        _expected_chunk_id(
            str(chunk.metadata["source"]),
            int(chunk.metadata["page"]),
            int(chunk.metadata["chunk_index"]),
            chunk.page_content,
        )
        for chunk in chunks
    }
    assert set(stored["ids"]) == expected_ids
    assert len(stored["ids"]) == 3
    for chunk_metadata in stored["metadatas"]:
        assert set(chunk_metadata) == {"source", "page", "file_type", "chunk_index"}
        assert isinstance(chunk_metadata["source"], str) and chunk_metadata["source"]
        assert isinstance(chunk_metadata["page"], int)
        assert isinstance(chunk_metadata["file_type"], str)
        assert isinstance(chunk_metadata["chunk_index"], int)
    assert sorted(stored["documents"]) == sorted(chunk.page_content for chunk in chunks)
    assert len(stored["embeddings"]) == 3
    assert all(len(vector) == fake_embeddings.dimensions for vector in stored["embeddings"])


def test_build_index_deduplicates_by_stable_id_and_rebuild_is_stable(
    kb: KnowledgeBase,
    fake_embeddings: FakeEmbeddings,
) -> None:
    """相同文本块按稳定 ID 去重（且不重复向量化）；重复构建得到相同 ID。"""

    chunks = make_chunks()
    duplicated = [
        chunks[0],
        # 内容、来源、页码、chunk_index 完全相同的副本
        Document(page_content=chunks[0].page_content, metadata=dict(chunks[0].metadata)),
        chunks[1],
    ]

    info = kb.build_index(duplicated)

    assert info.chunk_count == 2
    assert info.doc_count == 2
    assert kb.count() == 2
    # 去重发生在向量化之前：2 个有效块只占 1 批，不会为重复块额外调用 Embedding
    assert [len(batch) for batch in fake_embeddings.document_batches] == [2]

    first_results = kb.search(YEAR_LEAVE_TEXT, top_k=3)
    assert len(first_results) == 2
    assert first_results[0].chunk_id == _expected_chunk_id("policy.txt", 0, 0, YEAR_LEAVE_TEXT)
    assert {chunk.chunk_id for chunk in first_results} == {
        _expected_chunk_id("policy.txt", 0, 0, YEAR_LEAVE_TEXT),
        _expected_chunk_id("finance.md", 0, 1, EXPENSE_TEXT),
    }

    # 用同一批输入再次构建：稳定 ID 不变
    info_again = kb.build_index(duplicated)
    assert info_again.chunk_count == 2
    second_results = kb.search(YEAR_LEAVE_TEXT, top_k=3)
    assert {chunk.chunk_id for chunk in second_results} == {chunk.chunk_id for chunk in first_results}


def test_build_index_normalises_metadata_fields(
    kb: KnowledgeBase,
    persist_dir: Path,
    fake_embeddings: FakeEmbeddings,
) -> None:
    """元数据只保留约定字段，并完成 source 去目录、页码/块序号转整数、缺失值兜底。"""

    chunks = [
        Document(
            page_content="第一块内容。",
            metadata={"source": "data/docs/员工手册.pdf", "page": "3", "file_type": ""},
        ),
        Document(page_content="第二块内容。", metadata={}),
    ]

    info = kb.build_index(chunks)

    assert info.chunk_count == 2
    assert info.doc_count == 2

    raw = _raw_collection(persist_dir)
    stored = raw.get(include=["metadatas", "documents"])
    metadata_by_text = {
        document: metadata for document, metadata in zip(stored["documents"], stored["metadatas"])
    }

    first = metadata_by_text["第一块内容。"]
    assert first == {"source": "员工手册.pdf", "page": 3, "file_type": ".pdf", "chunk_index": 0}
    second = metadata_by_text["第二块内容。"]
    assert second == {"source": "未知来源", "page": 0, "file_type": "未知类型", "chunk_index": 1}

    # ID 使用清洗后的元数据计算
    expected_ids = {
        _expected_chunk_id("员工手册.pdf", 3, 0, "第一块内容。"),
        _expected_chunk_id("未知来源", 0, 1, "第二块内容。"),
    }
    assert set(stored["ids"]) == expected_ids
    assert fake_embeddings.document_batches == [["第一块内容。", "第二块内容。"]]


def test_build_index_cleans_stale_aux_collections(
    kb: KnowledgeBase,
    persist_dir: Path,
) -> None:
    """构建前清理历史残留的 staging/backup 集合，同时不误删其他集合。"""

    persist_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(
        path=str(persist_dir),
        settings=ChromaSettings(anonymized_telemetry=False),
    )
    for name in ("office_docs_staging_deadbeef", "office_docs_backup_deadbeef", "other_collection"):
        client.create_collection(name=name, embedding_function=None)

    info = kb.build_index(make_chunks())

    assert info.chunk_count == 3
    names = _collection_names(persist_dir)
    assert "office_docs" in names
    assert "other_collection" in names
    assert not any("staging" in name or "backup" in name for name in names)


def test_build_index_rejects_empty_or_blank_chunks_without_touching_old_index(
    kb: KnowledgeBase,
    tmp_path: Path,
    persist_dir: Path,
    fake_embeddings: FakeEmbeddings,
) -> None:
    """空输入或全空白文本块直接报错：不发起向量化、不破坏旧索引、不创建空集合。"""

    old_info = kb.build_index(make_chunks())
    batches_before = len(fake_embeddings.document_batches)

    with pytest.raises(VectorStoreError) as excinfo:
        kb.build_index([])
    assert "没有可索引的文本内容" in excinfo.value.message
    assert excinfo.value.hint

    blank_chunks = [
        Document(page_content="   \n\t ", metadata={"source": "blank.txt", "page": 0, "file_type": ".txt"})
    ]
    with pytest.raises(VectorStoreError):
        kb.build_index(blank_chunks)

    # 旧索引保持不变，且空输入不会触发 Embedding 调用
    assert len(fake_embeddings.document_batches) == batches_before
    assert kb.get_index_info() == old_info
    assert kb.count() == 3
    assert kb.search("年假政策")[0].source == "policy.txt"

    # 全新知识库的空构建不会留下空集合
    fresh_dir = tmp_path / "fresh_chroma"
    fresh = KnowledgeBase(
        settings=make_settings(),
        persist_dir=fresh_dir,
        collection_name="office_docs",
        embeddings=fake_embeddings,
    )
    with pytest.raises(VectorStoreError):
        fresh.build_index([])
    assert fresh.has_index() is False
    assert fresh.count() == 0
    assert _collection_names(fresh_dir) == []


def test_build_index_rejects_invalid_chunk_settings(
    tmp_path: Path,
    fake_embeddings: FakeEmbeddings,
) -> None:
    """CHUNK_SIZE / CHUNK_OVERLAP 非法时在向量化前报错，绝不写入错误元数据。"""

    invalid_pairs = [(0, 0), (100, 100), (100, -1)]
    for index, (chunk_size, chunk_overlap) in enumerate(invalid_pairs):
        config = make_settings(CHUNK_SIZE=chunk_size, CHUNK_OVERLAP=chunk_overlap)
        store = KnowledgeBase(
            settings=config,
            persist_dir=tmp_path / f"chroma_case_{index}",
            collection_name="office_docs",
            embeddings=fake_embeddings,
        )
        with pytest.raises(VectorStoreError) as excinfo:
            store.build_index(make_chunks())
        assert "切分参数不合法" in excinfo.value.message

    assert fake_embeddings.document_batches == []


# ---------------------------------------------------------------------------
# 语义检索
# ---------------------------------------------------------------------------
def test_search_returns_ranked_chunks_with_similarity_scores(
    kb: KnowledgeBase,
    fake_embeddings: FakeEmbeddings,
) -> None:
    """检索结果按相似度降序排列，余弦距离被换算成 [0, 1] 的相似度。"""

    kb.build_index(make_chunks())

    leave_results = kb.search("年假政策", top_k=3)
    assert len(leave_results) == 3
    assert all(isinstance(chunk, RetrievedChunk) for chunk in leave_results)
    assert leave_results[0].source == "policy.txt"
    assert leave_results[0].page == 0
    assert leave_results[0].text == YEAR_LEAVE_TEXT
    assert leave_results[0].chunk_id == _expected_chunk_id("policy.txt", 0, 0, YEAR_LEAVE_TEXT)
    scores = [chunk.score for chunk in leave_results]
    assert scores == sorted(scores, reverse=True)
    assert all(0.0 <= score <= 1.0 for score in scores)
    assert leave_results[0].score > scores[1]

    expense_results = kb.search("报销流程", top_k=1)
    assert len(expense_results) == 1
    assert expense_results[0].source == "finance.md"
    assert expense_results[0].page == 0

    travel_results = kb.search("差旅标准", top_k=1)
    assert travel_results[0].source == "travel.pdf"
    assert travel_results[0].page == 2

    # 查询文本与文本块完全一致时，余弦距离为 0，相似度为 1
    exact_results = kb.search(YEAR_LEAVE_TEXT, top_k=1)
    assert exact_results[0].chunk_id == _expected_chunk_id("policy.txt", 0, 0, YEAR_LEAVE_TEXT)
    assert exact_results[0].score == pytest.approx(1.0, abs=1e-6)
    assert len(fake_embeddings.query_calls) == 4


def test_search_respects_top_k_limits(
    persist_dir: Path,
    fake_embeddings: FakeEmbeddings,
) -> None:
    """top_k 缺省用 TOP_K；超过实际数量时按实际返回；非正数直接返回空且不调用 Embedding。"""

    config = make_settings(TOP_K=2)
    store = KnowledgeBase(
        settings=config,
        persist_dir=persist_dir,
        collection_name="office_docs",
        embeddings=fake_embeddings,
    )
    store.build_index(make_chunks())

    assert len(store.search("年假政策")) == 2  # 默认使用 TOP_K=2
    assert len(store.search("年假政策", top_k=1)) == 1
    assert len(store.search("年假政策", top_k=99)) == 3  # 超过索引数量时按实际返回

    calls_before = len(fake_embeddings.query_calls)
    assert store.search("年假政策", top_k=0) == []
    assert store.search("年假政策", top_k=-3) == []
    assert len(fake_embeddings.query_calls) == calls_before


@pytest.mark.parametrize("query", ["", "   ", "\n\t  "])
def test_search_empty_query_returns_empty_without_embedding(
    kb: KnowledgeBase,
    fake_embeddings: FakeEmbeddings,
    query: str,
) -> None:
    """空问题/纯空白问题直接返回空列表，不读取索引也不调用 Embedding。"""

    kb.build_index(make_chunks())

    assert kb.search(query) == []
    assert kb.search(query, top_k=2) == []
    assert fake_embeddings.query_calls == []


def test_search_without_index_returns_empty(
    kb: KnowledgeBase,
    persist_dir: Path,
    fake_embeddings: FakeEmbeddings,
) -> None:
    """尚未建立索引时：search 返回空，状态查询友好，不调用 Embedding。"""

    assert kb.search("年假政策") == []
    assert kb.has_index() is False
    assert kb.get_index_info() is None
    assert kb.count() == 0
    assert fake_embeddings.query_calls == []
    assert _collection_names(persist_dir) == []


# ---------------------------------------------------------------------------
# 模型不一致
# ---------------------------------------------------------------------------
def test_search_model_mismatch_raises_before_embedding(
    persist_dir: Path,
    fake_embeddings: FakeEmbeddings,
) -> None:
    """索引模型与当前 EMBED_MODEL 不一致时抛 IndexMismatchError；重建后恢复。"""

    build_config = make_settings(EMBED_MODEL="fake-embed-model")
    builder = KnowledgeBase(
        settings=build_config,
        persist_dir=persist_dir,
        collection_name="office_docs",
        embeddings=fake_embeddings,
    )
    builder.build_index(make_chunks())

    other_config = make_settings(EMBED_MODEL="other-embed-model")
    other = KnowledgeBase(
        settings=other_config,
        persist_dir=persist_dir,
        collection_name="office_docs",
        embeddings=fake_embeddings,
    )
    # 索引存在、元数据完整，只是模型不一致
    assert other.has_index() is True
    assert other.get_index_info().embedding_model == "fake-embed-model"

    with pytest.raises(IndexMismatchError) as excinfo:
        other.search("年假政策")

    assert "不一致" in excinfo.value.message
    assert "fake-embed-model" in excinfo.value.message
    assert "other-embed-model" in excinfo.value.message
    assert excinfo.value.hint
    # 模型不一致时必须在调用 Embedding 之前失败，避免浪费一次远程请求
    assert fake_embeddings.query_calls == []

    # 用当前模型重建后，索引模型标记更新，检索恢复正常
    rebuilt = other.build_index(make_chunks())
    assert rebuilt.embedding_model == "other-embed-model"
    assert other.search("年假政策")[0].source == "policy.txt"

    # 重建后旧配置实例反而检测到不一致
    with pytest.raises(IndexMismatchError):
        builder.search("年假政策")


# ---------------------------------------------------------------------------
# 失败处理与回滚
# ---------------------------------------------------------------------------
def test_build_index_embedding_failure_keeps_old_index(
    kb: KnowledgeBase,
    persist_dir: Path,
    fake_embeddings: FakeEmbeddings,
) -> None:
    """向量化阶段失败：旧索引、旧元数据、集合列表都保持不变。"""

    old_info = kb.build_index(make_chunks())
    fake_embeddings.fail_documents = True

    with pytest.raises(VectorStoreError) as excinfo:
        kb.build_index(replacement_chunks())

    assert isinstance(excinfo.value, VectorStoreError)
    assert "文本向量化失败" in excinfo.value.message
    assert "EMBED_" in (excinfo.value.hint or "")
    # 旧索引完好：数量、元数据、检索结果均未变化
    assert kb.count() == 3
    assert kb.get_index_info() == old_info
    assert _collection_names(persist_dir) == ["office_docs"]
    # 向量化失败后没有发起任何查询向量化
    assert fake_embeddings.query_calls == []
    assert kb.search("年假政策")[0].source == "policy.txt"


def test_search_embedding_failure_raises_vector_store_error(
    kb: KnowledgeBase,
    fake_embeddings: FakeEmbeddings,
) -> None:
    """查询向量化失败时抛中文 VectorStoreError，索引保持可继续使用。"""

    kb.build_index(make_chunks())
    fake_embeddings.fail_query = True

    with pytest.raises(VectorStoreError) as excinfo:
        kb.search("年假政策")

    assert "问题向量化失败" in excinfo.value.message
    assert "EMBED_" in (excinfo.value.hint or "")
    assert kb.count() == 3

    # 故障恢复后可以正常检索
    fake_embeddings.fail_query = False
    assert kb.search("年假政策")[0].source == "policy.txt"


def test_build_index_write_failure_cleans_staging_and_keeps_old_index(
    kb: KnowledgeBase,
    persist_dir: Path,
    fake_embeddings: FakeEmbeddings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Chroma 写入阶段失败：清理 staging 集合，旧索引不受影响，故障解除后可重建。"""

    old_info = kb.build_index(make_chunks())

    def broken_write(*args: object, **kwargs: object) -> None:
        """模拟 Chroma 在写入向量时抛错。"""

        raise RuntimeError("模拟 Chroma 写入失败")

    with monkeypatch.context() as patch:
        patch.setattr(kb, "_write_records", broken_write)
        with pytest.raises(VectorStoreError) as excinfo:
            kb.build_index(replacement_chunks())

    assert "构建向量库索引失败" in excinfo.value.message
    assert "模拟 Chroma 写入失败" in excinfo.value.message
    assert excinfo.value.hint
    # 没有残留 staging / backup，旧集合仍是唯一集合
    assert _collection_names(persist_dir) == ["office_docs"]
    assert kb.get_index_info() == old_info
    assert kb.count() == 3
    assert kb.search("年假政策")[0].source == "policy.txt"
    assert kb.search("年假政策")[0].text == YEAR_LEAVE_TEXT

    # 临时故障解除后重建成功
    new_info = kb.build_index(replacement_chunks())
    assert new_info.chunk_count == 4
    assert kb.get_index_info() == new_info
    assert kb.search("新差旅制度", top_k=1)[0].source == "new_travel.pdf"


def test_build_index_swap_failure_restores_backup_collection(
    kb: KnowledgeBase,
    persist_dir: Path,
    fake_embeddings: FakeEmbeddings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """集合替换阶段失败：旧集合已改名为 backup 时，回滚必须把它恢复为正式集合。"""

    old_info = kb.build_index(make_chunks())
    original_modify = ChromaCollection.modify
    state = {"fail_next_target_rename": True}

    def flaky_modify(self: ChromaCollection, *args: object, **kwargs: object) -> None:
        """让「staging 改名为正式集合」这一次调用失败，其余改名（含回滚恢复）正常。"""

        new_name = kwargs.get("name", args[0] if args else None)
        if new_name == "office_docs" and state["fail_next_target_rename"]:
            state["fail_next_target_rename"] = False
            raise RuntimeError("模拟集合重命名失败")
        return original_modify(self, *args, **kwargs)

    monkeypatch.setattr(ChromaCollection, "modify", flaky_modify)

    with pytest.raises(VectorStoreError) as excinfo:
        kb.build_index(replacement_chunks())

    assert "构建向量库索引失败" in excinfo.value.message
    assert "模拟集合重命名失败" in excinfo.value.message
    # 旧索引已从 backup 恢复：集合名称、元数据、数量、检索内容全部保持旧值
    assert _collection_names(persist_dir) == ["office_docs"]
    assert kb.get_index_info() == old_info
    assert kb.count() == 3
    results = kb.search("年假政策", top_k=1)
    assert results[0].source == "policy.txt"
    assert results[0].text == YEAR_LEAVE_TEXT

    # 再次构建（此时改名已恢复正常）应成功替换为新索引
    monkeypatch.undo()
    new_info = kb.build_index(replacement_chunks())
    assert new_info.chunk_count == 4
    assert kb.search("新员工手册", top_k=1)[0].source == "new_handbook.txt"


def test_damaged_index_metadata_raises_friendly_error(
    kb: KnowledgeBase,
    persist_dir: Path,
    fake_embeddings: FakeEmbeddings,
) -> None:
    """索引元数据缺失时，状态查询与检索都给出中文友好错误；重置后可重建。"""

    kb.build_index(make_chunks())
    client = chromadb.PersistentClient(
        path=str(persist_dir),
        settings=ChromaSettings(anonymized_telemetry=False),
    )
    collection = client.get_collection("office_docs", embedding_function=None)
    # 只保留 embedding_model，删掉计数、切分参数、built_at 与 hnsw:space
    collection.modify(metadata={"embedding_model": "fake-embed-model"})

    with pytest.raises(VectorStoreError) as excinfo:
        kb.get_index_info()
    assert "索引元数据缺失或已损坏" in excinfo.value.message
    assert "重建索引" in (excinfo.value.hint or "")

    # 状态检查降级为「无可用索引」，避免页面因状态查询而崩溃
    assert kb.has_index() is False
    assert kb.count() == 3  # 实际文本块仍可统计

    with pytest.raises(VectorStoreError):
        kb.search("年假政策")
    assert fake_embeddings.query_calls == []

    # 重建后恢复正常
    kb.reset_index()
    assert kb.has_index() is False
    assert kb.build_index(make_chunks()).chunk_count == 3
    assert kb.search("年假政策")[0].source == "policy.txt"


def test_index_with_non_cosine_distance_is_rejected(
    persist_dir: Path,
    fake_embeddings: FakeEmbeddings,
) -> None:
    """集合距离度量不是余弦距离时拒绝使用，避免把 L2 距离误当成余弦距离换算相似度。"""

    client = chromadb.PersistentClient(
        path=str(persist_dir),
        settings=ChromaSettings(anonymized_telemetry=False),
    )
    collection = client.create_collection(
        name="office_docs",
        metadata={
            "hnsw:space": "l2",
            "embedding_model": "fake-embed-model",
            "chunk_size": 50,
            "chunk_overlap": 10,
            "doc_count": 1,
            "chunk_count": 1,
            "built_at": "2026-01-01T00:00:00+08:00",
        },
        embedding_function=None,
    )
    collection.add(
        ids=["legacy-id"],
        embeddings=[[1.0] * fake_embeddings.dimensions],
        documents=["历史数据"],
        metadatas=[{"source": "legacy.txt", "page": 0, "file_type": ".txt", "chunk_index": 0}],
    )

    store = KnowledgeBase(
        settings=make_settings(),
        persist_dir=persist_dir,
        collection_name="office_docs",
        embeddings=fake_embeddings,
    )

    with pytest.raises(VectorStoreError) as excinfo:
        store.get_index_info()
    assert "距离度量不是余弦距离" in excinfo.value.message
    assert store.has_index() is False
    with pytest.raises(VectorStoreError):
        store.search("历史数据")


def test_index_count_mismatch_is_reported(
    kb: KnowledgeBase,
    persist_dir: Path,
    fake_embeddings: FakeEmbeddings,
) -> None:
    """元数据记录数量与实际存储数量不一致时，按索引损坏处理并提示重建。"""

    kb.build_index(make_chunks())
    client = chromadb.PersistentClient(
        path=str(persist_dir),
        settings=ChromaSettings(anonymized_telemetry=False),
    )
    collection = client.get_collection("office_docs", embedding_function=None)
    stored_ids = collection.get(include=["documents"])["ids"]
    collection.delete(ids=[stored_ids[0]])

    with pytest.raises(VectorStoreError) as excinfo:
        kb.get_index_info()
    assert "索引数据不一致" in excinfo.value.message
    assert "重建索引" in (excinfo.value.hint or "")
    assert kb.has_index() is False
    # 实际数量仍然可以如实读取
    assert kb.count() == 2
    with pytest.raises(VectorStoreError):
        kb.search("年假政策")
    assert fake_embeddings.query_calls == []


def test_corrupt_storage_raises_friendly_vector_store_error(
    tmp_path: Path,
    fake_embeddings: FakeEmbeddings,
) -> None:
    """chroma.sqlite3 损坏时转换为中文 VectorStoreError，状态检查降级为 False。"""

    persist_dir = tmp_path / "chroma"
    persist_dir.mkdir()
    (persist_dir / "chroma.sqlite3").write_bytes(b"this is not a sqlite database" * 20)

    store = KnowledgeBase(
        settings=make_settings(),
        persist_dir=persist_dir,
        collection_name="office_docs",
        embeddings=fake_embeddings,
    )

    with pytest.raises(VectorStoreError) as excinfo:
        store.count()
    assert "向量库初始化失败" in excinfo.value.message
    assert "存储目录" in (excinfo.value.hint or "")
    assert store.has_index() is False
    with pytest.raises(VectorStoreError):
        store.search("年假政策")
    assert fake_embeddings.query_calls == []


# ---------------------------------------------------------------------------
# 持久化与重置
# ---------------------------------------------------------------------------
def test_index_persists_across_knowledge_base_instances(
    persist_dir: Path,
    fake_embeddings: FakeEmbeddings,
) -> None:
    """重建知识库实例后仍能读取已持久化的索引、元数据与稳定 ID。"""

    config = make_settings()
    first = KnowledgeBase(
        settings=config,
        persist_dir=persist_dir,
        collection_name="office_docs",
        embeddings=fake_embeddings,
    )
    info = first.build_index(make_chunks())
    first_results = first.search("报销流程", top_k=2)

    # 全新实例 + 全新 FakeEmbeddings（模拟应用重启后的新进程）
    second = KnowledgeBase(
        settings=config,
        persist_dir=persist_dir,
        collection_name="office_docs",
        embeddings=FakeEmbeddings(),
    )

    assert second.has_index() is True
    assert second.get_index_info() == info
    assert second.count() == 3
    second_results = second.search("报销流程", top_k=2)
    assert second_results[0].source == "finance.md"
    assert [chunk.chunk_id for chunk in second_results] == [chunk.chunk_id for chunk in first_results]
    assert second_results[0].text == EXPENSE_TEXT


def test_reset_index_removes_collections_and_is_idempotent(
    kb: KnowledgeBase,
    persist_dir: Path,
    fake_embeddings: FakeEmbeddings,
) -> None:
    """reset_index 删除正式集合与残留临时集合；重复调用不报错；重置后可重建。"""

    kb.build_index(make_chunks())
    client = chromadb.PersistentClient(
        path=str(persist_dir),
        settings=ChromaSettings(anonymized_telemetry=False),
    )
    client.create_collection("office_docs_staging_deadbeef", embedding_function=None)

    kb.reset_index()

    assert _collection_names(persist_dir) == []
    assert kb.has_index() is False
    assert kb.get_index_info() is None
    assert kb.count() == 0
    assert kb.search("年假政策") == []
    assert fake_embeddings.query_calls == []

    # 幂等：再次重置不报错
    kb.reset_index()
    assert kb.has_index() is False

    # 重置后可以重新构建
    info = kb.build_index(make_chunks())
    assert info.chunk_count == 3
    assert kb.count() == 3
    assert kb.search("年假政策")[0].source == "policy.txt"


def test_reset_index_on_fresh_storage_is_noop(
    kb: KnowledgeBase,
    persist_dir: Path,
) -> None:
    """从未构建过索引时调用 reset_index 也不应报错。"""

    kb.reset_index()

    assert kb.has_index() is False
    assert kb.get_index_info() is None
    assert kb.count() == 0
    assert kb.search("年假政策") == []
    assert _collection_names(persist_dir) == []


# ---------------------------------------------------------------------------
# 模块级工厂
# ---------------------------------------------------------------------------
def test_module_level_factories_build_search_and_reset(
    tmp_path: Path,
    fake_embeddings: FakeEmbeddings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """模块级工厂使用默认持久化目录与集合名，串起构建 → 检索 → 重置全流程。"""

    persist_dir = tmp_path / "chroma"
    config = make_settings(EMBED_MODEL="factory-embed-model", TOP_K=2)
    # 将默认持久化目录指向临时目录，并把 Embedding 替换为 Fake，避免真实网络与真实存储
    monkeypatch.setattr(vector_store, "STORAGE_DIR", persist_dir)
    monkeypatch.setattr(vector_store, "get_embeddings", lambda config=None: fake_embeddings)

    store = vector_store.get_vector_store(config)
    retriever = vector_store.get_retriever(config)
    assert isinstance(store, KnowledgeBase)
    assert isinstance(retriever, KnowledgeBase)
    assert store.settings is config
    assert store.persist_dir == persist_dir
    assert store.collection_name == "office_docs"

    info = vector_store.build_index(make_chunks(), config=config)
    assert info.collection_name == "office_docs"
    assert info.chunk_count == 3
    assert info.doc_count == 3
    assert info.embedding_model == "factory-embed-model"
    assert fake_embeddings.document_batches  # 确实经过注入的 Fake Embeddings

    assert store.has_index() is True
    results = vector_store.get_retriever(config).search("年假政策")
    assert len(results) == 2  # 默认使用 TOP_K=2
    assert results[0].source == "policy.txt"
    assert fake_embeddings.query_calls == ["年假政策"]

    vector_store.reset_index(config=config)
    assert store.has_index() is False
    assert store.count() == 0
    assert store.search("年假政策") == []
    assert _collection_names(persist_dir) == []


def test_get_vector_store_defaults_use_project_storage_dir() -> None:
    """工厂默认参数指向项目 storage/chroma 与 office_docs 集合（构造本身不访问磁盘/网络）。"""

    config = make_settings()
    store = get_vector_store(config)
    retriever = get_retriever(config)

    assert isinstance(store, KnowledgeBase)
    assert isinstance(retriever, KnowledgeBase)
    assert store.settings is config
    assert store.persist_dir == STORAGE_DIR
    assert store.collection_name == "office_docs"
    assert retriever.persist_dir == STORAGE_DIR
    assert retriever.collection_name == "office_docs"
