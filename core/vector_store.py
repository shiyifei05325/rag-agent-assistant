"""向量化与 Chroma 本地持久化向量库模块。

职责：
1. 基于 ``Settings`` 构造 OpenAI 兼容的 Embedding 客户端（``OpenAIEmbeddings``），
   支持在测试中注入自定义 Embedding 实现；
2. 直接使用 ``chromadb.PersistentClient``（关闭匿名遥测）把文本块及其向量写入本地
   Chroma，集合距离度量固定为余弦距离（``hnsw:space=cosine``）；
3. 提供带相似度分数的语义检索、索引信息查询、索引重建与清空能力；
4. 构建索引采用「先全部向量化 → 写入 staging 集合 → 备份旧集合 → 改名替换 → 删除备份」
   的流程，任何一步失败都会清理临时集合并尽量恢复旧索引，不留下半成品；
5. 所有失败都转换为项目统一异常体系中的中文异常（``VectorStoreError`` /
   ``IndexMismatchError`` / ``ConfigError``），不向页面泄漏 Chroma 的英文底层报错。
"""

from __future__ import annotations

import hashlib
import logging
import math
import re
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

from chromadb import PersistentClient
from chromadb.api.models.Collection import Collection
from chromadb.config import Settings as ChromaSettings
from chromadb.errors import NotFoundError
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_openai import OpenAIEmbeddings

from config import STORAGE_DIR, Settings, is_placeholder, settings
from core.exceptions import ConfigError, IndexMismatchError, VectorStoreError
from core.sources import RetrievedChunk

logger = logging.getLogger(__name__)

# 默认集合名称：Chroma 要求名称 3~512 个字符，且以字母/数字开头和结尾
DEFAULT_COLLECTION_NAME = "office_docs"
_COLLECTION_NAME_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{1,510}[A-Za-z0-9]$")

# 集合元数据中必须存在的字段：既用于展示，也用于判断索引是否完整
_INDEX_METADATA_KEYS: tuple[str, ...] = (
    "embedding_model",
    "chunk_size",
    "chunk_overlap",
    "doc_count",
    "chunk_count",
    "built_at",
)

# 写入 Chroma 时的分批大小：避免单次 add 携带过多向量导致内存和 SQLite 事务过大
_WRITE_BATCH_SIZE = 256

# 临时集合命名标记：staging 为待替换的新索引，backup 为被替换下来的旧索引
_STAGING_TAG = "staging"
_BACKUP_TAG = "backup"

# 集合名称总长度上限（Chroma 限制为 512）
_MAX_COLLECTION_NAME_LENGTH = 512


# ---------------------------------------------------------------------------
# 数据模型
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class IndexInfo:
    """索引元信息：用于界面展示、日志记录与 Embedding 模型一致性校验。"""

    chunk_count: int
    doc_count: int
    embedding_model: str
    chunk_size: int
    chunk_overlap: int
    built_at: str
    collection_name: str

    def to_dict(self) -> dict[str, object]:
        """转换为普通字典，便于写入日志、缓存或 Streamlit session_state。"""

        return {
            "chunk_count": self.chunk_count,
            "doc_count": self.doc_count,
            "embedding_model": self.embedding_model,
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
            "built_at": self.built_at,
            "collection_name": self.collection_name,
        }


@dataclass(frozen=True)
class _IndexedChunk:
    """一条已清洗、可写入 Chroma 的文本块记录。"""

    chunk_id: str
    text: str
    metadata: dict[str, str | int]


# ---------------------------------------------------------------------------
# 通用小工具
# ---------------------------------------------------------------------------
def _short_error(exc: BaseException, limit: int = 200) -> str:
    """提取简短的异常描述，避免把超长响应整段带进界面提示。"""

    text = " ".join(str(exc).split())
    if not text:
        return type(exc).__name__
    if len(text) > limit:
        return text[: limit - 1] + "…"
    return text


def _normalise_model_name(value: object) -> str:
    """统一模型名比较口径：去掉首尾空白，``None`` 视为空字符串。"""

    return str(value or "").strip()


def _safe_int(value: object, *, default: int, minimum: int | None = None) -> int:
    """把元数据或配置中的值安全转换为整数；非法值回退到 ``default``。"""

    if isinstance(value, bool):
        # bool 是 int 的子类，但页面/块序号写成 True/False 明显不是本意，按非法值处理
        result = default
    else:
        try:
            result = int(value)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            result = default
    if minimum is not None and result < minimum:
        result = minimum
    return result


def _stable_chunk_id(source: str, page: int, chunk_index: int, text: str) -> str:
    """生成稳定的文本块 ID。

    ID 由 ``source + page + chunk_index + 文本内容`` 的 SHA-256 哈希得到：
    - 同一份文档重复构建索引时得到完全相同的 ID，便于去重与排查；
    - 任意字段（包括文本）变化都会产生新 ID，不会误覆盖其他文本块。
    """

    payload = f"{source}\x1f{page}\x1f{chunk_index}\x1f{text}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _aux_name_prefix(collection_name: str, tag: str) -> str:
    """返回临时集合（staging / backup）的公共前缀。

    Chroma 集合名上限为 512 个字符，而临时集合要在原名后追加
    ``_<tag>_<32 位随机串>``，因此过长的原名需要先截断，确保拼接后的名称依然合法。
    """

    reserved = 1 + len(tag) + 1 + 32
    max_base_length = max(1, _MAX_COLLECTION_NAME_LENGTH - reserved)
    return f"{collection_name[:max_base_length]}_{tag}_"


def _new_aux_name(collection_name: str, tag: str) -> str:
    """生成带随机后缀的临时集合名称，避免与历史残留或并发构建冲突。"""

    return f"{_aux_name_prefix(collection_name, tag)}{uuid.uuid4().hex}"


# ---------------------------------------------------------------------------
# Embedding 客户端工厂
# ---------------------------------------------------------------------------
@lru_cache(maxsize=8)
def get_embeddings(config: Settings = settings) -> OpenAIEmbeddings:
    """构造并缓存 OpenAI 兼容的 Embedding 客户端。

    关键参数说明：
    - ``base_url`` / ``api_key`` / ``model`` 全部来自 ``Settings``，因此兼容 DeepSeek、
      智谱、硅基流动等任意 OpenAI 兼容服务商；
    - ``check_embedding_ctx_length=False``：直接把文本列表发给服务商，不经过本地
      tiktoken 分词与 token 数组请求体，兼容性更好（部分兼容接口不接受 token 数组）；
    - ``chunk_size`` 与 ``EMBED_BATCH_SIZE`` 保持一致，``KnowledgeBase`` 也会按该大小
      在外部再分批，避免单次请求体过大。

    配置缺失或仍为示例占位符时抛出中文 :class:`ConfigError`，不会用无效配置发起请求。
    """

    missing: list[str] = []
    if not _normalise_model_name(config.EMBED_BASE_URL):
        missing.append("EMBED_BASE_URL")
    if is_placeholder(config.EMBED_API_KEY):
        missing.append("EMBED_API_KEY")
    if not _normalise_model_name(config.EMBED_MODEL):
        missing.append("EMBED_MODEL")
    if missing:
        raise ConfigError(
            "向量模型配置不完整，缺少：" + "、".join(missing),
            hint="请检查项目根目录下的 .env 文件，填写完整的 EMBED_* 配置后重启应用。",
        )

    batch_size = _safe_int(config.EMBED_BATCH_SIZE, default=64, minimum=1)
    logger.debug("初始化向量模型：%s @ %s", config.EMBED_MODEL, config.EMBED_BASE_URL)
    return OpenAIEmbeddings(
        model=config.EMBED_MODEL,
        base_url=config.EMBED_BASE_URL,
        api_key=config.EMBED_API_KEY,
        check_embedding_ctx_length=False,
        timeout=config.EMBED_TIMEOUT,
        max_retries=2,
        chunk_size=batch_size,
    )


# ---------------------------------------------------------------------------
# 知识库（Chroma 向量库封装）
# ---------------------------------------------------------------------------
class KnowledgeBase:
    """本地 Chroma 知识库：负责索引构建、语义检索、状态查询与清空。

    使用方式::

        store = KnowledgeBase(settings=settings)
        info = store.build_index(chunks)
        results = store.search("年假有几天？", top_k=4)

    ``embeddings`` 参数用于注入自定义 Embedding 实现（单元测试用）；不传时在第一次
    真正需要向量化时才按配置构造 ``OpenAIEmbeddings``，因此仅查询索引状态、重置索引
    等操作不会触发 Embedding 客户端初始化或网络请求。
    """

    def __init__(
        self,
        settings: Settings = settings,
        persist_dir: str | Path = STORAGE_DIR,
        collection_name: str = DEFAULT_COLLECTION_NAME,
        embeddings: Embeddings | None = None,
    ) -> None:
        """初始化知识库实例。

        参数：
            settings: 应用配置，默认使用全局 ``config.settings``。
            persist_dir: Chroma 持久化目录，默认 ``config.STORAGE_DIR``。
            collection_name: 集合名称，默认 ``office_docs``；需满足 Chroma 命名规则。
            embeddings: 可选的 Embedding 客户端；传入后不再调用 :func:`get_embeddings`。

        异常：
            集合名称不合法时抛出中文 :class:`VectorStoreError`。
        """

        if not isinstance(collection_name, str) or not _COLLECTION_NAME_PATTERN.match(collection_name):
            raise VectorStoreError(
                f"向量库集合名称不合法：{collection_name!r}",
                hint=(
                    "集合名称需要 3~512 个字符，只能包含字母、数字、点、下划线和连字符，"
                    "并且以字母或数字开头和结尾。"
                ),
            )
        self.settings = settings
        self.persist_dir = Path(persist_dir)
        self.collection_name = collection_name
        # 注入的 Embedding 优先；为 None 时延迟到真正需要向量化时再创建
        self._embeddings: Embeddings | None = embeddings
        # Chroma 客户端同样延迟创建：只读索引状态时不产生额外文件句柄
        self._client: PersistentClient | None = None

    # ---------------------------- 基础资源 ----------------------------
    def _embedding_client(self) -> Embeddings:
        """返回 Embedding 客户端；未注入时按当前配置延迟构造（配置缺失抛 ConfigError）。"""

        if self._embeddings is None:
            self._embeddings = get_embeddings(self.settings)
        return self._embeddings

    def _get_client(self) -> PersistentClient:
        """延迟创建 Chroma 持久化客户端（关闭匿名遥测，避免向外部上报使用数据）。"""

        if self._client is not None:
            return self._client
        try:
            self.persist_dir.mkdir(parents=True, exist_ok=True)
            client = PersistentClient(
                path=str(self.persist_dir),
                settings=ChromaSettings(anonymized_telemetry=False),
            )
        except Exception as exc:  # noqa: BLE001 - 目录权限/磁盘损坏等异常类型不统一
            logger.exception("初始化 Chroma 向量库客户端失败：%s", self.persist_dir)
            raise VectorStoreError(
                f"向量库初始化失败，无法打开本地存储目录（{_short_error(exc)}）。",
                hint=(
                    f"请检查存储目录 {self.persist_dir} 是否存在且可读写；"
                    "如果目录中的索引文件已损坏，请删除该目录下的文件后重新构建索引。"
                ),
            ) from exc
        self._client = client
        return client

    def _get_collection(self, *, allow_missing: bool = False) -> Collection | None:
        """读取当前集合。

        ``allow_missing=True`` 时集合不存在返回 ``None``（表示尚未建立索引）；
        否则抛出中文 ``VectorStoreError``。其余底层异常一律转换为友好错误。
        """

        client = self._get_client()
        try:
            # embedding_function=None：检索时始终显式传入查询向量，避免触发 Chroma 默认模型
            return client.get_collection(self.collection_name, embedding_function=None)
        except NotFoundError as exc:
            if allow_missing:
                return None
            raise VectorStoreError(
                f"尚未建立索引（集合 {self.collection_name} 不存在）。",
                hint="请先上传文档并点击「重建索引」。",
            ) from exc
        except Exception as exc:  # noqa: BLE001 - 索引文件损坏时 Chroma 可能抛出多种异常
            logger.exception("读取向量库集合失败：%s", self.collection_name)
            raise VectorStoreError(
                f"读取向量库索引失败（{_short_error(exc)}）。",
                hint=(
                    "索引文件可能已损坏，请点击「重建索引」；如果仍然失败，"
                    "请删除 storage/chroma 下的索引文件后重试。"
                ),
            ) from exc

    # ---------------------------- 进度回调 ----------------------------
    @staticmethod
    def _emit(progress: Callable[[str], None] | None, message: str) -> None:
        """安全调用进度回调；回调自身出错只记日志，不能影响索引构建或检索。"""

        if progress is None:
            return
        try:
            progress(message)
        except Exception:  # noqa: BLE001 - 界面回调（st.write 等）异常不应中断后台流程
            logger.warning("进度回调执行失败，已忽略：%s", message, exc_info=True)

    # ---------------------------- 向量化 ----------------------------
    @staticmethod
    def _normalise_vectors(
        raw_vectors: object,
        *,
        expected: int,
        scene: str,
    ) -> list[list[float]]:
        """校验并规范化 Embedding 返回值。

        校验项：返回数量与输入条数一致、每个向量非空、元素可转为有限浮点数、
        同一批向量维度一致。任何不满足都抛出中文 ``VectorStoreError``，
        避免把非法向量写入 Chroma 或得到难以理解的底层错误。
        """

        try:
            candidates = list(raw_vectors)  # type: ignore[arg-type]
        except TypeError as exc:
            raise VectorStoreError(
                f"{scene}失败：Embedding 服务返回了无法解析的结果。",
                hint="请检查 Embedding 服务是否兼容 OpenAI 接口，并确认 EMBED_* 配置正确。",
            ) from exc
        if len(candidates) != expected:
            raise VectorStoreError(
                f"{scene}失败：期望得到 {expected} 个向量，实际返回 {len(candidates)} 个。",
                hint="请检查 Embedding 服务是否兼容 OpenAI 接口，或降低 EMBED_BATCH_SIZE 后重试。",
            )

        vectors: list[list[float]] = []
        dimensions: int | None = None
        for index, candidate in enumerate(candidates):
            try:
                vector = [float(value) for value in candidate]  # type: ignore[union-attr]
            except (TypeError, ValueError) as exc:
                raise VectorStoreError(
                    f"{scene}失败：第 {index + 1} 个向量的内容不是合法数字。",
                    hint="请检查 Embedding 服务返回格式是否为 OpenAI 兼容的浮点数数组。",
                ) from exc
            if not vector:
                raise VectorStoreError(
                    f"{scene}失败：第 {index + 1} 个向量为空。",
                    hint="请检查 Embedding 服务是否正常返回向量。",
                )
            if any(not math.isfinite(value) for value in vector):
                raise VectorStoreError(
                    f"{scene}失败：第 {index + 1} 个向量包含 NaN 或无穷大。",
                    hint="请检查输入文本是否异常，或更换 Embedding 服务后重试。",
                )
            if dimensions is None:
                dimensions = len(vector)
            elif len(vector) != dimensions:
                raise VectorStoreError(
                    f"{scene}失败：向量维度不一致（期望 {dimensions} 维，实际 {len(vector)} 维）。",
                    hint="请检查 Embedding 服务是否稳定返回同一模型的向量，必要时重建索引。",
                )
            vectors.append(vector)
        return vectors

    def _embed_texts(
        self,
        texts: Sequence[str],
        *,
        progress: Callable[[str], None] | None = None,
    ) -> list[list[float]]:
        """按 ``EMBED_BATCH_SIZE`` 分批完成全部文本的向量化。

        只有所有批次都成功才返回；任一批次失败都抛出中文 ``VectorStoreError``
        （配置缺失时仍由 :func:`get_embeddings` 抛出 ``ConfigError``）。
        """

        client = self._embedding_client()
        batch_size = _safe_int(self.settings.EMBED_BATCH_SIZE, default=64, minimum=1)
        batches = [list(texts[start : start + batch_size]) for start in range(0, len(texts), batch_size)]
        total_batches = len(batches)

        vectors: list[list[float]] = []
        for batch_index, batch in enumerate(batches, start=1):
            self._emit(
                progress,
                f"正在向量化第 {batch_index}/{total_batches} 批文本块（共 {len(texts)} 块）…",
            )
            try:
                raw_vectors = list(client.embed_documents(batch))
                batch_vectors = self._normalise_vectors(
                    raw_vectors,
                    expected=len(batch),
                    scene="文本向量化",
                )
            except VectorStoreError:
                raise
            except Exception as exc:  # noqa: BLE001 - OpenAI 客户端/网络/服务商异常类型不统一
                logger.exception("调用 Embedding 接口失败（第 %s/%s 批）", batch_index, total_batches)
                raise VectorStoreError(
                    f"文本向量化失败（{_short_error(exc)}）。",
                    hint=(
                        "请检查 .env 中 EMBED_BASE_URL、EMBED_API_KEY、EMBED_MODEL 是否正确，"
                        "以及网络是否可用后重试。"
                    ),
                ) from exc
            vectors.extend(batch_vectors)
        return vectors

    def _embed_query(self, query: str) -> list[float]:
        """向量化用户问题；失败抛出中文 ``VectorStoreError``。"""

        client = self._embedding_client()
        try:
            raw_vector = client.embed_query(query)
            return self._normalise_vectors([raw_vector], expected=1, scene="问题向量化")[0]
        except VectorStoreError:
            raise
        except Exception as exc:  # noqa: BLE001 - OpenAI 客户端/网络/服务商异常类型不统一
            logger.exception("问题向量化失败")
            raise VectorStoreError(
                f"问题向量化失败（{_short_error(exc)}）。",
                hint=(
                    "请检查 .env 中 EMBED_BASE_URL、EMBED_API_KEY、EMBED_MODEL 是否正确，"
                    "以及网络是否可用后重试。"
                ),
            ) from exc

    # ---------------------------- 索引元数据 ----------------------------
    def _read_index_info(self, collection: Collection) -> IndexInfo:
        """从集合元数据解析索引信息；字段缺失、类型异常或距离度量不对都视为索引损坏。"""

        metadata = dict(collection.metadata or {})
        missing = [key for key in _INDEX_METADATA_KEYS if key not in metadata]
        distance_space = metadata.get("hnsw:space")
        corrupt_reason = ""
        if missing:
            corrupt_reason = "缺少字段 " + "、".join(missing)
        elif distance_space != "cosine":
            # 相似度分数按「1 - 余弦距离」换算，距离度量不是 cosine 时结果没有意义
            corrupt_reason = f"距离度量不是余弦距离（当前为 {distance_space!r}）"
        if corrupt_reason:
            raise VectorStoreError(
                f"索引元数据缺失或已损坏（{corrupt_reason}），无法确认索引状态。",
                hint="请点击「重建索引」重新生成向量库；如果仍然失败，请删除 storage/chroma 下的索引文件后重试。",
            )

        # 逐项转成整数后再校验取值范围；任何一项不合法都说明索引元数据不可信
        try:
            chunk_count = int(metadata["chunk_count"])
            doc_count = int(metadata["doc_count"])
            chunk_size = int(metadata["chunk_size"])
            chunk_overlap = int(metadata["chunk_overlap"])
        except (TypeError, ValueError) as exc:
            raise VectorStoreError(
                "索引元数据格式异常，无法解析向量库信息。",
                hint="请点击「重建索引」重新生成向量库。",
            ) from exc
        if chunk_count < 0 or doc_count < 0 or chunk_size <= 0 or chunk_overlap < 0:
            raise VectorStoreError(
                "索引元数据取值异常（数量为负或切分参数不合法）。",
                hint="请点击「重建索引」重新生成向量库。",
            )

        return IndexInfo(
            chunk_count=chunk_count,
            doc_count=doc_count,
            embedding_model=_normalise_model_name(metadata["embedding_model"]),
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            built_at=str(metadata["built_at"]),
            collection_name=self.collection_name,
        )

    def get_index_info(self) -> IndexInfo | None:
        """返回当前索引信息；尚未建立索引时返回 ``None``。

        索引元数据缺失、集合内容与元数据不一致、或底层存储异常时抛出中文
        :class:`VectorStoreError`，由调用方决定是提示用户重建索引还是降级展示。
        """

        collection = self._get_collection(allow_missing=True)
        if collection is None:
            return None
        info = self._read_index_info(collection)
        try:
            actual_count = int(collection.count())
        except Exception as exc:  # noqa: BLE001 - 存储损坏时异常类型不统一
            raise VectorStoreError(
                f"读取向量库文本块数量失败（{_short_error(exc)}）。",
                hint="索引文件可能已损坏，请点击「重建索引」；必要时删除 storage/chroma 下的索引文件。",
            ) from exc
        if actual_count != info.chunk_count:
            raise VectorStoreError(
                f"索引数据不一致：元数据记录 {info.chunk_count} 个文本块，实际存储 {actual_count} 个。",
                hint="索引可能在写入过程中被中断或外部修改，请点击「重建索引」重新生成。",
            )
        return info

    def has_index(self) -> bool:
        """判断当前是否存在可用的索引（集合存在、元数据完整且文本块数量大于 0）。

        索引损坏或存储不可读时返回 ``False`` 并记录日志，便于界面降级到「未建立索引」；
        真正检索时仍会抛出具体的中文错误。
        """

        try:
            info = self.get_index_info()
        except VectorStoreError:
            logger.warning("检查索引状态时发现向量库异常，按「无可用索引」处理", exc_info=True)
            return False
        return info is not None and info.chunk_count > 0

    def count(self) -> int:
        """返回向量库中实际存储的文本块数量；尚未建立索引时返回 0。"""

        collection = self._get_collection(allow_missing=True)
        if collection is None:
            return 0
        try:
            return int(collection.count())
        except Exception as exc:  # noqa: BLE001 - 存储损坏时异常类型不统一
            raise VectorStoreError(
                f"统计向量库文本块失败（{_short_error(exc)}）。",
                hint="索引文件可能已损坏，请点击「重建索引」；必要时删除 storage/chroma 下的索引文件。",
            ) from exc

    # ---------------------------- 文本块预处理 ----------------------------
    @staticmethod
    def _sanitise_metadata(raw_metadata: object, position: int) -> dict[str, str | int]:
        """只保留 ``source`` / ``page`` / ``file_type`` / ``chunk_index`` 四个字段。

        - Chroma 的 metadata 只接受 ``str`` / ``int`` / ``float`` / ``bool``，这里统一清洗，
          避免调用方传入 ``None``、列表或嵌套字典导致写入失败；
        - ``source`` 统一取文件名（去掉目录），与来源展示口径保持一致；
        - ``page`` 为非负整数（PDF 为 1-based 真实页码，未分页文件为 0）；
        - ``chunk_index`` 缺失时回退到文本块在输入序列中的位置，保证同一份输入重复构建
          时 ID 仍然稳定。
        """

        metadata = raw_metadata if isinstance(raw_metadata, dict) else {}
        raw_source = metadata.get("source")
        source_name = Path(str(raw_source)).name if raw_source else ""
        source_name = source_name or "未知来源"
        page = _safe_int(metadata.get("page"), default=0, minimum=0)
        chunk_index = _safe_int(metadata.get("chunk_index"), default=position, minimum=0)

        raw_file_type = metadata.get("file_type")
        if raw_file_type is not None and str(raw_file_type).strip():
            file_type = str(raw_file_type).strip().lower()
        else:
            # 没有 file_type 时按文件名后缀推断，便于来源展示区分文档类型
            file_type = Path(source_name).suffix.lower() or "未知类型"

        return {
            "source": source_name,
            "page": page,
            "file_type": file_type,
            "chunk_index": chunk_index,
        }

    def _prepare_index_records(self, chunks: Sequence[Document]) -> list[_IndexedChunk]:
        """把输入文本块整理为可入库记录：跳过空白块、清洗元数据、生成稳定 ID 并去重。"""

        records: list[_IndexedChunk] = []
        seen_ids: set[str] = set()
        duplicate_count = 0
        blank_count = 0
        for position, chunk in enumerate(chunks):
            text = str(getattr(chunk, "page_content", "") or "")
            if not text.strip():
                blank_count += 1
                continue
            metadata = self._sanitise_metadata(getattr(chunk, "metadata", None), position)
            chunk_id = _stable_chunk_id(
                str(metadata["source"]),
                int(metadata["page"]),
                int(metadata["chunk_index"]),
                text,
            )
            if chunk_id in seen_ids:
                # 完全相同的文本块只保留第一条，避免 Chroma 因重复 ID 报错
                duplicate_count += 1
                continue
            seen_ids.add(chunk_id)
            records.append(_IndexedChunk(chunk_id=chunk_id, text=text, metadata=metadata))

        if blank_count:
            logger.info("已跳过 %s 个空白文本块", blank_count)
        if duplicate_count:
            logger.info("检测到 %s 个重复文本块，已按稳定 ID 去重", duplicate_count)
        return records

    # ---------------------------- 索引构建 ----------------------------
    def build_index(
        self,
        chunks: Sequence[Document],
        *,
        progress: Callable[[str], None] | None = None,
    ) -> IndexInfo:
        """向量化文本块并重建知识库索引，成功后替换旧索引。

        执行顺序（也是失败时的安全边界）：
        1. 校验切分参数、清洗文本块、按稳定 ID 去重；没有有效文本块时直接报错，不动旧索引；
        2. 按 ``EMBED_BATCH_SIZE`` 分批完成**全部**向量化——此阶段尚未触碰 Chroma，
           网络/API 失败时旧索引完好无损；
        3. 在临时 staging 集合中写入向量与元数据，全部写完才进入替换阶段；
        4. 把旧集合改名为 backup，把 staging 改名为正式集合，最后删除 backup；
        5. 任何一步失败都会清理 staging，并在需要时把 backup 改回正式名称，避免半成品索引；
           若旧索引恢复也失败，会在日志中保留 backup 集合名，供人工恢复。

        参数：
            chunks: 文档切分后的文本块序列（``Document`` 或任何带 ``page_content`` /
                ``metadata`` 属性的对象）。
            progress: 可选的进度回调，接收中文阶段描述，供 CLI 或 Streamlit 展示。

        返回：
            :class:`IndexInfo`，包含文本块数、文件数、Embedding 模型、切分参数与构建时间。

        异常：
            - 没有可索引文本、切分参数非法、Embedding 调用失败、Chroma 写入/替换失败等
              均抛出中文 :class:`VectorStoreError`；
            - Embedding 配置缺失时由 :func:`get_embeddings` 抛出中文 :class:`ConfigError`。
        """

        # 1) 校验切分配置（索引元数据会写入这两个值，非法配置会误导后续排查）
        chunk_size = _safe_int(self.settings.CHUNK_SIZE, default=0)
        chunk_overlap = _safe_int(self.settings.CHUNK_OVERLAP, default=0)
        if chunk_size <= 0 or chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise VectorStoreError(
                f"切分参数不合法：CHUNK_SIZE={self.settings.CHUNK_SIZE!r}，"
                f"CHUNK_OVERLAP={self.settings.CHUNK_OVERLAP!r}。",
                hint="请检查 .env 中的 CHUNK_SIZE 与 CHUNK_OVERLAP 配置，确保块大小大于 0 且重叠长度小于块大小。",
            )

        records = self._prepare_index_records(chunks)
        if not records:
            raise VectorStoreError(
                "没有可索引的文本内容，无法构建索引。",
                hint="请先上传 PDF、DOCX、TXT 或 Markdown 文档，并确认文档中包含可提取的文字。",
            )

        # 2) 先完成全部向量化：此阶段失败不会触碰旧索引
        texts = [record.text for record in records]
        vectors = self._embed_texts(texts, progress=progress)

        # 3) 准备元数据并写入 staging 集合
        client = self._get_client()
        self._cleanup_stale_aux_collections(client)

        doc_count = len({str(record.metadata["source"]) for record in records})
        chunk_count = len(records)
        built_at = datetime.now().astimezone().isoformat(timespec="seconds")
        collection_metadata: dict[str, str | int] = {
            "embedding_model": _normalise_model_name(self.settings.EMBED_MODEL),
            "chunk_size": chunk_size,
            "chunk_overlap": chunk_overlap,
            "doc_count": doc_count,
            "chunk_count": chunk_count,
            "built_at": built_at,
            "hnsw:space": "cosine",
        }

        staging_name = _new_aux_name(self.collection_name, _STAGING_TAG)
        backup_name: str | None = None
        old_renamed = False
        try:
            self._emit(progress, "正在写入向量库…")
            # embedding_function=None：向量由本模块计算并显式传入，避免 Chroma 触发默认模型
            staging = client.create_collection(
                name=staging_name,
                metadata=collection_metadata,
                embedding_function=None,
            )
            self._write_records(staging, records, vectors, progress=progress)

            self._emit(progress, "正在替换旧索引…")
            try:
                old_collection: Collection | None = client.get_collection(
                    self.collection_name,
                    embedding_function=None,
                )
            except NotFoundError:
                old_collection = None
            if old_collection is not None:
                backup_name = _new_aux_name(self.collection_name, _BACKUP_TAG)
                old_collection.modify(name=backup_name)
                old_renamed = True

            # 新集合改名占用正式名称；至此检索已经指向新索引
            staging.modify(name=self.collection_name)
            if backup_name is not None:
                try:
                    client.delete_collection(backup_name)
                    backup_name = None
                except Exception:  # noqa: BLE001 - 新索引已就位，清理备份失败不应让构建失败
                    logger.warning("旧索引备份集合删除失败，已忽略：%s", backup_name, exc_info=True)
        except Exception as exc:  # noqa: BLE001 - Chroma 写入/改名失败类型不统一，统一回滚并转换
            self._rollback_swap(
                client,
                staging_name=staging_name,
                backup_name=backup_name if old_renamed else None,
            )
            if isinstance(exc, VectorStoreError):
                raise
            logger.exception("构建向量库索引失败")
            raise VectorStoreError(
                f"构建向量库索引失败（{_short_error(exc)}）。",
                hint="旧索引已尽量保留；请检查磁盘空间与 storage/chroma 目录权限后重试。",
            ) from exc

        self._emit(
            progress,
            f"索引构建完成：共 {chunk_count} 个文本块，来自 {doc_count} 个文件。",
        )
        return IndexInfo(
            chunk_count=chunk_count,
            doc_count=doc_count,
            embedding_model=_normalise_model_name(self.settings.EMBED_MODEL),
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            built_at=built_at,
            collection_name=self.collection_name,
        )

    def _write_records(
        self,
        collection: Collection,
        records: Sequence[_IndexedChunk],
        vectors: Sequence[Sequence[float]],
        *,
        progress: Callable[[str], None] | None = None,
    ) -> None:
        """把文本块、向量与元数据分批写入指定集合。"""

        total = len(records)
        for start in range(0, total, _WRITE_BATCH_SIZE):
            end = min(start + _WRITE_BATCH_SIZE, total)
            batch = records[start:end]
            collection.add(
                ids=[record.chunk_id for record in batch],
                embeddings=[list(vector) for vector in vectors[start:end]],
                documents=[record.text for record in batch],
                metadatas=[dict(record.metadata) for record in batch],
            )
            self._emit(progress, f"正在写入向量库：{end}/{total} 块…")

    def _rollback_swap(
        self,
        client: PersistentClient,
        *,
        staging_name: str,
        backup_name: str | None,
    ) -> None:
        """回滚一次未完成的集合替换，尽量让旧索引保持可用。

        处理逻辑：
        1. 删除临时 staging 集合（若它已经成功改名为正式集合，删除会得到 NotFound，忽略即可）；
        2. 若旧集合已被改名为 backup：正式集合不存在时把 backup 改回正式名称；
           正式集合已存在时说明新集合已就位，直接删除 backup。

        回滚过程中的任何异常只记录日志，不覆盖最初导致构建失败的异常。
        """

        # 1) 清理 staging
        try:
            client.delete_collection(staging_name)
        except NotFoundError:
            pass
        except Exception:  # noqa: BLE001 - 回滚失败只记录，不覆盖原始异常
            logger.warning("回滚时清理临时集合失败：%s", staging_name, exc_info=True)

        if backup_name is None:
            return

        # 2) 判断正式集合当前状态，决定恢复 backup 还是删除 backup
        target_exists = False
        try:
            client.get_collection(self.collection_name, embedding_function=None)
            target_exists = True
        except NotFoundError:
            target_exists = False
        except Exception:  # noqa: BLE001 - 无法确认状态时保守处理，保留 backup 供人工恢复
            logger.error(
                "回滚时无法确认正式集合状态，旧索引备份保留为：%s",
                backup_name,
                exc_info=True,
            )
            return

        if target_exists:
            # staging 已经改名为正式集合（或回滚前正式集合仍然存在），新索引可用，删除旧备份
            try:
                client.delete_collection(backup_name)
            except Exception:  # noqa: BLE001 - 备份清理失败只记录
                logger.warning("回滚时删除备份集合失败：%s", backup_name, exc_info=True)
            return

        # 正式集合缺失：把旧索引从 backup 改回正式名称
        try:
            backup = client.get_collection(backup_name, embedding_function=None)
            backup.modify(name=self.collection_name)
            logger.info("索引替换失败，已把旧索引从备份集合恢复为：%s", self.collection_name)
        except Exception:  # noqa: BLE001 - 恢复失败必须保留明确日志，便于人工处理
            logger.error(
                "旧索引恢复失败，备份集合仍保留为：%s，请重建索引或手动恢复该集合。",
                backup_name,
                exc_info=True,
            )

    def _aux_collection_names(self, client: PersistentClient) -> list[str]:
        """列出属于当前集合的临时集合（staging / backup），用于清理残留。"""

        prefixes = (
            _aux_name_prefix(self.collection_name, _STAGING_TAG),
            _aux_name_prefix(self.collection_name, _BACKUP_TAG),
        )
        try:
            collections = client.list_collections()
        except Exception as exc:  # noqa: BLE001 - 列举失败转换为友好错误
            raise VectorStoreError(
                f"读取向量库集合列表失败（{_short_error(exc)}）。",
                hint="请检查 storage/chroma 目录是否损坏；必要时删除该目录后重新构建索引。",
            ) from exc

        names: list[str] = []
        for collection in collections:
            # 兼容不同 Chroma 版本：新版本返回 Collection 对象，旧版本可能返回名称字符串
            if isinstance(collection, str):
                name = collection
            else:
                name = getattr(collection, "name", "")
            if (
                isinstance(name, str)
                and name != self.collection_name
                and name.startswith(prefixes)
            ):
                names.append(name)
        return names

    def _cleanup_stale_aux_collections(self, client: PersistentClient) -> None:
        """清理历史构建/替换失败遗留的 staging / backup 临时集合；失败只告警不阻断构建。"""

        try:
            stale_names = self._aux_collection_names(client)
        except VectorStoreError:
            logger.warning("列举临时集合失败，跳过残留清理", exc_info=True)
            return
        for name in stale_names:
            try:
                client.delete_collection(name)
                logger.info("已清理残留临时集合：%s", name)
            except Exception:  # noqa: BLE001 - 残留清理失败不影响新索引构建
                logger.warning("清理残留临时集合失败：%s", name, exc_info=True)

    # ---------------------------- 语义检索 ----------------------------
    def search(self, query: str, top_k: int | None = None) -> list[RetrievedChunk]:
        """按语义相似度检索知识库，返回按相似度从高到低排列的文本块。

        - 问题为空/纯空白：直接返回 ``[]``，不调用 Embedding 接口；
        - 尚未建立索引（或索引为空）：返回 ``[]``；
        - 索引记录的 ``embedding_model`` 与当前 ``settings.EMBED_MODEL`` 不一致：
          抛出 :class:`IndexMismatchError`，提示重建索引；
        - 相似度换算：余弦距离 ``distance`` → ``score = clamp(1 - distance, 0, 1)``；
        - Embedding 接口失败或向量库查询失败：抛出中文 :class:`VectorStoreError`。

        参数：
            query: 用户问题（原始文本，无需手动拼接提示词）。
            top_k: 期望返回的文本块数量；``None`` 时使用 ``settings.TOP_K``。
                超过索引实际数量时按实际数量返回；小于等于 0 时返回 ``[]``。

        返回：
            :class:`core.sources.RetrievedChunk` 列表，包含 ``source`` / ``page`` /
            ``text`` / ``score`` / ``chunk_id``。
        """

        question = str(query or "").strip()
        if not question:
            return []

        # 先读取索引信息：无索引 / 空索引直接返回，避免无意义的 Embedding 调用
        info = self.get_index_info()
        if info is None or info.chunk_count <= 0:
            return []

        current_model = _normalise_model_name(self.settings.EMBED_MODEL)
        if info.embedding_model != current_model:
            raise IndexMismatchError(
                f"当前索引使用的向量模型是「{info.embedding_model or '未配置'}」，"
                f"与当前配置的 EMBED_MODEL「{current_model or '未配置'}」不一致。",
                hint="更换 Embedding 模型后旧向量无法继续使用，请点击「重建索引」后再提问。",
            )

        # 解析 top_k：非法输入回退到配置值，避免把字符串等异常值带进 Chroma 查询
        if top_k is None:
            requested = _safe_int(self.settings.TOP_K, default=1, minimum=1)
        else:
            try:
                requested = int(top_k)
            except (TypeError, ValueError):
                requested = _safe_int(self.settings.TOP_K, default=1, minimum=1)
        if requested <= 0:
            return []

        collection = self._get_collection(allow_missing=True)
        if collection is None:
            return []
        try:
            actual_count = int(collection.count())
        except Exception as exc:  # noqa: BLE001 - 存储损坏时异常类型不统一
            raise VectorStoreError(
                f"读取向量库文本块数量失败（{_short_error(exc)}）。",
                hint="索引文件可能已损坏，请点击「重建索引」；必要时删除 storage/chroma 下的索引文件。",
            ) from exc
        if actual_count <= 0:
            return []

        n_results = min(requested, actual_count)
        query_vector = self._embed_query(question)
        try:
            raw_result = collection.query(
                query_embeddings=[query_vector],
                n_results=n_results,
                include=["documents", "metadatas", "distances"],
            )
        except Exception as exc:  # noqa: BLE001 - Chroma 查询异常类型不统一
            logger.exception("向量库检索失败")
            raise VectorStoreError(
                f"向量库检索失败（{_short_error(exc)}）。",
                hint="请尝试点击「重建索引」；如果仍然失败，请检查 storage/chroma 目录后重试。",
            ) from exc

        return self._parse_query_result(raw_result)

    @staticmethod
    def _parse_query_result(result: Any) -> list[RetrievedChunk]:
        """把 Chroma 查询结果转换为 ``RetrievedChunk``，并完成余弦距离 → 相似度换算。"""

        if not isinstance(result, dict):
            return []

        def _first_row(key: str) -> list[Any]:
            """Chroma 查询结果按「查询批次」分组，单条查询取第 0 组。"""

            rows = result.get(key) or []
            if not rows:
                return []
            first = rows[0]
            return list(first) if first else []

        ids = _first_row("ids")
        documents = _first_row("documents")
        metadatas = _first_row("metadatas")
        distances = _first_row("distances")

        chunks: list[RetrievedChunk] = []
        for position, raw_id in enumerate(ids):
            text = ""
            if position < len(documents) and documents[position] is not None:
                text = str(documents[position])
            raw_metadata = metadatas[position] if position < len(metadatas) else {}
            metadata = raw_metadata if isinstance(raw_metadata, dict) else {}

            raw_distance = distances[position] if position < len(distances) else 1.0
            try:
                distance = float(raw_distance)
            except (TypeError, ValueError):
                distance = 1.0
            if not math.isfinite(distance):
                distance = 1.0
            # 余弦距离越小越相似：0 → 相似度 1；1 → 相似度 0；超出范围时截断到 [0, 1]
            score = max(0.0, min(1.0, 1.0 - distance))

            chunks.append(
                RetrievedChunk(
                    source=str(metadata.get("source") or "未知来源"),
                    page=_safe_int(metadata.get("page"), default=0, minimum=0),
                    text=text,
                    score=score,
                    chunk_id=str(raw_id or ""),
                )
            )

        # Chroma 已按距离升序返回；这里再显式按相似度降序稳定排序，保证对外契约
        chunks.sort(key=lambda chunk: chunk.score, reverse=True)
        return chunks

    # ---------------------------- 重置索引 ----------------------------
    def reset_index(self) -> None:
        """删除当前索引集合，并清理遗留的 staging / backup 临时集合。

        重置后 ``has_index()`` 为 ``False``、``count()`` 为 0、``get_index_info()`` 为
        ``None``、``search()`` 返回 ``[]``；重复调用不会报错。底层存储不可读时抛出中文
        :class:`VectorStoreError`（此时可删除 storage/chroma 目录后重建）。
        """

        client = self._get_client()
        try:
            names = [self.collection_name, *self._aux_collection_names(client)]
            for name in names:
                try:
                    client.delete_collection(name)
                    logger.info("已删除向量库集合：%s", name)
                except NotFoundError:
                    # 集合本来就不存在（例如从未建过索引，或临时集合已被清理），视为成功
                    continue
        except VectorStoreError:
            raise
        except Exception as exc:  # noqa: BLE001 - 删除失败统一转换为中文错误
            logger.exception("清空向量库索引失败")
            raise VectorStoreError(
                f"清空向量库索引失败（{_short_error(exc)}）。",
                hint="请检查 storage/chroma 目录是否被其他程序占用；也可以直接删除该目录下的索引文件后重试。",
            ) from exc


# ---------------------------------------------------------------------------
# 模块级工厂与快捷函数
# ---------------------------------------------------------------------------
def get_vector_store(config: Settings = settings) -> KnowledgeBase:
    """按当前配置创建知识库实例（默认使用 ``STORAGE_DIR`` 与 ``office_docs`` 集合）。

    每次调用返回新的轻量 ``KnowledgeBase`` 对象：Chroma 客户端与 Embedding 客户端都在
    真正需要时才创建，因此频繁调用不会产生额外的网络请求；同一个持久化目录下多个实例
    共享同一份 Chroma 数据，重建索引后其他实例可以立即读到新索引。
    """

    return KnowledgeBase(
        settings=config,
        persist_dir=STORAGE_DIR,
        collection_name=DEFAULT_COLLECTION_NAME,
    )


def get_retriever(config: Settings = settings) -> KnowledgeBase:
    """返回知识库检索器；``search(query)`` 默认按配置中的 ``TOP_K`` 返回结果。"""

    return get_vector_store(config)


def build_index(
    chunks: Sequence[Document],
    config: Settings = settings,
    progress: Callable[[str], None] | None = None,
) -> IndexInfo:
    """模块级快捷入口：使用默认知识库构建索引并返回 :class:`IndexInfo`。"""

    return get_vector_store(config).build_index(chunks, progress=progress)


def reset_index(config: Settings = settings) -> None:
    """模块级快捷入口：清空默认知识库的索引。"""

    get_vector_store(config).reset_index()


__all__ = [
    "DEFAULT_COLLECTION_NAME",
    "IndexInfo",
    "KnowledgeBase",
    "build_index",
    "get_embeddings",
    "get_retriever",
    "get_vector_store",
    "reset_index",
]
