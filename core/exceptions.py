"""项目统一异常体系。

所有异常的 ``str()`` 都是可以直接展示给用户的中文提示；
技术细节由调用方通过 ``logger.exception`` 记录，避免把密钥、URL 等敏感信息带到页面。
"""

from __future__ import annotations


class AppError(Exception):
    """项目内可预期错误的基类。"""

    def __init__(self, message: str, *, hint: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.hint = hint

    def display(self) -> str:
        """返回适合在界面/工具结果中展示的完整提示。"""

        if self.hint:
            return f"{self.message}\n\n提示：{self.hint}"
        return self.message


class ConfigError(AppError):
    """配置缺失或不合法。"""


class DocumentLoadError(AppError):
    """文档读取或解析失败。"""


class UnsupportedFileTypeError(DocumentLoadError):
    """上传了不支持的文档类型。"""


class VectorStoreError(AppError):
    """向量库初始化、读写、检索失败。"""


class IndexMismatchError(VectorStoreError):
    """当前索引与配置的 Embedding 模型不一致。"""


class RAGError(AppError):
    """RAG 问答链路失败。"""


class AgentError(AppError):
    """Agent 构建或执行失败。"""
