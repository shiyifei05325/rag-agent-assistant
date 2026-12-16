"""项目配置加载模块。

所有可变配置均来自项目根目录下的 ``.env`` 文件（或进程环境变量）。
这样可以在不修改代码的前提下切换 DeepSeek、智谱、硅基流动等
OpenAI 兼容服务商。
"""

from __future__ import annotations

import logging
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 路径常量：统一以项目根目录为基准，避免受启动时工作目录影响
# ---------------------------------------------------------------------------
BASE_DIR: Path = Path(__file__).resolve().parent
DATA_DIR: Path = BASE_DIR / "data" / "docs"
STORAGE_DIR: Path = BASE_DIR / "storage" / "chroma"
ENV_FILE: Path = BASE_DIR / ".env"


def ensure_directories() -> None:
    """确保文档目录与向量库持久化目录存在。"""

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    STORAGE_DIR.mkdir(parents=True, exist_ok=True)


ensure_directories()

# override=False：已经通过终端/容器注入的环境变量优先级更高，方便测试与部署
load_dotenv(ENV_FILE, override=False)

# 这些占位值会被视为“尚未配置”，防止用户复制 .env.example 后直接启动
_PLACEHOLDER_MARKERS = (
    "请替换",
    "请填写",
    "your-",
    "your_",
    "replace-me",
    "placeholder",
    "sk-xxx",
    "<",
    ">",
)

# 必填的六项模型配置：base_url、api_key、model 各一组
_REQUIRED_FIELDS = (
    "LLM_BASE_URL",
    "LLM_API_KEY",
    "LLM_MODEL",
    "EMBED_BASE_URL",
    "EMBED_API_KEY",
    "EMBED_MODEL",
)


def _clean(value: object) -> str:
    """去除首尾空白，并把 None 统一成空字符串。"""

    if value is None:
        return ""
    return str(value).strip()


def is_placeholder(value: object) -> bool:
    """判断配置值是否为空或仍是示例占位符。"""

    text = _clean(value)
    if not text:
        return True
    lowered = text.lower()
    return any(marker in lowered for marker in _PLACEHOLDER_MARKERS)


def mask_secret(value: str) -> str:
    """对 API Key 做脱敏展示，绝不把完整密钥输出到页面或日志。"""

    text = _clean(value)
    if not text:
        return "未配置"
    if is_placeholder(text):
        return "未配置"
    if len(text) <= 8:
        return "已配置"
    return f"{text[:3]}••••••{text[-4:]}"


def _env_int(
    env: Mapping[str, str],
    name: str,
    default: int,
    *,
    minimum: int,
    maximum: int,
) -> int:
    """读取整数配置；非法值回退到默认值并记录告警，而不是让应用崩溃。"""

    raw = _clean(env.get(name))
    if not raw:
        return default
    try:
        value = int(raw)
    except (TypeError, ValueError):
        logger.warning("配置项 %s=%r 不是合法整数，已回退为 %s", name, raw, default)
        return default
    if value < minimum or value > maximum:
        logger.warning(
            "配置项 %s=%s 超出允许范围 [%s, %s]，已回退为 %s",
            name,
            value,
            minimum,
            maximum,
            default,
        )
        return default
    return value


def _env_float(
    env: Mapping[str, str],
    name: str,
    default: float,
    *,
    minimum: float,
    maximum: float,
) -> float:
    """读取浮点配置；非法值回退到默认值。"""

    raw = _clean(env.get(name))
    if not raw:
        return default
    try:
        value = float(raw)
    except (TypeError, ValueError):
        logger.warning("配置项 %s=%r 不是合法数字，已回退为 %s", name, raw, default)
        return default
    if value < minimum or value > maximum:
        logger.warning(
            "配置项 %s=%s 超出允许范围 [%s, %s]，已回退为 %s",
            name,
            value,
            minimum,
            maximum,
            default,
        )
        return default
    return value


@dataclass(frozen=True)
class Settings:
    """应用配置。

    字段名与 ``.env`` 中的变量名一一对应，便于排查问题。
    API Key 使用 ``repr=False``，避免异常堆栈或调试日志意外泄露密钥。
    """

    # 大语言模型（OpenAI 兼容接口）
    LLM_BASE_URL: str = ""
    LLM_API_KEY: str = field(default="", repr=False)
    LLM_MODEL: str = ""
    LLM_TEMPERATURE: float = 0.2
    LLM_TIMEOUT: float = 60.0
    LLM_MAX_RETRIES: int = 2

    # 向量模型（OpenAI 兼容接口，可与 LLM 使用不同服务商）
    EMBED_BASE_URL: str = ""
    EMBED_API_KEY: str = field(default="", repr=False)
    EMBED_MODEL: str = ""
    EMBED_BATCH_SIZE: int = 64
    EMBED_TIMEOUT: float = 60.0

    # 文本切分与检索
    CHUNK_SIZE: int = 500
    CHUNK_OVERLAP: int = 80
    TOP_K: int = 4

    # 联网搜索
    WEB_SEARCH_MAX_RESULTS: int = 5
    WEB_SEARCH_TIMEOUT: int = 8

    # 智能体与多轮记忆
    AGENT_RECURSION_LIMIT: int = 25
    MAX_HISTORY_TURNS: int = 6

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> Settings:
        """从环境变量构造配置。

        参数 ``env`` 主要供单元测试注入隔离的环境，生产代码默认读取 ``os.environ``。
        数值项均带范围校验，异常时回退默认值，确保配置错误不会直接拖垮页面。
        """

        source: Mapping[str, str] = os.environ if env is None else env

        chunk_size = _env_int(source, "CHUNK_SIZE", 500, minimum=100, maximum=4000)
        chunk_overlap = _env_int(
            source,
            "CHUNK_OVERLAP",
            80,
            minimum=0,
            maximum=max(0, chunk_size - 1),
        )

        return cls(
            LLM_BASE_URL=_clean(source.get("LLM_BASE_URL")),
            LLM_API_KEY=_clean(source.get("LLM_API_KEY")),
            LLM_MODEL=_clean(source.get("LLM_MODEL")),
            LLM_TEMPERATURE=_env_float(
                source, "LLM_TEMPERATURE", 0.2, minimum=0.0, maximum=2.0
            ),
            LLM_TIMEOUT=_env_float(
                source, "LLM_TIMEOUT", 60.0, minimum=5.0, maximum=600.0
            ),
            LLM_MAX_RETRIES=_env_int(
                source, "LLM_MAX_RETRIES", 2, minimum=0, maximum=10
            ),
            EMBED_BASE_URL=_clean(source.get("EMBED_BASE_URL")),
            EMBED_API_KEY=_clean(source.get("EMBED_API_KEY")),
            EMBED_MODEL=_clean(source.get("EMBED_MODEL")),
            EMBED_BATCH_SIZE=_env_int(
                source, "EMBED_BATCH_SIZE", 64, minimum=1, maximum=512
            ),
            EMBED_TIMEOUT=_env_float(
                source, "EMBED_TIMEOUT", 60.0, minimum=5.0, maximum=600.0
            ),
            CHUNK_SIZE=chunk_size,
            CHUNK_OVERLAP=chunk_overlap,
            TOP_K=_env_int(source, "TOP_K", 4, minimum=1, maximum=20),
            WEB_SEARCH_MAX_RESULTS=_env_int(
                source, "WEB_SEARCH_MAX_RESULTS", 5, minimum=1, maximum=10
            ),
            WEB_SEARCH_TIMEOUT=_env_int(
                source, "WEB_SEARCH_TIMEOUT", 8, minimum=2, maximum=60
            ),
            AGENT_RECURSION_LIMIT=_env_int(
                source, "AGENT_RECURSION_LIMIT", 25, minimum=5, maximum=100
            ),
            MAX_HISTORY_TURNS=_env_int(
                source, "MAX_HISTORY_TURNS", 6, minimum=0, maximum=30
            ),
        )

    def check(self) -> list[str]:
        """返回缺失或仍为占位符的关键配置项名称列表。"""

        missing: list[str] = []
        for name in _REQUIRED_FIELDS:
            value = getattr(self, name)
            if name.endswith("_API_KEY"):
                missing_flag = is_placeholder(value)
            else:
                missing_flag = not _clean(value)
            if missing_flag:
                missing.append(name)
        return missing

    @property
    def is_ready(self) -> bool:
        """六项模型配置齐全时返回 True。"""

        return not self.check()


# 全局单例：应用内各模块共享同一份配置
settings: Settings = Settings.from_env()


if __name__ == "__main__":
    # 直接运行本文件可快速检查配置是否齐全（不会打印任何密钥）
    missing_items = settings.check()
    if missing_items:
        print("配置不完整，缺少：" + ", ".join(missing_items))
        print(f"请复制 {ENV_FILE.with_name('.env.example')} 为 .env 并填写后重试。")
    else:
        print("配置检查通过。")
        print(f"LLM: {settings.LLM_MODEL} @ {settings.LLM_BASE_URL}")
        print(f"Embedding: {settings.EMBED_MODEL} @ {settings.EMBED_BASE_URL}")
        print(f"API Key: LLM={mask_secret(settings.LLM_API_KEY)}, "
              f"EMBED={mask_secret(settings.EMBED_API_KEY)}")
