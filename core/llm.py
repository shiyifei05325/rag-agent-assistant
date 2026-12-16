"""统一的大语言模型工厂。

项目中的所有对话（RAG 问答、查询改写、Agent 推理）都通过同一个
OpenAI 兼容的 ``ChatOpenAI`` 实例配置构造，方便统一处理超时、重试与报错。
"""

from __future__ import annotations

import logging
from functools import lru_cache

from langchain_openai import ChatOpenAI

from config import Settings, settings
from core.exceptions import ConfigError

logger = logging.getLogger(__name__)


@lru_cache(maxsize=8)
def get_chat_model(config: Settings = settings) -> ChatOpenAI:
    """构造并缓存 ChatOpenAI 客户端。

    ``use_responses_api=False`` 强制使用 Chat Completions 协议：DeepSeek、
    硅基流动、智谱等 OpenAI 兼容服务普遍实现了该协议，但未必支持 OpenAI
    较新的 Responses API，因此这里显式固定，避免不同厂商行为不一致。
    """

    missing = [
        name
        for name in ("LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL")
        if not getattr(config, name)
    ]
    if missing:
        raise ConfigError(
            "大语言模型配置不完整，缺少：" + "、".join(missing),
            hint="请检查项目根目录下的 .env 文件，填写完整的 LLM_* 配置后重启应用。",
        )

    logger.debug("初始化对话模型：%s @ %s", config.LLM_MODEL, config.LLM_BASE_URL)
    return ChatOpenAI(
        model=config.LLM_MODEL,
        api_key=config.LLM_API_KEY,
        base_url=config.LLM_BASE_URL,
        temperature=config.LLM_TEMPERATURE,
        timeout=config.LLM_TIMEOUT,
        max_retries=config.LLM_MAX_RETRIES,
        use_responses_api=False,
    )
