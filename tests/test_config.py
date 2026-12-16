"""配置加载、脱敏与占位符检测测试。"""

from __future__ import annotations

import pytest

from config import Settings, is_placeholder, mask_secret


def _valid_env() -> dict[str, str]:
    """返回一份合法的最小配置环境。"""

    return {
        "LLM_BASE_URL": "https://api.deepseek.com/v1",
        "LLM_API_KEY": "sk-real-llm-key-123456",
        "LLM_MODEL": "deepseek-chat",
        "EMBED_BASE_URL": "https://api.siliconflow.cn/v1",
        "EMBED_API_KEY": "sk-real-embed-key-654321",
        "EMBED_MODEL": "BAAI/bge-m3",
    }


def test_valid_env_is_ready() -> None:
    """六项配置齐全时 check() 为空且 is_ready 为 True。"""

    config = Settings.from_env(_valid_env())
    assert config.check() == []
    assert config.is_ready is True
    assert config.CHUNK_SIZE == 500
    assert config.CHUNK_OVERLAP == 80
    assert config.TOP_K == 4


def test_missing_and_placeholder_fields_are_reported() -> None:
    """缺失字段与示例占位符都会被判定为未配置。"""

    env = _valid_env()
    env["LLM_API_KEY"] = "sk-请替换为你的DeepSeek-API-Key"
    env["EMBED_MODEL"] = ""
    config = Settings.from_env(env)
    assert config.check() == ["LLM_API_KEY", "EMBED_MODEL"]
    assert config.is_ready is False


def test_placeholder_detection() -> None:
    """占位符检测覆盖常见模板写法，且不误伤正常 URL。"""

    assert is_placeholder("") is True
    assert is_placeholder("sk-请替换为你的Key") is True
    assert is_placeholder("sk-your-api-key") is True
    assert is_placeholder("https://api.deepseek.com/v1") is False
    assert is_placeholder("sk-abcdef1234567890") is False


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("", "未配置"),
        ("sk-请替换为你的Key", "未配置"),
        ("short", "已配置"),
        ("sk-abcdef1234567890", "sk-••••••7890"),
    ],
)
def test_mask_secret(raw: str, expected: str) -> None:
    """密钥脱敏结果不包含完整密钥。"""

    masked = mask_secret(raw)
    assert masked == expected
    if len(raw) > 8 and "请替换" not in raw:
        assert raw not in masked


def test_invalid_numbers_fall_back_to_defaults() -> None:
    """非法数值不抛异常，而是安全回退默认值。"""

    env = _valid_env()
    env.update(
        {
            "CHUNK_SIZE": "abc",
            "CHUNK_OVERLAP": "9999",
            "TOP_K": "100",
            "LLM_TEMPERATURE": "9.9",
            "MAX_HISTORY_TURNS": "-1",
            "WEB_SEARCH_MAX_RESULTS": "0",
        }
    )
    config = Settings.from_env(env)
    assert config.CHUNK_SIZE == 500
    assert config.CHUNK_OVERLAP == 80
    assert config.TOP_K == 4
    assert config.LLM_TEMPERATURE == 0.2
    assert config.MAX_HISTORY_TURNS == 6
    assert config.WEB_SEARCH_MAX_RESULTS == 5


def test_overlap_must_be_smaller_than_chunk_size() -> None:
    """overlap 大于等于 chunk_size 时回退默认 overlap，避免切分器报错。"""

    env = _valid_env()
    env["CHUNK_SIZE"] = "200"
    env["CHUNK_OVERLAP"] = "500"
    config = Settings.from_env(env)
    assert config.CHUNK_SIZE == 200
    assert config.CHUNK_OVERLAP == 80


def test_settings_does_not_repr_api_keys() -> None:
    """repr 中不应出现 API Key 明文。"""

    config = Settings.from_env(_valid_env())
    text = repr(config)
    assert "sk-real-llm-key-123456" not in text
    assert "sk-real-embed-key-654321" not in text
