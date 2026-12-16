"""pytest 公共配置：保证项目根目录可导入。"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def pytest_configure(config: object) -> None:
    """注册自定义标记，避免 pytest 告警。"""

    config.addinivalue_line("markers", "integration: 需要启动本地 Mock 服务的端到端测试")
