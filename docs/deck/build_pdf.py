"""把 deck.html 渲染为 16:9 的 PDF 项目讲解。

用法（在任意目录执行均可）：
    python docs/deck/build_pdf.py
    python docs/deck/build_pdf.py --output "docs/智办公项目讲解.pdf"

依赖：
    pip install playwright
    优先使用本机 Edge（channel="msedge"）；不可用时回退到 Playwright 自带的 Chromium。
    本项目运行/测试并不依赖本脚本；只有修改讲解稿后重新生成 PDF 时才需要。
"""

from __future__ import annotations

import argparse
from pathlib import Path

from playwright.sync_api import sync_playwright

DECK_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT = DECK_DIR.parent / "智办公项目讲解.pdf"


def _launch_browser(playwright: object):
    """优先使用本机 Edge，失败时回退到 Playwright Chromium。"""

    try:
        return playwright.chromium.launch(channel="msedge", headless=True)
    except Exception:  # noqa: BLE001 - 不同机器浏览器环境不同，回退即可
        return playwright.chromium.launch(headless=True)


def build(output: Path) -> None:
    """加载本地 HTML，等待字体与图片就绪后输出 PDF。"""

    html_path = DECK_DIR / "deck.html"
    if not html_path.exists():
        raise FileNotFoundError(f"找不到讲解稿源文件：{html_path}")

    output.parent.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as playwright:
        browser = _launch_browser(playwright)
        page = browser.new_page(viewport={"width": 1280, "height": 720}, device_scale_factor=2)
        page.goto(html_path.as_uri(), wait_until="networkidle")
        page.evaluate("document.fonts.ready")
        page.wait_for_timeout(600)
        page.pdf(
            path=str(output),
            width="13.333333in",
            height="7.5in",
            print_background=True,
            prefer_css_page_size=True,
            margin={"top": "0", "right": "0", "bottom": "0", "left": "0"},
        )
        browser.close()

    print(f"PDF 已生成：{output}")
    print(f"大小：{output.stat().st_size / 1024 / 1024:.2f} MB")


def main() -> None:
    parser = argparse.ArgumentParser(description="生成「智办公」项目讲解 PDF")
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"输出 PDF 路径，默认：{DEFAULT_OUTPUT}",
    )
    args = parser.parse_args()
    build(args.output.resolve())


if __name__ == "__main__":
    main()
