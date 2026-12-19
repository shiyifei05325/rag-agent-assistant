# 更新日志

本文件记录「智办公 · RAG + Agent 智能办公助手」的重要变更。格式参考
[Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/)，版本号遵循
[语义化版本](https://semver.org/lang/zh-CN/)。

## [1.0.0] - 2026-12-19

首个正式版本。

### 新增

- **RAG 知识库问答**：支持 PDF、DOCX、TXT、Markdown 加载与中文递归切分；PDF 保留 1-based 真实页码；
  调用 OpenAI 兼容 Embedding 接口向量化并持久化到本地 Chroma；严格依据检索资料回答，资料不足时明确拒答；
  回答与来源卡片按「文件名 + 页码」给出来源、相关度与原文片段；多轮追问自动改写检索查询。
- **Agent 智能体**：基于 LangChain 1.x / LangGraph `create_agent` 实现 Function Calling 工具循环，
  内置 `knowledge_base`、`web_search`、`calculator`、`current_time` 四个工具；
  页面展示工具调用参数、返回节选与命中来源。
- **Streamlit 中文界面**：蓝白主题、模式切换、知识库状态卡、文档上传与 `st.status` 分阶段重建索引、
  示例问题、来源卡片、工具轨迹、配置脱敏展示、清空对话。
- **工程化**：`.env` 配置校验与占位符识别、索引元数据与 Embedding 模型兼容检测、
  staging / backup 原子重建与回滚、AST 白名单安全计算器、上传文件名清洗与原子写入、全链路中文失败降级。
- **配套材料**：3 份数据自洽的示例制度文档、命令行建索引脚本、本地 OpenAI 兼容 Mock 服务、
  14 页 16:9 项目讲解 PDF 与 4 张界面截图。

### 测试与持续集成

- 9 个测试文件、342 个 pytest 用例，全部通过；测试不访问真实网络与真实 API。
- 端到端集成测试（本地 Mock 服务）与 Streamlit `AppTest` 完整 UI 流程测试。
- GitHub Actions `tests` 工作流：在 Ubuntu + Python 3.13 上运行全量测试。

### 文档与开源

- 完整中文 README（架构、设计取舍、配置、验证步骤、FAQ、已知限制）。
- 添加 [MIT License](LICENSE)。
- 添加 GitHub Pages 项目主页（`docs/index.html`）。
- 添加本更新日志与 README 徽章（测试状态、发布版本、开源许可、项目主页）。

### 说明与边界

- 本机验证使用本地 Mock 服务与注入的假模型完成，**未使用真实厂商 API Key**；
  真实 DeepSeek / 硅基流动 / 智谱模型与 DuckDuckGo 成功路径需配置真实 Key 后按 README 第 15.3 节复验。
- 示例制度文档中的部门、金额与流程均为虚构演示内容，不代表任何真实企业制度。

[1.0.0]: https://github.com/shiyifei05325/rag-agent-assistant/releases/tag/v1.0.0