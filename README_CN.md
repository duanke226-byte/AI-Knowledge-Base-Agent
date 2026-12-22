# AI Knowledge Base Agent

[English](README.md) · [系统架构](docs/architecture.md) · [外部评估](docs/evaluation.md) · [合成演示](demo/README.md)

一个面向制度、流程和业务文档的本地优先知识库。应用负责解析、版本管理、证据检索和带出处的问答，也可以作为其他 Agent 的 Python 知识工具。

## 演示

截图使用合成知识库。本地模型执行检索，回答及 Agent 路由使用脚本化 Fake Provider。

![合成制度问答与引用字符定位](docs/images/chat-citations.png)

[更多演示截图](demo/README.md#screenshots)

## 功能与技术栈

- 支持 PDF、DOCX、Markdown 和纯文本。以知识库及活跃版本确定检索范围。
- 本地 E5、Qdrant Dense 为默认路径，SQLite 保存稀疏索引、版本元数据与遥测。可选 Hybrid 与本地 Cross-Encoder。
- Python 控制 Context、调用预算和引用校验。Streamlit 提供问答、知识库管理、评估和运维界面。生成配置为 DeepSeek 时，会发送问题和实际证据。

## 架构与工程设计

默认执行 **Dense Top-5 → Context → Generator → Python 校验引用和发布状态**。显式范围校验可在合同目标有歧义时请求澄清。Agentic Auto 为可选实验路径，模型提出结构化建议，Python 执行允许的工具并管理预算。Progressive Retrieval 按证据反馈补检。High Reliability 和相邻证据扩展也保持可选。[四张架构与执行图](docs/architecture.md)

工程上复用本地模型，在网络请求前释放索引资源，并以文档实例、页码和字符偏移保留引用来源。对外使用结构化业务结果，内部诊断仅供可信调试。

## 真实评估

五个公开数据集覆盖 150 份真实来源文档，其中 135 份成功入库，形成 41,693 个切片。冻结终验含 70 道题、140 个 A/B 槽位。

| 指标 | A 原始 Dense Top-5 | B 范围校验及按需邻块 |
| --- | ---: | ---: |
| 完整任务 | 22/70 | 21/70 |
| 部分任务 | 5/70 | 5/70 |
| 文件 Recall@5 | 48/68 | 48/68 |
| 严格 Context 证据召回 | 10/39 | 10/39 |
| 可判引用支持目标事实 | 68/129 | 59/67 |
| 应澄清题正确澄清 | 0/15 | 14/15 |

范围校验减少错误合同回答并节省 14 次生成。澄清独立计分。B 的引用支持比例上升，支持条数下降。相邻扩展未提高本轮证据召回。主要问题包括原件不可达、财报必要数据分离、年份或实体混淆，以及证据充分时的误拒答。[分层结果与评分口径](docs/evaluation.md)

## 安装与启动

Windows 使用 Python 3.12。先从 PyTorch CPU 源安装固定版本，再安装其余依赖。

```powershell
python --version  # Python 3.12
python -m venv .venv
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install torch==2.9.1+cpu --index-url https://download.pytorch.org/whl/cpu
& $python -m pip install -r requirements.txt
& $python app.py --parse evaluation/corpus/annual_leave.md
& $python -m pytest -q
```

解析与普通测试都无需 API Key。[合成演示](demo/README.md)包含模型准备、建库、检索和 Web 启动。真实生成单独配置 `.env`，会向 Provider 发送问题及所选证据并可能产生费用。

## 外部 Python 调用

先按合成演示建库，使用相同的 Dense 路径。以下是可选真实生成示例，从进程环境读取 `DEEPSEEK_API_KEY`。

```python
from src.config import load_config
from src.llm import DeepSeekProvider
from src.question_workflow import run_question

runtime = load_config("cli")
result = run_question("正式员工有多少天带薪年假？", "portfolio-demo",
                      DeepSeekProvider(runtime.llm),
                      runtime=runtime).to_public_dict()
print(result["status"], result["answer"], result["citations"])
```

## 当前限制

扫描件和加密 PDF 的解析能力有限，复杂表格与跨页限制条件仍可能丢失，隐式公司或合同指代可能漏检。合法引用和验证通过都不足以保证答案正确。本轮未验证 Agentic Auto 优于固定 RAG。项目许可证待作者确认，真实外部语料与逐题运行产物留在原始评估环境。
