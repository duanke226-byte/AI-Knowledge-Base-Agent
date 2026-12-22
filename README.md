# AI Knowledge Base Agent

[简体中文](README_CN.md) · [Architecture](docs/architecture.md) · [External evaluation](docs/evaluation.md) · [Synthetic demo](demo/README.md)

A local-first knowledge-base assistant for document-heavy teams. It ingests and versions documents, retrieves evidence, and returns answers with references to the specific document instance, page, and text span. The Python workflow can also serve as the knowledge component of another agent.

## Demo

The screenshots use a synthetic knowledge base. Retrieval runs with local models. The answer and Agent routing use a scripted Fake Provider.

![Synthetic policy answer and source offsets in the chat interface](docs/images/chat-citations.png)

[Demo gallery](demo/README.md#screenshots)

## What it does

- Parse PDF, DOCX, Markdown and text, and manage document versions in a local knowledge base.
- Search with Dense Top-5 by default. Select Sparse-backed Hybrid search or a local Cross-Encoder reranker when the use case warrants it.
- Ask for clarification if an explicitly enabled document scope check finds an ambiguous target. Trace requests and inspect evaluations through Streamlit dashboards.

## Architecture and engineering

Python coordinates document parsing, lifecycle, retrieval, context budgets and citation validation. Local multilingual E5 and an optional Cross-Encoder run inference. Qdrant stores dense vectors. SQLite backs sparse search, lifecycle metadata and telemetry. DeepSeek is called for generation when configured. See the [four architecture diagrams](docs/architecture.md).

**Default RAG** goes from the question to Dense Top-5, bounded evidence, generation, and Python publication checks. **Experimental Agentic Auto** uses a model to propose decisions, then Python selects and budgets available tools. Progressive Retrieval uses an evidence-driven retry path. High Reliability and adjacent evidence expansion are also opt-in.

- **Evidence provenance.** Citations resolve against the exact context and active document instance. A valid citation ID alone cannot establish factual support.
- **Resource boundaries.** Local models are reused across requests. Index resources are released before model network calls. Dense and sparse publish state is checked against lifecycle metadata.
- **Separation of concerns.** Streamlit is a client of the typed Python workflow. Tests and dashboards can exercise evidence and operational behavior locally.

## What the external evaluation showed

Five public datasets supplied 150 source documents. 135 were indexed, producing 41,693 chunks. The frozen test ran 70 questions across 140 paired slots.

| Metric | Dense Top-5 | Dense Top-5 + scope check + on-demand neighbors |
| --- | ---: | ---: |
| Complete tasks | 22/70 | 21/70 |
| Partial tasks | 5/70 | 5/70 |
| File Recall@5 | 48/68 | 48/68 |
| Strict evidence recall in context | 10/39 | 10/39 |
| Assessable citations supporting in-scope claims | 68/129 | 59/67 |
| Correct clarifications on ambiguous cases | 0/15 | 14/15 |

Scope checks avoided wrong-contract answers and saved 14 generation calls. Clarification was scored separately from completion. The citation support rate rose as wrong-scope citations were withheld, while the count of supported citations fell. Neighbor expansion did not improve evidence recall in this run. Misses included inaccessible PDFs, fragmented financial tables and answers that confused company or year. See the [aggregate results and scoring denominators](docs/evaluation.md).

## Quick start

The source release was exercised on Windows with Python 3.12. Use a clean virtual environment. Install the pinned CPU wheel from the PyTorch index before the remaining dependencies.

```powershell
python --version  # Python 3.12
python -m venv .venv
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install torch==2.9.1+cpu --index-url https://download.pytorch.org/whl/cpu
& $python -m pip install -r requirements.txt
& $python app.py --parse evaluation/corpus/annual_leave.md
& $python -m pytest -q
```

The parser and default tests require no API key. The [synthetic demo](demo/README.md) shows one-time model preparation, local ingestion and retrieval, and how to launch the web app. Evaluation and operations dashboards are separate entry points. Set up `.env` from `.env.example` only if you want live generation. Live requests send the question and selected evidence to the provider and may be billed.

## Python integration

Run the demo ingestion first and use the same Dense index path. This example requires `DEEPSEEK_API_KEY` in the process environment and sends one generation request for a successful retrieval.

```python
from src.config import load_config
from src.llm import DeepSeekProvider
from src.question_workflow import run_question

runtime = load_config("cli")
run = run_question("正式员工有多少天带薪年假？", "portfolio-demo",
                   DeepSeekProvider(runtime.llm), runtime=runtime)
result = run.to_public_dict()
print(result["status"], result["answer"])
print(result["citations"])
```

Use the public result for downstream integrations. It includes evidence, citations, quality status, trace ID and usage. Treat full internal diagnostics as trusted local debug output.

## Current limits

Encrypted PDFs, scans and complex table layouts can make evidence inaccessible. Keyword and scope rules can miss implicit entity references. Retrieval and valid citations do not guarantee correct answers. The 70-question experiment evaluates fixed retrieval configurations on one frozen run. It does not establish the superiority of Agentic Auto. A code license for this snapshot is pending author selection. External datasets, model weights and evaluation logs are kept out of the distribution.
