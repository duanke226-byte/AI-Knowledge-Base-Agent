# Synthetic knowledge-base demo

The eight fictional policy documents in [evaluation/corpus](../evaluation/corpus) are the demo data. Use commands from the repository root after [installing dependencies](../README.md#quick-start). No prebuilt indexes or credentials are included.

## Local Dense smoke test

Prepare the pinned multilingual E5 snapshot once with network access to the model host. Model download does not use the generator.

```powershell
$python = '.\.venv\Scripts\python.exe'
& $python app.py --prepare-embedding-model
# Optional for reranked retrieval
& $python -m src.reranker --prepare
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$env:RAG_DENSE_PATH = 'data/portfolio-demo/dense'
$env:RAG_SPARSE_PATH = 'data/portfolio-demo/sparse.sqlite3'
$env:RAG_OBSERVABILITY_DB = 'data/portfolio-demo/observability.sqlite3'
Get-ChildItem evaluation/corpus -Filter '*.md' | Sort-Object Name | ForEach-Object {
    & $python app.py --ingest $_.FullName --db-path $env:RAG_DENSE_PATH --knowledge-base portfolio-demo
    if ($LASTEXITCODE -ne 0) { throw 'Demo ingestion failed' }
}
& $python app.py --search '正式员工有多少天带薪年假？' --db-path $env:RAG_DENSE_PATH --knowledge-base portfolio-demo --top-k 5
```

The result list should include `annual_leave.md`. Its synthetic policy states 10 paid days of annual leave for regular employees. This command only retrieves evidence. The CLI builds a simple Dense index; managed dual-index workflows use the knowledge-base management UI on a new KB.

## Optional UI

```powershell
& $python -m streamlit run web_app.py --server.address 127.0.0.1 --server.port 8502
# In separate terminals
& $python -m streamlit run evaluation_dashboard.py --server.address 127.0.0.1 --server.port 8503
& $python -m streamlit run operations_dashboard.py --server.address 127.0.0.1 --server.port 8504
```

Use the same shell variables for chat startup and choose `portfolio-demo`. Local retrieval needs no API key. Web answer generation needs credentials and may be billed. Dashboards accept local runtime data and may start empty. The published aggregate evaluation is available as [Markdown](../docs/evaluation.md).

## Screenshots

These captures show the running Streamlit applications with synthetic policy documents. Retrieval and indexing use local models. The chat answers and Agent routing use a scripted Fake Provider. The local demo adapter enabled the chat input for testing without real credentials. The evaluation dashboard reads a local retrieval report that was generated on the synthetic corpus. Operations shows telemetry from these local runs.

| Screen | What to look for |
| --- | --- |
| [Chat and evidence](../docs/images/chat-citations.png) | The active annual-leave text and exact character range behind the citation |
| [Knowledge-base management](../docs/images/knowledge-management.png) | Document upload, version selection and a superseded version |
| [Agent diagnostics](../docs/images/agent-diagnostics.png) | Python execution states and tool calls driven by a scripted route |
| [Evaluation Dashboard](../docs/images/evaluation-dashboard.png) | Retrieval metrics calculated from the local synthetic run |
| [Operations Dashboard](../docs/images/operations-dashboard.png) | Local request timing, model usage and trace details |

To populate Evaluation Dashboard locally, run `python -m src.evaluation.retrieval_evaluator` in the activated virtual environment after preparing E5. The command creates a new report and index under `data/retrieval-evaluation/`.
