# Portfolio reproduction and release contents

## Independent verification

- Windows Python 3.12.9 was used to create a fresh virtual environment. The pinned CPU Torch wheel was installed first from the PyTorch CPU index, followed by the unchanged requirements file from PyPI. The two fixed local model snapshots were downloaded into this checkout.
- The eight synthetic policy documents were parsed, chunked and imported into a new lifecycle-managed knowledge base. Annual leave was updated from a 5-day historical version to the 10-day active version. Dense, Hybrid and both reranked paths returned the active text and preserved its citation coordinates. The independent Python API exported a round-trippable public JSON result. A separate browser check uploaded a new synthetic policy and updated annual leave through the management form. Database inspection confirmed the active and superseded states.
- Agentic Auto ran a scripted route with real local retrieval. Fake Provider responses and route decisions were used for all generation and planning during this acceptance run.
- Ordinary pytest passed 555 tests. The real local model suite passed all 10 selected tests using a freshly built synthetic fixture. Python compilation, pip dependency consistency, four Mermaid parses and local documentation links passed.

Some Windows Python installations expose only `python`. The quick start uses that entry after confirming version 3.12. Hugging Face downloaded both snapshots over HTTP fallback on this host, with local caches under `data/`.

## Release allowlist

- Root entry points `app.py`, `web_app.py`, `evaluation_dashboard.py`, and `operations_dashboard.py`.
- Project metadata and configuration `requirements.txt`, `pytest.ini`, `.env.example`, `.gitignore`, and `.gitattributes`.
- Source and tests under `src/` and `tests/`, and the reviewed synthetic fixtures and schema under `evaluation/`.
- Both READMEs, `demo/README.md`, this note, the public architecture and aggregate evaluation documents, and five real demo PNGs under `docs/images/`.
- The empty `data/.gitkeep` placeholder.

The local working directory also contains an ignored virtual environment and runtime data. The upload selection excludes model caches, databases, generated evaluation reports, browser tooling, validation scripts, debug output, credentials, and private or external raw corpora. The screenshot sources are synthetic. [Screenshots and demo](../demo/README.md#screenshots)
