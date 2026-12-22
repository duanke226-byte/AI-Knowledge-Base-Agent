# Architecture

## 1. System overview

```mermaid
flowchart LR
    Client["Streamlit or Python integration"] --> Work["Python question workflow"]
    Client --> Intake["Python ingestion and lifecycle"]
    Work --> E5["Local multilingual E5"]
    Work --> Index["Qdrant Dense and SQLite sparse indexes"]
    E5 --> Index
    Intake --> E5
    Intake --> Index
    Intake --> Registry["SQLite lifecycle metadata"]
    Registry --> Work
    Work --> Rank["Optional local Cross-Encoder"]
    Work --> LLM["External model provider"]
    Work --> Trace["SQLite traces and usage"]
    Trace --> Ops["Operations Dashboard"]
    Reports["Local evaluation reports"] --> Eval["Evaluation Dashboard"]
```

## 2. Parsing and dual-index ingestion

```mermaid
flowchart TD
    Input["Upload a supported document"] --> Parse["Parse and chunk with source coordinates"]
    Parse --> Dense["E5 embedding and Qdrant write"]
    Parse --> Sparse["SQLite sparse indexing"]
    Dense --> Check["Verify document instance and chunk identity"]
    Sparse --> Check
    Check --> Active["Publish the active lifecycle version"]
    Check -->|"failure"| Recover["Record state for retry or cleanup"]
```

This diagram describes lifecycle-managed ingestion. The simple CLI demo uses a Dense index only.

## 3. Default RAG

```mermaid
flowchart LR
    Q["Question and KB ID"] --> D["Dense Top-5 within active scope"]
    D --> C["Freeze bounded evidence and source IDs"]
    C --> L["Release index resources"]
    L --> G["Generator"]
    G --> P["Python citation and publication checks"]
    P --> R["Public answer, evidence, citations and status"]
```

For fixed retrieval, scope clarification can short-circuit generation when explicitly requested. Neighbor expansion and High Reliability are opt-in.

## 4. Optional experimental Agentic Auto

```mermaid
flowchart TD
    Ask["Question with explicit Agentic Auto"] --> Router["LLM route suggestion"]
    Router --> Plan["Python validates strategy and budget"]
    Plan --> Tools["Allowed retrieval, rewrite, decomposition or reranking tools"]
    Tools --> Context["Bounded evidence context"]
    Context --> Assess["Optional evidence assessment"]
    Assess -->|"budgeted corrective action"| Tools
    Context --> Gen["Generator when ready"]
    Assess -->|"stop or proceed with current evidence"| Gen
    Gen --> Verify["Citation checks and conditional answer validation"]
    Verify --> Complete["Published result or explicit outcome"]
```

Only the selected tools run. The Python workflow controls scope, budget, failure states, repeated actions and termination. Progressive Retrieval is a separate opt-in path that starts with Dense and uses evidence feedback to choose corrective actions. Neither experimental workflow is on the default request path.
