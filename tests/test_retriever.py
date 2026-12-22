import json
import subprocess
import sys
from pathlib import Path

from src.ingestion import ingest_document
from src.retriever import retrieve
from src.vector_store import QdrantVectorStore, VectorStoreConfig
from test_vector_store import Fake


def test_filter_ranking_and_serialization(tmp_path):
    fake = Fake()
    with QdrantVectorStore(VectorStoreConfig(tmp_path / "db")) as db:
        for name, text in [("leave.txt", "leave for 12 days"), ("engine.txt", "engine fuel")]:
            path = tmp_path / name
            path.write_text(text, encoding="utf8")
            ingest_document(path, "kb", fake, db)
        hits = retrieve("question", "kb", fake, db, top_k=5)
        assert len(hits) == 2 and hits[0].score >= hits[1].score
        assert hits[0].chunk.source_name == "leave.txt"
        assert len(retrieve("q", "kb", fake, db, top_k=1)) == 1
        from dataclasses import asdict
        assert json.loads(json.dumps(asdict(hits[0])))["chunk"]["text"] == "leave for 12 days"


def test_cli_delete_needs_confirmation(tmp_path):
    app = Path(__file__).resolve().parents[1] / "app.py"
    result = subprocess.run([sys.executable, app, "--delete-document", "id", "--knowledge-base", "kb",
                             "--db-path", tmp_path / "db"], capture_output=True)
    assert result.returncode and not (tmp_path / "db").exists()
