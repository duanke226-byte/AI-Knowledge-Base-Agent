import json
from types import SimpleNamespace

import pytest

from src.config import load_config
from src.lifecycle import Lifecycle
from src.llm import LLMResponse
from src.query_scope import DocumentBinding, DocumentScope
from src.question_workflow import run_question
from src.retrieval_pipeline import RetrievalMode, RetrievalOptions
from src.sparse_retriever import SparseIndex
from src.vector_store import QdrantVectorStore
from test_vector_store import Fake


class Generator:
    def __init__(self):
        self.evidence = []

    def generate(self, messages):
        self.evidence.append(json.loads(messages[-1]["content"])["evidence"])
        return LLMResponse("Recorded answer [S1]", "test", "local-fake", None, "stop")


@pytest.fixture
def workspace(tmp_path):
    cfg = load_config("evaluation", environ={}, dense_path=tmp_path/"dense",
                      sparse_path=tmp_path/"sparse.sqlite3", observability_enabled=False)
    provider = Fake()
    with QdrantVectorStore(cfg.vector_store) as store:
        life = Lifecycle(store, SparseIndex(cfg.sparse_path), provider)
        kb, other = life.create_kb("Contracts"), life.create_kb("Outside")
        a = life.upload(kb, "alpha.txt", b"Alpha contract renews every year.")
        b = life.upload(kb, "beta.txt", b"Beta contract renews every month.")
        external = life.upload(other, "alpha.txt", b"Other KB secret.")
    resources = SimpleNamespace(embedding=lambda _: provider)
    return cfg,kb,other,a,b,external,provider,resources


def test_clarification_is_structured_without_generation(workspace):
    cfg,kb,_,a,_,other_doc,_,resources = workspace
    for question, scope in [("When does this contract renew?", DocumentScope()),
                            ("When does it renew?", DocumentScope(document_ids=(other_doc["document_id"],))),
                            ("When does it renew?", DocumentScope(document_names=("unknown.txt",)))]:
        model = Generator()
        run = run_question(question,kb,model,runtime=cfg,resources=resources,document_scope=scope)
        public = json.loads(json.dumps(run.to_public_dict()))
        assert public["status"] == public["quality"]["task"] == "clarification_required"
        assert public["quality"]["generation"] == "not_run" and public["quality"]["publication"] == "notice"
        assert public["scope"]["clarification_required"] and not public["citations"] and not model.evidence
        assert a["document_id"] not in json.dumps(public)


@pytest.mark.parametrize("mode", [RetrievalMode.DENSE, RetrievalMode.HYBRID])
def test_explicit_name_id_and_multi_document_enforce_scope(workspace, mode):
    cfg,kb,_,a,b,_,_,resources = workspace
    options = RetrievalOptions(mode=mode)
    for question, scope, expected in [
        ('When does "alpha.txt" renew?', DocumentScope(), {"alpha.txt"}),
        ("When does this contract renew?",DocumentScope(document_names=("BETA.TXT",)), {"beta.txt"}),
        ("When does the contract renew? doc:"+a["document_id"],DocumentScope(), {"alpha.txt"}),
        ("Compare renewal frequencies.",DocumentScope(document_ids=(a["document_id"],b["document_id"])),
         {"alpha.txt","beta.txt"}),
    ]:
        model = Generator()
        run = run_question(question,kb,model,runtime=cfg,resources=resources,document_scope=scope,retrieval=options)
        assert run.response.status=="answered"
        assert {item["source_name"] for item in model.evidence[0]}==expected
        assert {hit.chunk.source_name for hit in run.context_sources.values()}==expected
        citation = run.to_public_dict()["citations"][0]
        assert citation["chunk_id"]==run.context_sources[citation["source_id"]].chunk.chunk_id


def test_binding_rechecked_on_update_and_single_active_document_still_works(workspace):
    cfg,kb,other,a,_,external,provider,resources = workspace
    bound = DocumentScope(binding=DocumentBinding(kb,((a["document_id"],a["id"]),)))
    assert run_question("When does it renew?",kb,Generator(),runtime=cfg,resources=resources,
                        document_scope=bound).to_public_dict()["scope"]["reason"]=="confirmed_binding"
    with QdrantVectorStore(cfg.vector_store) as store:
        life = Lifecycle(store,SparseIndex(cfg.sparse_path),provider)
        life.upload(kb,"alpha.txt",b"Alpha now renews every two years.",document_id=a["document_id"])
    model=Generator()
    assert run_question("When does it renew?",kb,model,runtime=cfg,resources=resources,
                        document_scope=bound).response.status=="clarification_required"
    assert not model.evidence
    run=run_question("When does this contract renew?",other,Generator(),runtime=cfg,resources=resources,
                     document_scope=DocumentScope())
    assert run.to_public_dict()["scope"]["reason"]=="single_active_document"
    assert {h.document_instance_id for h in run.context_sources.values()}=={external["dense_id"]}


def test_duplicate_display_name_requires_clarification_but_id_can_resolve(workspace):
    cfg,kb,_,a,b,_,provider,resources = workspace
    with QdrantVectorStore(cfg.vector_store) as store:
        life = Lifecycle(store,SparseIndex(cfg.sparse_path),provider)
        life.upload(kb,"different.txt",b"Another independent alpha contract.",display_name="alpha.txt")
    both=run_question('Summarize "alpha.txt".',kb,Generator(),runtime=cfg,resources=resources,
                      document_scope=DocumentScope())
    assert both.to_public_dict()["scope"]["reason"]=="ambiguous_name"
    only=run_question("Summarize this contract.",kb,Generator(),runtime=cfg,resources=resources,
                      document_scope=DocumentScope(document_ids=(a["document_id"],)))
    assert {h.document_instance_id for h in only.context_sources.values()}=={a["dense_id"]}


def test_scope_rejects_unwired_adaptive_paths(workspace):
    cfg,kb,_,_,_,_,_,resources=workspace
    with pytest.raises(ValueError,match="文档范围限定"):
        run_question("Compare contracts",kb,Generator(),auto_route=True,runtime=cfg,resources=resources,
                     document_scope=DocumentScope())
