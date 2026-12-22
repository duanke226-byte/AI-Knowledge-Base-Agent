import web_app
from src.config import load_config
from src.question_workflow import run_question
from src.query_router import AUTO_ROUTE
from test_corrective_rag import FixtureLLM, Scorer
from test_web_app import browser


def test_corrective_opt_in_matches_public_workflow(browser, monkeypatch):
    page, _ = browser
    monkeypatch.delenv("RAG_CORRECTIVE_RAG_ENABLED", raising=False)
    monkeypatch.setattr(web_app, "DeepSeekProvider", lambda _: FixtureLLM("enough"))
    monkeypatch.setattr(web_app._resources(), "reranker", lambda _: Scorer())
    page.run()
    assert page.checkbox(key="corrective-rag").disabled
    page.selectbox(key="retrieval-mode").set_value(AUTO_ROUTE).run()
    assert not page.checkbox(key="corrective-rag").value
    page.checkbox(key="corrective-rag").check().run()
    page.chat_input[0].set_value("员工在哪里取件？").run()
    assert not page.exception and any(item.label == "查看证据评价与答案验证" for item in page.expander)
    turn = page.session_state["turns"][-1]
    llm = FixtureLLM("enough")
    external = run_question(turn.question, "phase5", llm, runtime=load_config("web"), planner=llm,
                            resources=web_app._resources(), auto_route=True, corrective_enabled=True)
    assert turn.response.citations == external.response.citations
    assert turn.corrective.validation.status == external.diagnostics.corrective.validation.status == "verified"
