from src.agent_orchestrator import AGENTIC_AUTO
from src.retrieval_pipeline import RetrievalMode
from test_agent_orchestrator import AgentFixture
from test_web_app import browser  # noqa: F401
import web_app


def test_agentic_auto_ui_uses_public_workflow(browser, monkeypatch):
    page, _ = browser
    llm = AgentFixture("direct")
    monkeypatch.setattr(web_app, "DeepSeekProvider", lambda config: llm)
    page.run()
    mode = page.selectbox(key="retrieval-mode")
    assert mode.value == RetrievalMode.DENSE
    mode.set_value(AGENTIC_AUTO).run()
    page.chat_input[0].set_value("员工的年假有几天？").run()
    assert not page.exception
    turn, = page.session_state["turns"]
    assert turn.agent.execution_status == "completed"
    assert turn.agent.validation_status is None
    citation, = turn.agent.citations
    assert citation.chunk_id == turn.agent.evidence[citation.source_id].chunk.chunk_id
    assert any(item.label == "查看 Agentic Auto 执行" for item in page.expander)
