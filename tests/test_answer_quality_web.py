import json

import web_app
from src.answer_validator import V4_PROMPT, V4_VERSION
from src.llm import LLMResponse
from test_web_app import browser  # noqa: F401


def test_web_explicit_high_reliability_displays_verified_need(browser, monkeypatch):
    page, _ = browser
    calls = []

    class Provider:
        def __init__(self, config):
            pass

        def generate(self, messages):
            payload = json.loads(messages[-1]["content"])
            source = next(row["source_id"] for row in payload["evidence"] if row["source_name"] == "policy.pdf")
            if messages[0]["content"] == V4_PROMPT:
                calls.append("validator")
                answer = {"version": V4_VERSION, "units": [{"id": "U1",
                                     "faithfulness": "pass", "answer_relevancy": "pass",
                                     "constraint_preservation": "pass"}],
                          "needs": [{"id": "N1", "coverage": "complete", "unit_ids": ["U1"]}],
                          "unlisted_needs": "none", "unresolved_conflict": False}
            elif "sub_questions" in payload:
                calls.append("evaluator")
                answer = {"needs": [{"need": "年假天数", "status": "supported", "source_ids": [source]}],
                          "recommended_action": None, "reason": "Direct evidence"}
            else:
                calls.append("generator")
                answer = f"10 天 [{source}]"
            return LLMResponse(answer if isinstance(answer, str) else json.dumps(answer), "fake", "fixture", None, "stop")

    monkeypatch.setattr(web_app, "DeepSeekProvider", Provider)
    page.run().chat_input[0].set_value("年假天数？").run()
    assert not page.exception and calls == ["generator"]
    assert any("语义 unverified" in item.value for item in page.caption)
    assert any("切题 unknown" in item.value for item in page.caption)
    page.checkbox(key="high-reliability").check().run()
    page.chat_input[0].set_value("年假天数？").run()
    assert not page.exception and calls == ["generator", "evaluator", "generator", "validator"]
    assert any("任务 complete" in item.value for item in page.caption)
    assert any("切题 pass · 需求覆盖 complete" in item.value for item in page.caption)
    assert any("年假天数 · 已验证回答" in item.value for item in page.text)
