"""Tests with a scripted model: the agents, tools and code run for real, no API key needed."""
import asyncio
import json
import os

os.environ.update(SANDBOX="local", ALLOW_DANGEROUS_LOCAL_HOST="1")
os.environ.setdefault("MISTRAL_API_KEY", "not-used")

import pytest
from fastapi.testclient import TestClient
from mistralai import agents

from copilot import api, team
from copilot.deals import make_deals

call, reply = agents.testing.call, agents.testing.reply


def use_script(monkeypatch, knowledge, analyst=()):
    """Replace the model of each agent with a fixed list of replies."""
    models = [agents.testing.ScriptedModel(knowledge), agents.testing.ScriptedModel(analyst)]
    make_knowledge, make_analyst = team.make_knowledge_agent, team.make_analyst
    monkeypatch.setattr(team, "make_knowledge_agent", lambda: make_knowledge().override(model=models[0]))
    monkeypatch.setattr(team, "make_analyst", lambda: make_analyst().override(model=models[1]))
    return models


def test_deals_are_reproducible():
    assert make_deals() == make_deals()
    assert {d["stage"] for d in make_deals()} == {"won", "lost", "open"}


def test_document_question_stays_with_the_knowledge_agent(monkeypatch):
    models = use_script(monkeypatch, [call("search_docs", query="15% discount approval"),
                                      reply("The regional manager [Discount policy].")])
    result = asyncio.run(team.answer("Who approves a 15% discount?"))
    assert result["ok"] and "regional manager" in result["answer"]
    assert result["steps"][0]["sources"][0] == "Discount policy"
    assert len(result["steps"]) == 1
    models[0].assert_consumed()


def test_number_question_is_handed_off_and_code_runs(monkeypatch, tmp_path):
    out = tmp_path / "count.txt"
    code = f"python3 -c \"import csv; print(sum(r['stage']=='won' for r in csv.DictReader(open('deals.csv'))))\" > {out}"
    models = use_script(monkeypatch, [call("ask_kpi_analyst", question="How many deals did we win?"), reply("Done.")],
                        [call("bash", command=code), reply("Counted won deals.")])
    result = asyncio.run(team.answer("How many deals did we win?"))
    assert [s["agent"] for s in result["steps"]] == ["knowledge", "kpi_analyst"]
    assert int(out.read_text()) == sum(d["stage"] == "won" for d in make_deals())
    for model in models:
        model.assert_consumed()


def test_failed_analyst_gives_no_number(monkeypatch):
    use_script(monkeypatch, [call("ask_kpi_analyst", question="Win rate?"), reply("I could not calculate it.")], [])
    result = asyncio.run(team.answer("Win rate?"))
    assert result["ok"] and result["steps"][-1]["action"] == "handoff to kpi_analyst"


def test_api_logs_runs_and_feedback(monkeypatch, tmp_path):
    monkeypatch.setenv("LOG_DIR", str(tmp_path))
    use_script(monkeypatch, [reply("Hello.")])
    client = TestClient(api.app)
    run = client.post("/api/ask", json={"question": "Say hello"}).json()
    client.post("/api/feedback", json={"run_id": run["run_id"], "helpful": True})
    log = [json.loads(line) for line in (tmp_path / "runs.jsonl").read_text().splitlines()]
    assert log[0]["answer"] == "Hello." and log[1] == {**log[1], "run_id": run["run_id"], "helpful": True}


def test_api_hides_errors_and_checks_input(monkeypatch, tmp_path):
    monkeypatch.setenv("LOG_DIR", str(tmp_path))

    async def broken(question):
        raise RuntimeError("secret detail")
    monkeypatch.setattr(team, "answer", broken)
    client = TestClient(api.app)
    res = client.post("/api/ask", json={"question": "Anything?"})
    assert res.status_code == 502 and "secret" not in res.text
    assert client.post("/api/ask", json={"question": ""}).status_code == 422
