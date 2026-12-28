"""FastAPI backend: answers questions and logs every run for evaluation."""
import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from . import team

ROOT = Path(__file__).parent.parent
app = FastAPI(title="GTM Copilot")


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=1000)


class Feedback(BaseModel):
    run_id: str
    helpful: bool


def write_log(record: dict) -> None:
    folder = Path(os.getenv("LOG_DIR", ROOT / "logs"))
    folder.mkdir(parents=True, exist_ok=True)
    record = {"time": datetime.now(timezone.utc).isoformat(), **record}
    with open(folder / "runs.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


@app.get("/")
def page():
    return FileResponse(ROOT / "static" / "index.html")


@app.post("/api/ask")
async def ask(body: Question):
    run_id = uuid4().hex[:12]
    try:
        result = await team.answer(body.question)
    except Exception as error:
        logging.exception("run %s failed", run_id)
        write_log({"run_id": run_id, "question": body.question, "error": repr(error)})
        raise HTTPException(502, "The assistant is not available right now.") from error
    write_log({"run_id": run_id, "question": body.question, **result})
    return {"run_id": run_id, **result}


@app.post("/api/feedback")
def feedback(body: Feedback):
    write_log({"run_id": body.run_id, "helpful": body.helpful})
    return {"saved": True}
