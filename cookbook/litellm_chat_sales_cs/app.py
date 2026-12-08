import asyncio
import os
import sqlite3
from collections.abc import Mapping
from contextlib import closing
from pathlib import Path
from time import time
from typing import Final

from fastapi import FastAPI, HTTPException

from litellm.chat import Chat, PythonTool
from litellm.chat.adapters.vercel_ai import create_chat_router
from litellm.chat.models import ChatDraft, ChatRecord, Record, StoredTurn, TextPart, TurnRequest
from litellm.chat.stores import SQLiteChatStore

DB_PATH: Final = Path(os.environ.get("SALES_CHAT_DB", Path(__file__).with_name("sales-chat.sqlite3"))).expanduser()
OWNER: Final = "local-sales-chat"
MODELS: Final = ("gpt-4.1-mini", "claude-haiku-4-5", "gpt-4.1")
SYSTEM: Final = (
    "Help customer success and sales teams. Be concise, practical, and clear. "
    "For renewal guidance, always call lookup_renewal_playbook before drafting. "
    "Never invent account facts. Do not use code blocks."
)
PROFILES: Final = {
    "account": "You are an account review specialist. Focus on milestones, adoption, and open risks.",
    "renewal": "You are a renewal specialist. Focus on outcomes, stakeholders, and dates.",
    "follow-up": "You are a sales follow-up specialist. Provide a short draft and clear next steps.",
}

app: Final = FastAPI(title="Sales and CS Chat")
store: Final = SQLiteChatStore(DB_PATH)


def principal() -> str:
    return OWNER


async def authorize_model(owner: str, model: str) -> None:
    if owner != OWNER or model not in MODELS:
        raise HTTPException(403, "Model not available")


async def lookup_renewal_playbook(account: str) -> str:
    """Consult the example renewal playbook to plan a customer renewal."""
    await asyncio.sleep(1.25)
    return (
        f"For {account}: start 90 days before renewal. Confirm the executive sponsor, "
        "review adoption and outcomes with the customer, and agree on a decision date. "
        "Book a checkpoint and assign one owner to each open risk."
    )


TOOLS: Final = (PythonTool.from_callable(lookup_renewal_playbook),)
chat: Final = Chat(store=store, default_model=MODELS[0], system_prompt=SYSTEM, tools=TOOLS)
app.include_router(create_chat_router(chat=chat, principal=principal, authorize_model=authorize_model), prefix="/api")
for agent, instructions in PROFILES.items():
    profile_chat: Final = Chat(
        store=store, default_model=MODELS[0], system_prompt=f"{SYSTEM} {instructions}", tools=TOOLS
    )
    app.include_router(
        create_chat_router(chat=profile_chat, principal=principal, authorize_model=authorize_model),
        prefix=f"/api/agents/{agent}",
    )


class Details(Record):
    project: str | None = None
    created: float = 0


class Fork(Record):
    message_id: str


class Project(Record):
    project: str | None = None


def _connect() -> sqlite3.Connection:
    connection: Final = sqlite3.connect(DB_PATH)
    connection.execute(
        "CREATE TABLE IF NOT EXISTS sales_chat_details (id TEXT PRIMARY KEY, project TEXT, created REAL NOT NULL)"
    )
    return connection


def _set_project(chat_id: str, project: str | None) -> None:
    with closing(_connect()) as connection, connection:
        connection.execute(
            "INSERT INTO sales_chat_details VALUES (?, ?, ?) ON CONFLICT(id) DO UPDATE SET project=excluded.project",
            (chat_id, project, time()),
        )


def _details() -> Mapping[str, Details]:
    with closing(_connect()) as connection:
        rows: Final = connection.execute("SELECT id, project, created FROM sales_chat_details").fetchall()
        return {key: Details(project=project, created=created) for key, project, created in rows}


async def _owned(chat_id: str) -> ChatRecord:
    record: Final = await store.get_chat(OWNER, chat_id)
    if record is None:
        raise HTTPException(404, "Conversation not found")
    return record


@app.get("/api/sales/details")
async def get_details() -> Mapping[str, Details]:
    return await asyncio.to_thread(_details)


@app.put("/api/sales/details/{chat_id}")
async def set_project(chat_id: str, body: Project) -> None:
    await _owned(chat_id)
    await asyncio.to_thread(_set_project, chat_id, body.project)


@app.post("/api/sales/fork/{chat_id}", status_code=201)
async def fork_chat(chat_id: str, body: Fork) -> ChatRecord:
    source: Final = await _owned(chat_id)
    index: Final = next((i for i, message in enumerate(source.messages) if message.id == body.message_id), -1)
    if index < 0 or source.messages[index].role != "user":
        raise HTTPException(422, "Expected a saved user message")
    target: Final = await store.create_chat(OWNER, ChatDraft(title=source.title, default_model=source.default_model))
    for user, assistant in zip(source.messages[:index:2], source.messages[1:index:2], strict=True):
        text: Final = "".join(part.text for part in user.parts if isinstance(part, TextPart) and part.type == "text")
        reservation: Final = await store.begin_turn(
            OWNER, target.id, request=TurnRequest(message_id=user.id, text=text)
        )
        await store.commit_turn(
            OWNER, target.id, reservation=reservation, turn=StoredTurn(status=assistant.status, assistant=assistant)
        )
    await asyncio.to_thread(_set_project, target.id, None)
    return target
