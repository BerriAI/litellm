"""Independent A2A agents with live read-only MCP sessions."""

import asyncio
import json
import os
import sys
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import boto3
from botocore.config import Config
from catalog import PREFIX, PRODUCTS, ROLES, card
from fastapi import FastAPI, HTTPException
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from pydantic import BaseModel, ConfigDict, Field

ROLE = os.environ["ROLE"]
SERVER = PREFIX + ROLES[ROLE][2]


class Order(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    sku: str
    quantity: int = Field(ge=1, le=500)
    days: int = Field(ge=1, le=7)
    discount: int = Field(ge=0, le=50)


@asynccontextmanager
async def lifespan(app):
    params = StdioServerParameters(
        command=sys.executable, args=[str(Path(__file__).with_name("tools_server.py")), ROLE]
    )
    async with stdio_client(params) as streams, ClientSession(*streams) as session:
        info = await session.initialize()
        assert info.server_info.name == SERVER
        app.state.session = session
        app.state.tools = [tool.name for tool in (await session.list_tools()).tools]
        app.state.br = boto3.client(
            "bedrock-runtime",
            region_name="us-east-1",
            config=Config(connect_timeout=4, read_timeout=22, retries={"mode": "adaptive", "total_max_attempts": 2}),
        )
        assert len(app.state.tools) == 2
        yield


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None)


@app.get("/ping")
async def ping():
    return {"status": "Healthy", "server": SERVER, "tools": app.state.tools}


@app.get("/.well-known/agent-card.json")
async def agent_card():
    url = os.environ.get("AGENT_PATH_URL")
    if not url:
        url = "https://bedrock-agentcore.us-east-1.amazonaws.com"
    return card(ROLE, url)


async def plan(order):
    trace = []

    async def call(tool, **arguments):
        started = time.monotonic()
        reply = await app.state.session.call_tool(tool, arguments, read_timeout_seconds=5)
        if reply.is_error:
            raise RuntimeError("MCP tool failed")
        out = reply.structured_content
        if out is None:
            out = json.loads(reply.content[0].text)
        trace.append(
            {"name": tool, "input": arguments, "output": out, "ms": round((time.monotonic() - started) * 1000, 1)}
        )
        return out

    sku, qty = order.sku, order.quantity
    if sku not in PRODUCTS:
        raise HTTPException(422)
    if int(time.time()) >= int(os.environ["EXPIRES"]):
        raise HTTPException(410, "This demo has ended")
    model = os.environ["MODEL_ID"]
    # Only the two tools actually negotiated on this server can be used.
    # The first lookup establishes the facts for the subsequent calculation.
    first = {
        "stock": "available_stock",
        "freight": "pack_order",
        "margin": "unit_economics",
        "supply": "demand_forecast",
    }[ROLE]
    follow = next(name for name in app.state.tools if name != first)
    args = {"sku": sku}
    if ROLE in ("freight", "supply"):
        args["quantity"] = qty
    a = await call(first, **args)
    context = {"role": ROLES[ROLE][0], "request": ROLES[ROLE][3], "order": order.model_dump(), "observation": a}
    tool_config = {
        "tools": [
            {
                "toolSpec": {
                    "name": follow,
                    "description": ROLES[ROLE][1] + " Use the validated order and observed data on this server.",
                    "inputSchema": {"json": {"type": "object", "properties": {}, "required": []}},
                }
            }
        ],
        "toolChoice": {"any": {}},
    }
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "text": "Use your calculation tool, then give a specific action in one sentence. This is a quote only. Do not claim to have executed any transaction. "
                    + json.dumps(context)
                }
            ],
        }
    ]

    async def converse(history, **kwargs):
        return await asyncio.to_thread(
            app.state.br.converse,
            modelId=model,
            messages=history,
            inferenceConfig={"maxTokens": 180, "temperature": 0.1},
            **kwargs,
        )

    choice = await converse(messages, toolConfig=tool_config)
    turn = choice["output"]["message"]
    requests = [part["toolUse"] for part in turn["content"] if "toolUse" in part]
    if (
        choice["stopReason"] != "tool_use"
        or len(requests) != 1
        or requests[0]["name"] != follow
        or requests[0]["input"] != {}
    ):
        raise HTTPException(502, "Bedrock did not request the expected MCP tool")
    if ROLE == "stock":
        b = await call("allocate_units", sku=sku, quantity=qty)
        gap = max(0, qty - a["available"])
        title = f"Short by {gap} units" if gap else f"All {qty} units available"
        action = "Ship " + ", ".join(f"{n} from {site}" for site, n in b["allocation"].items()) + "."
        action += f" Backorder the remaining {gap}." if gap else f" {a['available'] - qty} units will remain."
    elif ROLE == "freight":
        b = await call("compare_rates", cartons=a["cartons"], kg=a["kg"], days=order.days)
        q = b["best"]
        title = f"{q['service']} · ${q['usd']:,.2f}"
        action = f"Send {a['cartons']} carton(s) weighing {a['kg']} kg in total. Expected arrival {q['arrival']}. This is the lowest rate inside the {order.days}-day window."
    elif ROLE == "margin":
        b = await call("evaluate_discount", sku=sku, quantity=qty, discount=order.discount)
        limit = b["max_discount_pct"]
        title = f"{b['margin_pct']}% margin · " + ("within policy" if order.discount <= limit else "below target")
        action = f"Contribution is ${b['contribution_usd']:,.2f}. Limit the discount to {limit}% to protect the {a['floor_pct']}% floor."
    else:
        b = await call("size_reorder", **{k: a[k] for k in ("net_units", "daily_units", "lead_days")})
        title = f"Reorder {b['units']} units" if b["units"] else "No reorder needed"
        action = f"Stock covers {a['days_left']} days after this order. Lead time is {a['lead_days']} days. Target {b['target']} units including {b['reserve']} in reserve."
    messages.extend(
        [
            turn,
            {
                "role": "user",
                "content": [
                    {
                        "toolResult": {
                            "toolUseId": requests[0]["toolUseId"],
                            "content": [{"json": b}],
                            "status": "success",
                        }
                    }
                ],
            },
        ]
    )
    result = await converse(messages, toolConfig={"tools": tool_config["tools"], "toolChoice": {"auto": {}}})
    output = result["output"]["message"]["content"]
    summary = " ".join(x["text"] for x in output if "text" in x).strip()
    if result["stopReason"] != "end_turn" or not summary:
        raise HTTPException(502, "No final Bedrock answer")
    usage = [item["usage"] for item in (choice, result)]
    return {
        "role": ROLE,
        "headline": title,
        "answer": summary,
        "calculation": action,
        "trace": trace,
        "server": SERVER,
        "engine": model,
        "tokens": sum(x["totalTokens"] for x in usage),
        "requestIds": [x["ResponseMetadata"]["RequestId"] for x in (choice, result)],
    }


@app.post("/")
async def invoke(data: dict):
    try:
        if data["method"] != "message/send":
            raise ValueError
        order = Order.model_validate_json(data["params"]["message"]["parts"][0]["text"])
    except (IndexError, ValueError, KeyError, TypeError):
        raise HTTPException(422) from None
    async with asyncio.timeout(100):
        run = await plan(order)
    return {
        "jsonrpc": "2.0",
        "id": data["id"],
        "result": {
            "kind": "message",
            "role": "agent",
            "messageId": uuid.uuid4().hex,
            "parts": [{"kind": "text", "text": json.dumps(run)}],
        },
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=9000, access_log=False, log_level="warning")
