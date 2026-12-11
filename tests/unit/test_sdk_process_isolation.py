from __future__ import annotations

import json
import os
from typing import Final

import pytest

from tests.test_litellm_rust.support.child_interpreter import run_child_interpreter

_CHILD_TIMEOUT: Final = 120.0


def _child_env() -> dict[str, str]:
    return {**os.environ, "LITELLM_LOCAL_MODEL_COST_MAP": "True"}


def _run_isolated(script: str) -> dict[str, object]:
    result: Final = run_child_interpreter(script, env=_child_env(), timeout=_CHILD_TIMEOUT)
    assert result.returncode == 0, f"child exited {result.returncode}\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    last_line: Final = result.stdout.strip().splitlines()[-1]
    parsed: Final[dict[str, object]] = json.loads(last_line)
    return parsed


FIRST_CALL_SCENARIOS: Final[tuple[tuple[str, str, dict[str, object]], ...]] = (
    (
        "completion",
        (
            "import json, litellm\n"
            "resp = litellm.completion(\n"
            "    model='gpt-4o-mini',\n"
            "    messages=[{'role': 'user', 'content': 'hi'}],\n"
            "    mock_response='fresh-completion',\n"
            ")\n"
            "print(json.dumps({'content': resp.choices[0].message.content}))\n"
        ),
        {"content": "fresh-completion"},
    ),
    (
        "acompletion",
        (
            "import asyncio, json, litellm\n"
            "async def main():\n"
            "    resp = await litellm.acompletion(\n"
            "        model='gpt-4o-mini',\n"
            "        messages=[{'role': 'user', 'content': 'hi'}],\n"
            "        mock_response='fresh-acompletion',\n"
            "    )\n"
            "    return {'content': resp.choices[0].message.content}\n"
            "print(json.dumps(asyncio.run(main())))\n"
        ),
        {"content": "fresh-acompletion"},
    ),
    (
        "embedding",
        (
            "import json, httpx, respx, litellm\n"
            "payload = {\n"
            "    'object': 'list',\n"
            "    'data': [{'object': 'embedding', 'embedding': [0.25, 0.5, 0.75], 'index': 0}],\n"
            "    'model': 'text-embedding-3-small',\n"
            "    'usage': {'prompt_tokens': 3, 'total_tokens': 3},\n"
            "}\n"
            "with respx.mock(assert_all_called=True) as mock_router:\n"
            "    mock_router.post('https://api.openai.com/v1/embeddings').mock(\n"
            "        return_value=httpx.Response(200, json=payload)\n"
            "    )\n"
            "    resp = litellm.embedding(\n"
            "        model='text-embedding-3-small',\n"
            "        input=['hello'],\n"
            "        api_key='test-embed-key',\n"
            "    )\n"
            "print(json.dumps({'embedding': resp.data[0]['embedding']}))\n"
        ),
        {"embedding": [0.25, 0.5, 0.75]},
    ),
    (
        "text_completion",
        (
            "import json, httpx, respx, litellm\n"
            "payload = {\n"
            "    'id': 'cmpl-fresh-1',\n"
            "    'object': 'text_completion',\n"
            "    'created': 1700000000,\n"
            "    'model': 'gpt-3.5-turbo-instruct',\n"
            "    'choices': [{'text': 'fresh-text', 'index': 0, 'logprobs': None, 'finish_reason': 'stop'}],\n"
            "    'usage': {'prompt_tokens': 4, 'completion_tokens': 2, 'total_tokens': 6},\n"
            "}\n"
            "with respx.mock(assert_all_called=True) as mock_router:\n"
            "    mock_router.post('https://api.openai.com/v1/completions').mock(\n"
            "        return_value=httpx.Response(200, json=payload)\n"
            "    )\n"
            "    resp = litellm.text_completion(\n"
            "        model='gpt-3.5-turbo-instruct',\n"
            "        prompt='Say hi',\n"
            "        api_key='test-text-key',\n"
            "    )\n"
            "print(json.dumps({'text': resp.choices[0].text}))\n"
        ),
        {"text": "fresh-text"},
    ),
    (
        "responses",
        (
            "import json, httpx, respx, litellm\n"
            "payload = {\n"
            "    'id': 'resp_fresh_1',\n"
            "    'object': 'response',\n"
            "    'created_at': 1700000000,\n"
            "    'status': 'completed',\n"
            "    'model': 'gpt-4o-mini',\n"
            "    'output': [\n"
            "        {\n"
            "            'id': 'msg_fresh_1',\n"
            "            'type': 'message',\n"
            "            'status': 'completed',\n"
            "            'role': 'assistant',\n"
            "            'content': [{'type': 'output_text', 'text': 'fresh-responses', 'annotations': []}],\n"
            "        }\n"
            "    ],\n"
            "    'usage': {'input_tokens': 5, 'output_tokens': 3, 'total_tokens': 8},\n"
            "}\n"
            "with respx.mock(assert_all_called=True) as mock_router:\n"
            "    mock_router.post('https://api.openai.com/v1/responses').mock(\n"
            "        return_value=httpx.Response(200, json=payload)\n"
            "    )\n"
            "    resp = litellm.responses(\n"
            "        model='gpt-4o-mini',\n"
            "        input='hello',\n"
            "        api_key='test-responses-key',\n"
            "    )\n"
            "print(json.dumps({'has_resp_id': resp.id.startswith('resp_'), 'text': resp.output[0].content[0].text}))\n"
        ),
        {"has_resp_id": True, "text": "fresh-responses"},
    ),
    (
        "anthropic_messages",
        (
            "import asyncio, http.server, json, threading, litellm\n"
            "payload = json.dumps({\n"
            "    'id': 'msg_fresh_anthropic_1',\n"
            "    'type': 'message',\n"
            "    'role': 'assistant',\n"
            "    'model': 'claude-sonnet-4-20250514',\n"
            "    'content': [{'type': 'text', 'text': 'fresh-anthropic'}],\n"
            "    'stop_reason': 'end_turn',\n"
            "    'stop_sequence': None,\n"
            "    'usage': {'input_tokens': 7, 'output_tokens': 3},\n"
            "}).encode('utf-8')\n"
            "class Handler(http.server.BaseHTTPRequestHandler):\n"
            "    def do_POST(self):\n"
            "        length = int(self.headers.get('content-length', '0'))\n"
            "        if length:\n"
            "            self.rfile.read(length)\n"
            "        self.send_response(200)\n"
            "        self.send_header('content-type', 'application/json')\n"
            "        self.send_header('content-length', str(len(payload)))\n"
            "        self.end_headers()\n"
            "        self.wfile.write(payload)\n"
            "    def log_message(self, format, *args):\n"
            "        return None\n"
            "server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Handler)\n"
            "thread = threading.Thread(target=server.serve_forever, daemon=True)\n"
            "thread.start()\n"
            "async def main():\n"
            "    try:\n"
            "        resp = await litellm.anthropic_messages(\n"
            "            model='anthropic/claude-sonnet-4-20250514',\n"
            "            messages=[{'role': 'user', 'content': 'hi'}],\n"
            "            max_tokens=32,\n"
            "            api_key='test-anthropic-key',\n"
            "            api_base=f'http://127.0.0.1:{server.server_port}',\n"
            "        )\n"
            "    finally:\n"
            "        server.shutdown()\n"
            "        server.server_close()\n"
            "    text = resp['content'][0]['text'] if isinstance(resp, dict) else resp.content[0].text\n"
            "    return {'text': text}\n"
            "print(json.dumps(asyncio.run(main())))\n"
        ),
        {"text": "fresh-anthropic"},
    ),
    (
        "Router",
        (
            "import json, litellm\n"
            "router = litellm.Router(\n"
            "    model_list=[\n"
            "        {\n"
            "            'model_name': 'test-group',\n"
            "            'litellm_params': {'model': 'gpt-4o-mini', 'api_key': 'test-router-key'},\n"
            "        }\n"
            "    ]\n"
            ")\n"
            "resp = router.completion(\n"
            "    model='test-group',\n"
            "    messages=[{'role': 'user', 'content': 'hi'}],\n"
            "    mock_response='fresh-router',\n"
            ")\n"
            "print(json.dumps({'content': resp.choices[0].message.content}))\n"
        ),
        {"content": "fresh-router"},
    ),
    (
        "get_llm_provider",
        (
            "import json, litellm\n"
            "model, provider, _, _ = litellm.get_llm_provider('anthropic/claude-sonnet-4-20250514')\n"
            "print(json.dumps({'model': model, 'provider': provider}))\n"
        ),
        {"model": "claude-sonnet-4-20250514", "provider": "anthropic"},
    ),
    (
        "get_model_info",
        (
            "import json, litellm\n"
            "info = litellm.get_model_info(model='gpt-4o-mini')\n"
            "print(json.dumps({'provider': info['litellm_provider'], 'has_max_tokens': info['max_tokens'] is not None}))\n"
        ),
        {"provider": "openai", "has_max_tokens": True},
    ),
    (
        "token_counter",
        (
            "import json, litellm\n"
            "count = litellm.token_counter(model='gpt-4o-mini', text='hello world from fresh interpreter')\n"
            "print(json.dumps({'positive': isinstance(count, int) and count > 0}))\n"
        ),
        {"positive": True},
    ),
    (
        "completion_cost",
        (
            "import json, litellm\n"
            "cost = litellm.completion_cost(model='gpt-4o-mini', prompt='hello', completion='world')\n"
            "print(json.dumps({'positive': isinstance(cost, float) and cost > 0.0}))\n"
        ),
        {"positive": True},
    ),
    (
        "encode",
        (
            "import json, litellm\n"
            "tokens = litellm.encode(model='gpt-4o-mini', text='hello world')\n"
            "print(json.dumps({'non_empty_ints': len(tokens) > 0 and all(isinstance(t, int) for t in tokens)}))\n"
        ),
        {"non_empty_ints": True},
    ),
    (
        "decode",
        (
            "import json, litellm\n"
            "text = litellm.decode(model='gpt-4o-mini', tokens=[15339, 1917])\n"
            "print(json.dumps({'is_non_empty_str': isinstance(text, str) and len(text) > 0}))\n"
        ),
        {"is_non_empty_str": True},
    ),
    (
        "validate_environment",
        (
            "import json, os, litellm\n"
            "os.environ['OPENAI_API_KEY'] = 'test-validate-env-key'\n"
            "res = litellm.validate_environment(model='gpt-4o-mini')\n"
            "print(json.dumps({'keys_in_environment': res['keys_in_environment'], 'missing': res['missing_keys']}))\n"
        ),
        {"keys_in_environment": True, "missing": []},
    ),
    (
        "register_model",
        (
            "import json, litellm\n"
            "litellm.register_model({\n"
            "    'openai/fresh-registered-model': {\n"
            "        'max_tokens': 2048,\n"
            "        'input_cost_per_token': 0.0005,\n"
            "        'output_cost_per_token': 0.001,\n"
            "        'litellm_provider': 'openai',\n"
            "        'mode': 'chat',\n"
            "    }\n"
            "})\n"
            "info = litellm.get_model_info(model='openai/fresh-registered-model')\n"
            "print(json.dumps({\n"
            "    'input_cost': info['input_cost_per_token'],\n"
            "    'output_cost': info['output_cost_per_token'],\n"
            "    'provider': info['litellm_provider'],\n"
            "}))\n"
        ),
        {"input_cost": 0.0005, "output_cost": 0.001, "provider": "openai"},
    ),
)


@pytest.mark.parametrize(
    ("entry_point", "script", "expected"),
    FIRST_CALL_SCENARIOS,
    ids=[case[0] for case in FIRST_CALL_SCENARIOS],
)
def test_entry_point_succeeds_as_first_call_in_fresh_interpreter(
    entry_point: str,
    script: str,
    expected: dict[str, object],
) -> None:
    actual: Final = _run_isolated(script)
    assert actual == expected, f"unexpected result for fresh-interpreter {entry_point}: {actual}"


def test_concurrent_first_calls_from_threads_succeed_without_race_or_deadlock() -> None:
    script: Final = (
        "import concurrent.futures, json, threading, litellm\n"
        "worker_count = 8\n"
        "barrier = threading.Barrier(worker_count)\n"
        "def run_worker(idx: int) -> dict[str, object]:\n"
        "    barrier.wait()\n"
        "    if idx % 4 == 0:\n"
        "        resp = litellm.completion(\n"
        "            model='gpt-4o-mini',\n"
        "            messages=[{'role': 'user', 'content': f'thread-{idx}'}],\n"
        "            mock_response=f'reply-{idx}',\n"
        "        )\n"
        "        return {'kind': 'completion', 'val': resp.choices[0].message.content}\n"
        "    if idx % 4 == 1:\n"
        "        count = litellm.token_counter(model='gpt-4o-mini', text=f'hello thread {idx}')\n"
        "        return {'kind': 'token_counter', 'val': count > 0}\n"
        "    if idx % 4 == 2:\n"
        "        cost = litellm.completion_cost(model='gpt-4o-mini', prompt='hi', completion='there')\n"
        "        return {'kind': 'completion_cost', 'val': cost > 0.0}\n"
        "    router = litellm.Router(\n"
        "        model_list=[{'model_name': 'g', 'litellm_params': {'model': 'gpt-4o-mini', 'api_key': 'test-k'}}]\n"
        "    )\n"
        "    return {'kind': 'router', 'val': len(router.model_list)}\n"
        "with concurrent.futures.ThreadPoolExecutor(max_workers=worker_count) as pool:\n"
        "    results = list(pool.map(run_worker, range(worker_count)))\n"
        "print(json.dumps({'count': len(results), 'results': results}))\n"
    )
    output: Final = _run_isolated(script)
    assert output["count"] == 8
    assert output["results"] == [
        {"kind": "completion", "val": "reply-0"},
        {"kind": "token_counter", "val": True},
        {"kind": "completion_cost", "val": True},
        {"kind": "router", "val": 1},
        {"kind": "completion", "val": "reply-4"},
        {"kind": "token_counter", "val": True},
        {"kind": "completion_cost", "val": True},
        {"kind": "router", "val": 1},
    ]


def test_concurrent_first_calls_from_asyncio_tasks_succeed_without_race() -> None:
    script: Final = (
        "import asyncio, json, litellm\n"
        "async def run_task(idx: int) -> dict[str, object]:\n"
        "    resp = await litellm.acompletion(\n"
        "        model='gpt-4o-mini',\n"
        "        messages=[{'role': 'user', 'content': f'task-{idx}'}],\n"
        "        mock_response=f'async-reply-{idx}',\n"
        "    )\n"
        "    tokens = litellm.encode(model='gpt-4o-mini', text=f'task-{idx}')\n"
        "    decoded = litellm.decode(model='gpt-4o-mini', tokens=tokens)\n"
        "    return {'content': resp.choices[0].message.content, 'roundtrip': decoded}\n"
        "async def main() -> list[dict[str, object]]:\n"
        "    return await asyncio.gather(*(run_task(i) for i in range(8)))\n"
        "results = asyncio.run(main())\n"
        "print(json.dumps({'count': len(results), 'results': results}))\n"
    )
    output: Final = _run_isolated(script)
    assert output["count"] == 8
    assert output["results"] == [
        {"content": f"async-reply-{idx}", "roundtrip": f"task-{idx}"}
        for idx in range(8)
    ]
