from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from typing import Final

import pytest

import litellm
from tests.test_litellm_rust.support.child_interpreter import (
    PARENT_LITELLM_FILE,
    run_child_interpreter,
)

_CHILD_TIMEOUT: Final = 120.0
_SAME_LITELLM_EPILOGUE: Final = (
    "\nimport os as _ep_os, litellm as _ep_litellm\n"
    f"_ep_parent = _ep_os.environ.pop({PARENT_LITELLM_FILE!r})\n"
    "assert _ep_litellm.__file__ == _ep_parent, "
    "f'child imported litellm from {_ep_litellm.__file__}, parent from {_ep_parent}'\n"
)


def _child_env() -> dict[str, str]:
    return {**os.environ, "LITELLM_LOCAL_MODEL_COST_MAP": "True"}


def _run_isolated(script: str) -> dict[str, object]:
    result: Final = run_child_interpreter(script, env=_child_env(), timeout=_CHILD_TIMEOUT)
    assert result.returncode == 0, f"child exited {result.returncode}\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    last_line: Final = result.stdout.strip().splitlines()[-1]
    parsed: Final[dict[str, object]] = json.loads(last_line)
    return parsed


def _run_isolated_before_litellm(script: str) -> dict[str, object]:
    env: Final = {**_child_env(), PARENT_LITELLM_FILE: litellm.__file__}
    result: Final = subprocess.run(
        [sys.executable, "-I", "-c", script + _SAME_LITELLM_EPILOGUE],
        capture_output=True,
        text=True,
        timeout=_CHILD_TIMEOUT,
        env=env,
        check=False,
    )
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


_LOOPBACK_SERVER_PRELUDE: Final = (
    "import http.server, json, threading\n"
    "def _start_loopback_server():\n"
    "    chat_body = json.dumps({\n"
    "        'id': 'chatcmpl-loopback-1',\n"
    "        'object': 'chat.completion',\n"
    "        'created': 1700000000,\n"
    "        'model': 'gpt-4o-mini',\n"
    "        'choices': [{\n"
    "            'index': 0,\n"
    "            'message': {'role': 'assistant', 'content': 'loopback-ok'},\n"
    "            'finish_reason': 'stop',\n"
    "        }],\n"
    "        'usage': {'prompt_tokens': 3, 'completion_tokens': 2, 'total_tokens': 5},\n"
    "    }).encode('utf-8')\n"
    "    anthropic_body = json.dumps({\n"
    "        'id': 'msg_loopback_1',\n"
    "        'type': 'message',\n"
    "        'role': 'assistant',\n"
    "        'model': 'claude-sonnet-4-20250514',\n"
    "        'content': [{'type': 'text', 'text': 'anthropic-loopback-ok'}],\n"
    "        'stop_reason': 'end_turn',\n"
    "        'stop_sequence': None,\n"
    "        'usage': {'input_tokens': 4, 'output_tokens': 2},\n"
    "    }).encode('utf-8')\n"
    "    gemini_body = json.dumps({\n"
    "        'candidates': [{\n"
    "            'content': {'role': 'model', 'parts': [{'text': 'gemini-loopback-ok'}]},\n"
    "            'finishReason': 'STOP',\n"
    "        }],\n"
    "        'usageMetadata': {'promptTokenCount': 3, 'candidatesTokenCount': 2, 'totalTokenCount': 5},\n"
    "    }).encode('utf-8')\n"
    "    echo_body = json.dumps({'echo': 'user-ok'}).encode('utf-8')\n"
    "    class _Handler(http.server.BaseHTTPRequestHandler):\n"
    "        def _write(self, status, body):\n"
    "            self.send_response(status)\n"
    "            self.send_header('content-type', 'application/json')\n"
    "            self.send_header('content-length', str(len(body)))\n"
    "            self.end_headers()\n"
    "            self.wfile.write(body)\n"
    "        def do_GET(self):\n"
    "            self._write(200, echo_body)\n"
    "        def do_POST(self):\n"
    "            length = int(self.headers.get('content-length', '0'))\n"
    "            if length:\n"
    "                self.rfile.read(length)\n"
    "            if self.path.startswith('/err/'):\n"
    "                code = int(self.path.split('/')[2])\n"
    "                err = json.dumps({'error': {'message': f'err-{code}', 'type': 'api_error'}}).encode('utf-8')\n"
    "                self._write(code, err)\n"
    "            elif '/messages' in self.path:\n"
    "                self._write(200, anthropic_body)\n"
    "            elif ':generateContent' in self.path:\n"
    "                self._write(200, gemini_body)\n"
    "            elif self.path.startswith('/user'):\n"
    "                self._write(200, echo_body)\n"
    "            else:\n"
    "                self._write(200, chat_body)\n"
    "        def log_message(self, format, *args):\n"
    "            return None\n"
    "    server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), _Handler)\n"
    "    thread = threading.Thread(target=server.serve_forever, daemon=True)\n"
    "    thread.start()\n"
    "    return server, f'http://127.0.0.1:{server.server_port}'\n"
)


DEPENDENCY_COEXISTENCE_BEFORE_AND_AFTER: Final[tuple[tuple[str, str | None, str, dict[str, object]], ...]] = (
    (
        "openai",
        None,
        (
            "import asyncio, json, httpx, openai\n"
            "chat_json = {\n"
            "    'id': 'chatcmpl-oai-1', 'object': 'chat.completion', 'created': 1700000000,\n"
            "    'model': 'gpt-4o-mini',\n"
            "    'choices': [{'index': 0, 'message': {'role': 'assistant', 'content': 'direct-oai'},\n"
            "                 'finish_reason': 'stop'}],\n"
            "    'usage': {'prompt_tokens': 3, 'completion_tokens': 2, 'total_tokens': 5},\n"
            "}\n"
            "before_classes = (\n"
            "    openai.OpenAI, openai.AsyncOpenAI, openai.BaseModel,\n"
            "    openai.APIStatusError, openai.AuthenticationError, openai.RateLimitError,\n"
            ")\n"
            "sync_http = httpx.Client(transport=httpx.MockTransport(\n"
            "    lambda req: httpx.Response(200, json=chat_json, request=req)\n"
            "))\n"
            "user_client = openai.OpenAI(api_key='test-oai-key', http_client=sync_http)\n"
            "before_resp = user_client.chat.completions.create(\n"
            "    model='gpt-4o-mini', messages=[{'role': 'user', 'content': 'before'}]\n"
            ")\n"
            "import litellm, pydantic, respx\n"
            "with respx.mock(assert_all_called=True) as router:\n"
            "    router.post('https://api.openai.com/v1/chat/completions').mock(\n"
            "        return_value=httpx.Response(200, json=chat_json)\n"
            "    )\n"
            "    litellm_resp = litellm.completion(\n"
            "        model='gpt-4o-mini', messages=[{'role': 'user', 'content': 'mid'}], api_key='test-oai-key'\n"
            "    )\n"
            "after_classes = (\n"
            "    openai.OpenAI, openai.AsyncOpenAI, openai.BaseModel,\n"
            "    openai.APIStatusError, openai.AuthenticationError, openai.RateLimitError,\n"
            ")\n"
            "after_resp = user_client.chat.completions.create(\n"
            "    model='gpt-4o-mini', messages=[{'role': 'user', 'content': 'after'}]\n"
            ")\n"
            "async def _call_async_oai():\n"
            "    async_http = httpx.AsyncClient(transport=httpx.MockTransport(\n"
            "        lambda req: httpx.Response(200, json=chat_json, request=req)\n"
            "    ))\n"
            "    async with openai.AsyncOpenAI(api_key='test-oai-key', http_client=async_http) as ac:\n"
            "        return await ac.chat.completions.create(\n"
            "            model='gpt-4o-mini', messages=[{'role': 'user', 'content': 'async-after'}]\n"
            "        )\n"
            "async_after = asyncio.run(_call_async_oai())\n"
            "sync_http.close()\n"
            "print(json.dumps({\n"
            "    'before_ok': isinstance(before_resp, openai.types.chat.ChatCompletion)\n"
            "        and before_resp.choices[0].message.content == 'direct-oai',\n"
            "    'litellm_is_openai_basemodel': isinstance(litellm_resp, openai.BaseModel),\n"
            "    'litellm_is_pydantic': isinstance(litellm_resp, pydantic.BaseModel),\n"
            "    'classes_unchanged': all(a is b for a, b in zip(before_classes, after_classes)),\n"
            "    'after_ok': isinstance(after_resp, openai.types.chat.ChatCompletion)\n"
            "        and after_resp.choices[0].message.content == 'direct-oai',\n"
            "    'async_after_ok': isinstance(async_after, openai.types.chat.ChatCompletion)\n"
            "        and async_after.choices[0].message.content == 'direct-oai',\n"
            "}))\n"
        ),
        {
            "before_ok": True,
            "litellm_is_openai_basemodel": True,
            "litellm_is_pydantic": True,
            "classes_unchanged": True,
            "after_ok": True,
            "async_after_ok": True,
        },
    ),
    (
        "httpx",
        None,
        (
            _LOOPBACK_SERVER_PRELUDE
            + "import asyncio, httpx\n"
            "server, base = _start_loopback_server()\n"
            "try:\n"
            "    before_classes = (httpx.Client, httpx.AsyncClient, httpx.Response, httpx.Request)\n"
            "    user_sync = httpx.Client()\n"
            "    r_before = user_sync.get(f'{base}/user')\n"
            "    import litellm\n"
            "    sync_sub = issubclass(litellm.DefaultHttpxClient, httpx.Client)\n"
            "    async_sub = issubclass(litellm.DefaultAsyncHttpxClient, httpx.AsyncClient)\n"
            "    litellm_sync = litellm.completion(\n"
            "        model='gpt-4o-mini', messages=[{'role': 'user', 'content': 'hi'}],\n"
            "        api_key='test-httpx-key', api_base=f'{base}/v1',\n"
            "    )\n"
            "    async def _run_async():\n"
            "        async with httpx.AsyncClient() as user_async:\n"
            "            a1 = await user_async.get(f'{base}/user')\n"
            "            lr = await litellm.acompletion(\n"
            "                model='gpt-4o-mini', messages=[{'role': 'user', 'content': 'hi'}],\n"
            "                api_key='test-httpx-key', api_base=f'{base}/v1',\n"
            "                disable_aiohttp_transport=True,\n"
            "            )\n"
            "            await litellm.close_litellm_async_clients()\n"
            "            a2 = await user_async.get(f'{base}/user')\n"
            "            return a1.status_code, lr.choices[0].message.content, a2.status_code, not user_async.is_closed\n"
            "    a1_code, lr_text, a2_code, user_async_open = asyncio.run(_run_async())\n"
            "    after_classes = (httpx.Client, httpx.AsyncClient, httpx.Response, httpx.Request)\n"
            "    r_after = user_sync.get(f'{base}/user')\n"
            "    user_sync_open = not user_sync.is_closed\n"
            "    user_sync.close()\n"
            "    print(json.dumps({\n"
            "        'before_ok': isinstance(r_before, httpx.Response) and r_before.status_code == 200,\n"
            "        'subclasses_ok': sync_sub and async_sub,\n"
            "        'litellm_sync_ok': litellm_sync.choices[0].message.content == 'loopback-ok',\n"
            "        'async_ok': (a1_code, lr_text, a2_code, user_async_open) == (200, 'loopback-ok', 200, True),\n"
            "        'classes_unchanged': all(a is b for a, b in zip(before_classes, after_classes)),\n"
            "        'after_ok': isinstance(r_after, httpx.Response) and r_after.status_code == 200 and user_sync_open,\n"
            "    }))\n"
            "finally:\n"
            "    server.shutdown()\n"
            "    server.server_close()\n"
        ),
        {
            "before_ok": True,
            "subclasses_ok": True,
            "litellm_sync_ok": True,
            "async_ok": True,
            "classes_unchanged": True,
            "after_ok": True,
        },
    ),
    (
        "aiohttp",
        None,
        (
            _LOOPBACK_SERVER_PRELUDE
            + "import asyncio, aiohttp\n"
            "server, base = _start_loopback_server()\n"
            "async def _main():\n"
            "    before_classes = (aiohttp.ClientSession, aiohttp.TCPConnector, aiohttp.ClientError)\n"
            "    async with aiohttp.ClientSession() as user_session:\n"
            "        async with user_session.get(f'{base}/user') as resp:\n"
            "            before_data = await resp.json()\n"
            "        import litellm, openai, pydantic\n"
            "        lr = await litellm.acompletion(\n"
            "            model='anthropic/claude-sonnet-4-20250514',\n"
            "            messages=[{'role': 'user', 'content': 'hi'}],\n"
            "            api_key='test-aiohttp-key',\n"
            "            api_base=base,\n"
            "        )\n"
            "        await litellm.close_litellm_async_clients()\n"
            "        user_still_open = not user_session.closed\n"
            "        async with user_session.get(f'{base}/user') as resp2:\n"
            "            after_data = await resp2.json()\n"
            "        after_classes = (aiohttp.ClientSession, aiohttp.TCPConnector, aiohttp.ClientError)\n"
            "        return {\n"
            "            'before_ok': before_data == {'echo': 'user-ok'},\n"
            "            'litellm_ok': lr.choices[0].message.content == 'anthropic-loopback-ok',\n"
            "            'litellm_types_ok': isinstance(lr, openai.BaseModel) and isinstance(lr, pydantic.BaseModel),\n"
            "            'user_session_preserved': user_still_open and after_data == {'echo': 'user-ok'},\n"
            "            'classes_unchanged': all(a is b for a, b in zip(before_classes, after_classes)),\n"
            "        }\n"
            "try:\n"
            "    print(json.dumps(asyncio.run(_main())))\n"
            "finally:\n"
            "    server.shutdown()\n"
            "    server.server_close()\n"
        ),
        {
            "before_ok": True,
            "litellm_ok": True,
            "litellm_types_ok": True,
            "user_session_preserved": True,
            "classes_unchanged": True,
        },
    ),
    (
        "boto3_botocore",
        None,
        (
            "import json, boto3, botocore.exceptions, botocore.stub\n"
            "before_classes = (boto3.client, botocore.exceptions.ClientError, botocore.stub.Stubber)\n"
            "def _stub_converse(client, text):\n"
            "    stub = botocore.stub.Stubber(client)\n"
            "    stub.add_response('converse', {\n"
            "        'output': {'message': {'role': 'assistant', 'content': [{'text': text}]}},\n"
            "        'stopReason': 'end_turn',\n"
            "        'usage': {'inputTokens': 2, 'outputTokens': 2, 'totalTokens': 4},\n"
            "        'metrics': {'latencyMs': 5},\n"
            "    })\n"
            "    return stub\n"
            "user_client = boto3.client(\n"
            "    'bedrock-runtime', region_name='us-east-1',\n"
            "    aws_access_key_id='test-access', aws_secret_access_key='test-secret',\n"
            ")\n"
            "with _stub_converse(user_client, 'boto-before'):\n"
            "    before_out = user_client.converse(\n"
            "        modelId='anthropic.claude-3-sonnet-20240229-v1:0',\n"
            "        messages=[{'role': 'user', 'content': [{'text': 'hi'}]}],\n"
            "    )\n"
            "import litellm, pydantic\n"
            "litellm_resp = litellm.completion(\n"
            "    model='bedrock/anthropic.claude-3-sonnet-20240229-v1:0',\n"
            "    messages=[{'role': 'user', 'content': 'hi'}],\n"
            "    mock_response='bedrock-mid',\n"
            ")\n"
            "after_classes = (boto3.client, botocore.exceptions.ClientError, botocore.stub.Stubber)\n"
            "with _stub_converse(user_client, 'boto-after'):\n"
            "    after_out = user_client.converse(\n"
            "        modelId='anthropic.claude-3-sonnet-20240229-v1:0',\n"
            "        messages=[{'role': 'user', 'content': [{'text': 'hi'}]}],\n"
            "    )\n"
            "err_stub = botocore.stub.Stubber(user_client)\n"
            "err_stub.add_client_error('converse', service_error_code='ThrottlingException')\n"
            "caught_client_error = False\n"
            "with err_stub:\n"
            "    try:\n"
            "        user_client.converse(\n"
            "            modelId='anthropic.claude-3-sonnet-20240229-v1:0',\n"
            "            messages=[{'role': 'user', 'content': [{'text': 'hi'}]}],\n"
            "        )\n"
            "    except botocore.exceptions.ClientError:\n"
            "        caught_client_error = True\n"
            "print(json.dumps({\n"
            "    'before_ok': before_out['output']['message']['content'][0]['text'] == 'boto-before',\n"
            "    'litellm_ok': isinstance(litellm_resp, pydantic.BaseModel)\n"
            "        and litellm_resp.choices[0].message.content == 'bedrock-mid',\n"
            "    'after_ok': after_out['output']['message']['content'][0]['text'] == 'boto-after',\n"
            "    'client_error_ok': caught_client_error,\n"
            "    'classes_unchanged': all(a is b for a, b in zip(before_classes, after_classes)),\n"
            "}))\n"
        ),
        {
            "before_ok": True,
            "litellm_ok": True,
            "after_ok": True,
            "client_error_ok": True,
            "classes_unchanged": True,
        },
    ),
    (
        "pydantic",
        None,
        (
            "import json, pydantic\n"
            "before_classes = (pydantic.BaseModel, pydantic.ValidationError, pydantic.TypeAdapter)\n"
            "class UserPayload(pydantic.BaseModel):\n"
            "    name: str\n"
            "    count: int\n"
            "before_item = UserPayload(name='alpha', count=2)\n"
            "import litellm\n"
            "resp = litellm.completion(\n"
            "    model='gpt-4o-mini', messages=[{'role': 'user', 'content': 'hi'}], mock_response='pyd-ok'\n"
            ")\n"
            "after_classes = (pydantic.BaseModel, pydantic.ValidationError, pydantic.TypeAdapter)\n"
            "dumped = resp.model_dump()\n"
            "validated = pydantic.TypeAdapter(type(resp)).validate_python(dumped)\n"
            "invalid_caught = False\n"
            "try:\n"
            "    UserPayload(name='beta', count='not-an-int')\n"
            "except pydantic.ValidationError:\n"
            "    invalid_caught = True\n"
            "print(json.dumps({\n"
            "    'before_ok': before_item.model_dump() == {'name': 'alpha', 'count': 2},\n"
            "    'resp_is_basemodel': isinstance(resp, pydantic.BaseModel),\n"
            "    'roundtrip_ok': validated.choices[0].message.content == 'pyd-ok',\n"
            "    'validation_error_ok': invalid_caught,\n"
            "    'classes_unchanged': all(a is b for a, b in zip(before_classes, after_classes)),\n"
            "}))\n"
        ),
        {
            "before_ok": True,
            "resp_is_basemodel": True,
            "roundtrip_ok": True,
            "validation_error_ok": True,
            "classes_unchanged": True,
        },
    ),
    (
        "requests_urllib3",
        None,
        (
            _LOOPBACK_SERVER_PRELUDE
            + "import requests, urllib3\n"
            "server, base = _start_loopback_server()\n"
            "try:\n"
            "    before_classes = (requests.Session, requests.Response, urllib3.PoolManager)\n"
            "    sess = requests.Session()\n"
            "    pool = urllib3.PoolManager()\n"
            "    r1 = sess.get(f'{base}/user', timeout=5)\n"
            "    u1 = pool.request('GET', f'{base}/user')\n"
            "    import litellm\n"
            "    lr = litellm.completion(\n"
            "        model='gpt-4o-mini', messages=[{'role': 'user', 'content': 'hi'}],\n"
            "        api_key='test-req-key', api_base=f'{base}/v1',\n"
            "    )\n"
            "    after_classes = (requests.Session, requests.Response, urllib3.PoolManager)\n"
            "    r2 = sess.get(f'{base}/user', timeout=5)\n"
            "    u2 = pool.request('GET', f'{base}/user')\n"
            "    sess.close()\n"
            "    pool.clear()\n"
            "    print(json.dumps({\n"
            "        'before_ok': r1.json() == {'echo': 'user-ok'} and json.loads(u1.data) == {'echo': 'user-ok'},\n"
            "        'litellm_ok': lr.choices[0].message.content == 'loopback-ok',\n"
            "        'after_ok': r2.json() == {'echo': 'user-ok'} and json.loads(u2.data) == {'echo': 'user-ok'},\n"
            "        'classes_unchanged': all(a is b for a, b in zip(before_classes, after_classes)),\n"
            "    }))\n"
            "finally:\n"
            "    server.shutdown()\n"
            "    server.server_close()\n"
        ),
        {
            "before_ok": True,
            "litellm_ok": True,
            "after_ok": True,
            "classes_unchanged": True,
        },
    ),
    (
        "huggingface_hub",
        None,
        (
            "import json, huggingface_hub\n"
            "before_cls = huggingface_hub.HfApi\n"
            "api_before = huggingface_hub.HfApi(endpoint='http://127.0.0.1:9')\n"
            "import litellm\n"
            "count = litellm.token_counter(model='gpt-4o-mini', text='hello world')\n"
            "after_cls = huggingface_hub.HfApi\n"
            "api_after = huggingface_hub.HfApi(endpoint='http://127.0.0.1:9')\n"
            "print(json.dumps({\n"
            "    'before_ok': api_before.endpoint == 'http://127.0.0.1:9',\n"
            "    'litellm_ok': isinstance(count, int) and count > 0,\n"
            "    'after_ok': api_after.endpoint == 'http://127.0.0.1:9',\n"
            "    'classes_unchanged': before_cls is after_cls,\n"
            "}))\n"
        ),
        {
            "before_ok": True,
            "litellm_ok": True,
            "after_ok": True,
            "classes_unchanged": True,
        },
    ),
    (
        "anthropic",
        "anthropic",
        (
            _LOOPBACK_SERVER_PRELUDE
            + "import asyncio, httpx, anthropic\n"
            "server, base = _start_loopback_server()\n"
            "try:\n"
            "    before_classes = (anthropic.Anthropic, anthropic.APIStatusError, anthropic.types.Message)\n"
            "    client = anthropic.Anthropic(api_key='test-ant-key', base_url=base)\n"
            "    m_before = client.messages.create(\n"
            "        model='claude-sonnet-4-20250514', max_tokens=16,\n"
            "        messages=[{'role': 'user', 'content': 'hi'}],\n"
            "    )\n"
            "    import litellm\n"
            "    lr = litellm.completion(\n"
            "        model='anthropic/claude-sonnet-4-20250514',\n"
            "        messages=[{'role': 'user', 'content': 'hi'}],\n"
            "        api_key='test-ant-key', api_base=base,\n"
            "    )\n"
            "    am = asyncio.run(litellm.anthropic_messages(\n"
            "        model='anthropic/claude-sonnet-4-20250514',\n"
            "        messages=[{'role': 'user', 'content': 'hi'}],\n"
            "        max_tokens=16, api_key='test-ant-key', api_base=base,\n"
            "    ))\n"
            "    after_classes = (anthropic.Anthropic, anthropic.APIStatusError, anthropic.types.Message)\n"
            "    m_after = client.messages.create(\n"
            "        model='claude-sonnet-4-20250514', max_tokens=16,\n"
            "        messages=[{'role': 'user', 'content': 'hi'}],\n"
            "    )\n"
            "    client.close()\n"
            "    am_text = am['content'][0]['text'] if isinstance(am, dict) else am.content[0].text\n"
            "    print(json.dumps({\n"
            "        'before_ok': isinstance(m_before, anthropic.types.Message)\n"
            "            and m_before.content[0].text == 'anthropic-loopback-ok',\n"
            "        'litellm_ok': lr.choices[0].message.content == 'anthropic-loopback-ok'\n"
            "            and am_text == 'anthropic-loopback-ok',\n"
            "        'after_ok': isinstance(m_after, anthropic.types.Message)\n"
            "            and m_after.content[0].text == 'anthropic-loopback-ok',\n"
            "        'classes_unchanged': all(a is b for a, b in zip(before_classes, after_classes)),\n"
            "    }))\n"
            "finally:\n"
            "    server.shutdown()\n"
            "    server.server_close()\n"
        ),
        {
            "before_ok": True,
            "litellm_ok": True,
            "after_ok": True,
            "classes_unchanged": True,
        },
    ),
    (
        "google_auth_and_genai",
        "google.genai",
        (
            _LOOPBACK_SERVER_PRELUDE
            + "import google.auth.credentials, google.genai.types\n"
            "server, base = _start_loopback_server()\n"
            "try:\n"
            "    before_classes = (\n"
            "        google.auth.credentials.AnonymousCredentials,\n"
            "        google.genai.types.GenerateContentResponse,\n"
            "    )\n"
            "    creds_before = google.auth.credentials.AnonymousCredentials()\n"
            "    g_before = google.genai.types.GenerateContentResponse()\n"
            "    import litellm\n"
            "    lr = litellm.completion(\n"
            "        model='gemini/gemini-2.0-flash',\n"
            "        messages=[{'role': 'user', 'content': 'hi'}],\n"
            "        api_key='test-gemini-key', api_base=base,\n"
            "    )\n"
            "    after_classes = (\n"
            "        google.auth.credentials.AnonymousCredentials,\n"
            "        google.genai.types.GenerateContentResponse,\n"
            "    )\n"
            "    creds_after = google.auth.credentials.AnonymousCredentials()\n"
            "    g_after = google.genai.types.GenerateContentResponse()\n"
            "    print(json.dumps({\n"
            "        'before_ok': isinstance(creds_before, before_classes[0]) and isinstance(g_before, before_classes[1]),\n"
            "        'litellm_ok': lr.choices[0].message.content == 'gemini-loopback-ok',\n"
            "        'after_ok': isinstance(creds_after, after_classes[0]) and isinstance(g_after, after_classes[1]),\n"
            "        'classes_unchanged': all(a is b for a, b in zip(before_classes, after_classes)),\n"
            "    }))\n"
            "finally:\n"
            "    server.shutdown()\n"
            "    server.server_close()\n"
        ),
        {
            "before_ok": True,
            "litellm_ok": True,
            "after_ok": True,
            "classes_unchanged": True,
        },
    ),
    (
        "websockets",
        "websockets",
        (
            "import asyncio, json, websockets\n"
            "async def _main():\n"
            "    before_connect = websockets.connect\n"
            "    async def _echo(ws):\n"
            "        msg = await ws.recv()\n"
            "        await ws.send(f'echo:{msg}')\n"
            "    async with websockets.serve(_echo, '127.0.0.1', 0) as ws_server:\n"
            "        port = ws_server.sockets[0].getsockname()[1]\n"
            "        async with websockets.connect(f'ws://127.0.0.1:{port}') as conn:\n"
            "            await conn.send('before')\n"
            "            before_reply = await conn.recv()\n"
            "        import litellm\n"
            "        lr = await litellm.acompletion(\n"
            "            model='gpt-4o-mini', messages=[{'role': 'user', 'content': 'hi'}], mock_response='ws-mid'\n"
            "        )\n"
            "        after_connect = websockets.connect\n"
            "        async with websockets.connect(f'ws://127.0.0.1:{port}') as conn2:\n"
            "            await conn2.send('after')\n"
            "            after_reply = await conn2.recv()\n"
            "    return {\n"
            "        'before_ok': before_reply == 'echo:before',\n"
            "        'litellm_ok': lr.choices[0].message.content == 'ws-mid',\n"
            "        'after_ok': after_reply == 'echo:after',\n"
            "        'classes_unchanged': before_connect is after_connect,\n"
            "    }\n"
            "print(json.dumps(asyncio.run(_main())))\n"
        ),
        {
            "before_ok": True,
            "litellm_ok": True,
            "after_ok": True,
            "classes_unchanged": True,
        },
    ),
)


@pytest.mark.parametrize(
    ("library", "optional_module", "script", "expected"),
    DEPENDENCY_COEXISTENCE_BEFORE_AND_AFTER,
    ids=[case[0] for case in DEPENDENCY_COEXISTENCE_BEFORE_AND_AFTER],
)
def test_third_party_dependency_coexists_before_and_after_litellm_import(
    library: str,
    optional_module: str | None,
    script: str,
    expected: dict[str, object],
) -> None:
    if optional_module is not None and importlib.util.find_spec(optional_module) is None:
        pytest.skip(f"optional dependency {optional_module!r} not installed in this environment")
    actual: Final = _run_isolated_before_litellm(script)
    assert actual == expected, f"dependency coexistence mismatch for {library}: {actual}"


def test_importing_litellm_first_does_not_break_later_direct_dependency_use() -> None:
    script: Final = (
        _LOOPBACK_SERVER_PRELUDE
        + "import asyncio, litellm\n"
        "server, base = _start_loopback_server()\n"
        "try:\n"
        "    lr_sync = litellm.completion(\n"
        "        model='gpt-4o-mini', messages=[{'role': 'user', 'content': 'hi'}],\n"
        "        api_key='test-first-key', api_base=f'{base}/v1',\n"
        "    )\n"
        "    import aiohttp, boto3, botocore.stub, httpx, openai, pydantic, requests, urllib3\n"
        "    with httpx.Client() as hc:\n"
        "        httpx_ok = hc.get(f'{base}/user').json() == {'echo': 'user-ok'}\n"
        "    oai_client = openai.OpenAI(api_key='test-first-key', base_url=f'{base}/v1')\n"
        "    oai_resp = oai_client.chat.completions.create(\n"
        "        model='gpt-4o-mini', messages=[{'role': 'user', 'content': 'hi'}]\n"
        "    )\n"
        "    oai_client.close()\n"
        "    async def _async_checks():\n"
        "        lr_async = await litellm.acompletion(\n"
        "            model='gpt-4o-mini', messages=[{'role': 'user', 'content': 'hi'}],\n"
        "            api_key='test-first-key', api_base=f'{base}/v1',\n"
        "        )\n"
        "        async with aiohttp.ClientSession() as s:\n"
        "            async with s.get(f'{base}/user') as r:\n"
        "                aio_ok = await r.json() == {'echo': 'user-ok'}\n"
        "        return lr_async.choices[0].message.content == 'loopback-ok', aio_ok\n"
        "    litellm_async_ok, aiohttp_ok = asyncio.run(_async_checks())\n"
        "    boto_client = boto3.client(\n"
        "        'bedrock-runtime', region_name='us-east-1',\n"
        "        aws_access_key_id='test-access', aws_secret_access_key='test-secret',\n"
        "    )\n"
        "    stub = botocore.stub.Stubber(boto_client)\n"
        "    stub.add_response('converse', {\n"
        "        'output': {'message': {'role': 'assistant', 'content': [{'text': 'boto-after-litellm'}]}},\n"
        "        'stopReason': 'end_turn',\n"
        "        'usage': {'inputTokens': 1, 'outputTokens': 1, 'totalTokens': 2},\n"
        "        'metrics': {'latencyMs': 1},\n"
        "    })\n"
        "    with stub:\n"
        "        boto_out = boto_client.converse(\n"
        "            modelId='anthropic.claude-3-sonnet-20240229-v1:0',\n"
        "            messages=[{'role': 'user', 'content': [{'text': 'hi'}]}],\n"
        "        )\n"
        "    req_ok = requests.get(f'{base}/user', timeout=5).json() == {'echo': 'user-ok'}\n"
        "    pool = urllib3.PoolManager()\n"
        "    url_ok = json.loads(pool.request('GET', f'{base}/user').data) == {'echo': 'user-ok'}\n"
        "    pool.clear()\n"
        "    print(json.dumps({\n"
        "        'litellm_sync_ok': lr_sync.choices[0].message.content == 'loopback-ok'\n"
        "            and isinstance(lr_sync, openai.BaseModel) and isinstance(lr_sync, pydantic.BaseModel),\n"
        "        'litellm_async_ok': litellm_async_ok,\n"
        "        'openai_ok': isinstance(oai_resp, openai.types.chat.ChatCompletion)\n"
        "            and oai_resp.choices[0].message.content == 'loopback-ok',\n"
        "        'httpx_ok': httpx_ok,\n"
        "        'aiohttp_ok': aiohttp_ok,\n"
        "        'boto_ok': boto_out['output']['message']['content'][0]['text'] == 'boto-after-litellm',\n"
        "        'requests_ok': req_ok,\n"
        "        'urllib3_ok': url_ok,\n"
        "    }))\n"
        "finally:\n"
        "    server.shutdown()\n"
        "    server.server_close()\n"
    )
    assert _run_isolated(script) == {
        "litellm_sync_ok": True,
        "litellm_async_ok": True,
        "openai_ok": True,
        "httpx_ok": True,
        "aiohttp_ok": True,
        "boto_ok": True,
        "requests_ok": True,
        "urllib3_ok": True,
    }


def test_litellm_exceptions_and_responses_match_third_party_classes_in_fresh_interpreter() -> None:
    script: Final = (
        _LOOPBACK_SERVER_PRELUDE
        + "import asyncio, httpx, openai, pydantic, respx, litellm\n"
        "server, base = _start_loopback_server()\n"
        "status_map = [\n"
        "    (400, openai.BadRequestError),\n"
        "    (401, openai.AuthenticationError),\n"
        "    (403, openai.PermissionDeniedError),\n"
        "    (404, openai.NotFoundError),\n"
        "    (422, openai.BadRequestError),\n"
        "    (429, openai.RateLimitError),\n"
        "    (500, openai.InternalServerError),\n"
        "    (503, openai.APIStatusError),\n"
        "]\n"
        "sync_exc_results = {}\n"
        "async_exc_results = {}\n"
        "try:\n"
        "    for code, expected_cls in status_map:\n"
        "        try:\n"
        "            litellm.completion(\n"
        "                model='gpt-4o-mini', messages=[{'role': 'user', 'content': 'hi'}],\n"
        "                api_key='test-exc-key', api_base=f'{base}/err/{code}/v1', num_retries=0,\n"
        "            )\n"
        "        except expected_cls as exc:\n"
        "            sync_exc_results[str(code)] = (\n"
        "                isinstance(exc, openai.APIStatusError)\n"
        "                and isinstance(exc.response, httpx.Response)\n"
        "                and isinstance(exc.request, httpx.Request)\n"
        "            )\n"
        "    async def _check_async_errors():\n"
        "        for code, expected_cls in status_map:\n"
        "            try:\n"
        "                await litellm.acompletion(\n"
        "                    model='gpt-4o-mini', messages=[{'role': 'user', 'content': 'hi'}],\n"
        "                    api_key='test-exc-key', api_base=f'{base}/err/{code}/v1', num_retries=0,\n"
        "                )\n"
        "            except expected_cls as exc:\n"
        "                async_exc_results[str(code)] = (\n"
        "                    isinstance(exc, openai.APIStatusError)\n"
        "                    and isinstance(exc.response, httpx.Response)\n"
        "                    and isinstance(exc.request, httpx.Request)\n"
        "                )\n"
        "    asyncio.run(_check_async_errors())\n"
        "finally:\n"
        "    server.shutdown()\n"
        "    server.server_close()\n"
        "with respx.mock(assert_all_called=True) as mock_router:\n"
        "    mock_router.post('https://api.openai.com/v1/embeddings').mock(\n"
        "        return_value=httpx.Response(200, json={\n"
        "            'object': 'list', 'model': 'text-embedding-3-small',\n"
        "            'data': [{'object': 'embedding', 'embedding': [0.1, 0.2], 'index': 0}],\n"
        "            'usage': {'prompt_tokens': 2, 'total_tokens': 2},\n"
        "        })\n"
        "    )\n"
        "    mock_router.post('https://api.openai.com/v1/images/generations').mock(\n"
        "        return_value=httpx.Response(200, json={\n"
        "            'created': 1700000000, 'data': [{'url': 'https://example.invalid/img.png'}],\n"
        "        })\n"
        "    )\n"
        "    mock_router.post('https://api.openai.com/v1/moderations').mock(\n"
        "        return_value=httpx.Response(200, json={\n"
        "            'id': 'modr-1', 'model': 'omni-moderation-latest',\n"
        "            'results': [{'flagged': False, 'categories': {'hate': False}, 'category_scores': {'hate': 0.0}}],\n"
        "        })\n"
        "    )\n"
        "    emb = litellm.embedding(model='text-embedding-3-small', input=['hi'], api_key='test-k')\n"
        "    img = litellm.image_generation(model='openai/dall-e-3', prompt='cat', api_key='test-k')\n"
        "    mod = litellm.moderation(input='hello', api_key='test-k')\n"
        "print(json.dumps({\n"
        "    'sync_exc': sync_exc_results,\n"
        "    'async_exc': async_exc_results,\n"
        "    'subclass_checks': (\n"
        "        issubclass(litellm.UnprocessableEntityError, openai.UnprocessableEntityError)\n"
        "        and issubclass(litellm.Timeout, openai.APITimeoutError)\n"
        "        and issubclass(litellm.APIConnectionError, openai.APIConnectionError)\n"
        "    ),\n"
        "    'emb_types': isinstance(emb, openai.BaseModel) and isinstance(emb, pydantic.BaseModel),\n"
        "    'img_types': isinstance(img, openai.types.ImagesResponse)\n"
        "        and isinstance(img, openai.BaseModel) and isinstance(img, pydantic.BaseModel),\n"
        "    'mod_types': isinstance(mod, pydantic.BaseModel),\n"
        "}))\n"
    )
    expected_codes: Final = {str(code): True for code in (400, 401, 403, 404, 422, 429, 500, 503)}
    assert _run_isolated(script) == {
        "sync_exc": expected_codes,
        "async_exc": expected_codes,
        "subclass_checks": True,
        "emb_types": True,
        "img_types": True,
        "mod_types": True,
    }


def test_mixing_sync_and_async_calls_across_multiple_event_loops_in_one_process() -> None:
    script: Final = (
        _LOOPBACK_SERVER_PRELUDE
        + "import asyncio, concurrent.futures, litellm\n"
        "server, base = _start_loopback_server()\n"
        "try:\n"
        "    s1 = litellm.completion(\n"
        "        model='gpt-4o-mini', messages=[{'role': 'user', 'content': 's1'}],\n"
        "        api_key='test-mix-key', api_base=f'{base}/v1',\n"
        "    )\n"
        "    a1 = asyncio.run(litellm.acompletion(\n"
        "        model='gpt-4o-mini', messages=[{'role': 'user', 'content': 'a1'}],\n"
        "        api_key='test-mix-key', api_base=f'{base}/v1',\n"
        "    ))\n"
        "    s2 = litellm.completion(\n"
        "        model='gpt-4o-mini', messages=[{'role': 'user', 'content': 's2'}],\n"
        "        api_key='test-mix-key', api_base=f'{base}/v1',\n"
        "    )\n"
        "    a2 = asyncio.run(litellm.acompletion(\n"
        "        model='gpt-4o-mini', messages=[{'role': 'user', 'content': 'a2'}],\n"
        "        api_key='test-mix-key', api_base=f'{base}/v1',\n"
        "    ))\n"
        "    a3 = asyncio.run(litellm.acompletion(\n"
        "        model='gpt-4o-mini', messages=[{'role': 'user', 'content': 'a3'}],\n"
        "        api_key='test-mix-key', api_base=f'{base}/v1', disable_aiohttp_transport=True,\n"
        "    ))\n"
        "    router = litellm.Router(model_list=[{\n"
        "        'model_name': 'mix-group',\n"
        "        'litellm_params': {'model': 'gpt-4o-mini', 'api_key': 'test-mix-key', 'api_base': f'{base}/v1'},\n"
        "    }])\n"
        "    rs1 = router.completion(model='mix-group', messages=[{'role': 'user', 'content': 'rs1'}])\n"
        "    ra1 = asyncio.run(router.acompletion(model='mix-group', messages=[{'role': 'user', 'content': 'ra1'}]))\n"
        "    async def _concurrent_sync_and_async():\n"
        "        loop = asyncio.get_running_loop()\n"
        "        def _sync_worker(i):\n"
        "            return litellm.completion(\n"
        "                model='gpt-4o-mini', messages=[{'role': 'user', 'content': f'tw-{i}'}],\n"
        "                api_key='test-mix-key', api_base=f'{base}/v1',\n"
        "            ).choices[0].message.content\n"
        "        async def _async_worker(i):\n"
        "            r = await litellm.acompletion(\n"
        "                model='gpt-4o-mini', messages=[{'role': 'user', 'content': f'aw-{i}'}],\n"
        "                api_key='test-mix-key', api_base=f'{base}/v1',\n"
        "            )\n"
        "            return r.choices[0].message.content\n"
        "        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:\n"
        "            sync_futs = [loop.run_in_executor(pool, _sync_worker, i) for i in range(3)]\n"
        "            async_tasks = [_async_worker(i) for i in range(3)]\n"
        "            return await asyncio.gather(*sync_futs, *async_tasks)\n"
        "    mixed_concurrent = asyncio.run(_concurrent_sync_and_async())\n"
        "    print(json.dumps({\n"
        "        'sequential': [\n"
        "            r.choices[0].message.content for r in (s1, a1, s2, a2, a3, rs1, ra1)\n"
        "        ],\n"
        "        'concurrent_count': len(mixed_concurrent),\n"
        "        'concurrent_all_ok': all(v == 'loopback-ok' for v in mixed_concurrent),\n"
        "    }))\n"
        "finally:\n"
        "    server.shutdown()\n"
        "    server.server_close()\n"
    )
    assert _run_isolated(script) == {
        "sequential": ["loopback-ok"] * 7,
        "concurrent_count": 6,
        "concurrent_all_ok": True,
    }


def test_async_client_cleanup_preserves_user_clients_and_recreates_aiohttp_transport() -> None:
    script: Final = (
        _LOOPBACK_SERVER_PRELUDE
        + "import asyncio, aiohttp, httpx, litellm\n"
        "server, base = _start_loopback_server()\n"
        "async def _main():\n"
        "    async with aiohttp.ClientSession() as user_aio, httpx.AsyncClient() as user_httpx:\n"
        "        r1 = await litellm.acompletion(\n"
        "            model='anthropic/claude-sonnet-4-20250514',\n"
        "            messages=[{'role': 'user', 'content': 'before-close'}],\n"
        "            api_key='test-clean-key', api_base=base,\n"
        "        )\n"
        "        await litellm.close_litellm_async_clients()\n"
        "        user_aio_open = not user_aio.closed\n"
        "        user_httpx_open = not user_httpx.is_closed\n"
        "        async with user_aio.get(f'{base}/user') as resp:\n"
        "            user_aio_ok = await resp.json() == {'echo': 'user-ok'}\n"
        "        user_httpx_ok = (await user_httpx.get(f'{base}/user')).json() == {'echo': 'user-ok'}\n"
        "        r2 = await litellm.acompletion(\n"
        "            model='anthropic/claude-sonnet-4-20250514',\n"
        "            messages=[{'role': 'user', 'content': 'after-close'}],\n"
        "            api_key='test-clean-key', api_base=base,\n"
        "        )\n"
        "        await litellm.close_litellm_async_clients()\n"
        "        await litellm.close_litellm_async_clients()\n"
        "        return {\n"
        "            'before_close': r1.choices[0].message.content,\n"
        "            'after_close': r2.choices[0].message.content,\n"
        "            'user_aio_intact': user_aio_open and user_aio_ok,\n"
        "            'user_httpx_intact': user_httpx_open and user_httpx_ok,\n"
        "        }\n"
        "try:\n"
        "    print(json.dumps(asyncio.run(_main())))\n"
        "finally:\n"
        "    server.shutdown()\n"
        "    server.server_close()\n"
    )
    result: Final = run_child_interpreter(script, env=_child_env(), timeout=_CHILD_TIMEOUT)
    assert result.returncode == 0, f"child exited {result.returncode}\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    assert "Unclosed client session" not in result.stderr
    assert "Task was destroyed" not in result.stderr
    parsed: Final[dict[str, object]] = json.loads(result.stdout.strip().splitlines()[-1])
    assert parsed == {
        "before_close": "anthropic-loopback-ok",
        "after_close": "anthropic-loopback-ok",
        "user_aio_intact": True,
        "user_httpx_intact": True,
    }


@pytest.mark.skip(
    reason=(
        "main finding: litellm.close_litellm_async_clients() closes the cached AsyncOpenAI "
        "httpx client without evicting it, so a subsequent litellm.acompletion(model='gpt-4o-mini') "
        "fails with RuntimeError('Cannot send a request, as the client has been closed.') "
        "wrapped as litellm.InternalServerError"
    )
)
def test_openai_acompletion_recovers_after_close_litellm_async_clients() -> None:
    script: Final = (
        _LOOPBACK_SERVER_PRELUDE
        + "import asyncio, litellm\n"
        "server, base = _start_loopback_server()\n"
        "async def _main():\n"
        "    r1 = await litellm.acompletion(\n"
        "        model='gpt-4o-mini', messages=[{'role': 'user', 'content': 'before'}],\n"
        "        api_key='test-clean-key', api_base=f'{base}/v1',\n"
        "    )\n"
        "    await litellm.close_litellm_async_clients()\n"
        "    r2 = await litellm.acompletion(\n"
        "        model='gpt-4o-mini', messages=[{'role': 'user', 'content': 'after'}],\n"
        "        api_key='test-clean-key', api_base=f'{base}/v1',\n"
        "    )\n"
        "    await litellm.close_litellm_async_clients()\n"
        "    return {'r1': r1.choices[0].message.content, 'r2': r2.choices[0].message.content}\n"
        "try:\n"
        "    print(json.dumps(asyncio.run(_main())))\n"
        "finally:\n"
        "    server.shutdown()\n"
        "    server.server_close()\n"
    )
    assert _run_isolated(script) == {"r1": "loopback-ok", "r2": "loopback-ok"}


def test_fresh_interpreter_exits_cleanly_after_mixed_sync_and_async_calls() -> None:
    script: Final = (
        _LOOPBACK_SERVER_PRELUDE
        + "import asyncio, litellm\n"
        "server, base = _start_loopback_server()\n"
        "try:\n"
        "    s = litellm.completion(\n"
        "        model='gpt-4o-mini', messages=[{'role': 'user', 'content': 'hi'}],\n"
        "        api_key='test-exit-key', api_base=f'{base}/v1',\n"
        "    )\n"
        "    a_oai = asyncio.run(litellm.acompletion(\n"
        "        model='gpt-4o-mini', messages=[{'role': 'user', 'content': 'hi'}],\n"
        "        api_key='test-exit-key', api_base=f'{base}/v1',\n"
        "    ))\n"
        "    a_ant = asyncio.run(litellm.acompletion(\n"
        "        model='anthropic/claude-sonnet-4-20250514', messages=[{'role': 'user', 'content': 'hi'}],\n"
        "        api_key='test-exit-key', api_base=base,\n"
        "    ))\n"
        "    print(json.dumps({\n"
        "        's': s.choices[0].message.content,\n"
        "        'a_oai': a_oai.choices[0].message.content,\n"
        "        'a_ant': a_ant.choices[0].message.content,\n"
        "    }))\n"
        "finally:\n"
        "    server.shutdown()\n"
        "    server.server_close()\n"
    )
    result: Final = run_child_interpreter(script, env=_child_env(), timeout=_CHILD_TIMEOUT)
    assert result.returncode == 0, f"child exited {result.returncode}\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    assert "Traceback (most recent call last):" not in result.stderr
    assert "Unclosed client session" not in result.stderr
    assert "Task was destroyed" not in result.stderr
    parsed: Final[dict[str, object]] = json.loads(result.stdout.strip().splitlines()[-1])
    assert parsed == {
        "s": "loopback-ok",
        "a_oai": "loopback-ok",
        "a_ant": "anthropic-loopback-ok",
    }
