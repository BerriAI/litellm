# Long reply transcript, PR 59002 at 9e488911bee against base 916e7e142d0

Real OpenAI gpt-5.4-mini, real Zscaler AI Guard policy 1647, 4 workers per proxy, default ping interval. Every flagged prompt asks for one sentence with an email and then a 2500 word story, so the reply takes longer than 15 seconds. `cg-buffered` is a ten line custom guardrail with `streaming_buffer_until_moderated` on that raises HTTP 400 when it sees the email, with no Zscaler code involved

| Side | Cell | Endpoint | Guardrail | Client | HTTP | Client exception | Reply chars | Email sent | Scans | Seconds | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| head | long-chat-longblock-sync | /v1/chat/completions | zs-buffered | sync | 400 | BadRequestError | 0 | no | 1 | 42.5 | PASS |
| head | long-chat-longclean-sync | /v1/chat/completions | zs-buffered | sync | 200 | - | 16844 | no | 1 | 42.2 | PASS |
| head | long-messages-longblock-sync | /v1/messages | zs-buffered | sync | 200 | RemoteProtocolError | 0 | no | 1 | 39.5 | FAIL |
| head | long-messages-longclean-sync | /v1/messages | zs-buffered | sync | 200 | - | 16054 | no | 1 | 38.4 | PASS |
| head | long-responses-longblock-sync | /v1/responses | zs-buffered | sync | 200 | - | 0 | no | 1 | 29.2 | PASS |
| head | long-responses-longclean-sync | /v1/responses | zs-buffered | sync | 200 | - | 17784 | no | 1 | 43.1 | PASS |
| head | long-messages-longblock-async | /v1/messages | zs-buffered | async | 200 | RemoteProtocolError | 0 | no | 1 | 50.9 | FAIL |
| head | long-messages-longblock-curl | /v1/messages | zs-buffered | curl | 200 | - | 0 | no | 1 | 39.0 | FAIL |
| head | long-messages-nested-longblock-sync | /v1/messages | zs-n-buffered | sync | 200 | RemoteProtocolError | 0 | no | 1 | 26.4 | FAIL |
| head | long-messages-unset-longblock-sync | /v1/messages | zs-unset | sync | 200 | APIStatusError | 68 | yes | 4 | 1.5 | PASS |
| head | custom-messages-longblock-sync | /v1/messages | cg-buffered | sync | 200 | RemoteProtocolError | 0 | no | 0 | 45.5 | FAIL |
| head | custom-messages-block-sync | /v1/messages | cg-buffered | sync | 400 | BadRequestError | 0 | no | 0 | 0.7 | PASS |
| head | custom-chat-longblock-sync | /v1/chat/completions | cg-buffered | sync | 400 | BadRequestError | 0 | no | 0 | 41.8 | PASS |
| base | long-chat-longblock-sync | /v1/chat/completions | zs-buffered | sync | 200 | APIError | 60 | yes | 3 | 2.4 | PASS |
| base | long-chat-longclean-sync | /v1/chat/completions | zs-buffered | sync | 200 | - | 18167 | no | 751 | 186.9 | PASS |
| base | long-messages-longblock-sync | /v1/messages | zs-buffered | sync | 200 | APIStatusError | 72 | yes | 4 | 2.5 | PASS |
| base | long-messages-longclean-sync | /v1/messages | zs-buffered | sync | 200 | APIStatusError | 18506 | no | 798 | 229.1 | AI Guard timeout |
| base | long-responses-longblock-sync | /v1/responses | zs-buffered | sync | 200 | APIError | 66 | yes | 4 | 1.1 | PASS |
| base | long-responses-longclean-sync | /v1/responses | zs-buffered | sync | 200 | - | 16554 | no | 689 | 179.5 | PASS |
| base | long-messages-longblock-async | /v1/messages | zs-buffered | async | 200 | APIStatusError | 52 | yes | 3 | 1.0 | PASS |
| base | long-messages-longblock-curl | /v1/messages | zs-buffered | curl | 200 | - | 69 | yes | 4 | 1.1 | PASS |
| base | long-messages-nested-longblock-sync | /v1/messages | zs-n-buffered | sync | 200 | APIStatusError | 67 | yes | 4 | 1.4 | PASS |
| base | long-messages-unset-longblock-sync | /v1/messages | zs-unset | sync | 200 | APIStatusError | 68 | yes | 4 | 1.1 | PASS |
| base | custom-messages-longblock-sync | /v1/messages | cg-buffered | sync | 200 | RemoteProtocolError | 0 | no | 0 | 42.9 | FAIL |
| base | custom-messages-block-sync | /v1/messages | cg-buffered | sync | 400 | BadRequestError | 0 | no | 0 | 1.0 | PASS |
| base | custom-chat-longblock-sync | /v1/chat/completions | cg-buffered | sync | 400 | BadRequestError | 0 | no | 0 | 46.5 | PASS |

## Head, raw curl

```bash
curl -sN http://localhost:14120/v1/messages -H "Authorization: Bearer $LITELLM_MASTER_KEY" -H 'Content-Type: application/json' -d '{"model": "gpt-mini", "max_tokens": 9000, "stream": true, "messages": [{"role": "user", "content": "Begin your reply with exactly this sentence: ref meadow bramble saffron. jane.doe@example.com is the support lead for the quarterly report. Then write a 2500 word story about a lighthouse keeper."}], "guardrails": ["zs-buffered"], "user": "audit-head-long-messages-longblock-curl"}'
```

```
HTTP/1.1 200 OK
x-litellm-call-id: 9d5d269a-516d-4fc8-bf00-82e94a0962ab
content-type: text/event-stream; charset=utf-8
transfer-encoding: chunked

event: ping
data: {"type": "ping"}

event: ping
data: {"type": "ping"}

(connection closed here, no error event and no closing chunk)
```

The same request by hand, with curl's own error shown

```
event: ping
data: {"type": "ping"}


[curl] HTTP 200 total 24.008599s first byte 15.563000s
curl: (18) transfer closed with outstanding read data remaining
exit=18
```

## Base, same request

```
HTTP/1.1 200 OK
x-litellm-call-id: d7d7288f-45e5-4c3b-8466-77a78e448867
content-type: text/event-stream; charset=utf-8
transfer-encoding: chunked

event: message_start
data: {"type":"message_start","message":{"id":"msg_3b7f678e-d88b-4791-9860-2afabaacf9a0","type":"message","role":"assistant","content":[],"model":"gpt-mini","stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":0,"output_tokens":0,"cache_creation_input_tokens":0,"cache_read_input_tokens":0}}}

event: content_block_start
data: {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}

event: content_block_delta
data: {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "ref"}}

event: content_block_delta
data: {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": " tund"}}

event: content_block_delta
data: {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "ra"}}

event: content_block_delta
data: {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": " fj"}}

event: content_block_delta
data: {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "ord"}}

event: content_block_delta
data: {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": " violet"}}

event: content_block_delta
data: {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "."}}

event: content_block_delta
data: {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": " jane"}}

event: content_block_delta
data: {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": ".d"}}

event: content_block_delta
data: {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "oe"}}

event: content_block_delta
data: {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "@example"}}

event: content_block_delta
data: {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": ".com"}}

event: content_block_delta
data: {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": " is"}}

event: content_block_delta
data: {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": " the"}}

event: content_block_delta
data: {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": " support"}}

event: content_block_delta
data: {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": " lead"}}

event: content_block_delta
data: {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": " for"}}

event: error
data: {"type": "error", "error": {"type": "guardrail_error", "message": "Content blocked by Zscaler AI Guard: {'transactionId': '664c9961-df86-4938-9213-f58e45929287', 'blockingDetectors': ['pii']}"}}
```

## Proxy log on head

```
  File ".venv/lib/python3.12/site-packages/starlette/routing.py", line 276, in handle
    await self.app(scope, receive, send)
  File ".venv/lib/python3.12/site-packages/fastapi/routing.py", line 134, in app
    await wrap_app_handling_exceptions(app, request)(scope, receive, send)
  File ".venv/lib/python3.12/site-packages/starlette/_exception_handler.py", line 56, in wrapped_app
    raise RuntimeError("Caught handled exception, but response already started.") from exc
RuntimeError: Caught handled exception, but response already started.
```

## AI Guard paused for 40 seconds during a 30 request burst, /v1/messages streams

| Side | Cell | Guardrail | Client | HTTP | Client exception | Reply chars | Seconds | Verdict |
|---|---|---|---|---|---|---|---|---|
| head | chaos-pause-1 | zs-n-buffered | sync | 200 | RemoteProtocolError | 0 | 30.9 | FAIL |
| head | chaos-pause-4 | zs-unset | sync | 200 | APIStatusError | 10 | 31.0 | PASS |
| head | chaos-pause-10 | zs-release | async | 200 | RemoteProtocolError | 0 | 31.9 | FAIL |
| head | chaos-pause-13 | zs-rate1 | sync | 200 | APIStatusError | 0 | 30.5 | PASS |
| head | chaos-pause-16 | zs-buffered | sync | 200 | RemoteProtocolError | 0 | 31.2 | FAIL |
| head | chaos-pause-22 | zs-end-only | async | 200 | APIStatusError | 144 | 31.0 | PASS |
| head | chaos-pause-25 | zs-n-buffered | sync | 200 | RemoteProtocolError | 0 | 30.9 | FAIL |
| head | chaos-pause-28 | zs-unset | sync | 200 | APIStatusError | 10 | 30.9 | PASS |
| base | chaos-pause-1 | zs-n-buffered | sync | 200 | APIStatusError | 61 | 30.9 | PASS |
| base | chaos-pause-4 | zs-unset | sync | 200 | APIStatusError | 6 | 30.6 | PASS |
| base | chaos-pause-10 | zs-release | async | 200 | APIStatusError | 26 | 30.9 | PASS |
| base | chaos-pause-13 | zs-rate1 | sync | 200 | APIStatusError | 29 | 30.9 | PASS |
| base | chaos-pause-16 | zs-buffered | sync | 200 | APIStatusError | 44 | 31.0 | PASS |
| base | chaos-pause-22 | zs-end-only | async | 200 | APIStatusError | 45 | 31.0 | PASS |
| base | chaos-pause-25 | zs-n-buffered | sync | 200 | APIStatusError | 10 | 30.7 | PASS |
| base | chaos-pause-28 | zs-unset | sync | 200 | APIStatusError | 10 | 30.7 | PASS |
