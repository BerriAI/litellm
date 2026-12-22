"""What an application writes: the OpenAI Python SDK, sync and async, against the proxy."""
import asyncio
import json
import sys

from openai import AsyncOpenAI, OpenAI

mode, base_url, key, traceparent, tag = sys.argv[1:6]
extra = {"metadata": {"spend_logs_metadata": {"cost_center": tag}}}
headers = {"traceparent": traceparent}
if mode == "sync":
    client = OpenAI(base_url=base_url, api_key=key, default_headers=headers)
    r = client.chat.completions.create(model="gpt-real", messages=[{"role": "user", "content": "say ok"}], max_tokens=5, extra_body=extra)
    print(json.dumps({"id": r.id, "content": r.choices[0].message.content}))
else:
    async def main() -> None:
        client = AsyncOpenAI(base_url=base_url, api_key=key, default_headers=headers)
        stream = await client.chat.completions.create(model="gpt-real", messages=[{"role": "user", "content": "say ok"}], max_tokens=5, stream=True, extra_body=extra)
        text = "".join([c.choices[0].delta.content or "" async for c in stream if c.choices])
        print(json.dumps({"streamed_text": text}))
    asyncio.run(main())
