"""100 chat completions at once straight to OpenAI from the VM, no LiteLLM, over fresh connections, three rounds.
Prints each round's 200s and a histogram of client wait in 2-second buckets. usage: direct_burst.py"""
import asyncio, collections, os, time, uuid

import httpx, openai


async def one(c):
    t = time.monotonic()
    try:
        r = await c.chat.completions.create(model="gpt-5.4-mini", messages=[{"role": "user", "content": f"ref pm{uuid.uuid4().hex}. Reply with the word ok."}])
        return 200 if r.choices else 0, time.monotonic() - t
    except Exception as e:
        return type(e).__name__, time.monotonic() - t


async def rnd(i):
    async with httpx.AsyncClient(timeout=120) as h:
        c = openai.AsyncOpenAI(api_key=os.environ["OPENAI_API_KEY"], http_client=h, max_retries=0)
        res = await asyncio.gather(*[one(c) for _ in range(100)])
    hist = collections.Counter(int(s // 2 * 2) for _, s in res)
    print(f"direct round {i}: 200s {sum(st == 200 for st, _ in res)} of 100, buckets {sorted(hist.items())}", flush=True)


for i in (1, 2, 3):
    asyncio.run(rnd(i))
    time.sleep(5)
