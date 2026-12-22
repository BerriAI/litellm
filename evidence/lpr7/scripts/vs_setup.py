"""Create one small OpenAI vector store for the vector-store rig cell; prints only the store id and file status."""
import json
import time
from pathlib import Path

import httpx

key = None
for line in Path("~/litellm/.env").read_text().splitlines():
    if line.startswith("OPENAI_API_KEY="):
        key = line.split("=", 1)[1].strip().strip("'\"")
h = {"Authorization": f"Bearer {key}"}
doc = ("VSDOC_lpr4x58679_END Lighthouse handbook. The lighthouse keeper's code word is mangosteen. "
       "The lamp is lit at dusk and the keeper logs the weather every hour.")
f = httpx.post("https://api.openai.com/v1/files", headers=h, data={"purpose": "assistants"},
               files={"file": ("lpr4x58679-lighthouse.txt", doc.encode(), "text/plain")}, timeout=60).json()
vs = httpx.post("https://api.openai.com/v1/vector_stores", headers={**h, "OpenAI-Beta": "assistants=v2"},
                json={"name": "lpr4x58679-lighthouse", "file_ids": [f["id"]]}, timeout=60).json()
for _ in range(60):
    s = httpx.get(f"https://api.openai.com/v1/vector_stores/{vs['id']}", headers={**h, "OpenAI-Beta": "assistants=v2"}, timeout=60).json()
    if s.get("file_counts", {}).get("completed") == 1:
        break
    time.sleep(2)
Path("vs/store.json").write_text(json.dumps({"vector_store_id": vs["id"], "file_id": f["id"]}))
print("store", vs["id"], "file_counts", s.get("file_counts"))
