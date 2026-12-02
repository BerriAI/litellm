import json
import re
from urllib.request import urlopen

inbox = "http://127.0.0.1:18025"
subjects = ("LiteLLM: Welcome to LiteLLM Proxy", "LiteLLM: API Key Created", "LiteLLM: API Key Rotated")
legs = ("base-default", "head-default", "head-blank")


def get(path):
    with urlopen(inbox + path, timeout=10) as response:
        return json.load(response)


def normalized(html):
    html = re.sub(r"(?:base-default|head-default|head-blank)@example\.com", "recipient@example.com", html)
    html = re.sub(r"127\.0\.0\.1:145(?:10|11|13)", "127.0.0.1:PORT", html)
    html = re.sub(r"invitation_id=[a-f0-9-]{36}", "invitation_id=REDACTED", html)
    return " ".join(html.split())


messages = get("/api/v1/messages")["messages"]
for subject in subjects:
    results = []
    for leg in legs:
        matches = [m for m in messages if m["Subject"] == subject and m["To"][0]["Address"] == f"{leg}@example.com"]
        assert len(matches) == 1
        results.append(normalized(get("/api/v1/message/" + matches[0]["ID"])["HTML"]))
    assert len(set(results)) == 1, subject
    print(f"{subject}: base default, head default and head blank have identical normalized HTML")
