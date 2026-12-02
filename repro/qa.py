import base64
import json
import os
from pathlib import Path
import re
import secrets
import signal
import subprocess
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, quote, urlencode, urlsplit
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
LEGS = {"base-default": 14510, "head-default": 14511, "head-custom": 14512, "head-blank": 14513}
INBOX = "http://127.0.0.1:18025"
MASK = "[Key hidden for security - retrieve from dashboard]"
WARN = "Your previous API key has been deactivated and will no longer work."
DOCS = "https://docs.internal.example.com/litellm-keys"
EXPECTED = {
    "Invitation": (
        ("Welcome to the Sandbox {invite}.", "Your access is ready."),
        ("Accept your invitation below.", f"Internal docs: {DOCS}"),
        ("Get started by accepting your invitation.", "Here's a quickstart guide to get you started:"),
    ),
    "Created": (
        ("Your Sandbox key is ready {created}.", "Keep it out of logs."),
        ("Retrieve the key from the dashboard.", f"Internal docs: {DOCS}"),
        ("Great news! Your LiteLLM API key is ready to use.", "Here's how to use your key with the OpenAI SDK:"),
    ),
    "Rotated": (
        ("Your Sandbox key was rotated {rotated}.", "Update your local configuration."),
        ("Reload applications after replacing the key.", f"Internal docs: {DOCS}"),
        ("as part of our ongoing commitment to security best practices.", "Update your applications and systems"),
    ),
}


def request(url, body=None, bearer=None, method=None):
    headers = {"Content-Type": "application/json"}
    if bearer:
        headers["Authorization"] = f"Bearer {bearer}"
    try:
        with urlopen(Request(url, json.dumps(body).encode() if body is not None else None,
                             headers, method=method), timeout=30) as response:
            return response.status, response.read()
    except HTTPError as exc:
        return exc.code, exc.read()


def json_ok(label, url, body=None, bearer=None):
    status, payload = request(url, body, bearer)
    print(f"{label} -> {status}", flush=True)
    assert 200 <= status < 300, label
    return json.loads(payload)


def wait_for(predicate, timeout=120):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        try:
            if value := predicate():
                return value
        except (URLError, OSError, TimeoutError):
            pass
        time.sleep(1)
    raise AssertionError("Timed out waiting for proxy or SMTP inbox")


def run_leg(leg):
    origin = f"http://127.0.0.1:{LEGS[leg]}"
    recipient = f"{leg}@example.com"
    master = "sk-" + secrets.token_hex(24)
    logfile = ROOT / f"{leg}.private.log"
    with os.fdopen(os.open(logfile, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as log:
        proxy = subprocess.Popen(["bash", str(ROOT / "run-proxy.sh"), leg], stdout=log, stderr=log,
                                 start_new_session=True, env={**os.environ, "LITELLM_MASTER_KEY": master})
        try:
            wait_for(lambda: request(origin + "/health/readiness")[0] == 200)
            workers = wait_for(lambda: (
                pids if len(pids := set(re.findall(r"Started server process \[(\d+)\]", logfile.read_text()))) >= 2
                else None
            ))
            print(f"{leg}: ready with {len(workers)} server processes", flush=True)
            user_id = "qa-" + leg
            user = json_ok("POST /user/new (invitation)", origin + "/user/new",
                           {"user_id": user_id, "user_email": recipient, "user_role": "internal_user",
                            "auto_create_key": False, "send_invite_email": True}, master)
            assert user["user_id"] == user_id
            key = json_ok("POST /key/generate", origin + "/key/generate",
                          {"user_id": user_id, "key_alias": user_id, "send_invite_email": True,
                           "max_budget": 10}, master)["key"]
            new_key = json_ok("POST /key/[redacted]/regenerate", origin + "/key/" + quote(key, safe="") + "/regenerate",
                              {}, master)["key"]
            assert key != new_key

            def received():
                status, body = request(INBOX + "/api/v1/messages")
                assert status == 200
                matches = [m for m in json.loads(body)["messages"]
                           if any(addr["Address"] == recipient for addr in m["To"])]
                return matches if len(matches) >= 3 else None

            matches = wait_for(received, timeout=30)
            assert len(matches) == 3
            messages = {}
            for m in matches:
                event = next((e for e in EXPECTED if e.lower() in m["Subject"].lower()), None)
                if event is None and ("invit" in m["Subject"].lower() or "welcome" in m["Subject"].lower()):
                    event = "Invitation"
                assert event and event not in messages, m["Subject"]
                status, body = request(INBOX + "/api/v1/message/" + m["ID"])
                assert status == 200
                messages[event] = json.loads(body)["HTML"]
            for event, html in messages.items():
                message, instructions, defaults = EXPECTED[event]
                assert all(secret not in html for secret in (master, key, new_key))
                if leg == "head-custom":
                    assert "<br>".join(message) in html, f"{event}: custom message, braces or newline missing"
                    assert "<br>".join(instructions) in html, f"{event}: custom instructions or URL missing"
                    assert all(fragment not in html for fragment in defaults), f"{event}: defaults left in body"
                    print(f"{event}: both custom fields, literal braces, line breaks, and docs URL verified")
                else:
                    assert all(fragment in html for fragment in defaults), f"{event}: default copy missing"
                    assert DOCS not in html and all(line not in html for line in (*message, *instructions))
                    print(f"{event}: built-in opening and instructions verified")
                if event in ("Created", "Rotated"):
                    assert MASK in html, f"{event}: key mask missing"
                    print(f"{event}: hidden-key indicator present, no raw keys in HTML")
                if event == "Rotated":
                    assert WARN in html
                    print("Rotated: prior-key deactivation warning present")
            href = re.search(r'href="([^"]+)"[^>]*>Accept Invitation</a>', messages["Invitation"])
            assert href
            link = urlsplit(href.group(1))
            assert f"{link.scheme}://{link.netloc}" == origin and link.path == "/ui/onboarding"
            invite = parse_qs(link.query)["invitation_id"][0]
            assert re.fullmatch(r"[0-9a-f-]{36}", invite)
            status, page = request(href.group(1))
            print(f"GET /ui/onboarding (exact email href) -> {status}")
            assert status == 200 and b"/litellm-asset-prefix" in page
            token_url = origin + "/onboarding/get_token?" + urlencode({"invite_link": invite})
            ob = json_ok("GET /onboarding/get_token (from email href)", token_url)
            assert ob["user_email"] == recipient
            encoded_claims = ob["token"].split(".")[1]
            claims = json.loads(base64.urlsafe_b64decode(encoded_claims + "=" * (-len(encoded_claims) % 4)))
            assert claims["user_id"] == user_id and claims["premium_user"] is True
            print("Enterprise runtime confirmed by onboarding response")
            status, _ = request(origin + "/onboarding/claim_token",
                                {"invitation_link": invite, "user_id": user_id,
                                 "password": "Qa!9" + secrets.token_urlsafe(24)},
                                claims["key"])
            print(f"POST /onboarding/claim_token -> {status}")
            assert status == 200
            status, _ = request(token_url)
            print(f"GET /onboarding/get_token after accepting -> {status}")
            assert status == 401
            print(f"{leg}: verified all three SMTP deliveries and accepted invitation", flush=True)
        finally:
            os.killpg(proxy.pid, signal.SIGTERM)
            try:
                proxy.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(proxy.pid, signal.SIGKILL)
                proxy.wait()


for arg in sys.argv[1:]:
    run_leg(arg)
