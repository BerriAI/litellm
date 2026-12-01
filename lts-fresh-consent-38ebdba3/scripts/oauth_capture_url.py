"""usage: oauth_capture_url.py <label>  Extracts the authorize URL from `claude mcp login --no-browser` output into start_url.txt. Prints no secrets."""
import os, re, sys, urllib.parse as u
O = os.path.expanduser("~/task-scratch/mcp-backports/rig/oauth")
t = open(f"{O}/login_{sys.argv[1]}.out", errors="replace").read()
t = re.sub(r"\x1b\[[0-9;?]*[A-Za-z]|\x1b\][^\x07]*\x07", "", t)
start = t.index("https://")
end = t.index("Waiting for authorization", start)
url = re.sub(r"[^\x21-\x7e]", "", t[start:end])
assert re.fullmatch(r"https://[!-~]+", url) and "/authorize" in url
open(f"{O}/start_url.txt", "w").write(url)
q = u.parse_qs(u.urlsplit(url).query); sc = (q.get("scope") or [""])[0].split()
print("path", u.urlsplit(url).path, "params", sorted(q), "scopes", len(sc), "offline_access", "offline_access" in sc, "len", len(url))
