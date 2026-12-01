"""usage: branch_attr.py <worktree> <base_sha> <coverage.json> <prod files...>  Lists every missed branch arc in functions the
diff touches and says whether the arc's source line was added/changed by base..HEAD or is untouched code."""
import json, re, subprocess, sys
wt, base, cj, files = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
cov = json.load(open(cj))["files"]
for f in files:
    d = subprocess.run(["git", "-C", wt, "diff", "-U0", base, "HEAD", "--", f], capture_output=True, text=True).stdout
    changed = set()
    for m in re.finditer(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@", d, re.M):
        s, n = int(m.group(1)), int(m.group(2) or 1)
        changed |= set(range(s, s + n))
    c = cov.get(f)
    if not c: continue
    src = open(f"{wt}/{f}").read().splitlines()
    for name, fn in c.get("functions", {}).items():
        if not name: continue
        lines = set(fn["executed_lines"]) | set(fn["missing_lines"])
        if not (lines & changed): continue
        mb = fn.get("missing_branches", [])
        if not mb: continue
        s = fn["summary"]
        print(f"{f.split('/')[-1]} :: {name}  branches {s['covered_branches']}/{s['num_branches']}")
        for a, b in mb:
            tag = "CHANGED line" if a in changed else "untouched line"
            dest = "exit" if b < 0 else b
            dtag = "" if b < 0 else (" (dest changed)" if b in changed else " (dest untouched)")
            print(f"   {a}->{dest}{dtag} | {tag} | {src[a-1].strip()[:110]}")
