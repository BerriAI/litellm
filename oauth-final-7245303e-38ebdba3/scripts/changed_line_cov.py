"""usage: changed_line_cov.py <head_worktree> <base_sha> <coverage_json> <prod_file>...  Reports coverage of lines the head adds or changes versus the base."""
import json, re, subprocess, sys
wt, base, cov = sys.argv[1:4]
data = json.load(open(cov))["files"]
for f in sys.argv[4:]:
    diff = subprocess.run(["git", "-C", wt, "diff", "-U0", base, "HEAD", "--", f], capture_output=True, text=True, check=True).stdout
    added = [n for m in re.finditer(r"^@@ -\S+ \+(\d+)(?:,(\d+))? @@", diff, re.M) for n in range(int(m[1]), int(m[1]) + int(m[2] or 1))]
    removed = sum(1 for l in diff.splitlines() if l.startswith("-") and not l.startswith("---"))
    c = data[f]; ex, miss = set(c["executed_lines"]), set(c["missing_lines"])
    print(f, "| added/changed lines", len(added), "| removed lines", removed, "| executable", len([n for n in added if n in ex | miss]), "| executed", len([n for n in added if n in ex]), "| missed", [n for n in added if n in miss])
    for name, fn in c.get("functions", {}).items():
        if any(n in ex | miss for n in added if n in set(fn["executed_lines"]) | set(fn["missing_lines"])):
            s = fn["summary"]; print("   function", name, "statements", f'{s["covered_lines"]}/{s["num_statements"]}', "branches", f'{s["covered_branches"]}/{s["num_branches"]}')
