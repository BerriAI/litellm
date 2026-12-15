"""xround.py <old_dir> <old_label> <new_dir> <new_label>: per-cell diff of the 09c6-style observable across two rounds."""
import importlib.util, json, sys
from pathlib import Path
spec = importlib.util.spec_from_file_location("c6", "/Users/yucheng/rigs/lit11969-lpr/r09c6/compare6.py")
src = Path("/Users/yucheng/rigs/lit11969-lpr/r09c6/compare6.py").read_text().replace("\nmain()\n", "\n")
ns = {}
exec(compile(src, "compare6", "exec"), ns)
od, ol, nd, nl = sys.argv[1:5]
ra = json.loads(Path(od, f"result-{ol}-drive_sess.json").read_text())["cells"]
rb = json.loads(Path(nd, f"result-{nl}-drive_sess.json").read_text())["cells"]
n = 0
for tag in sorted(set(ra) & set(rb)):
    if tag.startswith("s_aff"):
        continue
    oa, ob = ns["observable"](ra[tag], ol), ns["observable"](rb[tag], nl)
    diff = sorted(k for k in oa if oa[k] != ob[k])
    if diff:
        n += 1
        print(f"== {tag} differs in {diff}")
        for k in diff:
            print(f"   {ol:>12}: {k} = {json.dumps(oa[k])[:400]}")
            print(f"   {nl:>12}: {k} = {json.dumps(ob[k])[:400]}")
print(f"-- {n} differing of {len(set(ra) & set(rb))} shared cells")
