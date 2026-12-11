import json, litellm, types

base = json.load(open("/tmp/base.json"))
missing = []
diff = []
for n, (t, m, q) in base.items():
    try:
        v = getattr(litellm, n)
    except Exception as e:
        missing.append((n, type(e).__name__, str(e)[:80]))
        continue
    got = [
        type(v).__name__,
        getattr(v, "__module__", None) if not isinstance(v, types.ModuleType) else v.__name__,
        getattr(v, "__qualname__", None),
    ]
    if got != [t, m, q]:
        diff.append((n, [t, m, q], got))
print(len(base), "baseline names; missing", len(missing), "different", len(diff))
for x in missing[:25]:
    print(" MISSING", x)
for x in diff[:25]:
    print(" DIFF", x)
