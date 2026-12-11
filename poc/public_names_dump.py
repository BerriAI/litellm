import sys, json, litellm, types

out = {}
for n in sorted(set(dir(litellm))):
    if n.startswith("__"):
        continue
    v = getattr(litellm, n)
    out[n] = (
        type(v).__name__,
        getattr(v, "__module__", None) if not isinstance(v, types.ModuleType) else v.__name__,
        getattr(v, "__qualname__", None),
    )
json.dump(out, open(sys.argv[1], "w"))
print(len(out))
