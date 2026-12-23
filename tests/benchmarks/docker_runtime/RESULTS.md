# Docker image runtime and allocator exploration

Nothing here beats what main's Dockerfile already does. Every allocator raised RSS, Python 3.14 raised RSS by 195 MB, and no variant moved requests per second or time to ready outside this box's run-to-run spread.

Base is the image built from `litellm/deploy/docker/Dockerfile` at dbbe8463e56 (Wolfi `python-3.13` 3.13.18, glibc malloc, `checked-hash` bytecode precompiled at build). Each run starts a fresh container with one worker pinned to two cores, waits for `/health/liveliness`, then sends `wrk -t2 -c16` at `/v1/chat/completions` against a local mock upstream with 80% small, 15% 20 KB, and 5% 400 KB bodies. RSS comes from `/proc/<pid>/smaps_rollup`. Variants ran interleaved with base and the order flipped on every pass. The box had slow spells that halved rps for a few minutes at a time, so medians are shown with the best run next to them. No run had a request error.

## Allocators and bytecode modes (6 runs each, 2 x 30 s rounds per run, base 12 runs)

| variant | ready s, median / best | RSS idle MB | RSS after load MB | rps, median / best |
| --- | --- | --- | --- | --- |
| base | 17.1 / 15.0 | 915 | 945 | 66.9 / 76.8 |
| `LD_PRELOAD` jemalloc | 17.3 / 15.2 | 924 | 954 | 68.0 / 75.9 |
| `LD_PRELOAD` tcmalloc-minimal | 16.4 / 14.1 | 932 | 965 | 63.9 / 79.1 |
| `LD_PRELOAD` mimalloc | 16.5 / 14.4 | 956 | 1008 | 71.8 / 84.5 |
| `MALLOC_ARENA_MAX=2` | 16.6 / 13.8 | 915 | 944 | 67.8 / 78.5 |
| jemalloc with `PYTHONMALLOC=malloc` | 20.4 / 15.0 | 943 | 968 | 56.9 / 81.4 |
| bytecode `unchecked-hash` | 18.4 / 15.0 | 916 | 946 | 69.3 / 81.3 |
| `PYTHONOPTIMIZE=1`, bytecode `-o 1` | 17.9 / 16.9 | 915 | 945 | 68.4 / 81.9 |
| `PYTHONOPTIMIZE=2`, bytecode `-o 2` | 16.3 / 15.4 | 899 | 929 | 70.8 / 78.6 |
| `PYTHONNODEBUGRANGES=1` | 17.3 / 15.0 | 915 | 944 | 69.6 / 75.9 |
| python-build-standalone 3.13.18 | 16.7 / 15.0 | 917 | 945 | 72.5 / 81.3 |

`PYTHONOPTIMIZE=2` saves 16 MB by dropping docstrings and asserts, which changes behavior for anything that reads a docstring at runtime, so it is not a free change. python-build-standalone bundles its own OpenSSL, which the image deliberately avoids.

## Sustained load (1 run each, 2 x 240 s rounds, about 30,000 requests)

| variant | RSS idle MB | RSS after 240 s | RSS after 480 s |
| --- | --- | --- | --- |
| base | 916 | 946 | 947 |
| jemalloc | 923 | 949 | 952 |
| tcmalloc-minimal | 930 | 962 | 967 |
| `MALLOC_ARENA_MAX=2` | 913 | 942 | 943 |

## Python 3.14 (6 runs each, 2 x 30 s rounds per run)

The 3.14 image is the same Dockerfile with every `3.13` replaced by `3.14`.

| variant | ready s, median / best | RSS idle MB | RSS after load MB | rps, median / best |
| --- | --- | --- | --- | --- |
| base (3.13.18) | 18.0 / 15.3 | 913 | 943 | 70.0 / 73.2 |
| 3.14.11 | 18.5 / 16.9 | 1108 | 1137 | 65.6 / 76.6 |
| 3.14.11 JIT build, `PYTHON_JIT=1` | 22.5 / 20.4 | 1110 | 1142 | 60.2 / 64.9 |
| 3.14.11 JIT build, `PYTHON_JIT=0` | 24.0 / 19.6 | 1108 | 1137 | 60.8 / 67.2 |

## glibc knobs and what the existing precompile is worth (4 runs each, 2 x 30 s rounds per run)

| variant | ready s, median / best | RSS idle MB | RSS after load MB | rps, median / best |
| --- | --- | --- | --- | --- |
| base | 18.1 / 16.1 | 913 | 943 | 66.0 / 71.8 |
| `__pycache__` removed | 31.2 / 25.6 | 1062 | 1079 | 59.0 / 69.3 |
| `PYTHONMALLOC=malloc` on glibc | 20.6 / 19.0 | 960 | 992 | 62.9 / 72.2 |
| `MALLOC_TRIM_THRESHOLD_=131072` | 18.8 / 16.2 | 913 | 938 | 60.0 / 70.3 |
| `MALLOC_ARENA_MAX=1` | 20.8 / 17.2 | 912 | 942 | 61.6 / 72.1 |

The build-time `compileall` step the Dockerfile already has is the one setting in this area that matters. Without it the proxy takes about 10 s longer to become ready and holds 149 MB more.

## Rerun

```
docker build -f litellm/deploy/docker/Dockerfile -t litellm-main:base .
cd tests/benchmarks/docker_runtime
docker build -f Dockerfile.variants --build-arg BASE=litellm-main:base --target allocs -t lv:allocs .
python mock_upstream.py &
python bench.py base litellm-main:base --dur 30 --rounds 2 --out r.jsonl
python bench.py jemalloc lv:allocs -e LD_PRELOAD=/usr/lib/libjemalloc.so.2 --dur 30 --rounds 2 --out r.jsonl
python summarize.py r.jsonl
```

The other targets in `Dockerfile.variants` build the same way. `pbs` needs a python-build-standalone 3.13 tree copied to `./pbs` first, and `py314-jit` takes the 3.14 image as `BASE`. Build from a clean checkout, since the Dockerfile copies the whole context and a local Rust `target` directory adds 15 GB per stage.
