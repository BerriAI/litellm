import argparse
import json
import os
import secrets
import statistics
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Final, Literal

import httpx
import psutil
from pydantic import BaseModel, ConfigDict

HERE: Final = Path(__file__).resolve().parent
TICK: Final = os.sysconf("SC_CLK_TCK")
PROXY_PORT: Final = 4000
MOCK_URL: Final = "http://127.0.0.1:8098"
Gated = Literal["process_cpu_us_per_event"]
GATED: Final[tuple[Gated, ...]] = ("process_cpu_us_per_event",)


@dataclass(frozen=True, slots=True)
class Leg:
    name: str
    venv: Path
    env: Mapping[str, str]


@dataclass(frozen=True, slots=True)
class Reading:
    leg: str
    round: int
    events_per_s: float
    main_cpu_us_per_event: float
    process_cpu_us_per_event: float
    loop_busy_cpu: float
    lag_mean_ms: float
    lag_p99_ms: float
    first_byte_p50_s: float
    health_p99_s: float
    statuses: tuple[str, ...]
    rust: tuple[str, ...]


class Options(BaseModel):
    model_config = ConfigDict(frozen=True)
    leg: tuple[str, ...]
    compare: tuple[str, ...]
    rounds: int
    streams: int
    warmup: float
    window: float
    threshold: float
    results: Path
    proxy_cpus: str
    mock_cpus: str
    client_cpus: str


class StreamRecord(BaseModel):
    model_config = ConfigDict(frozen=True)
    start: float
    status: str
    first_byte_s: float | None
    rust: str | None
    event_times: tuple[float, ...]


class Probe(BaseModel):
    model_config = ConfigDict(frozen=True)
    start: float
    seconds: float


class ClientOutput(BaseModel):
    model_config = ConfigDict(frozen=True)
    streams: tuple[StreamRecord, ...]
    probes: tuple[Probe, ...]


def percentile(values: Sequence[float], p: float) -> float:
    ordered: Final = sorted(values)
    return ordered[min(len(ordered) - 1, round(p / 100 * (len(ordered) - 1)))] if ordered else float("nan")


def thread_cpu_seconds(pid: int) -> Mapping[int, float]:
    def seconds(stat: str) -> float:
        fields: Final = stat.rsplit(")", 1)[1].split()
        return (int(fields[11]) + int(fields[12])) / TICK

    return {int(task.name): seconds((task / "stat").read_text()) for task in Path(f"/proc/{pid}/task").iterdir()}


def listening_pid(root: int) -> int:
    def listens(process: psutil.Process) -> bool:
        try:
            return any(c.status == psutil.CONN_LISTEN and c.laddr.port == PROXY_PORT for c in process.net_connections("tcp"))
        except psutil.Error:
            return False

    processes: Final = (psutil.Process(root), *psutil.Process(root).children(recursive=True))
    return next(process.pid for process in processes if listens(process))


def wait_ready(url: str, timeout_s: float) -> None:
    deadline: Final = time.time() + timeout_s
    while time.time() < deadline:
        try:
            if httpx.get(url, timeout=2).status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(0.5)
    raise TimeoutError(f"{url} did not answer 200 within {timeout_s}s")


def lag_samples(outdir: Path, start: float, end: float) -> tuple[float, ...]:
    rows: Final = (line.split() for path in outdir.glob("lag.*") for line in path.read_text().splitlines())
    return tuple(float(lag) for sent, lag in rows if start <= float(sent) < end)


def run_leg(leg: Leg, round_no: int, args: Options) -> Reading:
    outdir: Final = args.results / f"{leg.name}-r{round_no}"
    outdir.mkdir(parents=True, exist_ok=True)
    base_env: Final = {k: v for k, v in os.environ.items() if not k.startswith("LITELLM_")}
    env: Final = {**base_env, "LITELLM_MASTER_KEY": "sk-" + secrets.token_hex(16), "MOCK_UPSTREAM_KEY": "mock-upstream"}
    proxy_env: Final = {**env, **leg.env, "PYTHONPATH": str(HERE / "lag_probe"), "LAG_PROBE_OUT": str(outdir / "lag")}
    command: Final = [str(leg.venv / "bin" / "litellm"), "--config", str(HERE / "proxy_config.yaml"), "--port", str(PROXY_PORT), "--num_workers", "1"]
    client: Final = ["taskset", "-c", args.client_cpus, sys.executable, str(HERE / "stream_client.py")]
    with open(outdir / "proxy.log", "w") as log:
        proxy: Final = subprocess.Popen(["taskset", "-c", args.proxy_cpus, *command], cwd="/tmp", env=proxy_env, stdout=log, stderr=subprocess.STDOUT)
        try:
            wait_ready(f"http://127.0.0.1:{PROXY_PORT}/health/liveliness", 180)
            pid: Final = listening_pid(proxy.pid)
            _ = subprocess.run([*client, "2", "3", str(outdir / "warm.json")], env=env, check=True)
            load: Final = subprocess.Popen([*client, str(args.streams), str(args.warmup + args.window), str(outdir / "client.json")], env=env)
            time.sleep(args.warmup)
            cpu_before: Final = thread_cpu_seconds(pid)
            start: Final = time.time()
            time.sleep(args.window)
            cpu_after: Final = thread_cpu_seconds(pid)
            end: Final = time.time()
            _ = load.wait(timeout=300)
        finally:
            proxy.terminate()
            _ = proxy.wait(timeout=30)

    output: Final = ClientOutput.model_validate_json((outdir / "client.json").read_text())
    events: Final = max(1, sum(1 for s in output.streams for t in s.event_times if start <= t < end))
    main_cpu: Final = cpu_after.get(pid, 0.0) - cpu_before.get(pid, 0.0)
    process_cpu: Final = sum(cpu_after.values()) - sum(cpu_before.get(tid, 0.0) for tid in cpu_after)
    lags: Final = lag_samples(outdir, start, end)
    window_streams: Final = tuple(s for s in output.streams if start <= s.start < end)
    return Reading(
        leg=leg.name,
        round=round_no,
        events_per_s=events / (end - start),
        main_cpu_us_per_event=1e6 * main_cpu / events,
        process_cpu_us_per_event=1e6 * process_cpu / events,
        loop_busy_cpu=main_cpu / (end - start),
        lag_mean_ms=1e3 * statistics.fmean(lags) if lags else float("nan"),
        lag_p99_ms=1e3 * percentile(lags, 99),
        first_byte_p50_s=percentile(tuple(s.first_byte_s for s in window_streams if s.first_byte_s is not None), 50),
        health_p99_s=percentile(tuple(p.seconds for p in output.probes if start <= p.start < end), 99),
        statuses=tuple(sorted({s.status for s in output.streams})),
        rust=tuple(sorted({str(s.rust) for s in output.streams})),
    )


def parse_leg(spec: str) -> Leg:
    name, _, rest = spec.partition("=")
    venv, *pairs = rest.split(",")
    return Leg(name=name, venv=Path(venv), env=dict(pair.split("=", 1) for pair in pairs))


def gated(reading: Reading, metric: Gated) -> float:
    match metric:
        case "process_cpu_us_per_event":
            return reading.process_cpu_us_per_event


def report(readings: Sequence[Reading], pairs: Sequence[tuple[str, str]], threshold: float) -> bool:
    for reading in readings:
        print(json.dumps(asdict(reading)))
    legs: Final = tuple(dict.fromkeys(r.leg for r in readings))
    medians: Final = {
        (leg, metric): statistics.median(gated(r, metric) for r in readings if r.leg == leg) for leg in legs for metric in GATED
    }
    verdicts: Final = tuple(
        (base, head, metric, medians[head, metric] / medians[base, metric]) for base, head in pairs for metric in GATED
    )
    for base, head, metric, ratio in verdicts:
        print(f"{head} vs {base} {metric}: {ratio:.2f} ({'FAIL' if ratio > threshold else 'pass'}, limit {threshold})")
    return all(ratio <= threshold for *_, ratio in verdicts)


def main() -> int:
    parser: Final = argparse.ArgumentParser(description="Event loop cost of streaming /v1/messages, compared across builds")
    _ = parser.add_argument("--leg", action="append", required=True, help="NAME=VENV[,KEY=VALUE...]")
    _ = parser.add_argument("--compare", action="append", default=[], help="BASE:HEAD, gated on the ratio of medians")
    _ = parser.add_argument("--rounds", type=int, default=3)
    _ = parser.add_argument("--streams", type=int, default=20)
    _ = parser.add_argument("--warmup", type=float, default=15)
    _ = parser.add_argument("--window", type=float, default=60)
    _ = parser.add_argument("--threshold", type=float, default=1.25)
    _ = parser.add_argument("--results", type=Path, default=Path("loop-occupancy-results"))
    _ = parser.add_argument("--proxy-cpus", default="0")
    _ = parser.add_argument("--mock-cpus", default="1")
    _ = parser.add_argument("--client-cpus", default="2-3")
    args: Final = Options.model_validate(vars(parser.parse_args()))
    legs: Final = tuple(parse_leg(spec) for spec in args.leg)
    pairs: Final = tuple((base, head) for base, _, head in (spec.partition(":") for spec in args.compare))
    args.results.mkdir(parents=True, exist_ok=True)
    with open(args.results / "mock.log", "w") as mock_log:
        mock: Final = subprocess.Popen(
            ["taskset", "-c", args.mock_cpus, sys.executable, str(HERE / "mock_upstream.py")], stdout=mock_log, stderr=subprocess.STDOUT
        )
        try:
            wait_ready(f"{MOCK_URL}/stats", 30)
            readings: Final = tuple(
                run_leg(legs[(i + round_no) % len(legs)], round_no, args)
                for round_no in range(1, args.rounds + 1)
                for i in range(len(legs))
            )
        finally:
            mock.terminate()
    return 0 if report(readings, pairs, args.threshold) else 1


if __name__ == "__main__":
    sys.exit(main())
