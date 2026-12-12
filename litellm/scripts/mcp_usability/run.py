"""Measure the Agent MCP Usability score of a LiteLLM checkout.

uv run --no-sync python litellm/scripts/mcp_usability/run.py --out /tmp/mcp-usability
uv run --no-sync python litellm/scripts/mcp_usability/run.py --litellm-root ../pr-worktree --skip-agent
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import secrets
import socket
import subprocess
import sys
import time
from contextlib import AsyncExitStack, contextmanager
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Final

import httpx2

SCRIPTS_DIR: Final = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SCRIPTS_DIR))

from mcp_usability.agent import PROFILES, TaskRun, run_all  # noqa: E402
from mcp_usability.catalogs import SERVERS  # noqa: E402
from mcp_usability.connections import Connection, connect  # noqa: E402
from mcp_usability.presets import check_presets, load_presets, preset_report, proxy_stdio_enabled  # noqa: E402
from mcp_usability.score import agent_stats, components, surface_dict, usability_score  # noqa: E402
from mcp_usability.surface import direct_report, gateway_report  # noqa: E402
from mcp_usability.tasks import TASKS  # noqa: E402

GATEWAY_CONNECTION: Final = "litellm"
DEFAULT_MODELS: Final = ("claude-sonnet-5-5", "claude-haiku-5-5")
META_TOOL_SURFACE: Final = 10


def _external(value: str) -> tuple[str, list[str]]:
    name, _, urls = value.partition("=")
    if not name or not urls:
        raise argparse.ArgumentTypeError("expected NAME=URL or NAME=URL,FOCUSED_URL")
    return name, urls.split(",")


def _free_port_block(size: int) -> int:
    for _ in range(50):
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            base = probe.getsockname()[1]
        if base + size < 65000 and all(_port_free(base + offset) for offset in range(size)):
            return base
    raise RuntimeError("no free port block")


def _port_free(port: int) -> bool:
    with socket.socket() as probe:
        return probe.connect_ex(("127.0.0.1", port)) != 0


def _wait_ready(url: str, process: subprocess.Popen[bytes], seconds: float) -> None:
    deadline: Final = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"process for {url} exited with {process.returncode}")
        try:
            if httpx2.get(url, timeout=2).status_code == 200:
                return
        except httpx2.HTTPError:
            pass
        time.sleep(0.5)
    raise TimeoutError(url)


def _wait_listening(ports: range, process: subprocess.Popen[bytes], seconds: float) -> None:
    deadline: Final = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"upstream servers exited with {process.returncode}")
        if not any(_port_free(port) for port in ports):
            return
        time.sleep(0.5)
    raise TimeoutError(f"upstream ports {ports}")


def proxy_config(upstream_port: int) -> str:
    servers: Final = "\n".join(
        f'  {server.name}: {{transport: http, url: "http://127.0.0.1:{upstream_port + offset}/mcp", allow_all_keys: true}}'
        for offset, server in enumerate(SERVERS)
    )
    return f"general_settings:\n  master_key: os.environ/LITELLM_MASTER_KEY\nmcp_servers:\n{servers}\n"


@contextmanager
def running_stack(litellm_root: Path, workdir: Path, master_key: str, fixed_upstream_port: int | None):
    upstream_port: Final = fixed_upstream_port or _free_port_block(len(SERVERS))
    proxy_port: Final = _free_port_block(1)
    config: Final = workdir / "proxy_config.yaml"
    config.write_text(proxy_config(upstream_port))
    env: Final = {
        **{key: value for key, value in os.environ.items() if key not in ("DATABASE_URL", "DIRECT_URL")},
        "LITELLM_MASTER_KEY": master_key,
        "PYTHONPATH": f"{litellm_root}:{litellm_root / 'enterprise'}",
    }
    upstream: Final = subprocess.Popen(
        [sys.executable, str(Path(__file__).with_name("upstream.py")), "--port", str(upstream_port)],
        stdout=(workdir / "upstream.log").open("wb"),
        stderr=subprocess.STDOUT,
    )
    proxy: Final = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "litellm.proxy.proxy_cli",
            "--config",
            str(config),
            "--port",
            str(proxy_port),
            "--num_workers",
            "1",
        ],
        cwd=litellm_root,
        env=env,
        stdout=(workdir / "proxy.log").open("wb"),
        stderr=subprocess.STDOUT,
    )
    try:
        _wait_listening(range(upstream_port, upstream_port + len(SERVERS)), upstream, 30)
        _wait_ready(f"http://127.0.0.1:{proxy_port}/health/liveliness", proxy, 240)
        yield upstream_port, proxy_port
    finally:
        for process in (proxy, upstream):
            process.terminate()
            try:
                process.wait(15)
            except subprocess.TimeoutExpired:
                process.kill()


def _git_revision(root: Path) -> str:
    result: Final = subprocess.run(
        ["git", "-C", str(root), "log", "-1", "--format=%h %s"], capture_output=True, text=True, check=False
    )
    return result.stdout.strip()


async def measure(args: argparse.Namespace, upstream_port: int, proxy_port: int, master_key: str) -> dict[str, object]:
    auth: Final = {"x-litellm-api-key": f"Bearer {master_key}"}
    presets: Final = await _presets(args, proxy_port)
    async with AsyncExitStack() as stack:
        direct: Final[list[Connection]] = [
            await connect(stack, server.name, f"http://127.0.0.1:{upstream_port + offset}/mcp", {}, server.name)
            for offset, server in enumerate(SERVERS)
        ]
        gateway: Final = await connect(stack, GATEWAY_CONNECTION, f"http://127.0.0.1:{proxy_port}/mcp", auth, None)
        try:
            focused = await connect(stack, "statsig", f"http://127.0.0.1:{proxy_port}/mcp/statsig", auth, "statsig")
        except Exception:  # noqa: BLE001 - an unsupported focused endpoint scores zero
            focused = None
        proxy_surface: Final = await connect(
            stack, GATEWAY_CONNECTION, f"http://127.0.0.1:{proxy_port}/mcp/proxy", auth, None
        )
        external: Final = {}
        for name, urls in args.external:
            token = os.environ.get(f"{name.upper()}_MCP_TOKEN")
            headers = {"Authorization": f"Bearer {token}"} if token else {}
            conn = await connect(stack, name, urls[0], headers, None)
            focused_external = await connect(stack, name, urls[1], headers, "statsig") if len(urls) > 1 else None
            external[name] = (conn, await gateway_report(conn, focused_external, direct))
        gateway_surface: Final = await gateway_report(gateway, focused, direct)
        surfaces: Final = {
            "direct": direct_report(direct),
            "litellm": gateway_surface,
            "litellm_proxy": gateway_surface,
            "litellm_plus_direct_statsig": gateway_surface,
            **{name: surface for name, (_, surface) in external.items()},
        }
        plan: Final = {
            "direct": (direct, PROFILES),
            "litellm": ([gateway], PROFILES),
            "litellm_proxy": ([proxy_surface], ("eager",)),
            "litellm_plus_direct_statsig": ([gateway, *(conn for conn in direct if conn.name == "statsig")], PROFILES),
            **{
                name: ([conn], PROFILES if len(conn.tools) > META_TOOL_SURFACE else ("eager",))
                for name, (conn, _) in external.items()
            },
        }
        runs: list[TaskRun] = []
        if not args.skip_agent:
            tasks = [task for task in TASKS if not args.tasks or task.task_id in args.tasks]
            runs = await run_all(args.models, plan, tasks, args.repetitions, args.concurrency)
    cells: Final = {
        arm: [(model, profile) for model in args.models for profile in profiles] if runs else []
        for arm, (_, profiles) in plan.items()
    }
    stats: Final = {
        (arm, model, profile): agent_stats(
            [run for run in runs if (run.arm, run.model, run.profile) == (arm, model, profile)]
        )
        for arm in surfaces
        for model, profile in cells[arm]
    }
    arms: Final[dict[str, object]] = {}
    for arm, surface in surfaces.items():
        profiles = {}
        for model, profile in cells[arm]:
            parts = components(stats[(arm, model, profile)], stats[("direct", model, profile)], surface)
            profiles[f"{model} {profile}"] = {
                "score": usability_score(parts),
                "components": parts,
                **asdict(stats[(arm, model, profile)]),
            }
        overall = (
            round(sum(entry["score"] for entry in profiles.values()) / len(profiles), 1)
            if profiles
            else usability_score(components(None, None, surface))
        )
        agent_only = [
            usability_score({key: value for key, value in entry["components"].items() if key != "surface"})
            for entry in profiles.values()
        ]
        arms[arm] = {
            "score": overall,
            "agent_score": round(sum(agent_only) / len(agent_only), 1) if agent_only else None,
            "profiles": profiles,
            "surface": surface_dict(surface),
        }
    return {
        "measured_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "litellm_revision": _git_revision(args.litellm_root),
        "models": [] if args.skip_agent else list(args.models),
        "repetitions": args.repetitions,
        "agent": not args.skip_agent,
        "arms": arms,
        "presets": presets,
        "runs": [asdict(run) | {"first_tool_correct": run.first_tool_correct} for run in runs],
    }


async def _presets(args: argparse.Namespace, proxy_port: int) -> dict[str, object] | None:
    if args.skip_presets:
        return None
    async with httpx2.AsyncClient(timeout=httpx2.Timeout(30)) as client:
        stdio_enabled: Final = await proxy_stdio_enabled(client, f"http://127.0.0.1:{proxy_port}")
    return preset_report(await check_presets(load_presets(args.litellm_root), stdio_enabled), stdio_enabled)


def _preset_line(presets: dict[str, object]) -> str:
    problems: Final = ", ".join(f"{count} {problem}" for problem, count in presets["problems"].items())
    return (
        f"presets {presets['score']:.2f}: {presets['usable']} of {presets['presets']} UI presets work on this "
        f"proxy ({problems or 'no problems'})"
    )


def summary(result: dict[str, object]) -> str:
    arms = result["arms"]
    lines = [f"Agent MCP Usability at {result['litellm_revision']} ({result['measured_at']})"]
    for arm, data in arms.items():
        lines.append(f"{arm}: {data['score']} (agent only {data.get('agent_score')})")
        for profile, entry in data["profiles"].items():
            lines.append(
                f"  {profile}: score {entry['score']}, success {entry['task_success']:.0%}, "
                f"first tool {entry['first_tool_correct']:.0%}, first args {entry['first_args_valid']:.0%}, "
                f"calls {entry['mean_tool_calls']:.2f}, retries {entry['mean_retries']:.2f}, "
                f"prompt tokens {entry['mean_prompt_tokens']:.0f}, latency {entry['mean_latency_s']:.1f}s"
            )
        surface = data["surface"]
        names = surface["names"]
        lines.append(
            f"  surface {surface['score']:.2f}: {surface['largest_catalog']} tools in one connection, "
            f"{surface['catalog_tokens']} catalog tokens, names {names['score']:.2f} "
            f"({names['truncated']} truncated, {names['stem_collisions']} share a truncated stem, "
            f"{names['repeated_product']} repeat the product), metadata {surface['metadata_score']:.2f}, "
            f"focused endpoint {surface['focused_endpoint']:.0f}, flat schemas {surface['flat_schemas']:.2f}"
        )
    if result.get("presets"):
        lines.append(_preset_line(result["presets"]))
    return "\n".join(lines)


def compact(result: dict[str, object]) -> dict[str, object]:
    return {key: value for key, value in result.items() if key != "runs"}


def comparison(result: dict[str, object], baseline: dict[str, object]) -> str:
    lines = [f"Compared with baseline at {baseline['litellm_revision']} ({baseline['measured_at']})"]
    for arm, data in result["arms"].items():
        before = baseline["arms"].get(arm)
        if before is not None:
            lines.append(f"{arm}: {before['score']} -> {data['score']} ({data['score'] - before['score']:+.1f})")
    now, then = result.get("presets"), baseline.get("presets")
    if now and then:
        lines.append(f"presets: {then['score']:.2f} -> {now['score']:.2f} ({now['score'] - then['score']:+.2f})")
    return "\n".join(lines)


def main() -> None:
    parser: Final = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--litellm-root", type=Path, default=SCRIPTS_DIR.parent.parent)
    parser.add_argument("--out", type=Path, default=Path("mcp-usability-results"))
    parser.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS))
    parser.add_argument("--tasks", nargs="+", default=[], help="task ids to run, all by default")
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--concurrency", type=int, default=6)
    parser.add_argument("--skip-agent", action="store_true", help="surface checks only, no model calls")
    parser.add_argument("--skip-presets", action="store_true", help="skip the npm, PyPI, and URL checks of UI presets")
    parser.add_argument("--upstream-port", type=int, help="first port of the synthetic upstream servers")
    parser.add_argument(
        "--external",
        type=_external,
        action="append",
        default=[],
        help="score another MCP gateway serving the same upstreams: NAME=URL[,FOCUSED_STATSIG_URL], "
        "with an optional bearer token in NAME_MCP_TOKEN",
    )
    parser.add_argument("--compare", type=Path, default=Path(__file__).with_name("baseline.json"))
    args: Final = parser.parse_args()
    args.litellm_root = args.litellm_root.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    master_key: Final = "sk-" + secrets.token_hex(16)
    with running_stack(args.litellm_root, args.out, master_key, args.upstream_port) as (upstream_port, proxy_port):
        result: Final = asyncio.run(measure(args, upstream_port, proxy_port, master_key))
    stamp: Final = result["measured_at"].replace(":", "")
    (args.out / f"result-{stamp}.json").write_text(json.dumps(result, indent=2, default=str))
    (args.out / f"summary-{stamp}.json").write_text(json.dumps(compact(result), indent=2, default=str))
    sys.stdout.write(summary(result) + "\n")
    if args.compare.exists():
        sys.stdout.write(comparison(result, json.loads(args.compare.read_text())) + "\n")
    failed: Final = [run for run in result["runs"] if run["error"]]
    if failed:
        sys.exit(f"{len(failed)} agent runs hit API errors, first: {failed[0]['error']}")


if __name__ == "__main__":
    main()
