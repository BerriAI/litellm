"""
Prometheus multiprocess directory cleanup utilities.

Wipes all .db files and admitted-series files on startup so workers start with a clean slate.
"""

from __future__ import annotations

import atexit
import glob
import os
import re
import shutil
import tempfile
from collections.abc import Mapping, MutableMapping, Sequence
from typing import Final

from litellm._logging import print_startup_message, verbose_proxy_logger
from litellm.constants import PROMETHEUS_ADMITTED_SERIES_FILE_PREFIX
from litellm.integrations.prometheus_helpers.metrics_export_mode import settings_export_mode

_LIVE_GAUGE_PID: Final = re.compile(r"gauge_live[a-z]*_(\d+)\.db$")


def prometheus_callback_configured(litellm_settings: Mapping[str, object] | None) -> bool:
    """Whether config.yaml's ``litellm_settings`` names prometheus in any of its callback lists."""
    if litellm_settings is None:
        return False
    configured: Final = tuple(
        litellm_settings.get(key) for key in ("callbacks", "success_callback", "failure_callback")
    )
    return any(
        setting == "prometheus"
        if isinstance(setting, str)
        else isinstance(setting, Sequence) and "prometheus" in setting
        for setting in configured
    )


def prometheus_scrape_configured(litellm_settings: Mapping[str, object] | None) -> bool:
    """Whether config.yaml asks for metrics a Prometheus scrape reads: the prometheus callback, unless
    ``prometheus_metrics_export_mode: otlp`` has each worker push them over OTLP instead."""
    return prometheus_callback_configured(litellm_settings) and settings_export_mode(litellm_settings) != "otlp"


def configured_directory(environ: Mapping[str, str]) -> str | None:
    """The multiprocess directory the operator set, under either spelling ``prometheus_client`` honors."""
    return environ.get("PROMETHEUS_MULTIPROC_DIR") or environ.get("prometheus_multiproc_dir") or None


def metrics_only_pushed(litellm_settings: Mapping[str, object] | None) -> bool:
    """Whether config.yaml has each worker push its metrics over OTLP and serve none for a scrape."""
    return settings_export_mode(litellm_settings) == "otlp"


def forget_directory_when_only_pushed(
    litellm_settings: Mapping[str, object] | None,
    environ: MutableMapping[str, str],  # mutable-ok: the variable is dropped for every process started after this
) -> None:
    """Drop the operator's multiprocess directory from the environment when metrics are only pushed over OTLP,
    so no worker writes sample files that nothing scrapes."""
    if metrics_only_pushed(litellm_settings):
        environ.pop("PROMETHEUS_MULTIPROC_DIR", None)
        environ.pop("prometheus_multiproc_dir", None)


_created_directories: Final[dict[str, int]] = {}  # mutable-ok: filled once at boot, read again at shutdown


def remove_created_directories() -> None:
    """Remove the directories this process auto-created. A forked worker inherits the record but not the
    ownership, so only the process that created a directory removes it."""
    for directory, creator_pid in tuple(_created_directories.items()):
        if os.getpid() == creator_pid:
            shutil.rmtree(directory, ignore_errors=True)
            del _created_directories[directory]


def _create_directory() -> str | None:
    """A new directory only this boot uses, removed when the process that created it shuts down. A name shared
    by every boot would let a second proxy on the host wipe the files a running one is still writing."""
    try:
        directory: Final = tempfile.mkdtemp(prefix="litellm_prometheus_multiproc_")
    except FileNotFoundError:
        return None
    if not _created_directories:
        atexit.register(remove_created_directories)
    _created_directories[directory] = os.getpid()
    return directory


def prepare_shared_directory(
    environ: MutableMapping[str, str],  # mutable-ok: the directory is exported to every process started after this
) -> str | None:
    """Export the operator's multiprocess directory, or the auto-created one, as ``PROMETHEUS_MULTIPROC_DIR``,
    create it and wipe it, so every process started after this writes its samples there from a clean slate.
    Returns ``None`` and exports nothing when the operator set none and the host has no usable temp directory."""
    configured: Final = configured_directory(environ)
    directory: Final = configured or _create_directory()
    if directory is None:
        return None
    environ["PROMETHEUS_MULTIPROC_DIR"] = directory  # rebind-ok: exported to every process started after this
    os.makedirs(directory, exist_ok=True)
    wipe_directory(directory)
    action: Final = "Using existing" if configured else "Auto-created"
    print_startup_message(f"LiteLLM: {action} PROMETHEUS_MULTIPROC_DIR={directory}")
    return directory


def wipe_directory(directory: str) -> None:
    """Delete all .db files and admitted-series files in the directory. Called once at boot, before any worker
    starts, so a restart frees every capped slot and drops the samples of the workers that exited."""
    _remove(directory, (*glob.glob(os.path.join(directory, "*.db")), *_admitted_series_files(directory)))


def _admitted_series_files(directory: str) -> tuple[str, ...]:
    return tuple(glob.glob(os.path.join(directory, f"{PROMETHEUS_ADMITTED_SERIES_FILE_PREFIX}*")))


def _remove(directory: str, files: tuple[str, ...]) -> None:
    deleted: Final = sum(_removed(filepath) for filepath in files)
    if deleted:
        verbose_proxy_logger.info("Prometheus cleanup: wiped %s stale files from %s", deleted, directory)


def _removed(filepath: str) -> int:
    try:
        os.remove(filepath)
    except OSError as e:
        verbose_proxy_logger.warning("Failed to delete stale prometheus file %s: %s", filepath, e)
        return 0
    return 1


def mark_worker_exit(worker_pid: int) -> None:
    """Remove prometheus .db files for a dead worker. Called by gunicorn child_exit hook."""
    if not os.environ.get("PROMETHEUS_MULTIPROC_DIR"):
        return
    try:
        from prometheus_client import multiprocess

        multiprocess.mark_process_dead(worker_pid)
        verbose_proxy_logger.info("Prometheus cleanup: marked worker %s as dead", worker_pid)
    except Exception as e:
        verbose_proxy_logger.warning("Failed to mark prometheus worker %s as dead: %s", worker_pid, e)


def _is_running(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def mark_dead_workers(directory: str) -> tuple[int, ...]:
    """Drop the live-gauge files of workers that no longer exist and return their pids.

    Uvicorn's multi-worker supervisor has no exit hook, so a replacement worker calls this at startup; without it
    a crashed worker's in-flight gauges stay in the aggregate forever.
    """
    owners: Final = frozenset(
        int(match.group(1))
        for match in map(_LIVE_GAUGE_PID.search, glob.glob(os.path.join(directory, "gauge_live*_*.db")))
        if match is not None
    )
    dead: Final = tuple(sorted(pid for pid in owners if pid != os.getpid() and not _is_running(pid)))
    if not dead:
        return dead
    from prometheus_client import multiprocess

    for pid in dead:
        multiprocess.mark_process_dead(pid, path=directory)
    verbose_proxy_logger.info("Prometheus cleanup: marked dead workers %s in %s", dead, directory)
    return dead
