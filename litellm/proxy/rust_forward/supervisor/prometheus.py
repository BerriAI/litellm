import shutil
import tempfile
from collections.abc import Generator, Mapping, MutableMapping
from contextlib import contextmanager
from typing import Final

import yaml
from pydantic import TypeAdapter, ValidationError

from litellm.proxy.common_utils.config_file_io import open_config_file
from litellm.proxy.prometheus_cleanup import (
    configured_directory,
    forget_directory_when_only_pushed,
    prepare_shared_directory,
    prometheus_scrape_configured,
)

_SETTINGS: Final = TypeAdapter[Mapping[str, object]](Mapping[str, object])


def _litellm_settings(config_path: str) -> Mapping[str, object] | None:
    try:
        loaded: Final = _SETTINGS.validate_python(yaml.safe_load(open_config_file(config_path)))
        return _SETTINGS.validate_python(loaded.get("litellm_settings"))
    except (OSError, yaml.YAMLError, ValidationError):
        return None


def shared_multiproc_dir(
    config_path: str | None,
    environ: MutableMapping[str, str],  # mutable-ok: the environment both children inherit is written here
) -> str | None:
    """Prepare the ``PROMETHEUS_MULTIPROC_DIR`` that Rust and every Python worker write their samples to when the
    config file Rust reads names prometheus, before either child starts, so both inherit it and Python's scrape
    merges the calls Rust answered. Rust records metrics only for that file's callbacks, so without it, or with
    a file it cannot parse, nothing is prepared and the Python child sets the directory up as it would alone.
    Without an operator directory each supervisor gets its own new one, so starting a second proxy on the host
    never wipes the files of one already running.
    """
    litellm_settings: Final = None if config_path is None else _litellm_settings(config_path)
    if not prometheus_scrape_configured(litellm_settings):
        forget_directory_when_only_pushed(litellm_settings, environ)
        return None
    if configured_directory(environ) is None:
        environ["PROMETHEUS_MULTIPROC_DIR"] = tempfile.mkdtemp(  # rebind-ok: exported to the children
            prefix="litellm_prometheus_multiproc_"
        )
    return prepare_shared_directory(environ)


@contextmanager
def supervised_multiproc_dir(
    config_path: str | None,
    environ: MutableMapping[str, str],  # mutable-ok: the environment both children inherit is written here
) -> Generator[str | None]:
    """The directory ``shared_multiproc_dir`` prepares, held while the supervisor runs. One it created for itself
    is removed once its children are gone, so restarts leave no directories behind; an operator's is kept."""
    is_created: Final = configured_directory(environ) is None
    directory: Final = shared_multiproc_dir(config_path, environ)
    try:
        yield directory
    finally:
        if is_created and directory is not None:
            shutil.rmtree(directory, ignore_errors=True)
