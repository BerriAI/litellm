from pathlib import Path
from typing import Final
from uuid import uuid4

import yaml

_SHIPPED: Final = Path(__file__).parents[1] / "proxy_config.yaml"


def roles_on(directory: Path, config: Path = _SHIPPED) -> Path:
    """A copy of ``config`` whose ``general_settings`` turn roles on."""
    loaded: Final = yaml.safe_load(config.read_text())
    general: Final = {**(loaded.get("general_settings") or {}), "enable_custom_roles": True}
    path: Final = directory / f"roles-on-{uuid4().hex}.yaml"
    path.write_text(yaml.safe_dump({**loaded, "general_settings": general}))
    return path
