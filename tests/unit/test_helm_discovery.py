import json
from pathlib import Path
from typing import Final

import pytest
from jsonschema import Draft7Validator

_CHART: Final = Path(__file__).resolve().parents[2] / "litellm/deploy/helm/litellm"
_VALUES: Final = Draft7Validator(json.loads((_CHART / "values.schema.json").read_bytes()))


@pytest.mark.parametrize("enabled", [True, "true"])
def test_discovery_requires_an_explicit_enabled_field(enabled: bool | str) -> None:
    assert not _VALUES.is_valid({"discovery": enabled})
    assert _VALUES.is_valid({"discovery": {"enabled": True, "secretName": "worker", "image": "example"}})


@pytest.mark.parametrize("legacy", [False, "false", "legacy", {"registry": "legacy"}, {"enabled": "false"}])
def test_legacy_discovery_values_remain_valid(legacy: object) -> None:
    assert _VALUES.is_valid({"discovery": legacy})
