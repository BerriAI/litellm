import json
import uuid
from pathlib import Path
from typing import Final

import pytest
from pydantic import JsonValue

from tests.integration._support.client import Gateway
from tests.integration._support.process import owned_proxy


def _config(directory: Path, upstream_url: str, model: str, fips_mode: JsonValue) -> Path:
    config: Final = directory / f"fips_boot_{uuid.uuid4().hex}.yaml"
    config.write_text(
        json.dumps(
            {
                "model_list": [
                    {
                        "model_name": model,
                        "litellm_params": {
                            "model": f"openai/{model}",
                            "api_base": f"{upstream_url}/v1",
                            "api_key": "integration-provider-key",
                        },
                    }
                ],
                "general_settings": {
                    "master_key": "os.environ/LITELLM_MASTER_KEY",
                    "database_url": "os.environ/DATABASE_URL",
                    "fips_mode": fips_mode,
                },
            }
        )
    )
    return config


@pytest.mark.parametrize("fips_mode", [True, "enforced"], ids=["true", "not-a-boolean"])
@pytest.mark.parametrize("variable", ["true", "false"])
def test_a_standard_build_starts_and_serves_whatever_fips_mode_the_config_and_environment_name(
    gateway: Gateway, tmp_path: Path, fips_mode: JsonValue, variable: str
) -> None:
    model: Final = f"integration-fips-boot-{uuid.uuid4().hex}"
    config: Final = _config(tmp_path, gateway.upstream_url, model, fips_mode)
    environment: Final = {"STORE_MODEL_IN_DB": "False", "LITELLM_FIPS_MODE": variable}
    with owned_proxy(gateway, tmp_path, environment, config=config) as candidate:
        reply: Final = candidate.chat(model, text=f"fips boot {uuid.uuid4().hex}")
    assert reply["model"] == model, reply
