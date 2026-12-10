import pytest

from litellm.llms.fireworks_ai.common_utils import get_fireworks_served_model, resolve_fireworks_resource_name


@pytest.mark.parametrize(
    "model, expected",
    [
        ("routers/glm-latest", "accounts/fireworks/routers/glm-latest"),
        ("routers/firerouter", "accounts/fireworks/routers/firerouter"),
        ("fireworks_ai/routers/glm-latest", "accounts/fireworks/routers/glm-latest"),
        ("models/glm-4p6", "accounts/fireworks/models/glm-4p6"),
        ("fireworks_ai/models/glm-4p6", "accounts/fireworks/models/glm-4p6"),
        ("glm-4p6", "accounts/fireworks/models/glm-4p6"),
        ("fireworks_ai/glm-4p6", "accounts/fireworks/models/glm-4p6"),
        ("kimi-k2p6-fast", "accounts/fireworks/routers/kimi-k2p6-fast"),
        ("firerouter", "accounts/fireworks/routers/firerouter"),
        ("fireworks_ai/firerouter", "accounts/fireworks/routers/firerouter"),
        ("firerouter/kimi-k3/deepseek-v4", "accounts/fireworks/routers/firerouter/kimi-k3/deepseek-v4"),
        ("firerouter-v2", "accounts/fireworks/models/firerouter-v2"),
        ("auto", "accounts/fireworks/routers/auto"),
        ("fireworks_ai/auto", "accounts/fireworks/routers/auto"),
        ("auto-instant", "accounts/fireworks/routers/auto-instant"),
        ("fireworks_ai/auto-instant", "accounts/fireworks/routers/auto-instant"),
        ("firerouter/auto", "accounts/fireworks/routers/firerouter/auto"),
        ("autoglm-9b", "accounts/fireworks/models/autoglm-9b"),
        ("auto-v2", "accounts/fireworks/models/auto-v2"),
        (
            "accounts/fireworks/routers/glm-latest",
            "accounts/fireworks/routers/glm-latest",
        ),
        (
            "accounts/fireworks/models/glm-4p6",
            "accounts/fireworks/models/glm-4p6",
        ),
        (
            "fireworks_ai/accounts/fireworks/routers/glm-latest",
            "accounts/fireworks/routers/glm-latest",
        ),
        (
            "accounts/fireworks/models/qwen2p5-coder-7b#accounts/gitlab/deployments/2fb7764c",
            "accounts/fireworks/models/qwen2p5-coder-7b#accounts/gitlab/deployments/2fb7764c",
        ),
        (
            "glm-4p6#accounts/gitlab/deployments/2fb7764c",
            "glm-4p6#accounts/gitlab/deployments/2fb7764c",
        ),
        ("FW-Kimi-K3", "FW-Kimi-K3"),
        ("fireworks_ai/FW-Kimi-K3", "FW-Kimi-K3"),
        ("FW-GLM-5.2-Fast", "FW-GLM-5.2-Fast"),
    ],
)
def test_resolve_fireworks_resource_name(model, expected):
    assert resolve_fireworks_resource_name(model) == expected


@pytest.mark.parametrize(
    "hidden_params, expected",
    [
        ({"additional_headers": {"LLM_Provider-X-FireRouter-Served-Model": " glm-5p3-flash "}}, "glm-5p3-flash"),
        ({"additional_headers": {"llm_provider-x-firerouter-served-model": "   "}}, None),
        ({"additional_headers": {}}, None),
        (None, None),
    ],
)
def test_get_fireworks_served_model_handles_casing_and_blanks(hidden_params: object, expected: str | None) -> None:
    assert get_fireworks_served_model(hidden_params) == expected
