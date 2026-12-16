from litellm.llms.nvidia_nim.decisions.transformation import NvidiaNimDecisionsConfig
from litellm.utils import ProviderConfigManager
from litellm.types.utils import LlmProviders


def test_nvidia_decisions_provider_registration():
    config = ProviderConfigManager.get_provider_decisions_config(
        model="nvidia/nemotron-3.5-decision-8b", provider=LlmProviders.NVIDIA_NIM
    )
    assert isinstance(config, NvidiaNimDecisionsConfig)


def test_nvidia_decisions_url():
    config = NvidiaNimDecisionsConfig()
    assert config.get_complete_url(
        "https://integrate.api.nvidia.com/v1", "nvidia/nemotron-3.5-decision-8b"
    ) == "https://integrate.api.nvidia.com/v1/systemone"


def test_nvidia_decisions_default_base():
    assert NvidiaNimDecisionsConfig().get_default_api_base() == "https://integrate.api.nvidia.com/v1"
