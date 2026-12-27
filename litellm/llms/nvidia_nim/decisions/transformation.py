from litellm.llms.base_llm.decisions.transformation import BaseDecisionsConfig


class NvidiaNimDecisionsConfig(BaseDecisionsConfig):
    """NVIDIA hosted Nemotron structured decisions."""

    path = "/v1/systemone"
    api_key_env = ("NVIDIA_NIM_API_KEY",)
    api_base_env = ("NVIDIA_NIM_API_BASE",)

    def get_default_api_base(self) -> str | None:
        return "https://integrate.api.nvidia.com/v1"
