from ...openai.realtime.handler import OpenAIRealtime
from ..common_utils import BOSON_API_BASE


class BosonRealtime(OpenAIRealtime):
    def _get_default_api_base(self) -> str:
        return BOSON_API_BASE

    def _get_additional_headers(
        self,
        api_key: str,
        *,
        openai_beta_realtime: bool = False,
    ) -> dict[str, str]:  # mutable-ok: OpenAIRealtime declares dict
        return {"Authorization": f"Bearer {api_key}"}
