"""
Vertex AI Realtime (BidiGenerateContent) config.

Extends GeminiRealtimeConfig but adapts the WSS URL and auth header for the
Vertex AI endpoint instead of Google AI Studio.

URL pattern:
  wss://{vertex host for the location}/ws/
      google.cloud.aiplatform.v1.LlmBidiService/BidiGenerateContent

The host is the one ``litellm.llms.vertex_ai.common_utils.get_vertex_base_url``
resolves for the location: ``{region}-aiplatform.googleapis.com`` for a region,
``aiplatform.{geo}.rep.googleapis.com`` for the ``us`` / ``eu`` multi-regions,
and ``aiplatform.googleapis.com`` for ``global``.

Auth: OAuth2 Bearer token (not an API key).
"""

import json
from collections.abc import Awaitable, Callable
from typing import Final, Literal

from pydantic import TypeAdapter

from litellm import verbose_logger
from litellm.litellm_core_utils.core_helpers import (
    as_object_list,
    as_str_mapping,
    decoded_json_object,
    require_attributes,
)
from litellm.litellm_core_utils.url_utils import join_api_base
from litellm.llms.gemini.realtime.transformation import GeminiRealtimeConfig
from litellm.llms.vertex_ai.audio_transcription.realtime_transformation import (
    VertexChirpRealtimeConfig,
    is_vertex_speech_to_text_model,
)
from litellm.llms.vertex_ai.common_utils import get_vertex_base_url
from litellm.llms.vertex_ai.vertex_llm_base import VertexBase

_DECODED_JSON: Final = TypeAdapter(object)
_LIVE_ENDPOINTS: Final = frozenset(("/v1/realtime", "/vertex_ai/live"))


def confirm_live_setup_completed(first_message: str | bytes) -> Literal[True]:
    message: Final = as_str_mapping(_DECODED_JSON.validate_json(first_message))
    if message is not None and "setupComplete" in message:
        return True
    raise ValueError("Vertex AI Live answered the session setup without setupComplete")


class VertexAIRealtimeConfig(GeminiRealtimeConfig):
    """
    Realtime config for Vertex AI (BidiGenerateContent).

    ``access_token`` and ``project`` must be pre-resolved by the caller
    (they require async I/O) and injected at construction time.
    """

    def __init__(self, access_token: str, project: str, location: str, drop_params: bool = False) -> None:
        super().__init__(drop_params=drop_params)
        self._access_token = access_token
        self._project = project
        self._location = location

    def _include_function_response_id(self) -> bool:
        return False

    def _rejects_vad_tuning_with_detection_off(self) -> bool:
        return False

    def _rejects_undocumented_voices(self, model: str) -> bool:
        return True

    def _supports_avatars(self) -> bool:
        return True

    @classmethod
    def _cost_map_provider_prefixes(cls) -> tuple[str, ...]:
        return ("vertex_ai", "gemini")

    @classmethod
    def health_check_mode(cls, model: str) -> Literal["realtime"] | None:
        endpoints: Final = as_object_list(cls._model_cost_entry(model).get("supported_endpoints")) or ()
        return "realtime" if endpoints and _LIVE_ENDPOINTS.issuperset(endpoints) else None

    # ------------------------------------------------------------------
    # URL
    # ------------------------------------------------------------------

    def get_complete_url(
        self,
        api_base: str | None,
        model: str,
        api_key: str | None = None,  # noqa: ARG002
    ) -> str:
        """
        Build the Vertex AI Live WSS endpoint URL.

        If *api_base* is provided it overrides the default aiplatform host,
        allowing enterprise / VPC-SC deployments to point at a custom gateway.
        """
        if api_base:
            # Allow callers to supply a fully-qualified wss:// base URL.
            base: Final = api_base.replace("https://", "wss://").replace("http://", "ws://")
            return join_api_base(base, "ws/google.cloud.aiplatform.v1.LlmBidiService/BidiGenerateContent")

        host: Final = get_vertex_base_url(self._location).removeprefix("https://")
        return f"wss://{host}/ws/google.cloud.aiplatform.v1.LlmBidiService/BidiGenerateContent"

    # ------------------------------------------------------------------
    # Auth headers
    # ------------------------------------------------------------------

    def validate_environment(
        self,
        headers: dict[str, str],
        model: str,  # noqa: ARG002
        api_key: str | None = None,  # noqa: ARG002
    ) -> dict[str, str]:
        """
        Return headers with a Bearer token for Vertex AI.

        ``api_key`` is intentionally ignored — Vertex AI uses OAuth2 tokens,
        not API keys.  The token was resolved at config-construction time.
        """
        headers = dict(headers)
        headers["Authorization"] = f"Bearer {self._access_token}"
        if self._project:
            headers["x-goog-user-project"] = self._project
        return headers

    # ------------------------------------------------------------------
    # Audio MIME type — Vertex AI needs the sample rate in the MIME string
    # ------------------------------------------------------------------

    def get_audio_mime_type(self, input_audio_format: str = "pcm16") -> str:
        mime_types: Final = {
            # Gemini Live native audio (OpenAI GA realtime default) is 24kHz PCM.
            "pcm16": "audio/pcm;rate=24000",
            "g711_ulaw": "audio/pcmu",
            "g711_alaw": "audio/pcma",
        }
        return mime_types.get(input_audio_format, "application/octet-stream")

    # ------------------------------------------------------------------
    # Session setup message
    # ------------------------------------------------------------------

    def session_configuration_request(self, model: str) -> str:
        return json.dumps({"setup": self._build_vertex_ai_setup_config(model, {})})

    # ------------------------------------------------------------------
    # Request translation
    # ------------------------------------------------------------------

    def _vertex_model_path(self, model: str) -> str:
        """Return the fully-qualified Vertex AI model resource path."""
        return f"projects/{self._project}/locations/{self._location}/publishers/google/models/{model}"

    def _build_vertex_ai_setup_config(self, model: str, session_params: dict[str, object]) -> dict[str, object]:
        """Build Vertex AI setup configuration with proper model path and defaults."""
        # Normalize GA-remapped fields (``output_modalities``, nested
        # ``audio.input.transcription``, ``audio.input.turn_detection``) back to
        # their flat beta keys so ``map_openai_params`` picks them up. Without
        # this, GA clients' explicit modality / transcription / turn-detection
        # settings would be silently dropped because ``map_openai_params`` only
        # recognises the flat OpenAI-beta key names.
        session_params = self._normalize_session_payload_for_mapping(session_params)
        setup_config: Final = self.map_openai_params(optional_params={}, non_default_params=session_params, model=model)

        # Use full Vertex AI model path
        setup_config["model"] = self._vertex_model_path(model)

        # Add Vertex AI specific defaults if not provided
        generation_config: Final = setup_config.setdefault("generationConfig", {})
        generation_config.setdefault("responseModalities", ["AUDIO"])

        # Ensure Vertex defaults for realtimeInputConfig apply even when
        # the client provided a partial ``turn_detection`` (e.g. only
        # ``silence_duration_ms``). ``map_automatic_turn_detection`` sets
        # ``disabled=True`` whenever ``create_response`` is absent or
        # ``False``. Force ``disabled=False`` only when the client did
        # not explicitly request ``create_response: False`` or
        # ``turn_detection: null`` — the first of those paths
        # is how transcription guardrails suppress automatic responses,
        # and overriding it here would silently bypass the guardrail.
        # Vertex Live has no "VAD on, no auto-response" mode, so callers
        # that need that behaviour must accept that VAD is off.
        client_turn_detection: Final = session_params.get("turn_detection")
        client_disabled_auto_response: Final = (
            "turn_detection" in session_params and client_turn_detection is None
        ) or (isinstance(client_turn_detection, dict) and client_turn_detection.get("create_response") is False)
        realtime_input_config: Final = setup_config.setdefault("realtimeInputConfig", {})
        automatic_detection: Final = realtime_input_config.setdefault("automaticActivityDetection", {})
        if not client_disabled_auto_response:
            automatic_detection["disabled"] = False
        automatic_detection.setdefault("silenceDurationMs", 800)

        setup_config.setdefault("inputAudioTranscription", {})
        setup_config.setdefault("outputAudioTranscription", {})

        return self._finalize_gemini_live_setup(model, setup_config)

    def transform_realtime_request(
        self,
        message: str,
        model: str,
        session_configuration_request: str | None = None,
    ) -> list[str]:
        """
        Translate OpenAI realtime client messages to Vertex AI format.

        On the first ``session.update`` (when no setup has been sent yet) the
        full ``BidiGenerateContentSetup`` is built with Vertex AI's model path
        and forwarded. Any later ``session.update`` is dropped: Vertex AI
        documents ``setup`` as the first-and-only client message, and a second
        ``setup`` closes the connection with a 1007 policy error.
        """
        fields: Final = decoded_json_object(_DECODED_JSON.validate_python(json.loads(message)))
        msg_type: Final = fields.get("type")

        if msg_type == "session.update":
            session: Final = fields.get("session")
            session_params: Final = dict(as_str_mapping(session) or {})
            if session_configuration_request is None:
                setup_config: Final = self._build_vertex_ai_setup_config(
                    model, require_attributes(session or {}, dict[str, object], "items")
                )
                gemini_setup_msg: Final = json.dumps({"setup": setup_config})

                verbose_logger.debug("Vertex AI Realtime: Sending initial setup with tools to backend")
                return [gemini_setup_msg]

            # A follow-up session.update can't be forwarded as a second setup
            # (Vertex Live closes the WebSocket with 1007). If this drop is
            # silencing the audio-transcription guardrail's create_response
            # disable, surface a warning so operators know the model will
            # auto-respond before the guardrail can gate it on Vertex AI.
            client_turn_detection: Final = GeminiRealtimeConfig._extract_turn_detection(session_params)
            if isinstance(client_turn_detection, dict) and client_turn_detection.get("create_response") is False:
                verbose_logger.warning(
                    "Vertex AI Realtime: Dropping subsequent session.update "
                    "(turn_detection.create_response=False) — Vertex Live "
                    "rejects a second setup message. Audio-transcription "
                    "guardrails cannot suppress the model's auto-response on "
                    "Vertex AI in non-deferred mode."
                )
            else:
                verbose_logger.debug("Vertex AI Realtime: Ignoring session.update (setup already sent)")
            return []

        return super().transform_realtime_request(message, model, session_configuration_request)


def vertex_realtime_config(
    model: str,
    *,
    access_token: str,
    resolve_access_token: Callable[[], Awaitable[str]],
    project: str,
    location: str | None,
    drop_params: bool,
) -> VertexAIRealtimeConfig | VertexChirpRealtimeConfig:
    if is_vertex_speech_to_text_model(model):
        return VertexChirpRealtimeConfig(
            resolve_access_token=resolve_access_token, project=project, location=location, drop_params=drop_params
        )
    return VertexAIRealtimeConfig(
        access_token=access_token,
        project=project,
        location=VertexBase.get_vertex_region(vertex_region=location, model=model),
        drop_params=drop_params,
    )
