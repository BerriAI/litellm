"""Cost parity for the realtime websocket translation scenarios on Azure OpenAI,
Gemini Live, Vertex Gemini Live and Bedrock Nova Sonic.

Each scenario mirrors the session flow and model of the baseline test(s) named in
its `sources`, judged by the three checks in cost_parity.py. A session bills as one
row on the scenario's fresh key: the websocket route generates its own call id and
RealtimeStreaming.log_messages logs once per session with usage combined over every
response.done, so the expected price is the summed usage of the session's
response.done events, split into text and audio tokens (cost_oracle.realtime_usage).
A custom-priced session bills at the deployment's own cost-map entry
(cost_calculator.handle_realtime_stream_cost_calculation tries custom_pricing_model
first), where audio tokens with no audio rate of their own borrow the text rates.
"""

from __future__ import annotations

import array
import base64
import wave
from collections.abc import Iterable
from itertools import chain
from pathlib import Path
from typing import Final

import pytest
from coverage_registry.schema import LlmCapability
from e2e_metadata import Capability, Mode
from llm_translation.cost_oracle import MissingUsage, Normalized, realtime_usage, unit_usage
from llm_translation.cost_parity import (
    PRICINGS,
    Clients,
    Deployment,
    Driver,
    Observation,
    Scenario,
    Turn,
    assert_rollups_reconcile,
    assert_turns_attributed,
    assert_turns_billed_at_rates,
    scenario_params,
    turn_rows,
)
from llm_translation.cost_parity_backends import (
    AZURE_GPT_REALTIME,
    AZURE_LIVE_TRANSCRIBE,
    BEDROCK_NOVA_SONIC,
    BEDROCK_NOVA_SONIC_UNMODED,
    GEMINI_LIVE,
    VERTEX_GEMINI_LIVE,
)
from llm_translation.realtime.realtime_client import (
    ConversationItemCreate,
    FunctionCallArgumentsDone,
    FunctionCallOutputItem,
    FunctionTool,
    InputAudioBufferAppend,
    InputAudioBufferCommit,
    InputTranscription,
    JsonSchema,
    JsonSchemaProperty,
    RealtimeSession,
    ReceivedEvent,
    ResponseCreate,
    ResponseDone,
    SessionConfig,
    SessionUpdate,
    TranscriptionAudio,
    TranscriptionAudioInput,
    TranscriptionSessionConfig,
    TranscriptionSessionUpdate,
    build_client,
    user_message,
)
from proxy_client import ProxyClient
from pydantic import BaseModel
from quota_management.spend_tracking.spend_e2e_client import SpendClient

pytestmark = pytest.mark.e2e

REALTIME: Final = "llm_translation/realtime/test_realtime_e2e.py"
NOVA_REALTIME: Final = "llm_translation/realtime/test_realtime_bedrock_e2e.py"
SESSION_ROW: Final = "realtime-session"
QUESTION_WAV: Final = Path(__file__).parent / "realtime" / "fixtures" / "weather_question_24k.wav"
NOVA_INPUT_RATE: Final = 16000
CHUNK_SECONDS: Final = 0.1
GA_INPUT_RATE: Final = 24000
CHUNK_BYTES: Final = int(NOVA_INPUT_RATE * CHUNK_SECONDS) * 2
TERSE_INSTRUCTIONS: Final = "You are a terse assistant. Reply in one short sentence."
MAX_TOOL_ROUNDS: Final = 4
WEATHER_TOOL: Final = FunctionTool(
    name="get_weather",
    description="Get the current temperature in Fahrenheit for a given city.",
    parameters=JsonSchema(properties={"city": JsonSchemaProperty(type="string")}, required=["city"]),
)


class CachedTokensDetails(BaseModel):
    text_tokens: int | None = None
    audio_tokens: int | None = None


class InputTokenDetails(BaseModel):
    text_tokens: int | None = None
    audio_tokens: int | None = None
    cached_tokens: int | None = None
    cached_tokens_details: CachedTokensDetails | None = None


class OutputTokenDetails(BaseModel):
    text_tokens: int | None = None
    audio_tokens: int | None = None


class ClipUsage(BaseModel):
    type: str
    seconds: float | None = None


class TranscriptionCompleted(BaseModel):
    usage: ClipUsage | None = None


def _clip_usage(completed: TranscriptionCompleted) -> Normalized:
    """litellm bills a transcribed clip by the usage on its completed event, per second
    for duration usage (cost_calculator._transcription_usage_cost)."""
    if completed.usage is None or completed.usage.type != "duration":
        return MissingUsage(f"duration usage on the completed transcription, got {completed.usage}")
    return unit_usage(completed.usage.seconds, "second")


class RealtimeUsage(BaseModel):
    input_tokens: int | None = None
    output_tokens: int | None = None
    input_token_details: InputTokenDetails | None = None
    output_token_details: OutputTokenDetails | None = None
    input_tokens_details: InputTokenDetails | None = None
    output_tokens_details: OutputTokenDetails | None = None


class WeatherArgs(BaseModel):
    city: str


class WeatherResult(BaseModel):
    city: str
    temperature_f: int


def _responses_done(events: tuple[ReceivedEvent, ...]) -> tuple[ResponseDone, ...]:
    return tuple(ResponseDone.model_validate_json(event.payload) for event in events if event.type == "response.done")


def _sum(values: Iterable[int | None]) -> int | None:
    counted: Final = tuple(values)
    return None if any(value is None for value in counted) else sum(value or 0 for value in counted)


def _input_details(usage: RealtimeUsage) -> InputTokenDetails:
    return usage.input_token_details or InputTokenDetails()


def _cached_details(usage: RealtimeUsage) -> CachedTokensDetails:
    return _input_details(usage).cached_tokens_details or CachedTokensDetails()


def _output_details(usage: RealtimeUsage) -> OutputTokenDetails:
    return usage.output_token_details or OutputTokenDetails()


def _input_counts(details: InputTokenDetails | None) -> str:
    if details is None:
        return "none"
    cached: Final = details.cached_tokens_details or CachedTokensDetails()
    return (
        f"text={details.text_tokens} audio={details.audio_tokens} cached={details.cached_tokens} "
        f"cached_text={cached.text_tokens} cached_audio={cached.audio_tokens}"
    )


def _output_counts(details: OutputTokenDetails | None) -> str:
    return "none" if details is None else f"text={details.text_tokens} audio={details.audio_tokens}"


def realtime_usage_trace(done: tuple[ResponseDone, ...]) -> str:
    """The numeric usage of every response.done, in order, for a failed calculation's
    message: totals and the text, audio and cache counts of the singular and the plural
    detail forms litellm emits. Only these counts are kept; no message, audio, header
    or key reaches the log. The bill is still priced from `_session_usage` alone."""
    usages: Final = tuple(
        None if item.response.usage is None else RealtimeUsage.model_validate(item.response.usage) for item in done
    )
    described: Final = tuple(
        "usage=none"
        if usage is None
        else (
            f"in={usage.input_tokens} out={usage.output_tokens} "
            f"input_token_details=[{_input_counts(usage.input_token_details)}] "
            f"input_tokens_details=[{_input_counts(usage.input_tokens_details)}] "
            f"output_token_details=[{_output_counts(usage.output_token_details)}] "
            f"output_tokens_details=[{_output_counts(usage.output_tokens_details)}]"
        )
        for usage in usages
    )
    return f"response.done={len(done)} " + "; ".join(f"#{index + 1} {text}" for index, text in enumerate(described))


def _session_usage(done: tuple[ResponseDone, ...]) -> Normalized:
    """The session's combined usage. Every response.done must carry usage, since one
    without it would leave part of the bill unaccounted for. Totals that a response
    omits stay missing; detail counts it omits mean none of that kind."""
    usages: Final = tuple(
        RealtimeUsage.model_validate(item.response.usage) for item in done if item.response.usage is not None
    )
    if not usages or len(usages) != len(done):
        return MissingUsage("response.done usage")
    return realtime_usage(
        input_tokens=_sum(usage.input_tokens for usage in usages),
        output_tokens=_sum(usage.output_tokens for usage in usages),
        input_audio_tokens=_sum(_input_details(usage).audio_tokens or 0 for usage in usages),
        cached_tokens=_sum(_input_details(usage).cached_tokens or 0 for usage in usages),
        cached_audio_tokens=_sum(_cached_details(usage).audio_tokens or 0 for usage in usages),
        output_audio_tokens=_sum(_output_details(usage).audio_tokens or 0 for usage in usages),
    )


def _session_turn(events: tuple[ReceivedEvent, ...]) -> Turn:
    done: Final = _responses_done(events)
    return Turn(
        request_id=SESSION_ROW,
        call_id=SESSION_ROW,
        usage=_session_usage(done),
        header_cost=None,
        trace=realtime_usage_trace(done),
    )


def _configure(session: RealtimeSession, config: SessionConfig) -> None:
    session.collect_until("session.created", timeout=20)
    session.send(SessionUpdate(session=config))
    session.collect_until("session.updated", timeout=20)


def _text_conversation(modalities: tuple[str, ...]) -> Driver:
    def drive(clients: Clients, key: str, model: str) -> tuple[Turn, ...]:
        with build_client(clients.proxy).connect(key=key, model=model) as session:
            _configure(
                session,
                SessionConfig(
                    modalities=list(modalities),
                    instructions="You are a terse assistant. Reply in one short sentence.",
                ),
            )
            session.send(user_message("Say the single word hello."))
            session.send(ResponseCreate())
            events: Final = session.collect_until("response.done", timeout=60)
        return (_session_turn(events),)

    return drive


def _answer_tool_calls(
    session: RealtimeSession, rounds: tuple[tuple[ReceivedEvent, ...], ...]
) -> tuple[ReceivedEvent, ...]:
    """Answer every get_weather call in each response.done until one arrives without
    a call, as the baseline's tool loop does; every round's events are kept, since
    each response.done is billed."""
    events: Final = session.collect_until("response.done", timeout=60)
    done: Final = _responses_done(events)
    outputs: Final = (done[-1].response.output or ()) if done else ()
    calls: Final = tuple(item for item in outputs if item.type == "function_call")
    collected: Final = (*rounds, events)
    if not calls:
        assert len(collected) > 1, "the model did not emit a function call"
        return tuple(chain.from_iterable(collected))
    assert len(collected) < MAX_TOOL_ROUNDS, f"still calling tools after {MAX_TOOL_ROUNDS} rounds"
    arguments: Final = tuple(
        FunctionCallArgumentsDone.model_validate_json(event.payload)
        for event in events
        if event.type == "response.function_call_arguments.done"
    )
    for call in arguments:
        session.send(
            ConversationItemCreate(
                item=FunctionCallOutputItem(
                    call_id=call.call_id,
                    output=WeatherResult(
                        city=WeatherArgs.model_validate_json(call.arguments).city, temperature_f=72
                    ).model_dump_json(),
                )
            )
        )
    session.send(ResponseCreate())
    return _answer_tool_calls(session, collected)


def _tool_round_trip(modalities: tuple[str, ...]) -> Driver:
    def drive(clients: Clients, key: str, model: str) -> tuple[Turn, ...]:
        with build_client(clients.proxy).connect(key=key, model=model) as session:
            _configure(
                session,
                SessionConfig(
                    modalities=list(modalities),
                    tools=[WEATHER_TOOL],
                    tool_choice="auto",
                    instructions=(
                        "Use the get_weather tool when asked about weather. "
                        "After receiving the result, state the temperature."
                    ),
                ),
            )
            session.send(user_message("What's the weather in Paris right now?"))
            session.send(ResponseCreate())
            events: Final = _answer_tool_calls(session, ())
        return (_session_turn(events),)

    return drive


def _ga_text_turn(clients: Clients, key: str, model: str) -> tuple[Turn, ...]:
    with build_client(clients.proxy).connect(key=key, model=model) as session:
        _configure(session, SessionConfig(instructions="Reply with the single word hello."))
        session.send(user_message("Say the single word hello."))
        session.send(ResponseCreate())
        events: Final = session.collect_until("response.done", timeout=60)
    return (_session_turn(events),)


def _response_create(clients: Clients, key: str, model: str) -> tuple[Turn, ...]:
    with build_client(clients.proxy).connect(key=key, model=model) as session:
        session.collect_until("session.created", timeout=30)
        session.send(SessionUpdate(session=SessionConfig(instructions=TERSE_INSTRUCTIONS)))
        session.collect_until("session.updated", timeout=30)
        session.send(user_message("Say the single word hello."))
        session.send(ResponseCreate())
        events: Final = session.collect_until("response.done", timeout=90)
    return (_session_turn(events),)


def _pcm16_at_nova_input_rate(path: Path) -> bytes:
    with wave.open(str(path), "rb") as wav:
        assert (wav.getnchannels(), wav.getsampwidth()) == (1, 2), "fixture must be mono PCM16"
        ratio: Final = wav.getframerate() / NOVA_INPUT_RATE
        source: Final = array.array("h", wav.readframes(wav.getnframes()))
    positions: Final = (index * ratio for index in range(int(len(source) / ratio) - 1))
    return array.array("h", (_interpolated(source, position) for position in positions)).tobytes()


def _interpolated(source: array.array[int], position: float) -> int:
    base: Final = int(position)
    fraction: Final = position - base
    return round(source[base] * (1 - fraction) + source[base + 1] * fraction)


def _pcm_append(pcm: bytes) -> InputAudioBufferAppend:
    return InputAudioBufferAppend(audio=base64.b64encode(pcm).decode())


def _mic_chunks(pcm: bytes) -> tuple[InputAudioBufferAppend, ...]:
    return tuple(_pcm_append(pcm[start : start + CHUNK_BYTES]) for start in range(0, len(pcm), CHUNK_BYTES))


def _voice_turn(clients: Clients, key: str, model: str) -> tuple[Turn, ...]:
    with build_client(clients.proxy).connect(key=key, model=model) as session:
        _configure(
            session,
            SessionConfig(
                modalities=["text", "audio"],
                instructions="You are a friendly assistant. Answer in two or three short sentences.",
            ),
        )
        events: Final = session.stream_and_collect(
            _mic_chunks(_pcm16_at_nova_input_rate(QUESTION_WAV)),
            tail=_pcm_append(bytes(CHUNK_BYTES)),
            interval=CHUNK_SECONDS,
            idle=15,
            timeout=90,
        )
    return (_session_turn(events),)


def _weather_pcm_chunks() -> tuple[bytes, ...]:
    with wave.open(str(QUESTION_WAV), "rb") as wav:
        assert (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) == (1, 2, GA_INPUT_RATE), (
            "fixture must be mono PCM16 at 24 kHz"
        )
        pcm: Final = wav.readframes(wav.getnframes())
    size: Final = int(GA_INPUT_RATE * CHUNK_SECONDS) * 2
    return tuple(pcm[start : start + size] for start in range(0, len(pcm), size))


def _live_transcription(clients: Clients, key: str, model: str) -> tuple[Turn, ...]:
    with build_client(clients.proxy).connect(key=key, model=model, intent="transcription") as session:
        transcription: Final = TranscriptionAudioInput(transcription=InputTranscription(model=model))
        config: Final = TranscriptionSessionConfig(audio=TranscriptionAudio(input=transcription))
        session.send(TranscriptionSessionUpdate(session=config))
        session.collect_until("session.updated", timeout=30)
        for chunk in _weather_pcm_chunks():
            session.send(_pcm_append(chunk))
        session.send(InputAudioBufferCommit())
        events: Final = session.collect_until("conversation.item.input_audio_transcription.completed", timeout=60)
    completed: Final = TranscriptionCompleted.model_validate_json(events[-1].payload)
    return (Turn(request_id=SESSION_ROW, call_id=SESSION_ROW, usage=_clip_usage(completed), header_cost=None),)


def _session(
    deployment: Deployment,
    capability: LlmCapability,
    sources: tuple[str, ...],
    drive: Driver,
    *,
    variant: str,
    capabilities: tuple[Capability, ...] = (),
) -> tuple[Scenario, ...]:
    return tuple(
        Scenario(
            endpoint="realtime",
            deployment=deployment,
            capability=capability,
            streaming="stream",
            pricing=pricing,
            sources=sources,
            drive=drive,
            capabilities=capabilities,
            variant=variant,
            call_id_in_metadata=False,
            cost_header=False,
            session_row=True,
            subject_mode=Mode.WEBSOCKET,
        )
        for pricing in PRICINGS
    )


TOOLS: Final = (Capability.FUNCTION_CALLING,)
TEXT: Final = ("text",)
AUDIO: Final = ("audio",)

SCENARIOS: Final = (
    *_session(
        AZURE_GPT_REALTIME,
        "basic",
        (f"{REALTIME}::test_text_conversation[azure]",),
        _text_conversation(TEXT),
        variant="text_session",
    ),
    *_session(
        GEMINI_LIVE,
        "basic",
        (f"{REALTIME}::test_text_conversation[gemini]",),
        _text_conversation(AUDIO),
        variant="text_session",
    ),
    *_session(
        VERTEX_GEMINI_LIVE,
        "basic",
        (f"{REALTIME}::test_text_conversation[vertex_ai]",),
        _text_conversation(AUDIO),
        variant="text_session",
    ),
    *_session(
        BEDROCK_NOVA_SONIC,
        "basic",
        (f"{REALTIME}::test_text_conversation[bedrock]",),
        _text_conversation(TEXT),
        variant="text_session",
    ),
    *_session(
        AZURE_GPT_REALTIME,
        "tool_use",
        (f"{REALTIME}::test_tool_call_round_trip[azure]",),
        _tool_round_trip(TEXT),
        variant="tool_session",
        capabilities=TOOLS,
    ),
    *_session(
        GEMINI_LIVE,
        "tool_use",
        (f"{REALTIME}::test_tool_call_round_trip[gemini]",),
        _tool_round_trip(AUDIO),
        variant="tool_session",
        capabilities=TOOLS,
    ),
    *_session(
        VERTEX_GEMINI_LIVE,
        "tool_use",
        (f"{REALTIME}::test_tool_call_round_trip[vertex_ai]",),
        _tool_round_trip(AUDIO),
        variant="tool_session",
        capabilities=TOOLS,
    ),
    *_session(
        BEDROCK_NOVA_SONIC,
        "tool_use",
        (f"{REALTIME}::test_tool_call_round_trip[bedrock]",),
        _tool_round_trip(TEXT),
        variant="tool_session",
        capabilities=TOOLS,
    ),
    *_session(
        BEDROCK_NOVA_SONIC_UNMODED,
        "basic",
        (f"{NOVA_REALTIME}::TestNovaSonicRealtime::test_nova_sonic_response_create_completes",),
        _response_create,
        variant="response_create",
    ),
    *_session(
        BEDROCK_NOVA_SONIC,
        "basic",
        (
            "llm_translation/realtime/test_realtime_bedrock_duplicate_text_e2e.py::TestNovaSonicAssistantText"
            "::test_nova_sonic_voice_turn_shows_each_sentence_once",
        ),
        _voice_turn,
        variant="voice_turn",
        capabilities=(Capability.AUDIO_INPUT, Capability.AUDIO_OUTPUT),
    ),
    *_session(
        AZURE_LIVE_TRANSCRIBE,
        "basic",
        (
            f"{REALTIME}::TestRealtimeLiveTranscription"
            "::test_spoken_question_streams_transcript_deltas_that_match_the_completed_transcript[azure]",
        ),
        _live_transcription,
        variant="live_transcription",
        capabilities=(Capability.AUDIO_INPUT,),
    ),
    *_session(
        AZURE_GPT_REALTIME,
        "basic",
        (f"{REALTIME}::test_azure_ga_text_turn_is_answered_and_billed",),
        _ga_text_turn,
        variant="ga_text_turn",
    ),
)


class TestRealtimeCostParity:
    @pytest.mark.parametrize("observed", scenario_params(SCENARIOS, "calculation"), indirect=True)
    def test_each_turn_is_billed_at_the_independent_price_of_its_usage(
        self, observed: Observation, proxy: ProxyClient
    ) -> None:
        assert_turns_billed_at_rates(observed, turn_rows(proxy, observed))

    @pytest.mark.parametrize("observed", scenario_params(SCENARIOS, "attribution"), indirect=True)
    def test_each_turn_has_one_spend_row_attributed_to_its_key_team_user_and_deployment(
        self, observed: Observation, proxy: ProxyClient
    ) -> None:
        assert_turns_attributed(proxy, observed, turn_rows(proxy, observed))

    @pytest.mark.parametrize("observed", scenario_params(SCENARIOS, "reconciliation"), indirect=True)
    def test_key_team_user_and_usage_export_spend_equal_the_spend_rows(
        self, observed: Observation, proxy: ProxyClient, spend: SpendClient
    ) -> None:
        assert_rollups_reconcile(spend, observed, turn_rows(proxy, observed))
