# ElevenLabs realtime speech

Use the LiteLLM proxy's `/v1/realtime` WebSocket with `elevenlabs/eleven_v4_turbo` to synthesize text as it arrives. LiteLLM connects to the [ElevenLabs Text to Dialogue WebSocket](https://elevenlabs.io/docs/api-reference/text-to-dialogue/ttd-websocket). Scribe deployments on the same endpoint still transcribe audio.

## Configure the proxy

Set `ELEVENLABS_API_KEY` on the proxy with Text to Speech permissions. Set `ELEVENLABS_VOICE_ID` to a voice available to that account and `LITELLM_MASTER_KEY` to the proxy master key. Save this as `config.yaml`.

```yaml
model_list:
  - model_name: narrator
    litellm_params:
      model: elevenlabs/eleven_v4_turbo
      api_key: os.environ/ELEVENLABS_API_KEY
      voice: os.environ/ELEVENLABS_VOICE_ID
      output_format: pcm_24000
    model_info:
      mode: realtime
general_settings:
  master_key: os.environ/LITELLM_MASTER_KEY
```

Run `LITELLM_LOCAL_MODEL_COST_MAP=True litellm --config config.yaml` to use the model catalog bundled with this checkout. Setting `model_info.mode` to `realtime` makes health checks register the voice and close the WebSocket without synthesizing text. Existing speech deployments keep their HTTP health check by default.

The deployment also accepts `language_code`, `seed`, `apply_text_normalization`, and `enable_logging`. Use `api_base` for a regional HTTPS or WSS host.

## Stream text and play the result

Set `LITELLM_API_KEY` to a LiteLLM key authorized for `narrator`. The client needs Python and `websockets` 15. This example writes the audio to a mono, 24 kHz WAV file. Each text fragment is sent as written, so include spaces between words.

```python
import asyncio
import base64
import json
import os
import wave

from websockets.asyncio.client import connect


async def synthesize():
    headers = {"Authorization": f"Bearer {os.environ['LITELLM_API_KEY']}"}
    url = "ws://localhost:4000/v1/realtime?model=narrator"
    async with connect(url, additional_headers=headers) as socket:
        async def send_text():
            for text in ("Welcome to the show. ", "Here is today's first story."):
                item = {"type": "message", "role": "user", "content": [{"type": "input_text", "text": text}]}
                await socket.send(json.dumps({"type": "conversation.item.create", "item": item}))
            await socket.send(json.dumps({"type": "session.close"}))

        with wave.open("speech.wav", "wb") as audio:
            audio.setparams((1, 2, 24000, 0, "NONE", "NONE"))
            async for frame in socket:
                event = json.loads(frame)
                match event["type"]:
                    case "session.created":
                        await send_text()
                    case "response.output_audio.delta":
                        audio.writeframesraw(base64.b64decode(event["delta"]))
                    case "response.done":
                        print(event["response"]["usage"])
                    case "error":
                        raise RuntimeError(event["error"])


asyncio.run(synthesize())
```

To select a voice from the client, send `{"type":"session.update","session":{"audio":{"output":{"voice":"<VOICE_ID>"}}}}` before the first text. The proxy registers one voice per connection and sends `session.updated` after writing the registration. This confirms the local configuration. ElevenLabs can still reject the session. Every later `session.update` that keeps the voice gets its own `session.updated` without registering the voice again. Changing voices requires a new connection. Settings ElevenLabs cannot apply, such as `instructions` or another output format, are refused with an error, and so are options on `response.create` it cannot apply. Set `drop_params: true` on the deployment to drop them with a warning instead. Without a client override it uses the deployment voice. A deployment with no `voice` speaks with the LiteLLM `alloy` mapping, the ElevenLabs voice Rachel, and `session.created` reports the voice ID in use. A connection to this model with `?intent=transcription` is refused with an `invalid_request_error` and closed, since the model speaks text instead of transcribing audio.

The [dialogue streaming guide](https://elevenlabs.io/docs/eleven-api/guides/how-to/websockets/realtime-tdd) describes when audio starts. LiteLLM starts the provider WebSocket handshake while the client session is being established, then registers the selected voice before forwarding text. ElevenLabs closes a socket that receives nothing for 20 seconds, so when the first message comes more than 15 seconds after the session opens, LiteLLM registers the voice on a new connection instead. The provider can return audio before `response.create`. That event sends `flush` to generate any buffered text. The first text after a flush starts a new turn. LiteLLM emits the OpenAI Realtime response and audio lifecycle events for each turn. To finish the session, send `session.close` without waiting for a turn marker. The final message includes any remaining usage. Keep reading until the socket closes to receive the last audio. LiteLLM sends idle keep-alives automatically, and after five minutes without a client message, counted from when the session opens, it sends ElevenLabs the same close as `session.close`. Once ElevenLabs has started speaking a turn, it drops more text added to that turn that waits about a minute without `response.create` or `flush`, so closing after that, by the client or by the idle limit, ends the turn with a `something_went_wrong` error and that text is neither spoken nor billed. The standalone control frames `{"flush":true}`, `{"keep_alive":true}`, and `{"close_socket":true}` also work, and a client that wants to stay connected while quiet can send `{"keep_alive":true}` to restart the five minutes. The idle close lets a turn ElevenLabs is still generating finish before the socket closes. `response.cancel` is not supported because the ElevenLabs Text to Dialogue WebSocket does not expose a cancellation control, so LiteLLM returns an `invalid_request_error` and keeps the session open. With `drop_params: true` it is dropped with a warning instead.

When a guardrail screens typed input, LiteLLM holds a turn's text until the client ends the turn with `response.create`, `session.close`, `{"flush":true}`, or `{"close_socket":true}`, and screens the held text as one message. A `{"keep_alive":true}` sent in between, or a `response.create` refused with an error, leaves the text held. A blocked phrase split across messages is caught that way, and a masking guardrail masks the whole turn. Audio for that turn starts after that event. A blocked turn returns a `guardrail_violation` error and nothing from it is spoken or billed. A held turn is capped at 10 MB, and a text item past that cap gets a `held_text_too_large` error and is not added. Eleven v4 performs text in square brackets as an audio tag, so a masking guardrail's bracketed placeholder such as `[EMAIL]` comes out as a sound instead of being read aloud.

## Usage and cost

Each `response.done` includes `response.usage.input_characters`. LiteLLM estimates spend using the number of characters forwarded, including spaces, and the model's `input_cost_per_character` rate. The WebSocket does not return a billing receipt. If a client disconnects mid-turn, the estimate includes text already sent with `response.create`, `flush`, or `session.close`, even if the client did not receive all the audio, plus unflushed text up to the last point where ElevenLabs started generating it. ElevenLabs starts generating, and bills, once 40 characters, spaces included, and 8 words are waiting, and it keeps the last word back to count toward its next start. Unflushed text after that point adds no estimated spend, since ElevenLabs does not bill it either. If the provider rejects a turn before it produces audio, that turn adds no estimated spend. When the provider interrupts a turn that has already produced audio, the estimate includes that turn up to the text ElevenLabs had started generating when the turn's last audio chunk arrived, and excludes later queued turns, since ElevenLabs stops generating at the error. Voice registration and control messages add no characters.
