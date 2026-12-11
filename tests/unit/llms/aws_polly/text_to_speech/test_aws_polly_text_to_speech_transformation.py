import json
from typing import Final
from unittest.mock import MagicMock, patch

import httpx
import pytest

import litellm
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler


@pytest.mark.asyncio
async def test_azure_ava_tts_with_custom_voice():
    """
    Test that when using a custom Azure voice (en-US-AndrewNeural),
    the SSML request body contains the selected voice.
    """
    from unittest.mock import patch

    import httpx

    mock_response_content = b"fake_audio_data"
    mock_httpx_response = MagicMock(spec=httpx.Response)
    mock_httpx_response.content = mock_response_content
    mock_httpx_response.status_code = 200
    mock_httpx_response.headers = {"content-type": "audio/mpeg"}

    with patch("litellm.llms.custom_httpx.http_handler.AsyncHTTPHandler.post") as mock_post:
        mock_post.return_value = mock_httpx_response

        response = await litellm.aspeech(
            model="azure/speech/azure-tts",
            voice="en-US-AndrewNeural",
            input="Hello, this is a test",
            api_base="https://eastus.tts.speech.microsoft.com",
            api_key="fake-key",
            response_format="mp3",
        )

        assert mock_post.called

        call_args = mock_post.call_args
        ssml_body = call_args.kwargs.get("data")

        assert ssml_body is not None
        assert "en-US-AndrewNeural" in ssml_body
        assert "Hello, this is a test" in ssml_body
        assert "<speak" in ssml_body
        assert "<voice" in ssml_body


@pytest.mark.asyncio
async def test_azure_ava_tts_fable_voice_mapping():
    """
    Test that when using OpenAI voice 'fable',
    it gets mapped to Azure voice 'en-GB-RyanNeural' in the SSML.
    """
    from unittest.mock import patch

    import httpx

    mock_response_content = b"fake_audio_data"
    mock_httpx_response = MagicMock(spec=httpx.Response)
    mock_httpx_response.content = mock_response_content
    mock_httpx_response.status_code = 200
    mock_httpx_response.headers = {"content-type": "audio/mpeg"}

    with patch("litellm.llms.custom_httpx.http_handler.AsyncHTTPHandler.post") as mock_post:
        mock_post.return_value = mock_httpx_response

        response = await litellm.aspeech(
            model="azure/speech/azure-tts",
            voice="fable",
            input="Testing voice mapping",
            api_base="https://eastus.tts.speech.microsoft.com",
            api_key="fake-key",
            response_format="mp3",
        )

        assert mock_post.called

        call_args = mock_post.call_args
        ssml_body = call_args.kwargs.get("data")

        assert ssml_body is not None
        assert "en-GB-RyanNeural" in ssml_body
        assert "fable" not in ssml_body.lower()
        assert "Testing voice mapping" in ssml_body
        assert "<speak" in ssml_body
        assert "<voice" in ssml_body


@pytest.mark.asyncio
@pytest.mark.usefixtures("fake_provider_credentials")
async def test_aws_polly_tts_with_native_voice():
    """
    Test AWS Polly TTS with a native Polly voice (Joanna).
    Verifies the request is formatted correctly for the Polly API.
    """
    import json
    from unittest.mock import patch

    import httpx

    # Mock response - Polly returns audio bytes directly
    mock_response_content = b"fake_audio_data"
    mock_httpx_response = MagicMock(spec=httpx.Response)
    mock_httpx_response.content = mock_response_content
    mock_httpx_response.status_code = 200
    mock_httpx_response.headers = {"content-type": "audio/mpeg"}

    with patch("litellm.llms.custom_httpx.http_handler.AsyncHTTPHandler.post") as mock_post:
        mock_post.return_value = mock_httpx_response

        response = await litellm.aspeech(
            model="aws_polly/neural",
            voice="Joanna",
            input="Hello, this is a test of AWS Polly",
            aws_region_name="us-east-1",
        )

        # Verify the mock was called
        assert mock_post.called

        # Get the call arguments - AWS Polly uses data= with JSON string (for SigV4 signing)
        call_args = mock_post.call_args
        request_data = call_args.kwargs.get("data")

        # Parse the JSON body
        assert request_data is not None
        request_body = json.loads(request_data)

        # Verify the request body is formatted correctly for Polly
        assert request_body["VoiceId"] == "Joanna"
        assert request_body["Text"] == "Hello, this is a test of AWS Polly"
        assert request_body["OutputFormat"] == "mp3"
        assert request_body["Engine"] == "neural"
        assert request_body.get("TextType", "text") == "text"


@pytest.mark.asyncio
@pytest.mark.usefixtures("fake_provider_credentials")
@pytest.mark.parametrize("engine", ["standard", "neural", "long-form", "generative"])
async def test_aws_polly_tts_sends_engine_from_model(engine: str) -> None:
    """
    The engine in the model name must reach Polly. speech() strips the
    provider prefix before the config reads it, which used to turn every
    engine into the neural default.
    """
    mock_httpx_response = MagicMock(spec=httpx.Response)
    mock_httpx_response.content = b"fake_audio_data"
    mock_httpx_response.status_code = 200
    mock_httpx_response.headers = {"content-type": "audio/mpeg"}

    with patch("litellm.llms.custom_httpx.http_handler.AsyncHTTPHandler.post") as mock_post:
        mock_post.return_value = mock_httpx_response

        await litellm.aspeech(
            model=f"aws_polly/{engine}",
            voice="Joanna",
            input="Hello",
            aws_region_name="us-east-1",
        )

        request_body = json.loads(mock_post.call_args.kwargs["data"])
        assert request_body["Engine"] == engine


@pytest.mark.asyncio
@pytest.mark.usefixtures("fake_provider_credentials")
async def test_aws_polly_tts_requests_ogg_opus_for_opus_response_format() -> None:
    def polly_echoes_the_request(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=request.content, headers={"content-type": "audio/ogg"})

    polly: Final = AsyncHTTPHandler(client=httpx.AsyncClient(transport=httpx.MockTransport(polly_echoes_the_request)))

    response: Final = await litellm.aspeech(
        model="aws_polly/neural",
        voice="Joanna",
        input="Hello",
        response_format="opus",
        aws_region_name="us-east-1",
        client=polly,
    )

    assert json.loads(response.content) == {
        "Engine": "neural",
        "OutputFormat": "ogg_opus",
        "Text": "Hello",
        "VoiceId": "Joanna",
        "TextType": "text",
    }


@pytest.mark.asyncio
@pytest.mark.usefixtures("fake_provider_credentials")
@pytest.mark.parametrize(
    ("response_format", "expected_format_fields"),
    [
        ("opus", {"OutputFormat": "ogg_opus"}),
        ("ogg_vorbis", {"OutputFormat": "ogg_vorbis", "SampleRate": "24000"}),
    ],
)
async def test_aws_polly_tts_sends_sample_rate_only_for_formats_that_accept_it(
    response_format: str, expected_format_fields: dict[str, str]
) -> None:
    def polly_echoes_the_request(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=request.content, headers={"content-type": "audio/ogg"})

    polly: Final = AsyncHTTPHandler(client=httpx.AsyncClient(transport=httpx.MockTransport(polly_echoes_the_request)))

    response: Final = await litellm.aspeech(
        model="aws_polly/neural",
        voice="Joanna",
        input="Hello",
        response_format=response_format,
        sample_rate="24000",
        aws_region_name="us-east-1",
        client=polly,
    )

    assert json.loads(response.content) == {
        "Engine": "neural",
        "Text": "Hello",
        "VoiceId": "Joanna",
        "TextType": "text",
        **expected_format_fields,
    }


@pytest.mark.asyncio
@pytest.mark.usefixtures("fake_provider_credentials")
async def test_aws_polly_tts_with_openai_voice_mapping():
    """
    Test AWS Polly TTS with OpenAI voice mapping (alloy -> Joanna).
    Verifies that OpenAI voices are correctly mapped to Polly voices.
    """
    import json
    from unittest.mock import patch

    import httpx

    mock_response_content = b"fake_audio_data"
    mock_httpx_response = MagicMock(spec=httpx.Response)
    mock_httpx_response.content = mock_response_content
    mock_httpx_response.status_code = 200
    mock_httpx_response.headers = {"content-type": "audio/mpeg"}

    with patch("litellm.llms.custom_httpx.http_handler.AsyncHTTPHandler.post") as mock_post:
        mock_post.return_value = mock_httpx_response

        response = await litellm.aspeech(
            model="aws_polly/neural",
            voice="alloy",
            input="Testing OpenAI voice mapping",
            aws_region_name="us-east-1",
        )

        assert mock_post.called

        call_args = mock_post.call_args
        request_data = call_args.kwargs.get("data")

        # Parse the JSON body
        assert request_data is not None
        request_body = json.loads(request_data)

        # Verify alloy was mapped to Joanna
        assert request_body["VoiceId"] == "Joanna"
        assert request_body["Text"] == "Testing OpenAI voice mapping"


@pytest.mark.asyncio
@pytest.mark.usefixtures("fake_provider_credentials")
async def test_aws_polly_tts_with_ssml():
    """
    Test AWS Polly TTS with SSML input.
    Verifies that SSML is detected and TextType is set correctly.
    """
    import json
    from unittest.mock import patch

    import httpx

    mock_response_content = b"fake_audio_data"
    mock_httpx_response = MagicMock(spec=httpx.Response)
    mock_httpx_response.content = mock_response_content
    mock_httpx_response.status_code = 200
    mock_httpx_response.headers = {"content-type": "audio/mpeg"}

    ssml_input = '<speak>Hello, <break time="500ms"/> this is SSML.</speak>'

    with patch("litellm.llms.custom_httpx.http_handler.AsyncHTTPHandler.post") as mock_post:
        mock_post.return_value = mock_httpx_response

        response = await litellm.aspeech(
            model="aws_polly/neural",
            voice="Joanna",
            input=ssml_input,
            aws_region_name="us-east-1",
        )

        assert mock_post.called

        call_args = mock_post.call_args
        request_data = call_args.kwargs.get("data")

        # Parse the JSON body
        assert request_data is not None
        request_body = json.loads(request_data)

        # Verify SSML is detected and TextType is set to ssml
        assert request_body["Text"] == ssml_input
        assert request_body["TextType"] == "ssml"
        assert request_body["VoiceId"] == "Joanna"
