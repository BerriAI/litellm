"""
Test the audio utils functionality in litellm_core_utils/audio_utils/utils.py
"""

import base64
import io
import os
import struct
import sys
import tempfile
import wave
from pathlib import Path
from typing import Final
from unittest.mock import mock_open, patch

import numpy as np
import pytest
import soundfile as sf

from litellm.litellm_core_utils.audio_utils.utils import (
    AUDIO_BYTES_PER_TOKEN,
    AUDIO_TOKENS_PER_SECOND,
    DEFAULT_AUDIO_TOKEN_ESTIMATE,
    ProcessedAudioFile,
    calculate_request_duration,
    estimate_audio_tokens,
    get_audio_file_content_hash,
    get_audio_file_for_health_check,
    get_audio_file_name,
    process_audio_file,
)


def _encoded_audio(seconds: int, sample_rate: int, channels: int, container: str) -> str:
    buffer: Final = io.BytesIO()
    with sf.SoundFile(buffer, "w", samplerate=sample_rate, channels=channels, format=container) as audio:
        audio.buffer_write(b"\0" * (seconds * sample_rate * channels * 2), dtype="int16")
    return base64.b64encode(buffer.getvalue()).decode()


@pytest.mark.parametrize(
    ("sample_rate", "channels", "container"), [(8000, 1, "WAV"), (48000, 2, "WAV"), (24000, 1, "FLAC")]
)
def test_audio_estimate_uses_duration_independent_of_sample_rate_channels_and_compression(
    sample_rate: int, channels: int, container: str
) -> None:
    assert estimate_audio_tokens(_encoded_audio(1, sample_rate, channels, container)) == AUDIO_TOKENS_PER_SECOND
    assert estimate_audio_tokens(_encoded_audio(31, sample_rate, channels, container)) == 31 * AUDIO_TOKENS_PER_SECOND


# Audio rates verified 2026-10-28: https://ai.google.dev/gemini-api/docs/generate-content/media-resolution and
# https://developers.openai.com/api/docs/guides/voice-latency-cost
@pytest.mark.parametrize(
    ("models", "fallback", "expected"),
    [
        (("openai/gpt-audio-1.5",), "gemini-3.8-flash", 10),
        (("gpt-audio-1.5", "gemini/gemini-3.8-flash"), None, 25),
        (("vertex_ai/gemini-3.8-flash",), None, 25),
        (("openrouter/google/gemini-3.8-flash",), None, 25),
        (("azure/audio-deployment",), "gpt-audio-1.5", 10),
        (("opaque-deployment",), "gemini-3.8-flash", 25),
        ((), "gemini-3.8-flash", 25),
        (("gemini/gemini-2.5-flash", "gemini/gemini-3-pro-preview"), None, 32),
        (("other/gemini-3.8-flash",), None, 10),
    ],
)
def test_audio_estimate_prefers_each_backend_rate_over_the_requested_model(
    models: tuple[str, ...], fallback: str | None, expected: int
) -> None:
    assert estimate_audio_tokens(_encoded_audio(1, 8000, 1, "WAV"), models, fallback) == expected


@pytest.mark.parametrize("data", [None, "", "invalid-base64!", base64.b64encode(b"unreadable audio").decode()])
def test_audio_estimate_retains_nonzero_fallback_for_unreadable_audio(data: str | None) -> None:
    assert estimate_audio_tokens(data) == DEFAULT_AUDIO_TOKEN_ESTIMATE


def test_audio_estimate_reads_a_wav_clip_length_without_soundfile(monkeypatch: pytest.MonkeyPatch) -> None:
    buffer: Final = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(2)
        wav.setsampwidth(2)
        wav.setframerate(44100)
        wav.writeframes(b"\0" * (31 * 44100 * 2 * 2))
    monkeypatch.setitem(sys.modules, "soundfile", None)

    assert estimate_audio_tokens(base64.b64encode(buffer.getvalue()).decode()) == 31 * AUDIO_TOKENS_PER_SECOND


def test_audio_estimate_reads_a_streamed_wav_with_unknown_length_headers_without_soundfile(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    buffer: Final = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(24000)
        wav.writeframes(b"\0" * (6 * 24000 * 2))
    clip: Final = buffer.getvalue()
    unknown_length: Final = b"\xff\xff\xff\xff"
    streamed: Final = clip[:4] + unknown_length + clip[8:40] + unknown_length + clip[44:]
    monkeypatch.setitem(sys.modules, "soundfile", None)

    assert estimate_audio_tokens(base64.b64encode(streamed).decode()) == 6 * AUDIO_TOKENS_PER_SECOND


_ID3_TAG_OF_1000_BYTES: Final = b"ID3\x04\x00\x00\x00\x00\x07\x68" + b"\x00" * 1000
_MPEG1_LAYER3_32KBPS_44KHZ_MONO_HEADER: Final = b"\xff\xfb\x10\xc4"
_MPEG1_LAYER3_32KBPS_44KHZ_STEREO_HEADER: Final = b"\xff\xfb\x10\x00"
_MPEG1_LAYER3_320KBPS_44KHZ_STEREO_HEADER: Final = b"\xff\xfb\xe0\x00"


def _encoded_mp3(seconds: int, sample_rate: int) -> bytes:
    buffer: Final = io.BytesIO()
    sf.write(buffer, np.zeros(seconds * sample_rate, dtype="float32"), sample_rate, format="MP3")
    return buffer.getvalue()


@pytest.mark.parametrize(
    ("seconds", "sample_rate", "prefix"),
    [(60, 44100, b""), (23, 16000, b""), (10, 8000, b""), (60, 44100, _ID3_TAG_OF_1000_BYTES)],
    ids=["mpeg1", "mpeg2", "mpeg2.5", "id3-tagged"],
)
def test_audio_estimate_reads_an_mp3_clip_length_without_soundfile(
    monkeypatch: pytest.MonkeyPatch, seconds: int, sample_rate: int, prefix: bytes
) -> None:
    clip: Final = prefix + _encoded_mp3(seconds, sample_rate)
    monkeypatch.setitem(sys.modules, "soundfile", None)

    estimate: Final = estimate_audio_tokens(base64.b64encode(clip).decode())

    assert abs(estimate - seconds * AUDIO_TOKENS_PER_SECOND) <= AUDIO_TOKENS_PER_SECOND


def test_audio_estimate_reads_a_constant_bitrate_mp3_length_without_soundfile(monkeypatch: pytest.MonkeyPatch) -> None:
    frame: Final = _MPEG1_LAYER3_32KBPS_44KHZ_MONO_HEADER + b"\x00" * 100
    clip: Final = frame * (60 * 32000 // 8 // len(frame))
    monkeypatch.setitem(sys.modules, "soundfile", None)

    estimate: Final = estimate_audio_tokens(base64.b64encode(clip).decode())

    assert abs(estimate - 60 * AUDIO_TOKENS_PER_SECOND) <= AUDIO_TOKENS_PER_SECOND


@pytest.mark.parametrize("soundfile_installed", [True, False])
def test_audio_estimate_reads_a_variable_bitrate_mp3_length_without_a_xing_header(
    monkeypatch: pytest.MonkeyPatch, soundfile_installed: bool
) -> None:
    loud_frame: Final = _MPEG1_LAYER3_320KBPS_44KHZ_STEREO_HEADER + b"\x00" * 1040
    quiet_frame: Final = _MPEG1_LAYER3_32KBPS_44KHZ_STEREO_HEADER + b"\x00" * 100
    pairs: Final = 600
    if not soundfile_installed:
        monkeypatch.setitem(sys.modules, "soundfile", None)

    estimate: Final = estimate_audio_tokens(base64.b64encode((loud_frame + quiet_frame) * pairs).decode())

    assert abs(estimate - 2 * pairs * 1152 / 44100 * AUDIO_TOKENS_PER_SECOND) <= AUDIO_TOKENS_PER_SECOND


def test_audio_estimate_counts_bytes_after_the_last_mp3_frame_at_the_first_frame_bitrate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frame: Final = _MPEG1_LAYER3_32KBPS_44KHZ_MONO_HEADER + b"\x00" * 100
    clip: Final = frame + b"\x00" * (60 * 32000 // 8)
    monkeypatch.setitem(sys.modules, "soundfile", None)

    estimate: Final = estimate_audio_tokens(base64.b64encode(clip).decode())

    assert abs(estimate - 60 * AUDIO_TOKENS_PER_SECOND) <= AUDIO_TOKENS_PER_SECOND


def test_audio_estimate_retains_size_based_fallback_for_large_unreadable_audio() -> None:
    data: Final = base64.b64encode(b"\0" * (AUDIO_BYTES_PER_TOKEN * 400)).decode()
    assert estimate_audio_tokens(data) == 400


def test_audio_estimate_bounds_base64_allocation_before_decoding() -> None:
    data: Final = base64.b64encode(b"\0" * (16 * 1024 * 1024 + 1)).decode()
    with patch("base64.b64decode", side_effect=AssertionError("oversized audio must not be decoded")) as decode:
        estimate: Final = estimate_audio_tokens(data)
    assert estimate == len(data) * 3 // 4 // AUDIO_BYTES_PER_TOKEN
    decode.assert_not_called()


class TestProcessAudioFile:
    """Test the process_audio_file function with various input types"""

    def test_process_bytes_input(self):
        """Test processing raw bytes input"""
        audio_data = b"fake audio data"
        result = process_audio_file(audio_data)

        assert isinstance(result, ProcessedAudioFile)
        assert result.file_content == audio_data
        assert result.filename == "audio.wav"
        assert result.content_type == "audio/wav"

    def test_process_bytearray_input(self):
        """Test processing bytearray input"""
        audio_data = bytearray(b"fake audio data")
        result = process_audio_file(audio_data)

        assert isinstance(result, ProcessedAudioFile)
        assert result.file_content == bytes(audio_data)
        assert result.filename == "audio.wav"
        assert result.content_type == "audio/wav"

    def test_process_pathlib_input(self):
        """pathlib.Path is a Python-level type HTTP form values can't fabricate."""
        from pathlib import Path

        test_content = b"test audio content"

        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as temp_file:
            temp_file.write(test_content)
            temp_file_path = temp_file.name

        try:
            result = process_audio_file(Path(temp_file_path))

            assert isinstance(result, ProcessedAudioFile)
            assert result.file_content == test_content
            assert result.filename == os.path.basename(temp_file_path)
            assert result.content_type == "audio/mpeg"
        finally:
            os.unlink(temp_file_path)

    def test_process_bare_str_path_rejected(self):
        """Bare str paths are rejected — when this runs in a proxy request
        handler the value is attacker-controlled, and opening it as a path
        is an arbitrary local file read."""
        with pytest.raises(ValueError, match="does not accept bare str inputs"):
            process_audio_file("/etc/passwd")

    def test_process_tuple_input_with_bytes(self):
        """Test processing tuple input with bytes content"""
        filename = "test.wav"
        audio_data = b"fake audio data"
        audio_tuple = (filename, audio_data)

        result = process_audio_file(audio_tuple)

        assert isinstance(result, ProcessedAudioFile)
        assert result.file_content == audio_data
        assert result.filename == filename
        assert result.content_type == "audio/wav"

    def test_process_tuple_input_with_pathlib_content(self):
        """Tuple input with pathlib.Path content is allowed; bare str content is not."""
        from pathlib import Path

        test_content = b"test audio content"

        with tempfile.NamedTemporaryFile(suffix=".flac", delete=False) as temp_file:
            temp_file.write(test_content)
            temp_file_path = temp_file.name

        try:
            filename = "custom_name.flac"
            audio_tuple = (filename, Path(temp_file_path))

            result = process_audio_file(audio_tuple)

            assert isinstance(result, ProcessedAudioFile)
            assert result.file_content == test_content
            assert result.filename == filename
            assert result.content_type == "audio/flac"
        finally:
            os.unlink(temp_file_path)

    def test_process_file_like_object(self):
        """Test processing file-like object input"""
        test_content = b"test audio content"
        file_obj = io.BytesIO(test_content)
        file_obj.name = "test_audio.ogg"

        result = process_audio_file(file_obj)

        assert isinstance(result, ProcessedAudioFile)
        assert result.file_content == test_content
        assert result.filename == "test_audio.ogg"
        assert result.content_type == "audio/ogg"

        # Verify file pointer was reset
        assert file_obj.tell() == 0

    def test_process_file_like_object_without_name(self):
        """Test processing file-like object without name attribute"""
        test_content = b"test audio content"
        file_obj = io.BytesIO(test_content)

        result = process_audio_file(file_obj)

        assert isinstance(result, ProcessedAudioFile)
        assert result.file_content == test_content
        assert result.filename == "audio.wav"
        assert result.content_type == "audio/wav"

    def test_process_tuple_with_file_like_object(self):
        """Test processing tuple with file-like object as content"""
        test_content = b"test audio content"
        file_obj = io.BytesIO(test_content)

        filename = "custom.mp3"
        audio_tuple = (filename, file_obj)

        result = process_audio_file(audio_tuple)

        assert isinstance(result, ProcessedAudioFile)
        assert result.file_content == test_content
        assert result.filename == filename
        assert result.content_type == "audio/mpeg"

        # Verify file pointer was reset
        assert file_obj.tell() == 0

    def test_mime_type_detection_various_extensions(self):
        """Test MIME type detection for various audio file extensions"""
        test_cases = [
            ("test.wav", "audio/wav"),
            ("test.mp3", "audio/mpeg"),
            ("test.flac", "audio/flac"),
            ("test.ogg", "audio/ogg"),
            ("test.aac", "audio/aac"),
            ("test.m4a", "audio/x-m4a"),
        ]

        for filename, expected_mime_type in test_cases:
            audio_tuple = (filename, b"fake content")
            result = process_audio_file(audio_tuple)
            assert result.content_type == expected_mime_type, f"Failed for {filename}"

    def test_mime_type_fallback_for_unknown_extension(self):
        """Test MIME type fallback for unknown file extensions"""
        audio_tuple = ("test.unknown", b"fake content")
        result = process_audio_file(audio_tuple)

        assert result.content_type == "audio/wav"  # Should fallback to default

    def test_process_pathlike_object(self):
        """Test processing os.PathLike object"""
        test_content = b"test audio content"

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_file:
            temp_file.write(test_content)
            temp_file_path = temp_file.name

        try:
            # Convert to pathlib.Path
            from pathlib import Path

            path_obj = Path(temp_file_path)

            result = process_audio_file(path_obj)

            assert isinstance(result, ProcessedAudioFile)
            assert result.file_content == test_content
            assert result.filename == os.path.basename(temp_file_path)
            assert result.content_type == "audio/wav"
        finally:
            os.unlink(temp_file_path)

    def test_invalid_input_type(self):
        """Test that invalid input types raise ValueError"""
        with pytest.raises(ValueError, match="Unsupported audio_file type"):
            process_audio_file(123)  # Invalid type

    def test_invalid_tuple_length(self):
        """Test that tuple with less than 2 elements raises ValueError"""
        with pytest.raises(ValueError, match="Tuple must have at least 2 elements"):
            process_audio_file(("only_one_element",))

    def test_invalid_tuple_content_type(self):
        """Test that tuple with unsupported content type raises ValueError"""
        with pytest.raises(ValueError, match="Unsupported content type in tuple"):
            process_audio_file(("filename", 123))  # Invalid content type

    def test_tuple_with_none_filename(self):
        """Test tuple with None filename gets default name"""
        audio_tuple = (None, b"fake content")
        result = process_audio_file(audio_tuple)

        assert result.filename == "audio.wav"
        assert result.content_type == "audio/wav"


class TestCalculateRequestDuration:
    """Test the calculate_request_duration function"""

    @pytest.mark.skipif(
        os.environ.get("SKIP_AUDIO_TESTS") == "true",
        reason="Skipping audio tests - soundfile may not be available",
    )
    def test_bytesio_at_end_position(self):
        """
        Test that calculate_request_duration handles BytesIO with file pointer at end.
        This reproduces and verifies the fix for the OGG file bug where BytesIO
        position was at the end after a previous read(), causing "Format not recognised" error.
        """
        # Create a simple WAV file in memory (44 bytes header + some data)
        # This is a minimal valid WAV file
        wav_header = (
            b"RIFF"
            + (36 + 8).to_bytes(4, "little")  # ChunkSize
            + b"WAVE"
            + b"fmt "
            + (16).to_bytes(4, "little")  # Subchunk1Size
            + (1).to_bytes(2, "little")  # AudioFormat (PCM)
            + (1).to_bytes(2, "little")  # NumChannels
            + (16000).to_bytes(4, "little")  # SampleRate
            + (32000).to_bytes(4, "little")  # ByteRate
            + (2).to_bytes(2, "little")  # BlockAlign
            + (16).to_bytes(2, "little")  # BitsPerSample
            + b"data"
            + (8).to_bytes(4, "little")  # Subchunk2Size
            + b"\x00\x00\x00\x00\x00\x00\x00\x00"  # Sample data
        )

        # Create BytesIO object
        file_obj = io.BytesIO(wav_header)
        file_obj.name = "test_audio.wav"

        # Simulate the bug: something reads from the file first, moving position to end
        _ = file_obj.read()
        assert file_obj.tell() == len(wav_header), "File position should be at end"

        # Call calculate_request_duration - this would fail before the fix
        duration = calculate_request_duration(file_obj)

        # Verify it succeeded (returns a duration, not None)
        assert duration is not None, "Duration should be calculated even when BytesIO is at end"
        assert isinstance(duration, float), "Duration should be a float"
        assert duration > 0, "Duration should be positive"

        # Verify the file position was restored
        assert file_obj.tell() == len(wav_header), "File position should be restored to original position"


def _unsized_flac() -> bytes:
    streaminfo: Final = (
        struct.pack(">HH", 4096, 4096) + bytes(6) + ((16000 << 44) | (15 << 36)).to_bytes(8, "big") + bytes(16)
    )
    return b"fLaC" + b"\x80" + len(streaminfo).to_bytes(3, "big") + streaminfo


def test_duration_is_unknown_for_a_flac_that_does_not_state_its_length() -> None:
    assert calculate_request_duration(_unsized_flac()) is None


def _mp4_box(box_type: bytes, payload: bytes) -> bytes:
    return struct.pack(">I", 8 + len(payload)) + box_type + payload


def _m4a(timescale: int, duration: int) -> bytes:
    movie_header: Final = bytes(12) + struct.pack(">II", timescale, duration) + bytes(80)
    return (
        _mp4_box(b"ftyp", b"M4A \x00\x00\x02\x00")
        + _mp4_box(b"mdat", bytes(32))
        + _mp4_box(b"moov", _mp4_box(b"mvhd", movie_header))
    )


_UNKNOWN_SIZE: Final = b"\x01" + b"\xff" * 7


def _ebml(element_id: str, payload: bytes, size: bytes | None = None) -> bytes:
    return bytes.fromhex(element_id) + (size or (0x4000 | len(payload)).to_bytes(2, "big")) + payload


def _webm(info: bytes, clusters: bytes, size: bytes | None = None) -> bytes:
    return _ebml("1a45dfa3", _ebml("4282", b"webm")) + _ebml("18538067", _ebml("1549a966", info) + clusters, size)


def _simple_block(timestamp: int) -> bytes:
    return _ebml("a3", b"\x81" + struct.pack(">h", timestamp) + b"\x80" + bytes(8))


def _cluster(timestamp: int, blocks: bytes, size: bytes | None = None) -> bytes:
    return _ebml("1f43b675", _ebml("e7", timestamp.to_bytes(2, "big")) + blocks, size)


_MILLISECOND_SCALE: Final = _ebml("2ad7b1", (1_000_000).to_bytes(3, "big"))
_BLOCK_GROUP_AT_40: Final = _ebml("a0", _ebml("a1", b"\x81" + struct.pack(">h", 40) + b"\x00" + bytes(8)))


@pytest.mark.parametrize(
    ("audio", "seconds"),
    [
        pytest.param(_m4a(1000, 6500), 6.5, id="m4a"),
        pytest.param(
            _webm(_MILLISECOND_SCALE + _ebml("4489", struct.pack(">d", 6500.0)), _cluster(0, _simple_block(20))),
            6.5,
            id="webm-with-stated-duration",
        ),
        pytest.param(
            _webm(_ebml("2ad7b1", (500_000).to_bytes(3, "big")) + _ebml("4489", struct.pack(">f", 6500.0)), b""),
            3.25,
            id="webm-with-its-own-timestamp-scale",
        ),
        pytest.param(
            _webm(
                _MILLISECOND_SCALE,
                _cluster(0, _simple_block(0) + _simple_block(4980), _UNKNOWN_SIZE)
                + _cluster(5000, _simple_block(0) + _simple_block(1500), _UNKNOWN_SIZE),
                _UNKNOWN_SIZE,
            ),
            6.5,
            id="webm-recorded-live",
        ),
        pytest.param(_webm(_MILLISECOND_SCALE, _cluster(3000, _BLOCK_GROUP_AT_40)), 3.04, id="webm-block-group"),
    ],
)
def test_duration_is_read_from_containers_libsndfile_cannot_open(audio: bytes, seconds: float) -> None:
    assert calculate_request_duration(("recording", audio)) == pytest.approx(seconds)


@pytest.mark.parametrize(
    "audio",
    [
        pytest.param(_mp4_box(b"ftyp", b"") + _mp4_box(b"free", b"") * 10_000 + _m4a(1000, 6000), id="mp4-too-many-boxes"),
        pytest.param(_m4a(1000, 0), id="m4a-without-a-length"),
        pytest.param(_m4a(0, 6500), id="m4a-without-a-timescale"),
        pytest.param(_m4a(1000, 6500)[:-90], id="m4a-cut-off"),
        pytest.param(_webm(_MILLISECOND_SCALE, b""), id="webm-without-blocks"),
        pytest.param(_webm(_ebml("4489", struct.pack(">d", float("inf"))), b""), id="webm-infinite"),
        pytest.param(_webm(_ebml("4489", struct.pack(">d", float("nan"))), b""), id="webm-nan"),
        pytest.param(b"\x1a\x45\xdf\xa3", id="webm-magic-only"),
        pytest.param(b"\x1a\x45\xdf\xa3\x80" + bytes(64), id="webm-zero-filled"),
    ],
)
def test_duration_is_unknown_when_the_container_does_not_give_one(audio: bytes) -> None:
    assert calculate_request_duration(("recording", audio)) is None


class TestGetAudioFileContentHash:
    """Test the get_audio_file_content_hash function for cache key generation"""

    def test_different_content_same_filename_different_hash(self):
        """Test that different content with same filename produces different hashes"""
        content1 = b"audio content 1"
        content2 = b"audio content 2"
        filename = "test.mp3"

        hash1 = get_audio_file_content_hash((filename, content1))
        hash2 = get_audio_file_content_hash((filename, content2))

        assert hash1 != hash2, "Different content should produce different hashes"

    def test_same_content_same_hash(self):
        """Test that same content produces same hash"""
        content = b"same audio content"
        filename1 = "test1.mp3"
        filename2 = "test2.mp3"

        hash1 = get_audio_file_content_hash((filename1, content))
        hash2 = get_audio_file_content_hash((filename2, content))

        assert hash1 == hash2, "Same content should produce same hash regardless of filename"

    def test_bytes_input(self):
        """Test that raw bytes input works"""
        content = b"raw bytes content"
        hash1 = get_audio_file_content_hash(content)
        hash2 = get_audio_file_content_hash(content)

        assert hash1 == hash2, "Same bytes should produce same hash"
        assert len(hash1) == 64, "SHA-256 hash should be 64 characters"

    def test_fallback_to_filename(self):
        """Test that function falls back to filename when content extraction fails"""

        # Use a non-readable object that will trigger fallback
        class UnreadableFile:
            def __init__(self, name):
                self.name = name

        file_obj = UnreadableFile("test.mp3")
        hash_result = get_audio_file_content_hash(file_obj)

        assert isinstance(hash_result, str)
        assert len(hash_result) == 64, "Should return valid hash even on fallback"


class TestNormalizeTranscriptionLanguageToBcp47:
    @pytest.mark.parametrize(
        "language,expected",
        [
            ("en", "en-US"),
            ("EN", "en-US"),
            ("ja", "ja-JP"),
            ("en-US", "en-US"),
            ("en-GB", "en-GB"),
            ("auto", "auto"),
            ("xx", "xx"),
        ],
    )
    def test_normalization(self, language, expected):
        from litellm.litellm_core_utils.audio_utils.utils import (
            normalize_transcription_language_to_bcp47,
        )

        assert normalize_transcription_language_to_bcp47(language) == expected


class TestResolveSpeechMediaType:
    @pytest.mark.parametrize(
        ("upstream_content_type", "response_format", "expected"),
        [
            ("audio/wav", None, "audio/wav"),
            ("AUDIO/WAV", None, "audio/wav"),
            ("audio/flac; charset=binary", "mp3", "audio/flac"),
            ("application/json", "flac", "audio/flac"),
            ("application/octet-stream", "pcm", "audio/pcm"),
            (None, "wav", "audio/wav"),
            (None, "WAV", "audio/wav"),
            (None, "opus", "audio/opus"),
            (None, "aac", "audio/aac"),
            (None, "mp3", "audio/mpeg"),
            (None, "mp4", "audio/mpeg"),
            (None, "bogus", "audio/mpeg"),
            (None, None, "audio/mpeg"),
            ("", None, "audio/mpeg"),
        ],
    )
    def test_resolution(self, upstream_content_type, response_format, expected):
        from litellm.litellm_core_utils.audio_utils.utils import resolve_speech_media_type

        resolved = resolve_speech_media_type(
            upstream_content_type=upstream_content_type,
            response_format=response_format,
        )
        assert resolved == expected


class TestSpeechMediaTypeFromAudioBytes:
    @pytest.mark.parametrize(
        ("audio", "expected"),
        [
            (b"RIFF\x24\x00\x00\x00WAVEfmt ", "audio/wav"),
            (b"fLaC\x00\x00\x00\x22", "audio/flac"),
            (b"OggS" + b"\x00" * 24 + b"OpusHead", "audio/opus"),
            (b"OggS" + b"\x00" * 24 + b"\x01vorbis", "audio/ogg"),
            (b"ID3\x04\x00\x00\x00\x00\x00\x00", "audio/mpeg"),
            (b"\xff\xfb\x90\x64", "audio/mpeg"),
            (b"\xff\xf3\x80\x00", "audio/mpeg"),
            (b"\xff\xf1\x50\x80", "audio/aac"),
            (b"\xff\xf9\x50\x80", "audio/aac"),
            (b"RIFF\x24\x00\x00\x00AVI LIST", None),
            (b"\xff\xff\xff\xff\xff\xff", None),
            (b"\xff\xfb\xf0\x00", None),
            (b"\xff\xfb\x9c\x00", None),
            (b"\xff\xeb\x90\x00", None),
            (b"\xff\xf1\xf4\x80", None),
            (b"\xff\x00\x00\x00", None),
            (b"\x00\x01\x02\x03\x04\x05", None),
            (b"\xff\xfb", None),
            (b"\xff", None),
            (b"", None),
        ],
    )
    def test_sniffing(self, audio, expected):
        from litellm.litellm_core_utils.audio_utils.utils import speech_media_type_from_audio_bytes

        assert speech_media_type_from_audio_bytes(audio) == expected


@pytest.mark.parametrize("include_content_type", [False, True])
def test_duration_reads_pathlike_content_in_multipart_tuple(tmp_path: Path, include_content_type: bool) -> None:
    audio_path: Final = tmp_path / "sample.wav"
    audio_path.write_bytes(base64.b64decode(_encoded_audio(2, 8000, 1, "WAV")))
    upload: Final = ("sample.wav", audio_path, "audio/wav") if include_content_type else ("sample.wav", audio_path)
    assert calculate_request_duration(upload) == 2.0


def test_duration_does_not_open_bare_string_tuple_content(tmp_path: Path) -> None:
    audio_path: Final = tmp_path / "sample.wav"
    audio_path.write_bytes(base64.b64decode(_encoded_audio(2, 8000, 1, "WAV")))
    assert calculate_request_duration(("sample.wav", str(audio_path))) is None


_UPLOAD_CONTENT: Final = bytes(range(256)) * 64


@pytest.mark.parametrize(
    ("upload", "expected_name"),
    [
        (("meeting.mp3", _UPLOAD_CONTENT, "audio/mpeg"), "meeting.mp3"),
        (("meeting.mp3", io.BytesIO(_UPLOAD_CONTENT)), "meeting.mp3"),
        ((None, _UPLOAD_CONTENT), "audio.wav"),
        (("", _UPLOAD_CONTENT), "audio.wav"),
        ((_UPLOAD_CONTENT, _UPLOAD_CONTENT), "audio.wav"),
        ((), "audio.wav"),
        (_UPLOAD_CONTENT, "audio.wav"),
        (bytearray(_UPLOAD_CONTENT), "audio.wav"),
        (Path("recordings/meeting.mp3"), "meeting.mp3"),
    ],
    ids=[
        "tuple_with_bytes",
        "tuple_with_file",
        "tuple_without_filename",
        "tuple_with_empty_filename",
        "tuple_with_bytes_filename",
        "empty_tuple",
        "bytes",
        "bytearray",
        "path",
    ],
)
def test_audio_file_name_is_the_upload_name_and_never_its_content(upload: object, expected_name: str) -> None:
    assert get_audio_file_name(upload) == expected_name


def test_audio_file_name_of_an_open_file_is_its_name(tmp_path: Path) -> None:
    audio_path: Final = tmp_path / "meeting.mp3"
    audio_path.write_bytes(_UPLOAD_CONTENT)
    with audio_path.open("rb") as audio_file:
        assert get_audio_file_name(audio_file) == str(audio_path)
