from types import SimpleNamespace

from litellm.responses.streaming_iterator import ManagedResponsesWebSocketHandler


def _make_bridge(model: str, model_group: str | None, aliases: dict[str, str] | None):
    bridge = object.__new__(ManagedResponsesWebSocketHandler)
    bridge.model = model
    bridge.model_group = model_group
    bridge.user_api_key_dict = SimpleNamespace(aliases=aliases) if aliases is not None else None
    return bridge


def test_resolves_virtual_key_alias_matching_model_group():
    bridge = _make_bridge("hosted_vllm/local", "local", {"demo": "local", "other": "gpt-4o"})
    assert bridge._resolves_to_model_group("demo") is True
    assert bridge._resolves_to_model_group("other") is False
    assert bridge._resolves_to_model_group("unknown") is False


def test_resolves_false_without_key_or_model_group():
    assert _make_bridge("hosted_vllm/local", None, {"demo": "local"})._resolves_to_model_group("demo") is False
    assert _make_bridge("hosted_vllm/local", "local", None)._resolves_to_model_group("demo") is False
