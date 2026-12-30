"""
Unit tests for SensitiveDataMasker - List Preservation
"""

import uuid
from functools import reduce
from types import SimpleNamespace
from typing import Final

import pytest

from litellm.litellm_core_utils.sensitive_data_masker import SensitiveDataMasker


def test_lists_are_preserved_not_converted_to_strings():
    """
    Regression test: Ensure lists are preserved as JSON arrays, not converted to strings.
    Previously, tags field in /model/info was returned as "['tag1', 'tag2']" instead of ["tag1", "tag2"]
    """
    masker = SensitiveDataMasker()

    data = {
        "tags": ["East US 2", "production", "test"],
    }

    masked = masker.mask_dict(data)

    # Must be a list, not a string
    assert isinstance(masked["tags"], list)
    assert masked["tags"] == ["East US 2", "production", "test"]


def test_excluded_keys_exact_match():
    """
    Test that excluded_keys prevents masking of specific keys (exact match).
    """
    masker = SensitiveDataMasker()

    data = {
        "api_key": "sk-9876567890abcdef",
        "litellm_credentials_name": "my-credential-name",
        "access_token": "token-12345",
        "port": 6379,
    }

    # Without excluded_keys, sensitive keys should be masked
    masked = masker.mask_dict(data)
    assert masked["api_key"] != "sk-9876567890abcdef"
    assert "*" in masked["api_key"]
    assert masked["access_token"] != "token-12345"
    assert "*" in masked["access_token"]

    # With excluded_keys, litellm_credentials_name should NOT be masked (exact match)
    # This ensures that even if pattern matching logic changes, excluded keys won't be masked
    masked = masker.mask_dict(data, excluded_keys={"litellm_credentials_name"})
    assert masked["litellm_credentials_name"] == "my-credential-name"

    # Other sensitive keys should still be masked
    assert masked["api_key"] != "sk-9876567890abcdef"
    assert "*" in masked["api_key"]
    assert masked["access_token"] != "token-12345"
    assert "*" in masked["access_token"]

    # Non-sensitive keys should remain unchanged
    assert masked["port"] == 6379

    # Test case sensitivity - excluded_keys should be exact match. Supplying an
    # uppercase variant must NOT exclude the lowercase key, so the field falls
    # back to pattern matching ("credentials" is in the sensitive pattern set)
    # and is masked.
    masked = masker.mask_dict(data, excluded_keys={"LITELLM_CREDENTIALS_NAME"})
    assert masked["litellm_credentials_name"] != "my-credential-name"
    assert "*" in masked["litellm_credentials_name"]

    # Test with api_key in excluded_keys to verify it works for keys that would be masked
    masked = masker.mask_dict(data, excluded_keys={"api_key"})
    assert masked["api_key"] == "sk-9876567890abcdef"  # Should NOT be masked
    assert masked["access_token"] != "token-12345"  # Should still be masked
    assert "*" in masked["access_token"]


def test_extra_headers_are_masked_recursively():
    """
    Ensure nested dictionaries (like extra_headers) are masked.
    """
    masker = SensitiveDataMasker()

    data = {
        "litellm_params": {
            "model": "openai/gpt-4",
            "extra_headers": {
                "rits_api_key": "sk-secret-12345-very-sensitive",
                "Authorization": "Bearer token123",
            },
        }
    }

    masked = masker.mask_dict(data)
    extra_headers = masked["litellm_params"]["extra_headers"]

    assert extra_headers["rits_api_key"] != "sk-secret-12345-very-sensitive"
    assert "*" in extra_headers["rits_api_key"]
    assert extra_headers["Authorization"] != "Bearer token123"
    assert "*" in extra_headers["Authorization"]


def test_lists_with_sensitive_keys_are_masked():
    """
    Lists belonging to sensitive keys should have their values masked.
    """
    masker = SensitiveDataMasker()
    data = {
        "api_key": ["sk-9876567890abcdef", "sk-9876543210fedcba"],
        "tags": ["prod", "test"],
    }

    masked = masker.mask_dict(data)
    # sensitive key list entries should be masked
    assert masked["api_key"][0] != "sk-9876567890abcdef"
    assert "*" in masked["api_key"][0]
    assert masked["api_key"][1] != "sk-9876543210fedcba"
    assert "*" in masked["api_key"][1]

    # non-sensitive list should remain unchanged
    assert masked["tags"] == ["prod", "test"]


def test_short_secrets_are_fully_masked():
    """
    Regression test: secrets at or below the reveal threshold (visible_prefix +
    visible_suffix, 8 by default) were returned verbatim instead of masked.
    An exactly-8-char value hit masked_length == 0 and round-tripped unchanged;
    anything shorter hit the early return. Both leaked short credentials (e.g. an
    8-char redis password) in plaintext through mask_dict.
    """
    masker = SensitiveDataMasker()

    # Boundary: exactly 8 chars previously returned verbatim.
    assert masker.mask_value("abcd1234") == "********"
    # Below threshold previously hit the early return and leaked verbatim.
    assert masker.mask_value("sk-12") == "*****"
    # Values above the threshold must still partially reveal, not over-mask.
    assert masker.mask_value("abcd12345") == "abcd*2345"

    masked = masker.mask_dict({"redis_password": "pass1234", "api_key": "sk-7a"})
    assert masked["redis_password"] == "********"
    assert masked["api_key"] == "*****"


def test_mask_short_values_false_keeps_short_values_readable():
    """
    mask_short_values=False opts out of full masking so short values are returned
    as-is. This preserves the truncation use (e.g. CooldownCache shows the first 50
    chars of an exception and only masks longer tails), while longer values are still
    partially masked.
    """
    masker = SensitiveDataMasker(visible_prefix=50, visible_suffix=0, mask_short_values=False)

    short = "Test exception for structure validation"
    assert masker.mask_value(short) == short

    long_value = "x" * 60
    masked = masker.mask_value(long_value)
    assert masked.startswith("x" * 50)
    assert masked.endswith("*" * 10)
    assert len(masked) == 60


def test_cost_per_token_fields_not_masked():
    """
    Regression test: cost fields like input_cost_per_token contain "token" in their name
    but should NOT be masked — they are pricing fields, not secrets.
    Previously, these would be displayed as e.g. "3.60*******e-06" in the UI.
    """
    masker = SensitiveDataMasker()
    data = {
        "input_cost_per_token": 3.6e-06,
        "output_cost_per_token": 1.2e-05,
        "cache_read_input_token_cost": 9.0e-07,
        "cache_creation_input_token_cost": 3.75e-06,
        # Real secret fields should still be masked
        "api_key": "sk-9876567890abcdef",
        "access_token": "my-secret-token",
    }

    masked = masker.mask_dict(data)

    # Cost fields must not be masked
    assert masked["input_cost_per_token"] == 3.6e-06
    assert masked["output_cost_per_token"] == 1.2e-05
    assert masked["cache_read_input_token_cost"] == 9.0e-07
    assert masked["cache_creation_input_token_cost"] == 3.75e-06

    # Actual secrets must still be masked
    assert "*" in masked["api_key"]
    assert "*" in masked["access_token"]


def test_mask_sensitive_structure_passes_through_plain_topology_names():
    """Fallback groups are usually lists of model-group name strings; those
    carry no secrets and must survive verbatim so opt-in debug output stays useful."""
    from litellm.litellm_core_utils.sensitive_data_masker import mask_sensitive_structure

    assert mask_sensitive_structure(["gpt-4", "claude-3-haiku"]) == ["gpt-4", "claude-3-haiku"]
    assert mask_sensitive_structure([{"gpt-3.5-turbo": ["claude-3-haiku"]}]) == [{"gpt-3.5-turbo": ["claude-3-haiku"]}]
    assert mask_sensitive_structure(None) is None


def test_mask_sensitive_structure_masks_credentials_in_inline_fallback_dicts():
    """An inline-dict fallback can carry provider credentials; those values must be
    masked before the structure is embedded in a client-facing error message."""
    from litellm.litellm_core_utils.sensitive_data_masker import mask_sensitive_structure

    secret = "sk-INLINEFALLBACKSECRET1234567890"
    aws_secret = "wJalrXUtnFEMIK7MDENGbPxRfiCYSECRETKEY"
    masked = mask_sensitive_structure(
        [{"model": "openai/gpt-4", "api_key": secret, "aws_secret_access_key": aws_secret}]
    )

    rendered = str(masked)
    assert secret not in rendered
    assert aws_secret not in rendered
    # Non-secret keys stay visible so the fallback wiring remains debuggable
    assert masked[0]["model"] == "openai/gpt-4"
    assert "*" in masked[0]["api_key"]
    assert "*" in masked[0]["aws_secret_access_key"]


def test_mask_sensitive_structure_masks_credentials_nested_in_config_shape():
    """Credentials nested inside the {group: [fallbacks]} config shape must also be masked."""
    from litellm.litellm_core_utils.sensitive_data_masker import mask_sensitive_structure

    secret = "sk-NESTEDINLINESECRET0987654321"
    masked = mask_sensitive_structure([{"primary-group": [{"model": "gpt-4o", "api_key": secret}]}])
    assert secret not in str(masked)


def test_mask_credentials_in_payload_preserves_none_and_scalars():
    """The payload variant does not distort JSON-shaped values: None stays None,
    ints/floats/bools stay themselves, lists stay lists. This is what makes it
    safe for logging pipelines that persist the record verbatim."""
    from litellm.litellm_core_utils.sensitive_data_masker import mask_credentials_in_payload

    result = mask_credentials_in_payload(
        {
            "reason": None,
            "confidence": 0.42,
            "flagged": True,
            "tokens_used": 17,
            "categories": ["pii", "toxicity"],
            "nested": {"end_user_id": None},
        }
    )
    assert result == {
        "reason": None,
        "confidence": 0.42,
        "flagged": True,
        "tokens_used": 17,
        "categories": ["pii", "toxicity"],
        "nested": {"end_user_id": None},
    }


def test_mask_credentials_in_payload_masks_inside_pydantic_models():
    """A Pydantic model reached during the walk gets dumped to a dict so its
    sensitive-named string fields are masked. Without this the credentials
    inside a nested ``UserAPIKeyAuth`` in a guardrail_response reach the
    logging pipeline unmasked once JSON serialization flattens it."""
    from pydantic import BaseModel

    from litellm.litellm_core_utils.sensitive_data_masker import mask_credentials_in_payload

    class Auth(BaseModel):
        token: str = "1b01552f6e52e0d41963dd6a185bd6b074624e330999534ca7ff5adfdf622dfc"
        team_alias: str = "acme"

    result = mask_credentials_in_payload({"user_api_key_auth": Auth()})
    auth_dict = result["user_api_key_auth"]
    assert isinstance(auth_dict, dict)
    assert auth_dict["team_alias"] == "acme"
    assert auth_dict["token"] != "1b01552f6e52e0d41963dd6a185bd6b074624e330999534ca7ff5adfdf622dfc"
    assert "*" in auth_dict["token"]


def test_mask_credentials_in_payload_masks_only_sensitive_string_leaves():
    """Sensitive-named string leaves get masked; sibling non-string values
    (including None) under the same key stay verbatim."""
    from litellm.litellm_core_utils.sensitive_data_masker import mask_credentials_in_payload

    plaintext = "lsv2_pt_abcdef1234567890"
    result = mask_credentials_in_payload(
        {
            "model": "gpt-4o-mini",
            "callback_vars": {
                "langsmith_api_key": plaintext,
                "langsmith_project": "proj",
                "extra_token_count": 5,
            },
        }
    )
    assert result["model"] == "gpt-4o-mini"
    assert result["callback_vars"]["langsmith_project"] == "proj"
    assert result["callback_vars"]["extra_token_count"] == 5
    masked = result["callback_vars"]["langsmith_api_key"]
    assert masked != plaintext
    assert masked.startswith(plaintext[:4])
    assert masked.endswith(plaintext[-4:])


def _unique_dict_ids(node: object) -> frozenset[int]:
    if isinstance(node, dict):
        return frozenset((id(node),)).union(*(_unique_dict_ids(value) for value in node.values()))
    if isinstance(node, list):
        return frozenset().union(*(_unique_dict_ids(value) for value in node))
    return frozenset()


def _nested_under_levels(leaf: object, levels: int) -> object:
    return reduce(lambda inner, level: {f"l{level}": inner}, range(levels, 0, -1), leaf)


def test_mask_credentials_in_payload_keeps_a_shared_dict_shared():
    from litellm.litellm_core_utils.sensitive_data_masker import mask_credentials_in_payload

    shared: Final = {"api_key": "sk-shared-1234567890abcdef", "model": "gpt-4o-mini"}
    result: Final = mask_credentials_in_payload({"first": shared, "second": shared})

    assert result["first"] is result["second"]
    assert result["first"]["model"] == "gpt-4o-mini"
    assert result["first"]["api_key"] != "sk-shared-1234567890abcdef"


def test_mask_credentials_in_payload_walks_each_dag_node_once():
    from litellm.litellm_core_utils.sensitive_data_masker import mask_credentials_in_payload

    root: Final = reduce(
        lambda inner, _: {"a": inner, "b": inner, "c": inner}, range(8), {"api_key": "sk-leaf-1234567890abcdef"}
    )

    result: Final = mask_credentials_in_payload(root)

    assert len(_unique_dict_ids(root)) == 9
    assert len(_unique_dict_ids(result)) == 9
    assert "sk-leaf-1234567890abcdef" not in str(result)


def test_mask_credentials_in_payload_cuts_a_cycle_at_its_first_back_edge():
    from litellm.litellm_core_utils.secret_redaction import REDACTED
    from litellm.litellm_core_utils.sensitive_data_masker import mask_credentials_in_payload

    node: Final[dict[str, object]] = {"api_key": "sk-cycle-1234567890abcdef"}
    node["kids"] = [node] * 3

    result: Final = mask_credentials_in_payload(node)

    assert result["kids"] == [REDACTED, REDACTED, REDACTED]
    assert result["api_key"] != "sk-cycle-1234567890abcdef"
    assert len(_unique_dict_ids(result)) == 1


def test_mask_credentials_in_payload_masks_a_shared_list_only_under_a_sensitive_key():
    from litellm.litellm_core_utils.sensitive_data_masker import mask_credentials_in_payload

    shared: Final = ["sk-list-1234567890abcdef"]

    plain_first: Final = mask_credentials_in_payload({"tags": shared, "api_key": shared})
    assert plain_first["tags"] == ["sk-list-1234567890abcdef"]
    assert plain_first["api_key"] != ["sk-list-1234567890abcdef"]

    sensitive_first: Final = mask_credentials_in_payload({"api_key": shared, "tags": shared})
    assert sensitive_first["api_key"] != ["sk-list-1234567890abcdef"]
    assert sensitive_first["tags"] == ["sk-list-1234567890abcdef"]


def test_mask_credentials_in_payload_masks_a_shared_root_model_list_only_under_a_sensitive_key():
    from pydantic import RootModel

    from litellm.litellm_core_utils.sensitive_data_masker import mask_credentials_in_payload

    shared: Final = RootModel[list[str]](["sk-root-1234567890abcdef"])

    plain_first: Final = mask_credentials_in_payload({"tags": shared, "api_key": shared})
    assert plain_first["tags"] == ["sk-root-1234567890abcdef"]
    assert plain_first["api_key"] != ["sk-root-1234567890abcdef"]

    sensitive_first: Final = mask_credentials_in_payload({"api_key": shared, "tags": shared})
    assert sensitive_first["api_key"] != ["sk-root-1234567890abcdef"]
    assert sensitive_first["tags"] == ["sk-root-1234567890abcdef"]


def test_mask_credentials_in_payload_masks_a_root_model_string_as_one_string():
    from pydantic import RootModel

    from litellm.litellm_core_utils.sensitive_data_masker import mask_credentials_in_payload

    result: Final = mask_credentials_in_payload(
        {"api_key": RootModel[str]("sk-root-1234567890abcdef"), "model": RootModel[str]("gpt-5.4-mini")}
    )

    assert result["model"] == "gpt-5.4-mini"
    assert result["api_key"] != "sk-root-1234567890abcdef"
    assert result["api_key"].startswith("sk-r")


def test_mask_credentials_in_payload_hides_containers_past_the_depth_cap():
    from litellm.constants import DEFAULT_MAX_RECURSE_DEPTH_SENSITIVE_DATA_MASKER
    from litellm.litellm_core_utils.secret_redaction import REDACTED
    from litellm.litellm_core_utils.sensitive_data_masker import mask_credentials_in_payload

    secret: Final = "sk-deep-1234567890abcdef"
    cap: Final = DEFAULT_MAX_RECURSE_DEPTH_SENSITIVE_DATA_MASKER

    result: Final = mask_credentials_in_payload(_nested_under_levels({"api_key": secret}, cap))

    assert secret not in str(result)
    at_cap: Final = reduce(lambda node, level: node[f"l{level}"], range(1, cap), result)
    assert at_cap == {f"l{cap}": REDACTED}


def test_mask_credentials_in_payload_treats_strings_at_the_depth_cap_per_key():
    from litellm.constants import DEFAULT_MAX_RECURSE_DEPTH_SENSITIVE_DATA_MASKER
    from litellm.litellm_core_utils.sensitive_data_masker import mask_credentials_in_payload

    secret: Final = "sk-deep-1234567890abcdef"
    cap: Final = DEFAULT_MAX_RECURSE_DEPTH_SENSITIVE_DATA_MASKER

    strings_at_cap: Final = reduce(
        lambda node, level: node[f"l{level}"],
        range(1, cap),
        mask_credentials_in_payload(_nested_under_levels({"api_key": secret, "model": "gpt-5.4-mini"}, cap - 1)),
    )
    assert strings_at_cap["model"] == "gpt-5.4-mini"
    assert strings_at_cap["api_key"] != secret
    assert strings_at_cap["api_key"].startswith("sk-d")


def test_mask_credentials_in_payload_keeps_sibling_models_apart():
    """CPython reuses a freed temporary's id, so an id-keyed memo has to pin what it keys."""
    from pydantic import BaseModel

    from litellm.litellm_core_utils.sensitive_data_masker import mask_credentials_in_payload

    class Inner(BaseModel):
        label: str
        api_key: str

    class Outer(BaseModel):
        inner: Inner

    result: Final = mask_credentials_in_payload(
        {
            "first": Outer(inner=Inner(label="one", api_key="sk-first-1234567890abcdef")),
            "second": Outer(inner=Inner(label="two", api_key="sk-second-1234567890abcdef")),
        }
    )

    assert result["first"]["inner"]["label"] == "one"
    assert result["second"]["inner"]["label"] == "two"
    assert "sk-second-1234567890abcdef" not in str(result)
    assert result["second"]["inner"]["api_key"].startswith("sk-s")


def test_extra_sensitive_patterns_add_to_the_defaults():
    from litellm.litellm_core_utils.sensitive_data_masker import SensitiveDataMasker

    masker = SensitiveDataMasker(extra_sensitive_patterns={"connection"})

    assert masker.is_sensitive_key("mongodb_connection_string") is True
    assert masker.is_sensitive_key("api_key") is True
    assert masker.is_sensitive_key("aws_secret_access_key") is True
    assert masker.is_sensitive_key("mongodb_database") is False


def test_extra_sensitive_patterns_do_not_leak_into_other_maskers():
    from litellm.litellm_core_utils.sensitive_data_masker import SensitiveDataMasker

    SensitiveDataMasker(extra_sensitive_patterns={"connection"})

    assert SensitiveDataMasker().is_sensitive_key("mongodb_connection_string") is False


def test_the_second_positional_argument_is_still_the_override_set():
    """SensitiveDataMasker is public SDK surface, so adding a keyword must not shift what an
    existing positional call means. Putting extra_sensitive_patterns second would silently turn
    an override set into an extra sensitive set and start masking the caller's pricing fields."""
    from litellm.litellm_core_utils.sensitive_data_masker import SensitiveDataMasker

    masker = SensitiveDataMasker({"token"}, {"session"})

    assert masker.is_sensitive_key("session_token") is False
    assert masker.is_sensitive_key("auth_token") is True


def test_redact_credentials_in_payload_leaves_no_fragment_of_the_secret():
    """A payload rendered straight to stdout cannot afford the partial reveal
    mask_credentials_in_payload leaves, so every credential-named value is replaced
    whole, nested header dicts included, while ordinary params survive verbatim."""
    from litellm.litellm_core_utils.sensitive_data_masker import redact_credentials_in_payload

    fake_key = "sk-fake-lit6823-0000000000000000"
    fake_token = "fake-azure-ad-token-0000"
    result = redact_credentials_in_payload(
        {
            "api_key": fake_key,
            "azure_ad_token": fake_token,
            "aws_secret_access_key": "fake-aws-secret-0000",
            "vertex_credentials": {"private_key": "fake-pem"},
            "extra_headers": {
                "Authorization": "Bearer fake-bearer-0000",
                "Cookie": "session=fake-session",
                "Set-Cookie": "session=fake-session; HttpOnly",
                "x-request-id": "abc123",
            },
            "model": "gpt-4o-mini",
            "max_tokens": 17,
            "temperature": 0.25,
            "api_base": None,
        }
    )

    assert fake_key not in str(result)
    assert fake_token not in str(result)
    assert "fake-aws-secret-0000" not in str(result)
    assert "fake-pem" not in str(result)
    assert "fake-bearer-0000" not in str(result)
    assert result["api_key"] == "REDACTED"
    assert result["extra_headers"]["Authorization"] == "REDACTED"
    assert result["extra_headers"]["Cookie"] == "REDACTED"
    assert result["extra_headers"]["Set-Cookie"] == "REDACTED"
    assert result["extra_headers"]["x-request-id"] == "abc123"
    assert result["model"] == "gpt-4o-mini"
    assert result["max_tokens"] == 17
    assert result["temperature"] == 0.25
    assert result["api_base"] is None


def test_redact_credentials_in_payload_reaches_credentials_nested_in_sequences():
    """Free-form kwargs like extra_body and metadata routinely carry lists of dicts, so a
    credential hiding one level inside a list or tuple must be replaced too, while the
    surrounding container keeps its type and every ordinary element stays verbatim."""
    from litellm.litellm_core_utils.sensitive_data_masker import redact_credentials_in_payload

    result = redact_credentials_in_payload(
        {
            "extra_body": {"providers": [{"name": "openai", "api_key": "sk-fake-lit6823-in-a-list"}]},
            "metadata": {"upstreams": ({"aws_secret_access_key": "fake-aws-in-a-tuple"},)},
            "messages": [{"role": "user", "content": "hello"}],
        }
    )

    assert "sk-fake-lit6823-in-a-list" not in str(result)
    assert "fake-aws-in-a-tuple" not in str(result)
    assert result["extra_body"]["providers"][0]["api_key"] == "REDACTED"
    assert result["extra_body"]["providers"][0]["name"] == "openai"
    assert isinstance(result["extra_body"]["providers"], list)
    assert result["metadata"]["upstreams"][0]["aws_secret_access_key"] == "REDACTED"
    assert isinstance(result["metadata"]["upstreams"], tuple)
    assert result["messages"] == [{"role": "user", "content": "hello"}]


@pytest.mark.parametrize("wrap", ["mapping", "sequence"])
def test_redact_credentials_in_payload_hides_containers_at_the_recursion_limit(wrap):
    """The recursion limit exists to bound the walk, not to grant an exemption, so a caller who
    buries a credential deeper than the limit must get the container hidden rather than handed
    back verbatim. Nesting through lists costs depth twice as fast as nesting through mappings,
    so both shapes are pushed well past the limit here."""
    from litellm.constants import DEFAULT_MAX_RECURSE_DEPTH
    from litellm.litellm_core_utils.sensitive_data_masker import redact_credentials_in_payload

    fake_key = "sk-fake-lit6835-past-the-limit"
    node = {"api_key": fake_key}
    for _ in range(2 * DEFAULT_MAX_RECURSE_DEPTH + 1):
        node = {"extra_body": node} if wrap == "mapping" else {"providers": [node]}

    result = redact_credentials_in_payload({**node, "max_tokens": 17})

    assert fake_key not in str(result)
    assert "REDACTED" in str(result)
    assert result["max_tokens"] == 17


def test_redact_credentials_in_payload_leaves_a_realistic_tool_schema_intact():
    """The bound must not eat ordinary payloads: a tool whose JSON schema nests an array of
    objects inside a nested object is what agent traffic looks like, and the verbose line is
    useless if those leaves come back as REDACTED."""
    from litellm.litellm_core_utils.sensitive_data_masker import redact_credentials_in_payload

    tool = {
        "type": "function",
        "function": {
            "name": "search_orders",
            "parameters": {
                "type": "object",
                "properties": {
                    "filters": {
                        "type": "object",
                        "properties": {
                            "items": {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "properties": {"sku": {"type": "string"}, "qty": {"type": "integer"}},
                                },
                            }
                        },
                    }
                },
            },
        },
    }

    result = redact_credentials_in_payload({"model": "gpt-4o-mini", "tools": [tool], "api_key": "sk-fake-lit6835"})

    assert "REDACTED" not in str(result["tools"])
    assert result["tools"][0] == tool
    assert result["api_key"] == "REDACTED"


@pytest.mark.parametrize(
    "key",
    [
        "apiKey",
        "clientSecret",
        "accessToken",
        "secretAccessKey",
        "x-apiKey",
        "APIKey",
        "OpenAIAPIKey",
        "AWSSecret",
        "XAPIKey",
    ],
)
def test_split_camel_case_opt_in_catches_camel_case_credential_names(key: str):
    assert SensitiveDataMasker(split_camel_case=True).is_sensitive_key(key) is True


@pytest.mark.parametrize("key", ["apiKey", "clientSecret", "tokenCount", "keyAlias", "accessLevel"])
def test_default_masker_does_not_split_camel_case(key: str):
    assert SensitiveDataMasker().is_sensitive_key(key) is False


def test_split_camel_case_keeps_pricing_and_count_fields_clear():
    masker: Final = SensitiveDataMasker(split_camel_case=True)

    assert masker.is_sensitive_key("maxTokens") is False
    assert masker.is_sensitive_key("inputCostPerToken") is False


@pytest.mark.parametrize("key", ["sEt-CoOkIe", "AUTHORIZATION", "Api-Key", "X-API-KEY"])
def test_split_camel_case_does_not_break_odd_cased_plain_names(key: str):
    assert SensitiveDataMasker(split_camel_case=True).is_sensitive_key(key) is True


def test_empty_non_sensitive_overrides_disables_the_cost_exemption():
    strict: Final = SensitiveDataMasker(non_sensitive_overrides=frozenset())

    assert SensitiveDataMasker().is_sensitive_key("cost_center_api_key") is False
    assert strict.is_sensitive_key("cost_center_api_key") is True
    assert strict.is_sensitive_key("cost_center") is False


def test_redact_credentials_in_payload_drops_listed_keys_at_any_depth_with_the_given_masker():
    from litellm.litellm_core_utils.sensitive_data_masker import redact_credentials_in_payload

    payload: Final = {
        "logging": [{"callback_vars": {"langfuse_secret_key": "s"}}],
        "cost_center_api_key": "sk-cost",
        "nested": {"scim_roles": ["r"], "keep": 1, "deeper": [{"logging": {}, "apiKey": "k"}]},
    }

    result: Final = redact_credentials_in_payload(
        payload,
        SensitiveDataMasker(non_sensitive_overrides=frozenset(), split_camel_case=True),
        dropped_keys=frozenset({"logging", "scim_roles"}),
    )

    assert result == {
        "cost_center_api_key": "REDACTED",
        "nested": {"keep": 1, "deeper": [{"apiKey": "REDACTED"}]},
    }
    assert redact_credentials_in_payload(payload)["cost_center_api_key"] == "sk-cost"


def _probe() -> str:
    return f"probe{uuid.uuid4().hex}"


def test_every_leaf_under_a_sensitive_key_is_masked_like_a_top_level_secret():
    masker: Final = SensitiveDataMasker()
    apikey, project, scoped, held, rotated = _probe(), _probe(), _probe(), _probe(), _probe()

    masked: Final = masker.mask_dict(
        {
            "watsonx_credentials": {
                "apikey": apikey,
                "nested": {"project_id": project},
                "scopes": [{"value": scoped}],
                "rotations": [[rotated]],
                "holder": SimpleNamespace(value=held),
                "port": 443,
                "region": None,
            }
        }
    )

    credentials: Final = masked["watsonx_credentials"]
    top_level: Final = masker.mask_dict({"secret_port": 443, "secret_region": None})
    assert all(secret not in str(masked) for secret in (apikey, project, scoped, held, rotated))
    assert credentials["apikey"] == masker.mask_value(apikey)
    assert credentials["rotations"] == [[masker.mask_value(rotated)]]
    assert credentials["nested"] == {"project_id": masker.mask_value(project)}
    assert credentials["scopes"] == [{"value": masker.mask_value(scoped)}]
    assert credentials["holder"] == {"value": masker.mask_value(held)}
    assert (credentials["port"], credentials["region"]) == (top_level["secret_port"], top_level["secret_region"])


def test_a_dict_under_a_plain_key_still_judges_each_child_by_its_own_name():
    masker: Final = SensitiveDataMasker()
    secret: Final = _probe()

    masked: Final = masker.mask_dict(
        {"extra_headers": {"X-Request-Source": "dashboard", "X-Api-Key": secret}, "tags": [{"team": "search"}]}
    )

    assert masked["extra_headers"] == {"X-Request-Source": "dashboard", "X-Api-Key": masker.mask_value(secret)}
    assert masked["tags"] == [{"team": "search"}]


def test_excluded_keys_stay_readable_under_a_sensitive_parent():
    masker: Final = SensitiveDataMasker()
    secret: Final = _probe()

    masked: Final = masker.mask_dict(
        {"credentials": {"litellm_credential_name": "shared-watsonx", "region": secret}},
        excluded_keys={"litellm_credential_name"},
    )

    assert masked["credentials"] == {"litellm_credential_name": "shared-watsonx", "region": masker.mask_value(secret)}


class _Unprintable:
    __slots__ = ()

    def __str__(self) -> str:
        raise ValueError("no text form")


def test_a_value_that_cannot_become_text_is_replaced_instead_of_failing_the_mask():
    masked: Final = SensitiveDataMasker().mask_dict({"credentials": {"signer": _Unprintable(), "region": "us-south"}})

    assert masked["credentials"]["signer"] == "<unable to serialize>"
    assert masked["credentials"]["region"] == SensitiveDataMasker().mask_value("us-south")
