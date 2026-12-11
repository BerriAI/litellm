"""
Tests for litellm.litellm_core_utils.dot_notation_indexing module.
"""

from types import MappingProxyType
from typing import Final

from litellm.litellm_core_utils.dot_notation_indexing import (
    delete_nested_value,
    delete_nested_values,
    get_nested_value,
)


class TestGetNestedValue:
    """Tests for get_nested_value function."""

    def test_simple_key(self):
        """Test accessing a simple top-level key."""
        data = {"name": "test"}
        assert get_nested_value(data, "name") == "test"

    def test_nested_key(self):
        """Test accessing nested keys with dot notation."""
        data = {"a": {"b": {"c": "value"}}}
        assert get_nested_value(data, "a.b.c") == "value"

    def test_missing_key_returns_default(self):
        """Test that missing keys return the default value."""
        data = {"a": {"b": "value"}}
        assert get_nested_value(data, "a.b", "default") == "value"
        assert get_nested_value(data, "a.c", "default") == "default"
        assert get_nested_value(data, "x.y.z") is None

    def test_empty_key_path(self):
        """Test that empty key path returns default."""
        data = {"a": "value"}
        assert get_nested_value(data, "") is None
        assert get_nested_value(data, "", "default") == "default"

    def test_metadata_prefix_removal(self):
        """Test that metadata. prefix is properly removed."""
        data = {"user": {"email": "test@example.com"}}
        assert get_nested_value(data, "metadata.user.email") == "test@example.com"

    def test_escaped_dot_in_key(self):
        """Test accessing keys that contain dots using escape sequence."""
        data = {"kubernetes.io": {"namespace": "default"}}
        assert get_nested_value(data, "kubernetes\\.io.namespace") == "default"

    def test_escaped_dot_nested(self):
        """Test multiple levels with escaped dots."""
        data = {"kubernetes.io": {"pod.info": {"name": "my-pod"}}}
        assert get_nested_value(data, "kubernetes\\.io.pod\\.info.name") == "my-pod"

    def test_kubernetes_jwt_example(self):
        """Test with a realistic Kubernetes JWT structure."""
        jwt_token = {
            "aud": ["https://kubernetes.default.svc"],
            "exp": "1234567890",
            "iat": "123456789",
            "iss": "https://oidc.eks.region.amazonaws.com/id/randomstring",
            "jti": "randomstring",
            "kubernetes.io": {
                "namespace": "namespace",
                "node": {"name": "node-name", "uid": "node-uid"},
                "pod": {"name": "pod-name", "uid": "pod-uid"},
                "serviceaccount": {
                    "name": "serviceaccount-name",
                    "uid": "serviceaccount-uid",
                },
                "warnafter": 1234567880,
            },
            "nbf": 123456789,
            "sub": "system:serviceaccount:namespace:serviceaccount-name",
        }

        # Test accessing kubernetes.io.namespace
        assert get_nested_value(jwt_token, "kubernetes\\.io.namespace") == "namespace"

        # Test accessing nested values within kubernetes.io
        assert get_nested_value(jwt_token, "kubernetes\\.io.pod.name") == "pod-name"
        assert get_nested_value(jwt_token, "kubernetes\\.io.serviceaccount.name") == "serviceaccount-name"

        # Test accessing regular keys still works
        assert get_nested_value(jwt_token, "sub") == "system:serviceaccount:namespace:serviceaccount-name"

    def test_mixed_escaped_and_regular_dots(self):
        """Test path with both escaped dots (in keys) and regular dots (separators)."""
        data = {"config.v1": {"settings": {"feature.enabled": True}}}
        assert get_nested_value(data, "config\\.v1.settings.feature\\.enabled") is True


class TestDeleteNestedValue:
    """Tests for delete_nested_value function."""

    def test_delete_simple_key(self):
        """Test deleting a simple top-level key."""
        data = {"a": 1, "b": 2}
        result = delete_nested_value(data, "a")
        assert result == {"b": 2}
        # Original should be unchanged
        assert data == {"a": 1, "b": 2}

    def test_delete_nested_key(self):
        """Test deleting a nested key."""
        data = {"a": {"b": {"c": 1, "d": 2}}}
        result = delete_nested_value(data, "a.b.c")
        assert result == {"a": {"b": {"d": 2}}}

    def test_delete_array_wildcard(self):
        """Test deleting a field from all array elements."""
        data = {"tools": [{"name": "t1", "secret": "s1"}, {"name": "t2", "secret": "s2"}]}
        result = delete_nested_value(data, "tools[*].secret")
        assert result == {"tools": [{"name": "t1"}, {"name": "t2"}]}

    def test_delete_array_index(self):
        """Test deleting a field from a specific array element."""
        data = {"items": [{"a": 1, "b": 2}, {"a": 3, "b": 4}]}
        result = delete_nested_value(data, "items[0].b")
        assert result == {"items": [{"a": 1}, {"a": 3, "b": 4}]}

    def test_delete_returns_a_fresh_dict_and_leaves_a_narrowly_typed_input_untouched(self):
        payload: Final[dict[str, list[str]]] = {"tags": ["a", "b"], "secret": ["s"]}
        result = delete_nested_value(payload, "secret")
        assert result == {"tags": ["a", "b"]}
        assert payload == {"tags": ["a", "b"], "secret": ["s"]}
        assert result["tags"] is not payload["tags"]

    def test_delete_accepts_a_read_only_mapping(self):
        payload: Final = MappingProxyType({"tags": ["a"], "secret": ["s"]})
        assert delete_nested_value(payload, "secret") == {"tags": ["a"]}

    def test_delete_escaped_dot_in_key(self):
        """Test deleting a field under a key that contains dots (regression: issue #56475)."""
        data: Final = {
            "config.v1": {"optional": 1, "keep": 2},
            "plain": {"optional": 3, "keep": 4},
        }
        result = delete_nested_value(data, r"config\.v1.optional")
        assert result == {"config.v1": {"keep": 2}, "plain": {"optional": 3, "keep": 4}}
        # Original should be unchanged
        assert data == {
            "config.v1": {"optional": 1, "keep": 2},
            "plain": {"optional": 3, "keep": 4},
        }

    def test_delete_escaped_dot_top_level_key(self):
        """Test deleting a top-level key whose name contains dots."""
        data = {"config.v1": 1, "plain": 2}
        result = delete_nested_value(data, r"config\.v1")
        assert result == {"plain": 2}

    def test_delete_escaped_dot_nested_twice(self):
        """Test deleting through multiple escaped-dot levels."""
        data = {"kubernetes.io": {"pod.info": {"name": "p1", "uid": "u1"}}}
        result = delete_nested_value(data, r"kubernetes\.io.pod\.info.uid")
        assert result == {"kubernetes.io": {"pod.info": {"name": "p1"}}}

    def test_delete_escaped_dot_with_wildcard(self):
        """Test deleting a field under a dotted key inside array wildcard navigation."""
        data = {
            "kubernetes.io": [
                {"name": "t1", "secret": "s1"},
                {"name": "t2", "secret": "s2"},
            ]
        }
        result = delete_nested_value(data, r"kubernetes\.io[*].secret")
        assert result == {"kubernetes.io": [{"name": "t1"}, {"name": "t2"}]}

    def test_delete_escaped_dot_with_index(self):
        """Test deleting a field under a dotted key inside array index navigation."""
        data = {"kubernetes.io": [{"a": 1, "b": 2}, {"a": 3, "b": 4}]}
        result = delete_nested_value(data, r"kubernetes\.io[0].b")
        assert result == {"kubernetes.io": [{"a": 1}, {"a": 3, "b": 4}]}

    def test_delete_escaped_dot_matches_get_nested_value(self):
        """Test that read and delete resolve the same escaped path identically."""
        data = {"config.v1": {"optional": 1, "keep": 2}}
        assert get_nested_value(data, r"config\.v1.optional") == 1
        assert delete_nested_value(data, r"config\.v1.optional") == {"config.v1": {"keep": 2}}


def test_delete_nested_values_removes_every_path_and_leaves_the_input_untouched():
    payload: Final = MappingProxyType(
        {
            "tools": [{"name": "t1", "secret": "s1"}, {"name": "t2", "secret": "s2"}],
            "meta": {"keep": 1, "drop": 2},
            "top": "x",
        }
    )
    result: Final = delete_nested_values(
        payload, ("tools[*].secret", "meta.drop", "top", "top", "missing.path", "tools[9].name")
    )
    assert result == {"tools": [{"name": "t1"}, {"name": "t2"}], "meta": {"keep": 1}}
    assert payload["tools"] == [{"name": "t1", "secret": "s1"}, {"name": "t2", "secret": "s2"}]
    assert payload["meta"] == {"keep": 1, "drop": 2}


def test_delete_nested_values_removes_escaped_dot_paths_and_leaves_the_input_untouched():
    payload: Final = MappingProxyType(
        {
            "config.v1": {"optional": 1, "keep": 2},
            "plain": {"optional": 3, "keep": 4},
        }
    )
    result: Final = delete_nested_values(payload, (r"config\.v1.optional", "plain.optional"))
    assert result == {"config.v1": {"keep": 2}, "plain": {"keep": 4}}
    # Original should be unchanged
    assert payload["config.v1"] == {"optional": 1, "keep": 2}
    assert payload["plain"] == {"optional": 3, "keep": 4}
