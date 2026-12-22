"""
Test method-specific routing for pass-through endpoints.

This test demonstrates the ability to configure different targets
for the same path but different HTTP methods.
"""

import pytest

from litellm.proxy._types import PassThroughGenericEndpoint


def test_pass_through_endpoint_with_methods():
    """Test creating pass-through endpoints with specific methods"""

    # Create endpoint for GET /azure/kb
    get_endpoint = PassThroughGenericEndpoint(
        id="get-azure-kb",
        path="/azure/kb",
        target="https://api1.example.com/knowledge-base",
        methods=["GET"],
        headers={"Authorization": "Bearer token1"},
    )

    assert get_endpoint.path == "/azure/kb"
    assert get_endpoint.methods == ["GET"]
    assert get_endpoint.target == "https://api1.example.com/knowledge-base"

    # Create endpoint for POST /azure/kb
    post_endpoint = PassThroughGenericEndpoint(
        id="post-azure-kb",
        path="/azure/kb",
        target="https://api2.example.com/knowledge-base",
        methods=["POST"],
        headers={"Authorization": "Bearer token2"},
    )

    assert post_endpoint.path == "/azure/kb"
    assert post_endpoint.methods == ["POST"]
    assert post_endpoint.target == "https://api2.example.com/knowledge-base"

    # These should be different endpoints despite same path
    assert get_endpoint.id != post_endpoint.id
    assert get_endpoint.target != post_endpoint.target


def test_pass_through_endpoint_multiple_methods():
    """Test creating endpoint with multiple methods"""

    endpoint = PassThroughGenericEndpoint(
        id="multi-method",
        path="/azure/kb",
        target="https://api.example.com/kb",
        methods=["GET", "POST", "PUT"],
        headers={},
    )

    assert len(endpoint.methods) == 3
    assert "GET" in endpoint.methods
    assert "POST" in endpoint.methods
    assert "PUT" in endpoint.methods


def test_pass_through_endpoint_no_methods_backward_compatibility():
    """Test that endpoints without methods field work (backward compatibility)"""

    # When methods is None, all methods should be supported
    endpoint = PassThroughGenericEndpoint(
        id="all-methods",
        path="/azure/kb",
        target="https://api.example.com/kb",
        headers={},
    )

    assert endpoint.methods is None  # Default is None for backward compatibility


def test_pass_through_endpoint_serialization():
    """Test that endpoints with methods can be serialized/deserialized"""

    endpoint = PassThroughGenericEndpoint(
        id="test-endpoint",
        path="/test",
        target="https://api.example.com",
        methods=["GET", "POST"],
        headers={"key": "value"},
        cost_per_request=0.5,
    )

    # Serialize to dict
    endpoint_dict = endpoint.model_dump()
    assert endpoint_dict["methods"] == ["GET", "POST"]

    # Deserialize from dict
    restored_endpoint = PassThroughGenericEndpoint(**endpoint_dict)
    assert restored_endpoint.methods == ["GET", "POST"]
    assert restored_endpoint.path == "/test"
    assert restored_endpoint.target == "https://api.example.com"
