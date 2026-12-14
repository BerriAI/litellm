from typing import Final
from unittest.mock import Mock, patch

import pytest
from google.auth.exceptions import RefreshError

from litellm.proxy.agent_discovery.cloud import read_page
from litellm.proxy.agent_discovery.contracts import Source


@pytest.mark.parametrize("retryable,expected", [(True, OSError), (False, PermissionError)])
def test_vertex_refresh_failure_classification(retryable: bool, expected: type[OSError]) -> None:
    identity: Final = Mock()
    identity.refresh.side_effect = RefreshError("refresh failed", retryable=retryable)
    source: Final = Source(provider="vertex_ai", region="us-east1", project="example-project")
    with patch("google.auth.default", return_value=(identity, None)), pytest.raises(expected) as result:
        read_page(source, None)
    assert type(result.value) is expected


def test_absent_identity_is_not_an_outage() -> None:
    from google.auth.exceptions import DefaultCredentialsError

    source = Source(provider="vertex_ai", region="us-east1", project="demo-project")
    with patch("google.auth.default", side_effect=DefaultCredentialsError("missing")):
        with pytest.raises(PermissionError):
            read_page(source, None)


def test_denied_foundry_identity_is_not_an_outage() -> None:
    from azure.core.exceptions import ClientAuthenticationError

    source = Source(provider="azure_foundry", account="demo-account", project="demo-project")
    with patch("azure.identity.DefaultAzureCredential") as identity:
        identity.return_value.__enter__.return_value.get_token.side_effect = ClientAuthenticationError("denied")
        with pytest.raises(PermissionError):
            read_page(source, None)
