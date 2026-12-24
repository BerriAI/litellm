import asyncio
import json
import os
from datetime import datetime, timezone
import unittest.mock as mock
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Final
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from litellm.caching.caching import DualCache
from litellm_enterprise.enterprise_callbacks.send_emails.base_email import (
    BaseEmailLogger,
)

from litellm_enterprise.types.enterprise_callbacks.send_emails import (
    EmailEvent,
    SendKeyCreatedEmailEvent,
    SendKeyRotatedEmailEvent,
)

from litellm.integrations.email_templates import templates
from litellm.integrations.email_templates.email_footer import EMAIL_FOOTER
from litellm.proxy._types import (
    CallInfo,
    LiteLLM_UserTable,
    Litellm_EntityType,
    WebhookEvent,
)
from litellm.constants import EMAIL_BUDGET_ALERT_TTL


@pytest.fixture(autouse=True)
def no_invitation_wait(monkeypatch):
    async def _noop(self):
        return None

    monkeypatch.setattr(BaseEmailLogger, "_wait_for_invitation_creation", _noop)


@pytest.fixture
def base_email_logger():
    return BaseEmailLogger()


@pytest.fixture
def mock_send_email():
    with mock.patch.object(BaseEmailLogger, "send_email") as mock_send:
        yield mock_send


@pytest.fixture
def mock_lookup_user_email():
    with mock.patch.object(
        BaseEmailLogger, "_lookup_user_email_from_db"
    ) as mock_lookup:
        yield mock_lookup


def test_format_key_budget(base_email_logger):
    # Test with budget
    assert base_email_logger._format_key_budget(100.0) == "$100.0"

    # Test with no budget
    assert base_email_logger._format_key_budget(None) == "No budget"


@pytest.mark.asyncio
async def test_send_key_created_email(
    base_email_logger, mock_send_email, mock_lookup_user_email
):
    # Setup test data
    event = SendKeyCreatedEmailEvent(
        user_id="test_user",
        user_email="test@example.com",
        virtual_key="test_key",
        max_budget=100.0,
        spend=0.0,
        event_group=Litellm_EntityType.USER,
        event="key_created",
        event_message="Test Key Created",
    )

    # Mock environment variables
    with mock.patch.dict(
        os.environ,
        {
            "EMAIL_LOGO_URL": "https://litellm-listing.s3.amazonaws.com/litellm_logo.png",
            "EMAIL_SUPPORT_CONTACT": "support@berri.ai",
            "PROXY_BASE_URL": "http://test.com",
        },
    ):
        # Execute
        await base_email_logger.send_key_created_email(event)

        # Verify
        mock_send_email.assert_called_once()
        call_args = mock_send_email.call_args[1]
        assert call_args["from_email"] == BaseEmailLogger.DEFAULT_LITELLM_EMAIL
        assert call_args["to_email"] == ["test@example.com"]
        assert call_args["subject"] == "LiteLLM: Test Key Created"
        assert "test_key" in call_args["html_body"]
        assert "$100.0" in call_args["html_body"]


@pytest.mark.asyncio
async def test_send_user_invitation_email(
    base_email_logger, mock_send_email, mock_lookup_user_email
):
    # Setup test data
    event = WebhookEvent(
        user_id="test_user",
        user_email="invited@example.com",
        event_group=Litellm_EntityType.USER,
        event="internal_user_created",
        event_message="User Invitation",
        spend=0.0,
    )

    # Mock environment variables
    with mock.patch.dict(
        os.environ,
        {
            "EMAIL_LOGO_URL": "https://litellm-listing.s3.amazonaws.com/litellm_logo.png",
            "EMAIL_SUPPORT_CONTACT": "support@berri.ai",
            "PROXY_BASE_URL": "http://test.com",
        },
    ):
        # Execute
        await base_email_logger.send_user_invitation_email(event)

        # Verify
        mock_send_email.assert_called_once()
        call_args = mock_send_email.call_args[1]
        assert call_args["from_email"] == BaseEmailLogger.DEFAULT_LITELLM_EMAIL
        assert call_args["to_email"] == ["invited@example.com"]
        assert call_args["subject"] == "LiteLLM: User Invitation"
        assert "invited@example.com" in call_args["html_body"]


@pytest.mark.asyncio
async def test_send_user_invitation_email_from_db(
    base_email_logger, mock_send_email, mock_lookup_user_email
):
    # Setup test data with no direct email but one in the database
    event = WebhookEvent(
        user_id="test_user",
        event_group=Litellm_EntityType.USER,
        event="internal_user_created",
        event_message="User Invitation",
        spend=0.0,
    )

    # Mock the lookup to return an email
    mock_lookup_user_email.return_value = "db_user@example.com"

    # Mock environment variables
    with mock.patch.dict(
        os.environ,
        {
            "EMAIL_LOGO_URL": "https://litellm-listing.s3.amazonaws.com/litellm_logo.png",
            "EMAIL_SUPPORT_CONTACT": "support@berri.ai",
            "PROXY_BASE_URL": "http://test.com",
        },
    ):
        # Execute
        await base_email_logger.send_user_invitation_email(event)

        # Verify
        mock_lookup_user_email.assert_called_once_with(user_id="test_user")
        mock_send_email.assert_called_once()
        call_args = mock_send_email.call_args[1]
        assert call_args["from_email"] == BaseEmailLogger.DEFAULT_LITELLM_EMAIL
        assert call_args["to_email"] == ["db_user@example.com"]
        assert call_args["subject"] == "LiteLLM: User Invitation"
        assert "db_user@example.com" in call_args["html_body"]


@pytest.mark.asyncio
async def test_send_user_invitation_email_no_email(
    base_email_logger, mock_lookup_user_email
):
    # Setup test data with no email
    event = WebhookEvent(
        user_id="test_user",
        event_group=Litellm_EntityType.USER,
        event="internal_user_created",
        event_message="User Invitation",
        spend=0.0,
    )

    # Mock lookup to return None
    mock_lookup_user_email.return_value = None

    # Test that it raises ValueError
    with pytest.raises(ValueError, match="User email not found"):
        await base_email_logger.send_user_invitation_email(event)


@pytest.mark.asyncio
async def test_send_key_created_email_no_email(
    base_email_logger, mock_lookup_user_email
):
    # Setup test data with no email
    event = SendKeyCreatedEmailEvent(
        user_id="test_user",
        user_email=None,
        virtual_key="test_key",
        max_budget=100.0,
        event_message="Test Key Created",
        event_group=Litellm_EntityType.USER,
        event="key_created",
        spend=0.0,
    )

    # Mock lookup to return None
    mock_lookup_user_email.return_value = None

    # Test that it raises ValueError
    with pytest.raises(ValueError, match="User email not found"):
        await base_email_logger.send_key_created_email(event)


@pytest.mark.asyncio
async def test_send_key_rotated_email(
    base_email_logger, mock_send_email, mock_lookup_user_email
):
    """
    Test that send_key_rotated_email sends an email with the correct parameters and content
    """
    event = SendKeyRotatedEmailEvent(
        user_id="test_user",
        user_email="test@example.com",
        virtual_key="sk-rotated-key-123",
        key_alias="test-key-alias",
        max_budget=200.0,
        spend=50.0,
        event_group=Litellm_EntityType.KEY,
        event="key_rotated",
        event_message="API Key Rotated",
    )

    with mock.patch.dict(
        os.environ,
        {
            "EMAIL_LOGO_URL": "https://litellm-listing.s3.amazonaws.com/litellm_logo.png",
            "EMAIL_SUPPORT_CONTACT": "support@berri.ai",
            "PROXY_BASE_URL": "http://test.com",
        },
    ):
        await base_email_logger.send_key_rotated_email(event)

        mock_send_email.assert_called_once()
        call_args = mock_send_email.call_args[1]
        assert call_args["from_email"] == BaseEmailLogger.DEFAULT_LITELLM_EMAIL
        assert call_args["to_email"] == ["test@example.com"]
        assert call_args["subject"] == "LiteLLM: API Key Rotated"
        assert "sk-rotated-key-123" in call_args["html_body"]
        assert "$200.0" in call_args["html_body"]
        assert "rotated" in call_args["html_body"].lower()
        assert "Security Best Practices" in call_args["html_body"]


@pytest.mark.asyncio
async def test_send_key_created_email_without_key(
    base_email_logger, mock_send_email, mock_lookup_user_email
):
    """
    Test that send_key_created_email hides the API key when EMAIL_INCLUDE_API_KEY is false
    """
    event = SendKeyCreatedEmailEvent(
        user_id="test_user",
        user_email="test@example.com",
        virtual_key="sk-secret-key-456",
        max_budget=100.0,
        spend=0.0,
        event_group=Litellm_EntityType.USER,
        event="key_created",
        event_message="Test Key Created",
    )

    with mock.patch.dict(
        os.environ,
        {
            "EMAIL_INCLUDE_API_KEY": "false",
            "PROXY_BASE_URL": "http://test.com",
        },
    ):
        await base_email_logger.send_key_created_email(event)

        mock_send_email.assert_called_once()
        call_args = mock_send_email.call_args[1]
        assert "sk-secret-key-456" not in call_args["html_body"]
        assert (
            "[Key hidden for security - retrieve from dashboard]"
            in call_args["html_body"]
        )


@pytest.mark.asyncio
async def test_send_key_rotated_email_without_key(
    base_email_logger, mock_send_email, mock_lookup_user_email
):
    """
    Test that send_key_rotated_email hides the API key when EMAIL_INCLUDE_API_KEY is false
    """
    event = SendKeyRotatedEmailEvent(
        user_id="test_user",
        user_email="test@example.com",
        virtual_key="sk-secret-rotated-789",
        key_alias="test-key-alias",
        max_budget=200.0,
        spend=50.0,
        event_group=Litellm_EntityType.KEY,
        event="key_rotated",
        event_message="API Key Rotated",
    )

    with mock.patch.dict(
        os.environ,
        {
            "EMAIL_INCLUDE_API_KEY": "false",
            "PROXY_BASE_URL": "http://test.com",
        },
    ):
        await base_email_logger.send_key_rotated_email(event)

        mock_send_email.assert_called_once()
        call_args = mock_send_email.call_args[1]
        assert "sk-secret-rotated-789" not in call_args["html_body"]
        assert (
            "[Key hidden for security - retrieve from dashboard]"
            in call_args["html_body"]
        )


def _store_invitation(prisma_client: mock.MagicMock, invitation: object) -> None:
    """``invitation`` is the newest one the database holds, for an invitee who holds no role."""
    transaction = mock.MagicMock()
    transaction.execute_raw = mock.AsyncMock()
    transaction.query_raw = mock.AsyncMock(return_value=[])
    transaction.litellm_invitationlink.find_first = mock.AsyncMock(return_value=invitation)
    prisma_client.db.tx.return_value.__aenter__.return_value = transaction


@pytest.mark.asyncio
async def test_get_invitation_link(base_email_logger):
    # Mock prisma client and its response
    mock_invitation_row = mock.MagicMock()
    mock_invitation_row.id = "test-invitation-id"

    mock_prisma = mock.MagicMock()

    # Create an async mock for find_many
    async def mock_find_many(*args, **kwargs):
        return [mock_invitation_row]

    mock_prisma.db.litellm_invitationlink.find_many = mock_find_many
    _store_invitation(mock_prisma, mock_invitation_row)

    with mock.patch("litellm.proxy.proxy_server.prisma_client", mock_prisma):
        # Test with valid user_id
        result = await base_email_logger._get_invitation_link(
            user_id="test-user", base_url="http://test.com"
        )
        assert (
            result == "http://test.com/ui/onboarding?invitation_id=test-invitation-id"
        )

        # Test with None user_id
        result = await base_email_logger._get_invitation_link(
            user_id=None, base_url="http://test.com"
        )
        assert result == "http://test.com"

        # Test with no invitation links
        async def mock_find_many_empty(*args, **kwargs):
            return []

        @asynccontextmanager
        async def transaction():
            yield mock_prisma.db

        mock_prisma.db.litellm_invitationlink.find_many = mock_find_many_empty
        mock_prisma.db.litellm_invitationlink.create = mock.AsyncMock(
            return_value=SimpleNamespace(id="new-invitation-id")
        )
        mock_prisma.db.tx = transaction
        mock_prisma.db.execute_raw = mock.AsyncMock()
        mock_prisma.db.query_raw = mock.AsyncMock(return_value=[])
        mock_prisma.db.litellm_invitationlink.find_first = mock.AsyncMock(return_value=None)
        result = await base_email_logger._get_invitation_link(
            user_id="test-user", base_url="http://test.com"
        )
        assert (
            result == "http://test.com/ui/onboarding?invitation_id=new-invitation-id"
        )


def test_construct_invitation_link(base_email_logger):
    # Test invitation link construction
    result = base_email_logger._construct_invitation_link(
        invitation_id="test-id-123", base_url="http://test.com"
    )
    assert result == "http://test.com/ui/onboarding?invitation_id=test-id-123"


@pytest.mark.asyncio
async def test_get_invitation_link_creates_new_when_none_exist(base_email_logger):
    """Test that _get_invitation_link creates a new invitation when none exist"""
    # Mock prisma client with no existing invitation rows
    mock_prisma = mock.MagicMock()

    # Mock find_many to return empty list (no existing invitations)
    async def mock_find_many_empty(*args, **kwargs):
        return []

    mock_prisma.db.litellm_invitationlink.find_many = mock_find_many_empty

    # Mock the create_invitation_for_user function
    mock_created_invitation = mock.MagicMock()
    mock_created_invitation.id = "new-invitation-id"

    with mock.patch("litellm.proxy.proxy_server.prisma_client", mock_prisma):
        with mock.patch(
            "litellm.proxy.management_helpers.user_invitation.create_invitation_for_user",
            return_value=mock_created_invitation,
        ) as mock_create_invitation:
            # Execute
            result = await base_email_logger._get_invitation_link(
                user_id="test-user", base_url="http://test.com"
            )

            # Verify that create_invitation_for_user was called
            mock_create_invitation.assert_called_once()
            call_args = mock_create_invitation.call_args[1]
            assert call_args["data"].user_id == "test-user"
            assert call_args["user_api_key_dict"].user_id == "test-user"

            # Verify the returned link uses the new invitation ID
            assert (
                result
                == "http://test.com/ui/onboarding?invitation_id=new-invitation-id"
            )


@pytest.mark.asyncio
async def test_get_invitation_link_uses_existing_when_available(base_email_logger):
    """Test that _get_invitation_link uses existing invitation when available"""
    # Mock prisma client with existing invitation row
    mock_invitation_row = mock.MagicMock()
    mock_invitation_row.id = "existing-invitation-id"

    mock_prisma = mock.MagicMock()

    # Mock find_many to return existing invitation
    async def mock_find_many_existing(*args, **kwargs):
        return [mock_invitation_row]

    mock_prisma.db.litellm_invitationlink.find_many = mock_find_many_existing
    _store_invitation(mock_prisma, mock_invitation_row)

    with mock.patch("litellm.proxy.proxy_server.prisma_client", mock_prisma):
        # Execute
        result = await base_email_logger._get_invitation_link(
            user_id="test-user", base_url="http://test.com"
        )

        # Verify the returned link uses the existing invitation ID
        assert (
            result
            == "http://test.com/ui/onboarding?invitation_id=existing-invitation-id"
        )
        transaction = mock_prisma.db.tx.return_value.__aenter__.return_value
        transaction.litellm_invitationlink.create.assert_not_called()


@pytest.mark.asyncio
async def test_get_invitation_link_creates_new_when_list_is_none(base_email_logger):
    """Test that _get_invitation_link creates a new invitation when invitation_rows is None"""
    # Mock prisma client to return None
    mock_prisma = mock.MagicMock()

    # Mock find_many to return None
    async def mock_find_many_none(*args, **kwargs):
        return None

    mock_prisma.db.litellm_invitationlink.find_many = mock_find_many_none

    # Mock the create_invitation_for_user function
    mock_created_invitation = mock.MagicMock()
    mock_created_invitation.id = "new-invitation-from-none"

    with mock.patch("litellm.proxy.proxy_server.prisma_client", mock_prisma):
        with mock.patch(
            "litellm.proxy.management_helpers.user_invitation.create_invitation_for_user",
            return_value=mock_created_invitation,
        ) as mock_create_invitation:
            # Execute
            result = await base_email_logger._get_invitation_link(
                user_id="test-user", base_url="http://test.com"
            )

            # Verify that create_invitation_for_user was called
            mock_create_invitation.assert_called_once()
            call_args = mock_create_invitation.call_args[1]
            assert call_args["data"].user_id == "test-user"
            assert call_args["user_api_key_dict"].user_id == "test-user"

            # Verify the returned link uses the new invitation ID
            assert (
                result
                == "http://test.com/ui/onboarding?invitation_id=new-invitation-from-none"
            )


@pytest.mark.asyncio
async def test_get_email_params_user_invitation(
    base_email_logger, mock_lookup_user_email
):
    # Mock environment variables
    with mock.patch.dict(
        os.environ,
        {
            "EMAIL_LOGO_URL": "https://litellm-listing.s3.amazonaws.com/litellm_logo.png",
            "EMAIL_SUPPORT_CONTACT": "support@berri.ai",
            "PROXY_BASE_URL": "http://test.com",
        },
    ):
        # Mock invitation link
        with mock.patch.object(
            base_email_logger,
            "_get_invitation_link",
            return_value="http://test.com/ui/onboarding?invitation_id=test-id",
        ):
            # Test with user invitation event
            result = await base_email_logger._get_email_params(
                email_event=EmailEvent.new_user_invitation,
                user_id="test-user",
                user_email="test@example.com",
            )

            assert (
                result.logo_url
                == "https://litellm-listing.s3.amazonaws.com/litellm_logo.png"
            )
            assert result.support_contact == "support@berri.ai"
            assert (
                result.base_url == "http://test.com/ui/onboarding?invitation_id=test-id"
            )
            assert result.recipient_email == "test@example.com"


@pytest.fixture
def mock_env_vars(monkeypatch):
    """Set up test environment variables"""
    monkeypatch.setenv("EMAIL_LOGO_URL", "https://test-company.com/logo.png")
    monkeypatch.setenv("EMAIL_SUPPORT_CONTACT", "support@test-company.com")
    monkeypatch.setenv("EMAIL_SIGNATURE", "Best regards,\nTest Company Team")
    monkeypatch.setenv("EMAIL_SUBJECT_INVITATION", "Welcome to Test Company!")
    monkeypatch.setenv("EMAIL_SUBJECT_KEY_CREATED", "Your Test Company API Key")
    monkeypatch.setenv("PROXY_BASE_URL", "http://test.com")
    monkeypatch.setenv("PROXY_API_URL", "https://test.com")


@pytest.mark.asyncio
async def test_get_email_params_custom_templates_premium_user(mock_env_vars):
    """Test that _get_email_params returns correct values with custom templates for premium users"""
    # Mock premium_user as True
    with patch("litellm.proxy.proxy_server.premium_user", True):
        email_logger = BaseEmailLogger()

        # Test invitation email params
        invitation_params = await email_logger._get_email_params(
            email_event=EmailEvent.new_user_invitation,
            user_id="testid",
            user_email="test@example.com",
            event_message="New User Invitation",
        )

        assert invitation_params.subject == "Welcome to Test Company!"
        assert invitation_params.signature == "Best regards,\nTest Company Team"
        assert invitation_params.logo_url == "https://test-company.com/logo.png"
        assert invitation_params.support_contact == "support@test-company.com"
        assert invitation_params.base_url == "http://test.com"

        # Test key created email params
        key_params = await email_logger._get_email_params(
            email_event=EmailEvent.virtual_key_created,
            user_id="testid",
            user_email="test@example.com",
            event_message="API Key Created",
        )

        assert key_params.subject == "Your Test Company API Key"
        assert key_params.signature == "Best regards,\nTest Company Team"


@pytest.mark.asyncio
async def test_get_email_params_non_premium_user(mock_env_vars):
    """Test that non-premium users get default templates even when custom ones are provided"""
    # Mock premium_user as False
    with patch("litellm.proxy.proxy_server.premium_user", False):
        email_logger = BaseEmailLogger()

        # Test invitation email params
        email_params = await email_logger._get_email_params(
            email_event=EmailEvent.new_user_invitation,
            user_email="test@example.com",
            event_message="New User Invitation",
        )

        # Should use default values even though custom values are set in env
        assert email_params.subject == "LiteLLM: New User Invitation"
        assert email_params.signature == EMAIL_FOOTER
        assert (
            email_params.logo_url
            == "https://litellm-listing.s3.amazonaws.com/litellm_logo.png"
        )
        assert email_params.support_contact == "support@berri.ai"

        # Test key created email params
        key_params = await email_logger._get_email_params(
            email_event=EmailEvent.virtual_key_created,
            user_email="test@example.com",
            event_message="API Key Created",
        )

        assert key_params.subject == "LiteLLM: API Key Created"
        assert key_params.signature == EMAIL_FOOTER


@pytest.mark.asyncio
async def test_get_email_params_default_templates(monkeypatch):
    """Test that _get_email_params uses default templates when custom ones aren't provided"""
    # Clear any existing environment variables
    monkeypatch.delenv("EMAIL_SUBJECT_INVITATION", raising=False)
    monkeypatch.delenv("EMAIL_SUBJECT_KEY_CREATED", raising=False)
    monkeypatch.delenv("EMAIL_SIGNATURE", raising=False)

    # Mock premium_user as True (shouldn't matter since no custom values are set)
    with patch("litellm.proxy.proxy_server.premium_user", True):
        email_logger = BaseEmailLogger()

        # Test invitation email params with default template
        invitation_params = await email_logger._get_email_params(
            email_event=EmailEvent.new_user_invitation,
            user_email="test@example.com",
            event_message="New User Invitation",
        )

        assert invitation_params.subject == "LiteLLM: New User Invitation"
        assert invitation_params.signature == EMAIL_FOOTER

        # Test key created email params with default template
        key_params = await email_logger._get_email_params(
            email_event=EmailEvent.virtual_key_created,
            user_email="test@example.com",
            event_message="API Key Created",
        )

        assert key_params.subject == "LiteLLM: API Key Created"
        assert key_params.signature == EMAIL_FOOTER


def test_published_sender_can_render_key_alerts_without_identity() -> None:
    common: Final = dict(
        email_logo_url="logo",
        recipient_email="owner@example.com",
        spend="$90",
        base_url="dashboard",
        email_support_contact="support@example.com",
        email_footer="footer",
    )
    soft: Final = templates.SOFT_BUDGET_ALERT_EMAIL_TEMPLATE.format(
        **common, soft_budget="$50", max_budget_info=""
    )
    maximum: Final = templates.MAX_BUDGET_ALERT_EMAIL_TEMPLATE.format(
        **common, percentage=90, max_budget="$100", alert_threshold="$90"
    )
    assert "soft budget limit of $50" in soft
    assert "90% of its maximum budget" in maximum
    for body in (soft, maximum):
        assert "Hi owner@example.com," in body
        assert "<b>Current Spend:</b> $90" in body
        assert "{key_identity}" not in body


def test_published_sender_can_render_team_threshold_alerts() -> None:
    body: Final = templates.TEAM_MAX_BUDGET_ALERT_EMAIL_TEMPLATE.format(
        email_logo_url="logo",
        team_alias="operations",
        percentage=90,
        spend="$90",
        max_budget="$100",
        alert_threshold="$90",
        base_url="dashboard",
        email_support_contact="support@example.com",
        email_footer="footer",
    )
    assert "Team <b>operations</b> has reached <b>90% of its team budget</b>." in body
    assert "<b>Current Spend:</b> $90" in body
    assert "<b>Team Budget:</b> $100" in body


@pytest.mark.asyncio
@pytest.mark.parametrize("delivery", ["soft", "max", "threshold"])
@pytest.mark.parametrize(
    ("scope", "alias", "token", "identity"),
    [
        (Litellm_EntityType.KEY, "ops <west>", "a" * 64, "<b>Key alias:</b> ops &lt;west&gt;"),
        (Litellm_EntityType.KEY, None, "a" * 64, "<b>Key hash prefix:</b> " + "a" * 12),
        (Litellm_EntityType.KEY, None, "invalid-token", ""),
        (Litellm_EntityType.USER, "request-key", "a" * 64, ""),
    ],
)
async def test_key_identity_in_budget_email(
    base_email_logger: BaseEmailLogger,
    mock_send_email: mock.AsyncMock,
    delivery: str,
    scope: Litellm_EntityType,
    alias: str | None,
    token: str,
    identity: str,
) -> None:
    recipient: Final = "alerts@example.com"
    recipients: Final = [recipient, "finance@example.com"] if delivery == "threshold" else [recipient]
    event: Final = WebhookEvent(
        event="soft_budget_crossed" if delivery == "soft" else "max_budget_alert",
        event_message="Budget update",
        event_group=scope,
        user_email=None if delivery == "threshold" else recipient,
        key_alias=alias,
        token=token,
        soft_budget=50,
        max_budget=100,
        spend=90,
    )
    if delivery == "soft":
        await base_email_logger.send_soft_budget_alert_email(event)
    elif delivery == "threshold":
        await base_email_logger.send_max_budget_alert_email(event, threshold_pct=90, recipient_emails=recipients)
    else:
        await base_email_logger.send_max_budget_alert_email(event)

    mock_send_email.assert_awaited_once()
    assert mock_send_email.await_args is not None
    sent: Final = mock_send_email.await_args.kwargs
    assert sent["to_email"] == recipients
    assert sent["subject"] == "LiteLLM: Budget update"
    body: Final = sent["html_body"]
    greeting: Final = "Hi there," if delivery == "threshold" else f"Hi {recipient},"
    assert greeting in body
    assert token not in body
    assert ("<b>Key alias:" in body) == ("Key alias:" in identity)
    assert ("<b>Key hash prefix:" in body) == ("Key hash prefix:" in identity)
    if identity:
        assert identity + " <br />" in body


@pytest.mark.asyncio
async def test_send_soft_budget_alert_email(
    base_email_logger, mock_send_email, mock_lookup_user_email
):
    """Test that send_soft_budget_alert_email sends an email with the correct parameters and content"""
    event = WebhookEvent(
        user_id="test_user",
        user_email="test@example.com",
        event_group=Litellm_EntityType.USER,
        event="soft_budget_crossed",
        event_message="Soft Budget Crossed - Total Soft Budget: $100.0",
        spend=105.0,
        max_budget=200.0,
        soft_budget=100.0,
    )

    with mock.patch.dict(
        os.environ,
        {
            "EMAIL_LOGO_URL": "https://litellm-listing.s3.amazonaws.com/litellm_logo.png",
            "EMAIL_SUPPORT_CONTACT": "support@berri.ai",
            "PROXY_BASE_URL": "http://test.com",
        },
    ):
        await base_email_logger.send_soft_budget_alert_email(event)

        mock_send_email.assert_called_once()
        call_args = mock_send_email.call_args[1]
        assert call_args["from_email"] == BaseEmailLogger.DEFAULT_LITELLM_EMAIL
        assert call_args["to_email"] == ["test@example.com"]
        assert (
            call_args["subject"]
            == "LiteLLM: Soft Budget Crossed - Total Soft Budget: $100.0"
        )
        assert "$100.0" in call_args["html_body"]  # soft_budget
        assert "$105.0" in call_args["html_body"]  # spend
        assert "$200.0" in call_args["html_body"]  # max_budget


@pytest.mark.asyncio
async def test_send_soft_budget_alert_email_no_max_budget(
    base_email_logger, mock_send_email, mock_lookup_user_email
):
    """Test that send_soft_budget_alert_email handles missing max_budget correctly"""
    event = WebhookEvent(
        user_id="test_user",
        user_email="test@example.com",
        event_group=Litellm_EntityType.USER,
        event="soft_budget_crossed",
        event_message="Soft Budget Crossed - Total Soft Budget: $100.0",
        spend=105.0,
        max_budget=None,
        soft_budget=100.0,
    )

    with mock.patch.dict(
        os.environ,
        {
            "PROXY_BASE_URL": "http://test.com",
        },
    ):
        await base_email_logger.send_soft_budget_alert_email(event)

        mock_send_email.assert_called_once()
        call_args = mock_send_email.call_args[1]
        assert "$100.0" in call_args["html_body"]  # soft_budget
        assert "$105.0" in call_args["html_body"]  # spend
        assert (
            "Maximum Budget" not in call_args["html_body"]
        )  # max_budget should not be shown


@pytest.mark.asyncio
async def test_budget_alerts_soft_budget_crossed(base_email_logger, mock_send_email):
    """Test that budget_alerts sends email when soft budget is crossed"""
    user_info = CallInfo(
        user_id="test_user",
        user_email="test@example.com",
        spend=105.0,
        max_budget=200.0,
        soft_budget=100.0,
        event_group=Litellm_EntityType.USER,
    )

    # Mock the cache so the claim is won (increment returns 1)
    mock_cache = mock.AsyncMock()
    mock_cache.async_increment_cache = mock.AsyncMock(return_value=1)
    base_email_logger.internal_usage_cache = mock_cache

    with mock.patch.dict(
        os.environ,
        {
            "PROXY_BASE_URL": "http://test.com",
        },
    ):
        await base_email_logger.budget_alerts(type="soft_budget", user_info=user_info)

        # Verify email was sent
        mock_send_email.assert_called_once()
        call_args = mock_send_email.call_args[1]
        assert call_args["to_email"] == ["test@example.com"]

        # Verify the send slot was claimed to prevent duplicate alerts
        mock_cache.async_increment_cache.assert_called_once()
        cache_call_args = mock_cache.async_increment_cache.call_args[1]
        assert (
            cache_call_args["key"]
            == "email_budget_alerts:soft_budget_crossed:test_user"
        )
        assert cache_call_args["value"] == 1
        assert cache_call_args["ttl"] == EMAIL_BUDGET_ALERT_TTL


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "user_info",
    [
        CallInfo(spend=105.0, soft_budget=100.0, tag="tag-a", event_group=Litellm_EntityType.TAG),
        CallInfo(
            spend=105.0,
            soft_budget=100.0,
            model_access_group="group-a",
            event_group=Litellm_EntityType.MODEL_ACCESS_GROUP,
        ),
    ],
    ids=["tag", "model_access_group"],
)
async def test_budget_alerts_soft_budget_without_a_recipient_claims_no_send_slot(
    base_email_logger, mock_send_email, user_info
):
    mock_cache = mock.AsyncMock()
    mock_cache.async_increment_cache = mock.AsyncMock(return_value=1)
    base_email_logger.internal_usage_cache = mock_cache

    await base_email_logger.budget_alerts(type="soft_budget", user_info=user_info)

    assert mock_cache.async_increment_cache.call_count == 0, "a tag or group alert has no one to email"
    assert mock_send_email.call_count == 0


@pytest.mark.asyncio
async def test_budget_alerts_soft_budget_not_crossed(
    base_email_logger, mock_send_email
):
    """Test that budget_alerts does not send email when soft budget is not crossed"""
    user_info = CallInfo(
        user_id="test_user",
        user_email="test@example.com",
        spend=50.0,
        max_budget=200.0,
        soft_budget=100.0,
        event_group=Litellm_EntityType.USER,
    )

    mock_cache = mock.AsyncMock()
    base_email_logger.internal_usage_cache = mock_cache

    await base_email_logger.budget_alerts(type="soft_budget", user_info=user_info)

    # Verify email was NOT sent
    mock_send_email.assert_not_called()


@pytest.mark.asyncio
async def test_budget_alerts_soft_budget_duplicate_prevention(
    base_email_logger, mock_send_email
):
    """Test that budget_alerts does not send duplicate alerts within TTL period"""
    user_info = CallInfo(
        user_id="test_user",
        user_email="test@example.com",
        spend=105.0,
        max_budget=200.0,
        soft_budget=100.0,
        event_group=Litellm_EntityType.USER,
    )

    # Mock the cache so the slot is already claimed (increment returns > 1)
    mock_cache = mock.AsyncMock()
    mock_cache.async_increment_cache = mock.AsyncMock(return_value=2)
    base_email_logger.internal_usage_cache = mock_cache

    await base_email_logger.budget_alerts(type="soft_budget", user_info=user_info)

    # Verify email was NOT sent (duplicate prevention)
    mock_send_email.assert_not_called()


@pytest.mark.asyncio
async def test_budget_alerts_no_budgets(base_email_logger, mock_send_email):
    """Test that budget_alerts returns early when no budgets are set"""
    user_info = CallInfo(
        user_id="test_user",
        user_email="test@example.com",
        spend=50.0,
        max_budget=None,
        soft_budget=None,
        event_group=Litellm_EntityType.USER,
    )

    await base_email_logger.budget_alerts(type="soft_budget", user_info=user_info)

    # Verify email was NOT sent
    mock_send_email.assert_not_called()


@pytest.mark.asyncio
async def test_budget_alerts_uses_token_for_cache_key(
    base_email_logger, mock_send_email
):
    """Test that budget_alerts uses token for cache key when available"""
    user_info = CallInfo(
        user_id="test_user",
        user_email="test@example.com",
        token="hashed_token_123",
        spend=105.0,
        max_budget=200.0,
        soft_budget=100.0,
        event_group=Litellm_EntityType.KEY,
    )

    # Mock the cache so the claim is won (increment returns 1)
    mock_cache = mock.AsyncMock()
    mock_cache.async_increment_cache = mock.AsyncMock(return_value=1)
    base_email_logger.internal_usage_cache = mock_cache

    with mock.patch.dict(
        os.environ,
        {
            "PROXY_BASE_URL": "http://test.com",
        },
    ):
        await base_email_logger.budget_alerts(type="soft_budget", user_info=user_info)

        # Verify cache key uses token instead of user_id
        mock_cache.async_increment_cache.assert_called_once()
        cache_call_args = mock_cache.async_increment_cache.call_args[1]
        assert (
            cache_call_args["key"]
            == "email_budget_alerts:soft_budget_crossed:hashed_token_123"
        )


@pytest.mark.asyncio
async def test_get_email_params_soft_budget_crossed(
    base_email_logger, mock_lookup_user_email
):
    """Test that _get_email_params handles soft_budget_crossed event correctly"""
    with mock.patch.dict(
        os.environ,
        {
            "PROXY_BASE_URL": "http://test.com",
        },
    ):
        result = await base_email_logger._get_email_params(
            email_event=EmailEvent.soft_budget_crossed,
            user_email="test@example.com",
            event_message="Soft Budget Crossed - Total Soft Budget: $100.0",
        )

        # Should use default subject template for soft_budget_crossed
        assert (
            result.subject == "LiteLLM: Soft Budget Crossed - Total Soft Budget: $100.0"
        )
        assert result.recipient_email == "test@example.com"
        assert result.base_url == "http://test.com"


@pytest.mark.asyncio
async def test_budget_alerts_max_budget_alert_crossed(
    base_email_logger, mock_send_email
):
    """Test that budget_alerts sends email when max budget alert threshold is crossed"""
    user_info = CallInfo(
        user_id="test_user",
        user_email="test@example.com",
        spend=165.0,
        max_budget=200.0,
        event_group=Litellm_EntityType.USER,
    )

    mock_cache = mock.AsyncMock()
    mock_cache.async_increment_cache = mock.AsyncMock(return_value=1)
    base_email_logger.internal_usage_cache = mock_cache

    with mock.patch.dict(
        os.environ,
        {
            "PROXY_BASE_URL": "http://test.com",
        },
    ):
        await base_email_logger.budget_alerts(
            type="max_budget_alert", user_info=user_info
        )

        mock_send_email.assert_called_once()
        call_args = mock_send_email.call_args[1]
        assert call_args["to_email"] == ["test@example.com"]
        assert "Max Budget Alert" in call_args["subject"]

        mock_cache.async_increment_cache.assert_called_once()
        cache_call_args = mock_cache.async_increment_cache.call_args[1]
        assert (
            cache_call_args["key"] == "email_budget_alerts:max_budget_alert:test_user"
        )
        assert cache_call_args["value"] == 1
        assert cache_call_args["ttl"] == EMAIL_BUDGET_ALERT_TTL


@pytest.mark.asyncio
async def test_multi_threshold_sends_crossed_thresholds(
    base_email_logger, mock_send_email
):
    """Test that multi-threshold path sends emails for all crossed thresholds"""
    user_info = CallInfo(
        token="hashed_key_1",
        user_id="test_user",
        user_email="owner@co.com",
        spend=80.0,
        max_budget=100.0,
        event_group=Litellm_EntityType.KEY,
        max_budget_alert_emails={
            "50": ["finance@co.com"],
            "75": ["finance@co.com", "bu_lead@co.com"],
            "100": ["cto@co.com"],
        },
    )

    mock_cache = mock.AsyncMock()
    mock_cache.async_increment_cache = mock.AsyncMock(return_value=1)
    base_email_logger.internal_usage_cache = mock_cache

    with mock.patch.dict(os.environ, {"PROXY_BASE_URL": "http://test.com"}):
        await base_email_logger.budget_alerts(
            type="max_budget_alert", user_info=user_info
        )

        # spend=80 crosses 50% ($50) and 75% ($75), but not 100% ($100)
        assert mock_send_email.call_count == 2

        # Check cache keys include threshold percentage
        cache_keys = [
            c[1]["key"] for c in mock_cache.async_increment_cache.call_args_list
        ]
        assert "email_budget_alerts:max_budget_alert:50:hashed_key_1" in cache_keys
        assert "email_budget_alerts:max_budget_alert:75:hashed_key_1" in cache_keys


@pytest.mark.asyncio
async def test_multi_threshold_dedup_cache_prevents_resend(
    base_email_logger, mock_send_email
):
    """Test that cached thresholds are not re-sent"""
    user_info = CallInfo(
        token="hashed_key_1",
        user_id="test_user",
        user_email="owner@co.com",
        spend=80.0,
        max_budget=100.0,
        event_group=Litellm_EntityType.KEY,
        max_budget_alert_emails={
            "50": ["finance@co.com"],
            "75": ["finance@co.com"],
        },
    )

    # Simulate 50% already claimed (increment returns >1), 75% first send (returns 1)
    async def cache_increment(key, value, ttl=None):
        if "50:" in key:
            return 2
        return 1

    mock_cache = mock.AsyncMock()
    mock_cache.async_increment_cache = mock.AsyncMock(side_effect=cache_increment)
    base_email_logger.internal_usage_cache = mock_cache

    with mock.patch.dict(os.environ, {"PROXY_BASE_URL": "http://test.com"}):
        await base_email_logger.budget_alerts(
            type="max_budget_alert", user_info=user_info
        )

        # Only 75% should fire
        assert mock_send_email.call_count == 1
        cache_key = mock_cache.async_increment_cache.call_args[1]["key"]
        assert "75:" in cache_key


@pytest.mark.asyncio
async def test_multi_threshold_owner_email_auto_included(
    base_email_logger, mock_send_email
):
    """Test that the owner email is auto-appended and deduplicated"""
    user_info = CallInfo(
        token="hashed_key_1",
        user_id="test_user",
        user_email="owner@co.com",
        spend=60.0,
        max_budget=100.0,
        event_group=Litellm_EntityType.KEY,
        max_budget_alert_emails={
            "50": ["finance@co.com", "owner@co.com"],  # owner already in list
        },
    )

    mock_cache = mock.AsyncMock()
    mock_cache.async_increment_cache = mock.AsyncMock(return_value=1)
    base_email_logger.internal_usage_cache = mock_cache

    with mock.patch.dict(os.environ, {"PROXY_BASE_URL": "http://test.com"}):
        await base_email_logger.budget_alerts(
            type="max_budget_alert", user_info=user_info
        )

        mock_send_email.assert_called_once()
        to_emails = mock_send_email.call_args[1]["to_email"]
        # owner@co.com should appear exactly once (deduplicated)
        assert sorted(to_emails) == ["finance@co.com", "owner@co.com"]


@pytest.mark.asyncio
async def test_multi_threshold_malformed_keys_skipped(
    base_email_logger, mock_send_email
):
    """Test that non-numeric threshold keys are skipped"""
    user_info = CallInfo(
        token="hashed_key_1",
        user_id="test_user",
        user_email="owner@co.com",
        spend=60.0,
        max_budget=100.0,
        event_group=Litellm_EntityType.KEY,
        max_budget_alert_emails={
            "fifty": ["finance@co.com"],  # invalid
            "50": ["finance@co.com"],  # valid, crossed
        },
    )

    mock_cache = mock.AsyncMock()
    mock_cache.async_increment_cache = mock.AsyncMock(return_value=1)
    base_email_logger.internal_usage_cache = mock_cache

    with mock.patch.dict(os.environ, {"PROXY_BASE_URL": "http://test.com"}):
        await base_email_logger.budget_alerts(
            type="max_budget_alert", user_info=user_info
        )

        # Only the valid "50" threshold should fire
        assert mock_send_email.call_count == 1


@pytest.mark.asyncio
async def test_multi_threshold_empty_emails_only_owner(
    base_email_logger, mock_send_email
):
    """Test that empty email list for a threshold sends only to owner"""
    user_info = CallInfo(
        token="hashed_key_1",
        user_id="test_user",
        user_email="owner@co.com",
        spend=60.0,
        max_budget=100.0,
        event_group=Litellm_EntityType.KEY,
        max_budget_alert_emails={
            "50": [],  # empty list
        },
    )

    mock_cache = mock.AsyncMock()
    mock_cache.async_increment_cache = mock.AsyncMock(return_value=1)
    base_email_logger.internal_usage_cache = mock_cache

    with mock.patch.dict(os.environ, {"PROXY_BASE_URL": "http://test.com"}):
        await base_email_logger.budget_alerts(
            type="max_budget_alert", user_info=user_info
        )

        mock_send_email.assert_called_once()
        to_emails = mock_send_email.call_args[1]["to_email"]
        assert to_emails == ["owner@co.com"]


@pytest.mark.asyncio
async def test_multi_threshold_team_member_alert_renders_member_template_per_team(
    base_email_logger, mock_send_email
):
    """A team member budget alert is keyed per member and team, names the member and team,
    and goes to the member plus the threshold's configured recipients"""
    user_info = CallInfo(
        user_id="member_1",
        user_email="member@co.com",
        team_id="team_a",
        team_alias="Platform",
        spend=0.10,
        max_budget=0.10,
        event_group=Litellm_EntityType.TEAM_MEMBER,
        max_budget_alert_emails={"50": [], "100": ["finance@co.com"]},
    )

    mock_cache = mock.AsyncMock()
    mock_cache.async_increment_cache = mock.AsyncMock(return_value=1)
    base_email_logger.internal_usage_cache = mock_cache

    with mock.patch.dict(os.environ, {"PROXY_BASE_URL": "http://test.com"}):
        await base_email_logger.budget_alerts(type="max_budget_alert", user_info=user_info)

    cache_keys = sorted(c[1]["key"] for c in mock_cache.async_increment_cache.call_args_list)
    assert cache_keys == [
        "email_budget_alerts:max_budget_alert:100:team_member:member_1:team_a",
        "email_budget_alerts:max_budget_alert:50:team_member:member_1:team_a",
    ]
    assert mock_send_email.call_count == 2
    hundred = next(
        c.kwargs for c in mock_send_email.call_args_list if "100%" in c.kwargs["subject"]
    )
    assert hundred["subject"] == "LiteLLM: Team Member Budget Alert - 100% of Team Member Budget Reached"
    assert sorted(hundred["to_email"]) == ["finance@co.com", "member@co.com"]
    assert "member@co.com" in hundred["html_body"] and "Platform" in hundred["html_body"]
    assert "team member budget" in hundred["html_body"] and "$0.1" in hundred["html_body"]
    fifty = next(c.kwargs for c in mock_send_email.call_args_list if "50%" in c.kwargs["subject"])
    assert fifty["to_email"] == ["member@co.com"]


def _team_alert(team_id: str, team_alias: str, token: str | None = None, spend: float = 95.0) -> CallInfo:
    return CallInfo(
        token=token,
        team_id=team_id,
        team_alias=team_alias,
        spend=spend,
        max_budget=100.0,
        event_group=Litellm_EntityType.TEAM,
        max_budget_alert_emails={"50": ["finance@co.com"], "90": ["lead@co.com", "finance@co.com"]},
    )


@pytest.mark.asyncio
async def test_team_budget_alert_names_the_team_and_goes_only_to_the_configured_recipients(
    base_email_logger: BaseEmailLogger, mock_send_email: mock.AsyncMock
) -> None:
    with mock.patch.dict(os.environ, {"PROXY_BASE_URL": "http://test.com"}):
        await base_email_logger.budget_alerts(
            type="max_budget_alert", user_info=_team_alert("team_a", "Platform", token="sk-rotating-1")
        )

    assert mock_send_email.call_count == 2
    ninety: Final = next(c.kwargs for c in mock_send_email.call_args_list if "90%" in c.kwargs["subject"])
    assert ninety["subject"] == "LiteLLM: Team Budget Alert - 90% of Team Budget Reached"
    assert sorted(ninety["to_email"]) == ["finance@co.com", "lead@co.com"]
    assert "Platform" in ninety["html_body"] and "team budget" in ninety["html_body"]
    assert "sk-rotating-1" not in ninety["html_body"]
    fifty: Final = next(c.kwargs for c in mock_send_email.call_args_list if "50%" in c.kwargs["subject"])
    assert fifty["to_email"] == ["finance@co.com"]


@pytest.mark.asyncio
async def test_organization_retries_only_the_refused_recipient(
    base_email_logger: BaseEmailLogger,
) -> None:
    alert: Final = CallInfo(
        event_group=Litellm_EntityType.ORGANIZATION,
        organization_id="operations",
        spend=100,
        max_budget=100,
        max_budget_alert_emails={"100": ["accounting@example.com", "finance@example.com"]},
    )
    attempts: Final[list[str]] = []  # mutable-ok: record attempts by the email provider

    async def deliver(*, to_email: list[str], **_: str) -> None:
        for recipient in to_email:
            attempts.append(recipient)
            if recipient == "finance@example.com" and attempts.count(recipient) == 1:
                raise ValueError("temporary refusal")

    with mock.patch.object(base_email_logger, "send_email_and_confirm", side_effect=deliver):
        assert await base_email_logger.budget_alerts(type="max_budget_alert", user_info=alert) is False
        assert sorted(attempts) == ["accounting@example.com", "finance@example.com"]
        assert await base_email_logger.budget_alerts(type="max_budget_alert", user_info=alert) is True
        assert sorted(attempts) == ["accounting@example.com", "finance@example.com", "finance@example.com"]
        await base_email_logger.budget_alerts(type="max_budget_alert", user_info=alert)
    assert sorted(attempts) == ["accounting@example.com", "finance@example.com", "finance@example.com"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("budget", "spend", "amount"), [(0.90, 0.18, "$0.18"), (0.35, 0.06 + 0.01, "$0.07"), (0.0005, 0.0001, "$0.0001")]
)
async def test_decimal_organization_threshold_alerts_at_the_exact_amount(
    base_email_logger: BaseEmailLogger, mock_send_email: mock.AsyncMock, budget: float, spend: float, amount: str
) -> None:
    alert: Final = CallInfo(
        event_group=Litellm_EntityType.ORGANIZATION,
        organization_id="research",
        spend=spend - 0.00001,
        max_budget=budget,
        max_budget_alert_emails={"20": ["finance@example.com"]},
    )
    await base_email_logger.budget_alerts(type="max_budget_alert", user_info=alert)
    mock_send_email.assert_not_called()
    await base_email_logger.budget_alerts(type="max_budget_alert", user_info=alert.model_copy(update={"spend": spend}))
    assert [c.kwargs["to_email"] for c in mock_send_email.call_args_list] == [["finance@example.com"]]
    body = mock_send_email.call_args.kwargs["html_body"]
    assert f"Spend at crossing:</b> {amount} <br" in body
    assert f"Alert Threshold:</b> {amount} (20%)" in body


@pytest.mark.asyncio
async def test_organization_threshold_can_alert_again_after_budget_resets(
    base_email_logger: BaseEmailLogger, mock_send_email: mock.AsyncMock
) -> None:
    for month in (1, 1, 2, 2):
        await base_email_logger.budget_alerts(
            type="max_budget_alert",
            user_info=CallInfo(
                event_group=Litellm_EntityType.ORGANIZATION,
                organization_id="research",
                budget_reset_at=datetime(2030, month, 1, tzinfo=timezone.utc),
                spend=90,
                max_budget=100,
                max_budget_alert_emails={"90": ["finance@example.com"]},
            ),
        )
    assert [call.kwargs["to_email"] for call in mock_send_email.call_args_list] == [
        ["finance@example.com"], ["finance@example.com"]
    ]


@pytest.mark.asyncio
async def test_team_budget_alert_is_sent_once_per_team_and_threshold_across_rotating_keys(
    base_email_logger: BaseEmailLogger, mock_send_email: mock.AsyncMock
) -> None:
    for token in ("sk-old", "sk-new", None):
        await base_email_logger.budget_alerts(
            type="max_budget_alert", user_info=_team_alert("team_a", "Platform", token=token)
        )
    assert mock_send_email.call_count == 2

    await base_email_logger.budget_alerts(
        type="max_budget_alert", user_info=_team_alert("team_b", "Data", token="sk-old")
    )
    assert mock_send_email.call_count == 4

    await base_email_logger.budget_alerts(
        type="max_budget_alert", user_info=_team_alert("team_a", "Platform", spend=95.0)
    )
    assert mock_send_email.call_count == 4


@pytest.mark.asyncio
async def test_team_budget_alert_does_not_share_a_claim_with_a_key_alert_that_has_the_same_threshold(
    base_email_logger: BaseEmailLogger, mock_send_email: mock.AsyncMock
) -> None:
    key_alert: Final = CallInfo(
        token="sk-key-1",
        team_id="team_a",
        user_email="owner@co.com",
        spend=95.0,
        max_budget=100.0,
        event_group=Litellm_EntityType.KEY,
        max_budget_alert_emails={"90": []},
    )
    with mock.patch.dict(os.environ, {"PROXY_BASE_URL": "http://test.com"}):
        await base_email_logger.budget_alerts(type="max_budget_alert", user_info=key_alert)
        await base_email_logger.budget_alerts(
            type="max_budget_alert", user_info=_team_alert("team_a", "Platform", token="sk-key-1")
        )

    recipients: Final = sorted(tuple(sorted(c.kwargs["to_email"])) for c in mock_send_email.call_args_list)
    assert recipients == [("finance@co.com",), ("finance@co.com", "lead@co.com"), ("owner@co.com",)]


@pytest.mark.asyncio
async def test_no_map_preserves_old_single_threshold(
    base_email_logger, mock_send_email
):
    """Test that without max_budget_alert_emails, the old 80% single-threshold path works"""
    user_info = CallInfo(
        user_id="test_user",
        user_email="test@example.com",
        spend=165.0,
        max_budget=200.0,
        event_group=Litellm_EntityType.USER,
    )

    mock_cache = mock.AsyncMock()
    mock_cache.async_increment_cache = mock.AsyncMock(return_value=1)
    base_email_logger.internal_usage_cache = mock_cache

    with mock.patch.dict(os.environ, {"PROXY_BASE_URL": "http://test.com"}):
        await base_email_logger.budget_alerts(
            type="max_budget_alert", user_info=user_info
        )

        mock_send_email.assert_called_once()
        call_args = mock_send_email.call_args[1]
        assert call_args["to_email"] == ["test@example.com"]
        # Old path cache key has no threshold percentage
        cache_key = mock_cache.async_increment_cache.call_args[1]["key"]
        assert cache_key == "email_budget_alerts:max_budget_alert:test_user"


CUSTOM_SIGNATURE = "<div>Best,<br/>The Acme Platform Team</div>"


@pytest.mark.asyncio
async def test_send_soft_budget_alert_email_uses_custom_signature(
    base_email_logger, mock_send_email, mock_lookup_user_email
):
    """Soft budget alert honors EMAIL_SIGNATURE for premium users."""
    event = WebhookEvent(
        user_id="test_user",
        user_email="test@example.com",
        event_group=Litellm_EntityType.USER,
        event="soft_budget_crossed",
        event_message="Soft Budget Crossed",
        spend=105.0,
        max_budget=200.0,
        soft_budget=100.0,
    )
    with mock.patch.dict(
        os.environ,
        {"PROXY_BASE_URL": "http://test.com", "EMAIL_SIGNATURE": CUSTOM_SIGNATURE},
    ), patch("litellm.proxy.proxy_server.premium_user", True):
        await base_email_logger.send_soft_budget_alert_email(event)

        html_body = mock_send_email.call_args[1]["html_body"]
        assert CUSTOM_SIGNATURE in html_body
        assert "The LiteLLM team" not in html_body


@pytest.mark.asyncio
async def test_send_team_soft_budget_alert_email_uses_custom_signature(
    base_email_logger, mock_send_email, mock_lookup_user_email
):
    """Team soft budget alert honors EMAIL_SIGNATURE for premium users."""
    event = WebhookEvent(
        user_id="test_user",
        event_group=Litellm_EntityType.TEAM,
        event="soft_budget_crossed",
        event_message="Team Soft Budget Crossed",
        spend=105.0,
        max_budget=200.0,
        soft_budget=100.0,
        team_alias="Acme",
        alert_emails=["teamlead@example.com"],
    )
    with mock.patch.dict(
        os.environ,
        {"PROXY_BASE_URL": "http://test.com", "EMAIL_SIGNATURE": CUSTOM_SIGNATURE},
    ), patch("litellm.proxy.proxy_server.premium_user", True):
        await base_email_logger.send_team_soft_budget_alert_email(event)

        html_body = mock_send_email.call_args[1]["html_body"]
        assert CUSTOM_SIGNATURE in html_body
        assert "The LiteLLM team" not in html_body


@pytest.mark.asyncio
async def test_send_max_budget_alert_email_single_recipient_uses_custom_signature(
    base_email_logger, mock_send_email, mock_lookup_user_email
):
    """Max budget alert (single-recipient path) honors EMAIL_SIGNATURE."""
    event = WebhookEvent(
        user_id="test_user",
        user_email="test@example.com",
        event_group=Litellm_EntityType.USER,
        event="max_budget_alert",
        event_message="Max Budget Alert",
        spend=165.0,
        max_budget=200.0,
    )
    with mock.patch.dict(
        os.environ,
        {"PROXY_BASE_URL": "http://test.com", "EMAIL_SIGNATURE": CUSTOM_SIGNATURE},
    ), patch("litellm.proxy.proxy_server.premium_user", True):
        await base_email_logger.send_max_budget_alert_email(event)

        html_body = mock_send_email.call_args[1]["html_body"]
        assert CUSTOM_SIGNATURE in html_body
        assert "The LiteLLM team" not in html_body


@pytest.mark.asyncio
async def test_send_max_budget_alert_email_multi_recipient_uses_custom_signature(
    base_email_logger, mock_send_email, mock_lookup_user_email
):
    """Max budget alert (multi-threshold/recipient path) honors EMAIL_SIGNATURE."""
    event = WebhookEvent(
        user_id="test_user",
        user_email="owner@example.com",
        event_group=Litellm_EntityType.USER,
        event="max_budget_alert",
        event_message="Max Budget Alert",
        spend=165.0,
        max_budget=200.0,
    )
    with mock.patch.dict(
        os.environ,
        {"PROXY_BASE_URL": "http://test.com", "EMAIL_SIGNATURE": CUSTOM_SIGNATURE},
    ), patch("litellm.proxy.proxy_server.premium_user", True):
        await base_email_logger.send_max_budget_alert_email(
            event, threshold_pct=75, recipient_emails=["a@example.com", "b@example.com"]
        )

        html_body = mock_send_email.call_args[1]["html_body"]
        assert CUSTOM_SIGNATURE in html_body
        assert "The LiteLLM team" not in html_body


@pytest.mark.asyncio
async def test_send_soft_budget_alert_email_default_footer_when_no_signature(
    base_email_logger, mock_send_email, mock_lookup_user_email
):
    """Without EMAIL_SIGNATURE, budget alert falls back to the default EMAIL_FOOTER."""
    event = WebhookEvent(
        user_id="test_user",
        user_email="test@example.com",
        event_group=Litellm_EntityType.USER,
        event="soft_budget_crossed",
        event_message="Soft Budget Crossed",
        spend=105.0,
        max_budget=200.0,
        soft_budget=100.0,
    )
    with mock.patch.dict(os.environ, {"PROXY_BASE_URL": "http://test.com"}):
        await base_email_logger.send_soft_budget_alert_email(event)

        html_body = mock_send_email.call_args[1]["html_body"]
        assert EMAIL_FOOTER in html_body


_BUDGET_ALERT_BRANCHES = [
    (
        "multi_threshold",
        "max_budget_alert",
        "send_max_budget_alert_email",
        dict(max_budget=100.0, spend=80.0, max_budget_alert_emails={"50": ["finance@co.com"]}),
    ),
    (
        "single_threshold",
        "max_budget_alert",
        "send_max_budget_alert_email",
        dict(max_budget=100.0, spend=85.0),
    ),
    (
        "soft_budget",
        "soft_budget",
        "send_soft_budget_alert_email",
        dict(soft_budget=50.0, spend=60.0),
    ),
    (
        "project_soft_budget", "soft_budget", "send_soft_budget_alert_email",
        dict(soft_budget=50.0, spend=60.0, project_id="project-a"),
    ),
]


def _budget_alert_user_info(extra: dict) -> CallInfo:
    return CallInfo(
        token="hashed_key_1",
        user_id="test_user",
        user_email="owner@co.com",
        event_group=Litellm_EntityType.PROJECT if "project_id" in extra else Litellm_EntityType.KEY,
        **extra,
    )


@pytest.mark.parametrize(
    "branch, alert_type, send_method, ci_kwargs",
    _BUDGET_ALERT_BRANCHES,
    ids=[b[0] for b in _BUDGET_ALERT_BRANCHES],
)
@pytest.mark.asyncio
async def test_budget_alert_no_duplicate_on_concurrent_crossing(
    base_email_logger, branch, alert_type, send_method, ci_kwargs
):
    """Regression for LIT-4172: two requests crossing the same threshold at the
    same time must send exactly one email. The old code wrote the dedup marker
    only after the send finished awaiting, so both concurrent tasks passed the
    'already sent' check and both sent. Covers all three send branches."""
    base_email_logger.internal_usage_cache = DualCache()

    sends = []

    async def slow_send(*args, **kwargs):
        sends.append(1)
        await asyncio.sleep(0.05)

    with mock.patch.object(base_email_logger, send_method, side_effect=slow_send):
        with mock.patch.dict(os.environ, {"PROXY_BASE_URL": "http://test.com"}):
            await asyncio.gather(
                base_email_logger.budget_alerts(
                    type=alert_type, user_info=_budget_alert_user_info(ci_kwargs)
                ),
                base_email_logger.budget_alerts(
                    type=alert_type, user_info=_budget_alert_user_info(ci_kwargs).model_copy(
                        update={"token": "other-key"} if "project_id" in ci_kwargs else {}
                    )
                ),
            )

    assert len(sends) == 1


@pytest.mark.asyncio
async def test_project_soft_budget_emails_each_user_once(base_email_logger):
    base_email_logger.internal_usage_cache = DualCache()
    project = dict(soft_budget=50.0, spend=60.0, project_id="project-a")
    emailed = []

    async def record(event):
        emailed.append(event.user_id)

    with mock.patch.object(base_email_logger, "send_soft_budget_alert_email", side_effect=record):
        for user in ("alice", "bob", "alice"):
            await base_email_logger.budget_alerts(
                type="soft_budget",
                user_info=_budget_alert_user_info(project).model_copy(
                    update={"user_id": user, "user_email": None, "token": f"key-{user}"}
                ),
            )

    assert emailed == ["alice", "bob"]


@pytest.mark.parametrize(
    "branch, alert_type, send_method, ci_kwargs",
    _BUDGET_ALERT_BRANCHES,
    ids=[b[0] for b in _BUDGET_ALERT_BRANCHES],
)
@pytest.mark.asyncio
async def test_budget_alert_failed_send_releases_claim_for_retry(
    base_email_logger, branch, alert_type, send_method, ci_kwargs
):
    """Claiming the send slot before sending must not swallow the alert forever
    if the send fails; the claim is released so a later request retries. Covers
    all three send branches."""
    base_email_logger.internal_usage_cache = DualCache()

    attempts = []

    async def flaky_send(*args, **kwargs):
        attempts.append(1)
        if len(attempts) == 1:
            raise ValueError("transient email backend failure")

    with mock.patch.object(base_email_logger, send_method, side_effect=flaky_send):
        with mock.patch.dict(os.environ, {"PROXY_BASE_URL": "http://test.com"}):
            await base_email_logger.budget_alerts(
                type=alert_type, user_info=_budget_alert_user_info(ci_kwargs)
            )
            await base_email_logger.budget_alerts(
                type=alert_type, user_info=_budget_alert_user_info(ci_kwargs)
            )

    assert len(attempts) == 2


@pytest.mark.asyncio
async def test_budget_alert_release_failure_does_not_propagate(base_email_logger):
    """If the send fails and releasing the claim also fails (transient cache
    error), budget_alerts must swallow it and still log the send failure rather
    than letting the exception escape the fire-and-forget task."""
    mock_cache = mock.AsyncMock()
    mock_cache.async_increment_cache = mock.AsyncMock(return_value=1)
    mock_cache.async_delete_cache = mock.AsyncMock(
        side_effect=RuntimeError("cache backend unavailable")
    )
    base_email_logger.internal_usage_cache = mock_cache

    async def failing_send(*args, **kwargs):
        raise ValueError("smtp backend down")

    with mock.patch.object(
        base_email_logger, "send_max_budget_alert_email", side_effect=failing_send
    ):
        with mock.patch.dict(os.environ, {"PROXY_BASE_URL": "http://test.com"}):
            # Must not raise even though both the send and the release fail.
            await base_email_logger.budget_alerts(
                type="max_budget_alert",
                user_info=_budget_alert_user_info(dict(max_budget=100.0, spend=85.0)),
            )

    mock_cache.async_delete_cache.assert_awaited_once()


class _RecordingEmailLogger(BaseEmailLogger):
    def __init__(self):
        super().__init__()
        self.recipients = []

    async def send_email(self, from_email, to_email, subject, html_body):
        self.recipients.append(to_email)


class _UserTable:
    def __init__(self, rows):
        self._rows = rows

    async def find_unique(self, where):
        return self._rows.get(where["user_id"])


def _prisma_client_with_users(*rows):
    table: Final = _UserTable({row.user_id: row for row in rows})
    return SimpleNamespace(db=SimpleNamespace(litellm_usertable=table))


def _key_created_event(user_id):
    return SendKeyCreatedEmailEvent(
        user_id=user_id,
        user_email=None,
        virtual_key="sk-test",
        max_budget=None,
        spend=0.0,
        event_group=Litellm_EntityType.USER,
        event="key_created",
        event_message="Key Created",
    )


@pytest.mark.asyncio
async def test_key_created_email_goes_to_the_address_stored_for_the_user(monkeypatch):
    stored_user: Final = LiteLLM_UserTable(
        user_id="user-1", user_email="stored@example.com"
    )
    monkeypatch.setattr(
        "litellm.proxy.proxy_server.prisma_client",
        _prisma_client_with_users(stored_user),
    )
    email_logger: Final = _RecordingEmailLogger()

    await email_logger.send_key_created_email(_key_created_event("user-1"))

    assert email_logger.recipients == [["stored@example.com"]]


@pytest.mark.asyncio
async def test_key_created_email_is_refused_for_a_user_the_database_does_not_know(
    monkeypatch,
):
    monkeypatch.setattr(
        "litellm.proxy.proxy_server.prisma_client", _prisma_client_with_users()
    )
    email_logger: Final = _RecordingEmailLogger()

    with pytest.raises(ValueError, match="User email not found for user_id: user-2"):
        await email_logger.send_key_created_email(_key_created_event("user-2"))

    assert email_logger.recipients == []


class _CapturingEmailTransport(BaseEmailLogger):
    def __init__(self) -> None:
        super().__init__()
        self.deliveries: tuple[tuple[tuple[str, ...], str, str], ...] = ()

    async def send_email(self, from_email: str, to_email: list[str], subject: str, html_body: str) -> None:
        self.deliveries = (*self.deliveries, (tuple(to_email), subject, html_body))


@pytest.mark.asyncio
@pytest.mark.parametrize("days_remaining, remaining_text", [(1, "1 day remaining"), (7, "7 days remaining")])
async def test_expiry_email_contains_alias_utc_expiry_and_dashboard_link_without_key(
    days_remaining: int, remaining_text: str
) -> None:
    logger: Final = _CapturingEmailTransport()
    await logger.send_key_expiring_email(
        user_id="owner", user_email="owner@example.com", key_display="build <key>",
        expires=datetime(2026, 1, 8, 12, tzinfo=timezone.utc), days_remaining=days_remaining,
    )
    assert len(logger.deliveries) == 1
    recipients, subject, body = logger.deliveries[0]
    assert recipients == ("owner@example.com",)
    assert subject == "LiteLLM: Virtual Key Expiring"
    assert "build &lt;key&gt;" in body
    assert "2026-01-08 12:00:00 UTC" in body
    assert remaining_text in body
    assert "1 days remaining" not in body
    assert 'alt="LiteLLM Logo"' in body
    assert "Hi owner@example.com," in body
    assert "If you need assistance, please contact us at" in body
    assert EMAIL_FOOTER in body
    assert "Regenerate your key in the dashboard" in body
    assert 'href="' in body
    assert "secret-token-hash" not in body
    assert "sk-raw-secret" not in body


@pytest.mark.parametrize("spend", [90.0, 100.0, 110.0])
@pytest.mark.asyncio
async def test_team_percentage_emails_survive_mixed_webhook_routing_at_hard_limit(
    base_email_logger: BaseEmailLogger, mock_send_email: mock.AsyncMock, spend: float
) -> None:
    from litellm.integrations.SlackAlerting.slack_alerting import SlackAlerting
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
    from litellm.proxy.utils import ProxyLogging

    logging: Final = ProxyLogging(user_api_key_cache=UserApiKeyCache())
    logging.alerting = ["webhook", "email"]
    logging.email_logging_instance = base_email_logger
    logging.slack_alerting_instance = SlackAlerting(alerting=["webhook", "email"], internal_usage_cache=DualCache())
    logging.slack_alerting_instance.periodic_started = True
    with mock.patch.object(logging.slack_alerting_instance, "send_webhook_alert", new_callable=mock.AsyncMock) as webhook:
        await logging.budget_alerts(type="max_budget_alert", user_info=_team_alert("team_a", "Platform", spend=spend))

    assert webhook.await_count == 0
    delivered: Final = [call.kwargs for call in mock_send_email.call_args_list]
    assert len(delivered) == 2
    assert {call["subject"] for call in delivered} == {
        "LiteLLM: Team Budget Alert - 50% of Team Budget Reached",
        "LiteLLM: Team Budget Alert - 90% of Team Budget Reached",
    }
    assert sorted(delivered[0]["to_email"]) == ["finance@co.com"]


@pytest.mark.asyncio
@pytest.mark.parametrize("suffix", ["INVITATION", "KEY_CREATED", "KEY_ROTATED"])
@pytest.mark.parametrize(
    ("message", "instructions", "premium"),
    [
        ("Welcome <PMI> {key_token}", None, True),
        (None, "First step\nhttps://docs.example/guide", True),
        ("Welcome <PMI> {key_token}", "First step\nhttps://docs.example/guide", True),
        ("  ", "", True),
        ("Enterprise message", "Enterprise instructions", False),
    ],
)
async def test_event_email_copy(
    monkeypatch: pytest.MonkeyPatch, suffix: str, message: str | None, instructions: str | None, premium: bool
) -> None:
    monkeypatch.setattr("litellm.proxy.proxy_server.premium_user", premium)
    monkeypatch.setenv("EMAIL_INCLUDE_API_KEY", "False")
    logger: Final = _CapturingEmailTransport()
    common: Final = dict(
        user_id="recipient",
        user_email="recipient@example.com",
        spend=0,
        event_group=Litellm_EntityType.USER,
        event_message="Test event",
    )
    for other in ("INVITATION", "KEY_CREATED", "KEY_ROTATED"):
        for field, value in (("MESSAGE", message), ("INSTRUCTIONS", instructions)):
            if other != suffix:
                monkeypatch.setenv(f"EMAIL_{field}_{other}", "different event's copy")
            elif value is None:
                monkeypatch.delenv(f"EMAIL_{field}_{other}", raising=False)
            else:
                monkeypatch.setenv(f"EMAIL_{field}_{other}", value)

    if suffix == "INVITATION":
        monkeypatch.setenv("PROXY_BASE_URL", "https://proxy.example")
        database: Final = mock.MagicMock()
        database.db.litellm_invitationlink.find_many = mock.AsyncMock(return_value=[SimpleNamespace(id="example-id")])
        _store_invitation(database, SimpleNamespace(id="example-id"))
        monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", database)
        await logger.send_user_invitation_email(WebhookEvent(**common, event="internal_user_created"))
    elif suffix == "KEY_CREATED":
        await logger.send_key_created_email(
            SendKeyCreatedEmailEvent(**common, event="key_created", virtual_key="private-key", max_budget=10)
        )
    else:
        await logger.send_key_rotated_email(
            SendKeyRotatedEmailEvent(**common, event="key_rotated", virtual_key="private-key", max_budget=10)
        )
    default_intro: Final = {
        "INVITATION": "LiteLLM allows you",
        "KEY_CREATED": "Great news!",
        "KEY_ROTATED": "Your LiteLLM API key has been rotated",
    }[suffix]
    body: Final = logger.deliveries[0][2]
    custom_message: Final = premium and bool(message and message.strip())
    custom_instructions: Final = premium and bool(instructions and instructions.strip())
    assert (default_intro in body) == (not custom_message)
    assert ("https://docs.litellm.ai/docs/proxy/user_keys" in body) == (not custom_instructions)
    assert ("Welcome &lt;PMI&gt; {key_token}" in body) == custom_message
    assert ("First step<br>https://docs.example/guide" in body) == custom_instructions
    assert "different event" not in body
    assert "Enterprise message" not in body and "Enterprise instructions" not in body
    if suffix == "INVITATION":
        assert 'href="https://proxy.example/ui/onboarding?invitation_id=example-id"' in body
    else:
        assert "private-key" not in body
        assert "[Key hidden for security" in body and "$10" in body
    if suffix == "KEY_ROTATED":
        assert "Your previous API key has been deactivated" in body
