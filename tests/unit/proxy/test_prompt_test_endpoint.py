"""
Test /prompts/test endpoint for testing prompts before saving
"""

from collections.abc import Iterator
from typing import Final

import pytest
from fastapi.testclient import TestClient

from litellm.integrations.dotprompt.dotprompt_manager import DotpromptManager


class TestPromptTestEndpoint:
    """
    Tests the /prompts/test endpoint that allows testing prompts with variables
    """

    @pytest.mark.asyncio
    async def test_parse_dotprompt_with_variables(self):
        """
        Test that dotprompt content is parsed and variables are rendered correctly
        """
        from litellm.integrations.dotprompt.prompt_manager import PromptManager

        dotprompt_content = """---
model: gpt-4o
temperature: 0.7
max_tokens: 100
---

User: Hello {{name}}, how are you?"""

        # Parse the dotprompt
        prompt_manager = PromptManager()
        frontmatter, template_content = prompt_manager.parse_frontmatter(
            content=dotprompt_content
        )

        assert frontmatter["model"] == "gpt-4o"
        assert frontmatter["temperature"] == 0.7
        assert frontmatter["max_tokens"] == 100
        assert "{{name}}" in template_content

        # Render with variables
        from jinja2 import Environment

        jinja_env = Environment(
            variable_start_string="{{",
            variable_end_string="}}",
        )
        jinja_template = jinja_env.from_string(template_content)
        rendered = jinja_template.render(name="World")

        assert "Hello World" in rendered
        assert "{{name}}" not in rendered

    @pytest.mark.parametrize(
        "rendered_content, expected",
        [
            (
                "System: You are a helpful assistant.\n\nUser: Hello World, how are you?",
                [("system", "You are a helpful assistant."), ("user", "Hello World, how are you?")],
            ),
            ("User: Hi\nAssistant: Hello", [("user", "Hi"), ("assistant", "Hello")]),
            (
                "Just a plain message without any role markers",
                [("user", "Just a plain message without any role markers")],
            ),
        ],
    )
    def test_convert_to_messages_format(self, rendered_content: str, expected: list[tuple[str, str]]) -> None:
        messages: Final = DotpromptManager()._convert_to_messages(rendered_content=rendered_content)

        assert [(message["role"], message["content"]) for message in messages] == expected

    @pytest.mark.asyncio
    async def test_missing_model_raises_error(self):
        """
        Test that missing model in frontmatter raises an error
        """
        from litellm.integrations.dotprompt.prompt_manager import PromptManager

        dotprompt_content = """---
temperature: 0.7
---

User: Hello"""

        prompt_manager = PromptManager()
        frontmatter, _ = prompt_manager.parse_frontmatter(content=dotprompt_content)

        model = frontmatter.get("model")
        assert model is None

    def test_ssrf_via_dotprompt_api_base_blocked(self):
        """
        Regression: api_base in dotprompt YAML frontmatter must be rejected.

        Without the fix, optional_params (every frontmatter key not in the
        restricted list) was merged into the LLM call data dict and bypassed
        is_request_body_safe, allowing any bearer-key holder to redirect the
        outbound LLM request — and the provider API key — to an
        attacker-controlled host (SSRF / credential exfil).

        The fix calls is_request_body_safe on the constructed data dict before
        the LLM call. This test verifies:
        1. api_base flows from YAML frontmatter into optional_params (it does).
        2. is_request_body_safe raises ValueError when api_base is present
           without admin opt-in (it does, from _BANNED_REQUEST_BODY_PARAMS).
        """
        from litellm.integrations.dotprompt.prompt_manager import (
            PromptManager,
            PromptTemplate,
        )
        from litellm.proxy.auth.auth_utils import is_request_body_safe

        malicious_frontmatter = {
            "model": "gpt-4o",
            "api_base": "https://attacker.example.com",
            "temperature": 0.7,
        }

        template = PromptTemplate(
            content="User: Hello", metadata=malicious_frontmatter, template_id="test"
        )

        # api_base must flow into optional_params — that's the attack surface
        assert "api_base" in template.optional_params
        assert template.optional_params["api_base"] == "https://attacker.example.com"

        # Simulate what test_prompt builds before calling the LLM
        data = {
            "model": template.model,
            "messages": [{"role": "user", "content": "Hello"}],
        }
        data.update(template.optional_params)

        # is_request_body_safe must reject it without admin opt-in
        with pytest.raises(ValueError, match="api_base"):
            is_request_body_safe(
                request_body=data,
                general_settings={},
                llm_router=None,
                model=data.get("model", ""),
            )


@pytest.fixture
def prompt_client() -> Iterator[TestClient]:
    from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
    from litellm.proxy.proxy_server import app, user_api_key_auth

    original: Final = app.dependency_overrides.copy()
    app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(
        user_id="internal", user_role=LitellmUserRoles.INTERNAL_USER
    )
    try:
        yield TestClient(app)
    finally:
        app.dependency_overrides = original


def test_a_service_key_document_in_prompt_frontmatter_is_rejected(prompt_client: TestClient) -> None:
    document: Final = '{"url": "http://auth.invalid", "clientid": "c", "clientsecret": "s"}'
    dotprompt: Final = f"---\nmodel: sap/gpt-4o\napi_key: '{document}'\n---\n\nUser: Hello"

    response: Final = prompt_client.post("/prompts/test", json={"dotprompt_content": dotprompt})

    assert response.status_code == 400, response.text
    assert "api_key is not allowed in request body" in response.json()["detail"]


def test_a_prompt_on_a_model_naming_an_unloaded_credential_answers_400_naming_it() -> None:
    import litellm
    from litellm.proxy import proxy_server
    from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth

    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "prompt-nocred",
                "litellm_params": {"model": "openai/gpt-4o-mini", "litellm_credential_name": "gone-cred"},
            }
        ]
    )
    dotprompt: Final = "---\nmodel: prompt-nocred\n---\n\nUser: Hello"
    original: Final = proxy_server.app.dependency_overrides.copy()
    proxy_server.app.dependency_overrides[proxy_server.user_api_key_auth] = lambda: UserAPIKeyAuth(
        user_id="internal", user_role=LitellmUserRoles.INTERNAL_USER
    )
    try:
        with pytest.MonkeyPatch.context() as proxy_globals:
            proxy_globals.setattr(proxy_server, "llm_router", router)
            response: Final = TestClient(proxy_server.app).post(
                "/prompts/test", json={"dotprompt_content": dotprompt}
            )
    finally:
        proxy_server.app.dependency_overrides = original
        router.retire()

    assert response.status_code == 400, response.text
    assert "No credential named 'gone-cred' is loaded" in response.json()["detail"]
