from typing import Final

import httpx
import pytest

from litellm.integrations.generic_prompt_management import generic_prompt_manager
from litellm.integrations.generic_prompt_management.generic_prompt_manager import GenericPromptManager
from litellm.llms.custom_httpx.http_handler import HTTPHandler
from litellm.types.utils import StandardCallbackDynamicParams


@pytest.mark.parametrize(
    "template",
    [
        "Hello {name}, help me with {task}",
        "Hello {{name}}, help me with {{task}}",
        "Hello {{name}}, help me with {task}",
    ],
)
def test_prompt_variables_replace_single_and_double_brace_placeholders(
    monkeypatch: pytest.MonkeyPatch, template: str
) -> None:
    def prompt_api(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "prompt_id": request.url.params["prompt_id"],
                "prompt_template": [{"role": "system", "content": template}],
            },
        )

    monkeypatch.setattr(
        generic_prompt_manager,
        "get_httpx_client",
        lambda: HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(prompt_api))),
    )

    _, messages, _ = GenericPromptManager(api_base="https://prompts.example.com").get_chat_completion_prompt(
        model="gpt-4o",
        messages=[{"role": "user", "content": "Hi"}],
        non_default_params={},
        prompt_id="greeting",
        prompt_variables={"name": "Bob", "task": "billing"},
        dynamic_callback_params=StandardCallbackDynamicParams(),
    )

    expected: Final = [
        {"role": "system", "content": "Hello Bob, help me with billing"},
        {"role": "user", "content": "Hi"},
    ]
    assert messages == expected
