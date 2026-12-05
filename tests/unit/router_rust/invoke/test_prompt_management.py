from datetime import datetime
from pathlib import Path
from typing import Final

import pytest

import litellm
from litellm.litellm_core_utils.litellm_logging import Logging


@pytest.mark.asyncio
async def test_a_400_from_a_prompt_managed_deployment_names_the_callers_message_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ = (tmp_path / "one-word.prompt").write_text(
        "---\nmodel: anthropic/claude-sonnet-5-5\n---\nSystem: Answer in one word."
    )
    monkeypatch.setattr(litellm, "global_prompt_directory", str(tmp_path))
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "one-word-claude",
                "litellm_params": {
                    "model": "dotprompt/anthropic/claude-sonnet-5-5",
                    "prompt_id": "one-word",
                    "api_key": "<API_KEY>",
                },
            }
        ],
        num_retries=0,
    )
    messages: Final = [{"role": "user", "content": "Hi"}, {"role": ["user"], "content": "Go on"}]

    with pytest.raises(litellm.BadRequestError) as raised:
        await router.acompletion(
            model="one-word-claude",
            messages=messages,
            litellm_logging_obj=Logging(
                model="one-word-claude",
                messages=list(messages),
                stream=False,
                call_type="acompletion",
                start_time=datetime(2026, 1, 1),
                litellm_call_id="call-id",
                function_id="function-id",
            ),
        )

    assert "Invalid type for 'messages[1].role': expected a string, got list" in str(raised.value)
