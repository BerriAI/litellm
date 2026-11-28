"""The continued conversation the Responses-bridge prompt-cache baselines hold with
Bedrock Mantle, shared by the chat and Messages cost suites that mirror them."""

from __future__ import annotations

from typing import Final

from models import ChatTool, ChatToolFunction

BRIDGE: Final = "llm_translation/test_responses_bridge_prompt_cache_turns_e2e.py::TestBridgedConversationPromptCache"
STORES: Final[tuple[tuple[bool | None, str], ...]] = (
    (None, "store_unset"),
    (True, "store_true"),
    (False, "store_false"),
)
RULES: Final = 160
NOTES_BEFORE_THE_FIRST_QUESTION: Final = 12
QUESTIONS: Final = (
    " ".join(f"Note {index} is that the weather can wait." for index in range(NOTES_BEFORE_THE_FIRST_QUESTION))
    + " In one short sentence, what does rule 3 ask for?",
    "In one short sentence, does rule 7 ask for the same thing?",
    "In one short sentence, how many rules are there?",
)
TOOL_NAME: Final = "get_weather"
TOOL_DESCRIPTION: Final = "Get the current weather for a city."
TOOL_PARAMETERS: Final[dict[str, object]] = {
    "type": "object",
    "properties": {"city": {"type": "string"}},
    "required": ["city"],
}
CHAT_TOOL: Final = ChatTool(
    function=ChatToolFunction(name=TOOL_NAME, description=TOOL_DESCRIPTION, parameters=TOOL_PARAMETERS)
)


def system_prompt(marker: str) -> str:
    rules: Final = " ".join(
        f"Rule {index} is to answer in one short sentence without calling a tool." for index in range(RULES)
    )
    return f"Session {marker}. {rules}"
