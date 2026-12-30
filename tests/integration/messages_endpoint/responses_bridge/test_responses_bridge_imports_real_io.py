from typing import Final

from tests.test_litellm_rust.support.child_interpreter import run_child_interpreter


def test_a_fresh_interpreter_imports_the_native_messages_handler_and_the_responses_bridge():
    result: Final = run_child_interpreter(
        "import litellm.llms.anthropic.messages.native.handler\n"
        "import litellm.llms.anthropic.messages.responses_adapters.transformation\n",
        timeout=120,
    )

    assert result.returncode == 0, result.stderr
