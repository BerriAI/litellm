from __future__ import annotations

from typing import Final

import pytest
from copilot.harness import CopilotHarness
from copilot.setups import SETUPS
from e2e_config import unique_marker

pytestmark = pytest.mark.e2e

FILES_IN_CHAIN: Final = 5


@pytest.mark.parametrize("deployment", SETUPS)
class TestCopilotLongSession:
    def test_remembers_every_command_output_in_a_chain_of_files(self, copilot: CopilotHarness) -> None:
        codes: Final = tuple(unique_marker() for _ in range(FILES_IN_CHAIN))
        names: Final = ("start.txt", *(f"{unique_marker()}.txt" for _ in range(FILES_IN_CHAIN - 1)))
        workspace: Final = copilot.new_workspace(
            files={
                name: f"code {code}\n" + (f"next {names[index + 1]}\n" if index + 1 < len(names) else "last file\n")
                for index, (name, code) in enumerate(zip(names, codes, strict=True))
            }
        )
        run: Final = copilot.exec(
            "Run `cat start.txt`. Each file prints a code and then the name of the next file, until one says last"
            " file. Run `cat` on each next file, one command per step. Reply with every code in the order you read"
            " them.",
            cwd=workspace,
        )
        assert run.exit_code == 0, run
        assert len(run.commands) >= FILES_IN_CHAIN, run
        assert all(code in run.answer for code in codes), run
