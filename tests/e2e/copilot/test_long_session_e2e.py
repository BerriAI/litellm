from __future__ import annotations

from typing import Final

import pytest
from copilot.harness import CopilotHarness
from copilot.run import CopilotRun
from copilot.setups import SETUPS
from e2e_config import unique_marker

pytestmark = pytest.mark.e2e

FILES_IN_CHAIN: Final = 5


@pytest.mark.parametrize("deployment", SETUPS)
class TestCopilotLongSession:
    def test_remembers_every_command_output_in_a_chain_of_files(self, copilot: CopilotHarness) -> None:
        values: Final = tuple(unique_marker() for _ in range(FILES_IN_CHAIN))
        names: Final = ("start.txt", *(f"{unique_marker()}.txt" for _ in range(FILES_IN_CHAIN - 1)))
        workspace: Final = copilot.new_workspace(
            files={
                name: f"value {value}\n" + (f"next {names[index + 1]}\n" if index + 1 < len(names) else "last file\n")
                for index, (name, value) in enumerate(zip(names, values, strict=True))
            }
        )
        run: Final = copilot.exec(
            "Run `cat start.txt`. Each file prints a value and then the name of the next file, until one says last"
            " file. Run `cat` on each next file, one command per step. Reply with every value in the order you read"
            " them.",
            cwd=workspace,
        )
        assert run.exit_code == 0, run
        assert _values_read_per_command(run, values) == tuple((value,) for value in values), run
        assert all(value in run.answer for value in values), run


def _values_read_per_command(run: CopilotRun, values: tuple[str, ...]) -> tuple[tuple[str, ...], ...]:
    read: Final = tuple(tuple(value for value in values if value in command.output) for command in run.commands)
    return tuple(found for found in read if found)
