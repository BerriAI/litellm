from __future__ import annotations

import random
from typing import Final

import pytest
from cli_harness.stripes import COLOR_NAME, PALETTE, STRIPES, stripes_png
from copilot.harness import CopilotHarness
from copilot.setups import SETUPS
from e2e_config import unique_marker

pytestmark = pytest.mark.e2e


@pytest.mark.parametrize("deployment", SETUPS)
class TestCopilotVision:
    def test_names_the_colors_of_an_attached_image_without_a_tool(self, copilot: CopilotHarness) -> None:
        stripes: Final = tuple(random.Random(unique_marker()).sample(PALETTE, STRIPES))
        image: Final = copilot.home / "stripes.png"
        _ = image.write_bytes(stripes_png(tuple(rgb for _, rgb in stripes)))
        run: Final = copilot.exec(
            "The attached image is three vertical stripes of solid color. Without running any command or tool, reply"
            " with the three colors from left to right, lowercase, separated by spaces.",
            cwd=copilot.new_workspace(files={}),
            flags=(f"--attachment={image}",),
        )
        assert run.exit_code == 0, run
        assert run.tool_calls == (), run
        assert tuple(match.group(0) for match in COLOR_NAME.finditer(run.answer.lower())) == tuple(
            name for name, _ in stripes
        ), run
