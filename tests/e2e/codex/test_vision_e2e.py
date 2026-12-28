from __future__ import annotations

import random
from typing import Final

import pytest
from cli_harness.stripes import COLOR_NAME, PALETTE, STRIPES, stripes_png
from codex.harness import CodexHarness
from codex.setups import SETUPS, ModelSetup
from e2e_config import unique_marker

pytestmark = pytest.mark.e2e


@pytest.mark.parametrize("deployment", SETUPS)
class TestCodexVision:
    def test_names_the_colors_of_an_attached_image_without_the_shell(
        self, codex: CodexHarness, setup: ModelSetup
    ) -> None:
        stripes: Final = tuple(random.Random(unique_marker()).sample(PALETTE, STRIPES))
        image: Final = codex.home / "stripes.png"
        _ = image.write_bytes(stripes_png(tuple(rgb for _, rgb in stripes)))
        run: Final = codex.exec_with_flags(
            "The attached image is three vertical stripes of solid color. Without running any command, reply with"
            " the three colors from left to right, lowercase, separated by spaces.",
            model=setup.model,
            cwd=codex.new_workspace(files={}),
            flags=("--image", str(image)),
        )
        assert run.exit_code == 0, run
        assert run.commands == (), run
        assert tuple(match.group(0) for match in COLOR_NAME.finditer(run.answer.lower())) == tuple(
            name for name, _ in stripes
        ), run
