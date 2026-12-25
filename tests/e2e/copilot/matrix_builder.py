from __future__ import annotations

import sys
from typing import Final

from cli_harness.compat_matrix import CompatMatrix, MatrixCli

from copilot.setups import SETUPS


class Matrix(CompatMatrix):
    copilot_version: str


CLI: Final = MatrixCli(
    cli="copilot", model=Matrix, declared_setups=tuple(setup.id for setup in SETUPS if isinstance(setup.id, str))
)

if __name__ == "__main__":
    raise SystemExit(CLI.main(tuple(sys.argv[1:])))
