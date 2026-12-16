from __future__ import annotations

import sys
from typing import Final

from cli_harness.compat_matrix import CompatMatrix, MatrixCli

from antigravity.setups import SETUPS


class Matrix(CompatMatrix):
    antigravity_version: str


CLI: Final = MatrixCli(
    cli="antigravity", model=Matrix, declared_setups=tuple(setup.id for setup in SETUPS if isinstance(setup.id, str))
)

if __name__ == "__main__":
    raise SystemExit(CLI.main(tuple(sys.argv[1:])))
