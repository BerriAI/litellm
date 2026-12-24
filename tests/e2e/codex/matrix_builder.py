from __future__ import annotations

import sys
from datetime import datetime
from typing import Final

from cli_harness.compat_matrix import (
    REGRESSION_EXIT_CODE as REGRESSION_EXIT_CODE,
    CompatMatrix,
    MatrixCli,
    MatrixRow as MatrixRow,
    aggregate as aggregate,
    find_regressions as find_regressions,
)
from cli_harness.compat_matrix import setup_columns as _setup_columns
from cli_harness.compat_results import CellResult

from codex.setups import SETUPS


class Matrix(CompatMatrix):
    codex_version: str


CLI: Final = MatrixCli(
    cli="codex", model=Matrix, declared_setups=tuple(setup.id for setup in SETUPS if isinstance(setup.id, str))
)


def setup_columns(results: tuple[CellResult, ...]) -> tuple[str, ...]:
    return _setup_columns(CLI.declared_setups, results)


def build_matrix(
    results: tuple[CellResult, ...],
    *,
    columns: tuple[str, ...],
    litellm_version: str,
    codex_version: str,
    generated_at: datetime,
) -> Matrix:
    return CLI.build_matrix(
        results, columns=columns, litellm_version=litellm_version, cli_version=codex_version, generated_at=generated_at
    )


def main(argv: tuple[str, ...]) -> int:
    return CLI.main(argv)


if __name__ == "__main__":
    raise SystemExit(main(tuple(sys.argv[1:])))
