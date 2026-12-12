"""Reads of the spend ledger for tests that write charges and then roll them up."""

from typing import Final

import psycopg

from tests.integration._support.client import eventually

LEDGER_STATES: Final = """SELECT ledger.request_id,
    CASE WHEN EXISTS (SELECT 1 FROM "LiteLLM_SpendLedgerDeadLetter" dead WHERE dead.seq = ledger.seq) THEN 'parked'
         WHEN (ledger.txid, ledger.seq) <= (SELECT COALESCE(MAX(mark.txid), 0), COALESCE(MAX(mark.seq), 0)
                                            FROM "LiteLLM_SpendLedgerWatermark" mark) THEN 'applied'
         ELSE 'pending' END
FROM "LiteLLM_SpendLedger" ledger ORDER BY ledger.request_id"""
_HELD_BACK: Final = """SELECT COUNT(*) FROM "LiteLLM_SpendLedger"
WHERE txid >= txid_snapshot_xmin(txid_current_snapshot())"""


def ledger_states(url: str) -> list[tuple[str, str]]:
    """Each ledger row's request id with ``pending``, ``applied`` or ``parked``, the way the watermark sees it."""
    with psycopg.connect(url) as connection:
        return [(str(request_id), str(state)) for request_id, state in connection.execute(LEDGER_STATES).fetchall()]


def await_ledger_window(url: str) -> None:
    """Returns once every committed ledger row is inside the next window. A transaction open anywhere on the
    Postgres server, such as another test worker's, holds rows written after it began out of the window."""
    with psycopg.connect(url, autocommit=True) as connection:
        _ = eventually(lambda: connection.execute(_HELD_BACK).fetchall(), lambda held: held == [(0,)], seconds=30)
