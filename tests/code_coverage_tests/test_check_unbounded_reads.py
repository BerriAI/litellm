"""Tests for tests/code_coverage_tests/check_unbounded_reads.py.

Each case writes source files and a small Prisma schema into tmp_path and asserts on what the
checker reports, so a broken resolver, bound rule, marker, or baseline shows up as a wrong finding.
"""

import importlib.util
import sys
import textwrap
from pathlib import Path

import pytest

_HERE = Path(__file__).resolve().parent
_SPEC = importlib.util.spec_from_file_location("check_unbounded_reads", _HERE / "check_unbounded_reads.py")
assert _SPEC is not None and _SPEC.loader is not None
checker = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = checker
_SPEC.loader.exec_module(checker)

_SIBLING_SPEC = importlib.util.spec_from_file_location(
    "check_unbounded_in_lists", _HERE / "check_unbounded_in_lists.py"
)
assert _SIBLING_SPEC is not None and _SIBLING_SPEC.loader is not None
sibling = importlib.util.module_from_spec(_SIBLING_SPEC)
sys.modules[_SIBLING_SPEC.name] = sibling
_SIBLING_SPEC.loader.exec_module(sibling)

SCHEMA = """
model LiteLLM_EndUserTable {
  user_id   String  @id
  alias     String?
  budget_id String?
}

model LiteLLM_SpendLogs {
  request_id String   @id
  api_key    String   @default("") // hashed key, the leading column of the index below
  startTime  DateTime
  team_id    String? // read by team, but not an @id or @unique
  @@index([api_key, startTime])
}

model LiteLLM_SpendLogDelivery {
  delivery_id String  @id @default(uuid())
  request_id  String
  is_batch    Boolean
  state       String
}

model LiteLLM_UserTable {
  user_id     String   @id
  sso_user_id String?  @unique
  user_email  String?
  teams       String[]
}

model LiteLLM_AuditLog {
  id         String @id @map("audit_id")
  table_name String
  @@map("audit_log_rows")
}

model LiteLLM_DailyTeamSpend {
  id      String  @id
  team_id String?
  date    String
  @@unique([date, team_id], map: "daily_team_key")
}

model LiteLLM_TeamTable {
  team_id    String  @id
  team_alias String?
}

model LiteLLM_ErrorLogs {
  error_id   String
  request_id String
  @@unique([error_id])
}

model LiteLLM_SpendLogToolIndex {
  request_id String @id
  tool_name  String
}

model LiteLLM_DailyModelUsage {
  id    String @id
  model String
}
"""

REPOSITORIES = """
class BaseRepository:
    def __init__(self, prisma_client):
        self._prisma_client = prisma_client

    @property
    def table(self):
        ...

    async def find_many(self, where=None, skip=None, take=None, order=None):
        return await self.table.find_many(take=take, skip=skip, where=where, order=order)


class PrismaTableRepository:
    table_name: str

    def __init__(self, prisma_client, *, use_writer=False):
        self._prisma_client = prisma_client

    @property
    def table(self):
        return getattr(self._prisma_client.db, self.table_name)


class EndUserRepository(PrismaTableRepository):
    table_name = "litellm_endusertable"


class WriterEndUserRepository(EndUserRepository):
    pass


class TeamRepository(PrismaTableRepository):
    table_name = "litellm_teamtable"


class _UserTable(PrismaTableRepository):
    table_name = "litellm_usertable"


class UserRepository(BaseRepository):
    @property
    def table(self):
        return _UserTable(self._prisma_client).table


class SpendLogsRepository(PrismaTableRepository):
    table_name = "litellm_spendlogs"

    async def find_many(self, request_ids):
        return await self.table.find_many()
"""


def _write(root: Path, files: dict[str, str]) -> tuple[Path, ...]:
    root.mkdir(parents=True, exist_ok=True)
    written = tuple(root / name for name in files)
    for path, source in zip(written, files.values()):
        path.write_text(textwrap.dedent(source), encoding="utf-8")
    return written


def _scan(tmp_path: Path, files: dict[str, str], lowered: frozenset = frozenset()) -> tuple:
    paths = _write(tmp_path / "src", files)
    return checker.scan(paths, checker.parse_schema(SCHEMA, lowered))


def _reported(tmp_path: Path, source: str, *, with_repositories: bool = False) -> tuple:
    files = {"repositories.py": REPOSITORIES, "module.py": source} if with_repositories else {"module.py": source}
    return tuple(
        (finding.kind, finding.table, finding.line)
        for finding in _scan(tmp_path, files)
        if finding.path.name == "module.py"
    )


def _tables(tmp_path: Path, source: str, *, with_repositories: bool = False) -> tuple:
    return tuple(table for _, table, _ in _reported(tmp_path, source, with_repositories=with_repositories))


def _read(body: str) -> str:
    return (
        f"async def read(prisma_client, page_size, page, uid, uids, x, where_clause):\n{textwrap.indent(body, '    ')}"
    )


class TestLit10218EndUserList:
    def test_the_unpaged_client_read_is_reported(self, tmp_path):
        source = _read(
            "return await prisma_client.db.litellm_endusertable.find_many(\n"
            '    include={"litellm_budget_table": True, "object_permission": True}\n'
            ")\n"
        )
        assert _reported(tmp_path, source) == (("prisma", "LiteLLM_EndUserTable", 2),)

    def test_the_unpaged_repository_read_defined_in_another_file_is_reported(self, tmp_path):
        source = "from repositories import EndUserRepository\n\n" + _read(
            "return await EndUserRepository(prisma_client).table.find_many(\n"
            '    include={"litellm_budget_table": True, "object_permission": True}\n'
            ")\n"
        )
        assert _reported(tmp_path, source, with_repositories=True) == (("prisma", "LiteLLM_EndUserTable", 4),)

    def test_the_paged_fix_is_not_reported(self, tmp_path):
        source = _read(
            "return await EndUserRepository(prisma_client).table.find_many(\n"
            '    include={"litellm_budget_table": True},\n'
            "    take=page_size,\n"
            "    skip=(page - 1) * page_size,\n"
            ")\n"
        )
        assert _reported(tmp_path, source, with_repositories=True) == ()

    def test_take_none_is_no_bound(self, tmp_path):
        source = _read("return await prisma_client.db.litellm_endusertable.find_many(take=None)\n")
        assert _tables(tmp_path, source) == ("LiteLLM_EndUserTable",)

    @pytest.mark.parametrize(
        "signature, take",
        [
            ("limit: int | None = None", "limit"),
            ("limit: Optional[int] = 50", "limit"),
            ('limit: "int | None"', "limit"),
            ("limit=None", "limit"),
            ("limit: int = Query(None)", "limit"),
            ("limit: int = 50", "limit if limit > 0 else None"),
            ("limit: int = 50", "(cap := None)"),
            ("cap: int | None = None", "cap and 50"),
        ],
    )
    def test_a_take_that_can_be_none_is_no_bound(self, tmp_path, signature, take):
        source = (
            f"async def read(prisma_client, x, {signature}):\n"
            f"    return await prisma_client.db.litellm_endusertable.find_many(take={take})\n"
        )
        assert _tables(tmp_path, source) == ("LiteLLM_EndUserTable",)

    @pytest.mark.parametrize(
        "signature, take",
        [
            ("limit: int = 50", "limit"),
            ("limit: int = Query(50)", "limit"),
            ("limit", "limit"),
            ("limit: int | None = None", "limit or 50"),
        ],
    )
    def test_a_take_that_is_never_none_bounds(self, tmp_path, signature, take):
        source = (
            f"async def read(prisma_client, x, {signature}):\n"
            f"    return await prisma_client.db.litellm_endusertable.find_many(take={take})\n"
        )
        assert _tables(tmp_path, source) == ()

    _LIMITS = (
        "from typing import Optional\n\n\n"
        "def optional_limit(x) -> int | None:\n    return x\n\n\n"
        "def legacy_limit(x) -> Optional[int]:\n    return x\n\n\n"
        "async def awaited_limit(x) -> 'int | None':\n    return x\n\n\n"
        "def fixed_limit(x) -> int:\n    return 50\n\n\n"
        "def unannotated_limit(x):\n    return 50\n\n\n"
        "class Pager:\n"
        "    def limit(self) -> int | None:\n        return None\n\n"
        "    def cap(self) -> int:\n        return 5\n\n"
        "    def get(self, key) -> int:\n        return 5\n\n\n"
    )

    def _limited_read(self, take: str) -> str:
        return self._LIMITS + (
            "async def read(prisma_client, x, params: dict, fallback: int | None = None):\n"
            f"    return await prisma_client.db.litellm_endusertable.find_many(take={take})\n"
        )

    @pytest.mark.parametrize(
        "take",
        [
            'params.get("limit")',
            'params.get("limit", None)',
            'params.get("limit", default=None)',
            'params.get("limit", fallback)',
            '(cap := params.get("limit"))',
            "optional_limit(x)",
            "legacy_limit(x)",
            "await awaited_limit(x)",
            "Pager().limit()",
        ],
    )
    def test_a_take_from_a_lookup_or_call_that_can_return_none_is_no_bound(self, tmp_path, take):
        assert _tables(tmp_path, self._limited_read(take)) == ("LiteLLM_EndUserTable",)

    @pytest.mark.parametrize(
        "take",
        [
            'params.get("limit", 50)',
            'int(params.get("limit"))',
            "fixed_limit(x)",
            "unannotated_limit(x)",
            "unknown_limit(x)",
            "Pager().cap()",
            'Pager().get("limit")',
        ],
    )
    def test_a_take_from_a_lookup_with_a_default_or_a_call_that_never_returns_none_bounds(self, tmp_path, take):
        assert _tables(tmp_path, self._limited_read(take)) == ()

    def test_a_local_assigned_from_a_lookup_with_no_default_is_no_bound(self, tmp_path):
        source = (
            "async def read(prisma_client, params: dict):\n"
            '    cap = params.get("limit")\n'
            "    return await prisma_client.db.litellm_endusertable.find_many(take=cap)\n"
        )
        assert _tables(tmp_path, source) == ("LiteLLM_EndUserTable",)

    def test_a_local_reassigned_to_none_is_no_bound(self, tmp_path):
        source = (
            "async def read(prisma_client, page_size: int):\n"
            "    cap = page_size if page_size else None\n"
            "    return await prisma_client.db.litellm_endusertable.find_many(take=cap)\n"
        )
        assert _tables(tmp_path, source) == ("LiteLLM_EndUserTable",)


class TestOtherReads:
    @pytest.mark.parametrize(
        "call",
        [
            "count()",
            'count(where={"is_batch": True})',
            "count(take=limit)",
            'group_by(by=["state"])',
            'group_by(by=["state"], take=10)',
        ],
    )
    def test_an_unbounded_count_or_group_by_is_reported(self, tmp_path, call):
        source = (
            "async def read(prisma_client, limit=None):\n"
            f"    return await prisma_client.db.litellm_spendlogdelivery.{call}\n"
        )
        assert _tables(tmp_path, source) == ("LiteLLM_SpendLogDelivery",)

    @pytest.mark.parametrize(
        "call", ["count(take=1)", 'count(where={"delivery_id": x})', 'group_by(by=["state"], where={"delivery_id": x})']
    )
    def test_a_bounded_count_or_group_by_passes(self, tmp_path, call):
        source = (
            f"async def read(prisma_client, x):\n    return await prisma_client.db.litellm_spendlogdelivery.{call}\n"
        )
        assert _tables(tmp_path, source) == ()

    def test_find_first_reads_one_row(self, tmp_path):
        source = "async def read(prisma_client):\n    return await prisma_client.db.litellm_spendlogs.find_first()\n"
        assert _tables(tmp_path, source) == ()

    def test_a_count_on_a_repository_that_defines_count_is_left_to_the_repository(self, tmp_path):
        source = (
            "class Counter:\n"
            "    async def count(self):\n"
            "        return 0\n\n\n"
            "async def read():\n"
            "    return await Counter().count()\n"
        )
        assert _tables(tmp_path, source) == ()

    @pytest.mark.parametrize("table", ["litellm_spendlogtoolindex", "litellm_dailymodelusage"])
    def test_index_and_daily_tables_off_the_old_list_grow(self, tmp_path, table):
        source = f"async def read(prisma_client):\n    return await prisma_client.db.{table}.find_many()\n"
        assert len(_tables(tmp_path, source)) == 1


class TestTablePassedToAHelper:
    _HELPER = "async def _fetch(table, where):\n    return await table.find_many(where=where)\n\n\n"

    def test_a_growing_table_passed_with_an_unbounded_filter_is_reported_at_the_read(self, tmp_path):
        source = self._HELPER + (
            "async def caller(prisma_client, ids):\n"
            '    return await _fetch(prisma_client.db.litellm_usertable, {"teams": {"has": ids}})\n'
        )
        assert _reported(tmp_path, source) == (("prisma", "LiteLLM_UserTable", 2),)

    def test_a_keyed_filter_passed_by_keyword_bounds_the_read(self, tmp_path):
        source = self._HELPER + (
            "async def caller(prisma_client, uid):\n"
            '    return await _fetch(where={"user_id": uid}, table=prisma_client.db.litellm_usertable)\n'
        )
        assert _reported(tmp_path, source) == ()

    def test_a_table_that_does_not_grow_is_ignored(self, tmp_path):
        source = self._HELPER + (
            "async def caller(prisma_client):\n    return await _fetch(prisma_client.db.litellm_teamtable, {})\n"
        )
        assert _reported(tmp_path, source) == ()

    def test_each_growing_table_passed_is_its_own_finding(self, tmp_path):
        source = self._HELPER + (
            "async def caller(prisma_client):\n"
            "    await _fetch(prisma_client.db.litellm_usertable, {})\n"
            "    return await _fetch(prisma_client.db.litellm_spendlogs, {})\n"
        )
        assert sorted(_tables(tmp_path, source)) == ["LiteLLM_SpendLogs", "LiteLLM_UserTable"]

    def test_a_method_call_skips_the_bound_self_argument(self, tmp_path):
        source = (
            "class Job:\n"
            "    async def _fetch(self, table, take):\n"
            "        return await table.find_many(take=take)\n\n"
            "    async def run(self, prisma_client):\n"
            "        await self._fetch(prisma_client.db.litellm_usertable, 50)\n"
            "        return await self._fetch(prisma_client.db.litellm_spendlogs, None)\n"
        )
        assert _tables(tmp_path, source) == ("LiteLLM_SpendLogs",)

    _SHARED = "async def read_rows_of(table, where):\n    return await table.find_many(where=where)\n"

    def _across_modules(self, tmp_path: Path, caller: str) -> tuple:
        files = {"helpers.py": self._SHARED, "module.py": caller}
        return tuple((f.path.name, f.table, f.line) for f in _scan(tmp_path, files))

    @pytest.mark.parametrize(
        "imported, name",
        [
            ("from helpers import read_rows_of", "read_rows_of"),
            ("from helpers import (\n    read_rows_of as rows,\n)", "rows"),
        ],
    )
    def test_a_table_passed_to_a_helper_imported_from_another_module_is_reported_at_the_read(
        self, tmp_path, imported, name
    ):
        caller = (
            f"{imported}\n\n\nasync def caller(prisma_client, k):\n"
            f'    return await {name}(prisma_client.db.litellm_spendlogs, {{"api_key": k}})\n'
        )
        assert self._across_modules(tmp_path, caller) == (("helpers.py", "LiteLLM_SpendLogs", 2),)

    def test_a_keyed_filter_passed_from_another_module_bounds_the_read(self, tmp_path):
        caller = (
            "from helpers import read_rows_of\n\n\nasync def caller(prisma_client, k):\n"
            '    return await read_rows_of(prisma_client.db.litellm_spendlogs, {"request_id": k})\n'
        )
        assert self._across_modules(tmp_path, caller) == ()

    def test_a_same_named_function_the_caller_defines_itself_is_not_the_helper(self, tmp_path):
        caller = (
            "def read_rows_of(table, where):\n    return None\n\n\nasync def caller(prisma_client):\n"
            "    return await read_rows_of(prisma_client.db.litellm_spendlogs, {})\n"
        )
        assert self._across_modules(tmp_path, caller) == ()

    _CHUNKED = (
        "def _chunk_filter(field, chunk, where):\n"
        '    membership = {field: {"in": list(chunk)}}\n'
        "    if where is None:\n"
        "        return membership\n"
        '    return {"AND": (dict(where), membership)}\n\n\n'
        "async def _each_chunk(field, values, where, run):\n"
        "    starts = range(0, len(values), 100)\n"
        "    return [await run(_chunk_filter(field, values[at : at + 100], where)) for at in starts]\n\n\n"
        "async def find_many_in(table, field, values, *, where=None):\n"
        "    return await _each_chunk(field, values, where, lambda chunk: table.find_many(where=chunk))\n"
    )

    @pytest.mark.parametrize(
        "arguments, reported",
        [
            ('prisma_client.db.litellm_endusertable, "user_id", ids', ()),
            ('prisma_client.db.litellm_endusertable, "user_id", ids, where={"alias": x}', ()),
            ('prisma_client.db.litellm_endusertable, "alias", ids', (("chunked.py", "LiteLLM_EndUserTable", 14),)),
            ("prisma_client.db.litellm_endusertable, field, ids", (("chunked.py", "LiteLLM_EndUserTable", 14),)),
        ],
    )
    def test_a_filter_built_from_a_field_name_and_handed_to_the_read_through_a_callback_is_followed(
        self, tmp_path, arguments, reported
    ):
        files = {
            "chunked.py": self._CHUNKED,
            "module.py": f"from chunked import find_many_in\n\n\nasync def caller(prisma_client, ids, field, x):\n"
            f"    return await find_many_in({arguments})\n",
        }
        assert tuple((f.path.name, f.table, f.line) for f in _scan(tmp_path, files)) == reported

    def test_a_method_of_a_class_imported_from_another_module_is_followed_to_its_call_sites(self, tmp_path):
        files = {
            "jobs.py": (
                "class Job:\n    async def fetch(self, table, take):\n        return await table.find_many(take=take)\n"
            ),
            "module.py": (
                "from jobs import Job\n\n\nasync def caller(prisma_client):\n"
                "    await Job().fetch(prisma_client.db.litellm_usertable, 50)\n"
                "    return await Job().fetch(prisma_client.db.litellm_spendlogs, None)\n"
            ),
        }
        assert tuple((f.path.name, f.table, f.line) for f in _scan(tmp_path, files)) == (
            ("jobs.py", "LiteLLM_SpendLogs", 3),
        )


class TestWhereFilters:
    @pytest.mark.parametrize(
        "where",
        [
            '{"user_id": uid}',
            '{"user_id": {"equals": uid}}',
            '{"user_id": {"in": uids}}',
            '{"sso_user_id": x}',
            '{"AND": [{"teams": {"has": x}}, {"user_id": uid}]}',
        ],
    )
    def test_an_equality_on_a_key_bounds_the_read(self, tmp_path, where):
        assert (
            _tables(tmp_path, _read(f"return await prisma_client.db.litellm_usertable.find_many(where={where})\n"))
            == ()
        )

    @pytest.mark.parametrize(
        "where",
        [
            '{"user_email": x}',
            '{"user_id": None}',
            '{"user_id": {"not": uid}}',
            "{}",
            "where_clause",
            '{"AND": [{"teams": {"has": x}}]}',
            '{"OR": [{"user_id": uid}, {"user_email": x}]}',
        ],
    )
    def test_anything_else_is_reported(self, tmp_path, where):
        source = _read(f"return await prisma_client.db.litellm_usertable.find_many(where={where})\n")
        assert _tables(tmp_path, source) == ("LiteLLM_UserTable",)

    @pytest.mark.parametrize(
        "where",
        ['{"api_key": x}', '{"startTime": x}', '{"startTime": {"gte": x}}', '{"request_id": {"gte": x}}'],
    )
    def test_an_indexed_column_many_rows_share_and_a_range_are_no_bound(self, tmp_path, where):
        source = _read(f"return await prisma_client.db.litellm_spendlogs.find_many(where={where})\n")
        assert _tables(tmp_path, source) == ("LiteLLM_SpendLogs",)

    def test_a_composite_unique_bounds_by_none_of_its_columns_alone(self, tmp_path):
        first = _read('return await prisma_client.db.litellm_dailyteamspend.find_many(where={"date": x})\n')
        second = _read('return await prisma_client.db.litellm_dailyteamspend.find_many(where={"team_id": x})\n')
        assert _tables(tmp_path / "first", first) == ("LiteLLM_DailyTeamSpend",)
        assert _tables(tmp_path / "second", second) == ("LiteLLM_DailyTeamSpend",)

    def test_a_single_column_block_unique_bounds(self, tmp_path):
        unique = _read('return await prisma_client.db.litellm_errorlogs.find_many(where={"error_id": x})\n')
        other = _read('return await prisma_client.db.litellm_errorlogs.find_many(where={"request_id": x})\n')
        assert _tables(tmp_path / "unique", unique) == ()
        assert _tables(tmp_path / "other", other) == ("LiteLLM_ErrorLogs",)

    def test_a_local_filter_bound_once_is_read(self, tmp_path):
        once = _read(
            'where = {"user_id": uid}\nreturn await prisma_client.db.litellm_usertable.find_many(where=where)\n'
        )
        twice = _read(
            'where = {}\nwhere = {"user_id": uid}\nreturn await prisma_client.db.litellm_usertable.find_many(where=where)\n'
        )
        assert _tables(tmp_path / "once", once) == ()
        assert _tables(tmp_path / "twice", twice) == ("LiteLLM_UserTable",)

    def test_a_filter_built_by_a_helper_is_read_with_its_arguments(self, tmp_path):
        helper = 'def _in_filter(field, values):\n    return {field: {"in": sorted(values)}}\n\n\n'
        keyed = helper + _read(
            'return await prisma_client.db.litellm_usertable.find_many(where=_in_filter("user_id", uids))\n'
        )
        loose = helper + _read(
            'return await prisma_client.db.litellm_usertable.find_many(where=_in_filter("user_email", uids))\n'
        )
        partial = (
            'def _in_filter(field, values):\n    if not values:\n        return {}\n    return {field: {"in": values}}\n\n\n'
            + _read('return await prisma_client.db.litellm_usertable.find_many(where=_in_filter("user_id", uids))\n')
        )
        assert _tables(tmp_path / "keyed", keyed) == ()
        assert _tables(tmp_path / "loose", loose) == ("LiteLLM_UserTable",)
        assert _tables(tmp_path / "partial", partial) == ("LiteLLM_UserTable",)

    def test_a_mapped_field_bounds_by_its_prisma_name(self, tmp_path):
        source = _read('return await prisma_client.db.litellm_auditlog.find_many(where={"id": x})\n')
        assert _tables(tmp_path, source) == ()


class TestReceiverResolution:
    def test_a_helper_returning_a_table_is_followed(self, tmp_path):
        source = "def _end_user_table(prisma_client):\n    return prisma_client.db.litellm_endusertable\n\n\n" + _read(
            "return await _end_user_table(prisma_client).find_many()\n"
        )
        assert _tables(tmp_path, source) == ("LiteLLM_EndUserTable",)

    def test_a_helper_defined_in_another_file_is_followed(self, tmp_path):
        files = {
            "helpers.py": "def _end_user_table(c):\n    return c.db.litellm_endusertable\n",
            "module.py": _read("return await _end_user_table(prisma_client).find_many()\n"),
        }
        assert tuple(f.table for f in _scan(tmp_path, files)) == ("LiteLLM_EndUserTable",)

    def test_a_local_alias_is_followed(self, tmp_path):
        source = _read("t = prisma_client.db.litellm_endusertable\nreturn await t.find_many()\n")
        assert _tables(tmp_path, source) == ("LiteLLM_EndUserTable",)

    @pytest.mark.parametrize(
        "receiver",
        [
            'getattr(prisma_client.db, "litellm_endusertable")',
            'cast("Table", prisma_client.db.litellm_endusertable)',
            "(await prisma_client.connect()).litellm_endusertable",
        ],
    )
    def test_other_spellings_of_the_table_resolve(self, tmp_path, receiver):
        assert _tables(tmp_path, _read(f"return await {receiver}.find_many()\n")) == ("LiteLLM_EndUserTable",)

    def test_an_awaited_helper_and_both_branches_of_a_conditional_resolve(self, tmp_path):
        source = "async def _table(c):\n    return c.db.litellm_endusertable\n\n\n" + _read(
            "await (await _table(prisma_client)).find_many()\n"
            "t = prisma_client.db.litellm_endusertable if x else prisma_client.writer_db.litellm_endusertable\n"
            "return await t.find_many()\n"
        )
        assert _tables(tmp_path, source) == ("LiteLLM_EndUserTable", "LiteLLM_EndUserTable")

    def test_a_return_that_resolves_to_nothing_leaves_the_receiver_unresolved(self, tmp_path):
        source = (
            "def _maybe(c):\n    if c is None:\n        return\n    return c.db.litellm_endusertable\n\n\n"
            + _read("return await _maybe(prisma_client).find_many()\n")
        )
        assert _tables(tmp_path, source) == ()

    def test_a_branch_that_can_be_a_growing_table_is_checked_against_it(self, tmp_path):
        source = _read(
            "t = prisma_client.db.litellm_endusertable if x else prisma_client.db.litellm_teamtable\n"
            "return await t.find_many()\n"
        )
        assert _tables(tmp_path, source) == ("LiteLLM_EndUserTable",)

    def test_a_name_bound_in_each_branch_is_checked_against_every_table(self, tmp_path):
        source = _read(
            "if x:\n    table = prisma_client.db.litellm_teamtable\n"
            "else:\n    table = prisma_client.db.litellm_spendlogs\n"
            "return await table.find_many()\n"
        )
        assert _tables(tmp_path, source) == ("LiteLLM_SpendLogs",)

    @pytest.mark.parametrize(
        "body",
        [
            "table = prisma_client.db.litellm_spendlogs\nfor table in x:\n    pass\nreturn await table.find_many()\n",
            "table = prisma_client.db.litellm_spendlogs\ntable = x\nreturn await table.find_many()\n",
            "table = prisma_client.db.litellm_spendlogs\ntable = prisma_client.db.litellm_endusertable\n"
            "return await table.find_many(take=10)\n",
        ],
    )
    def test_a_rebound_name_with_an_untraceable_binding_or_a_bound_read_is_not_reported(self, tmp_path, body):
        assert _tables(tmp_path, _read(body)) == ()

    _LEGACY_END_USERS = "class EndUserRepository:\n    @property\n    def table(self):\n        return None\n"

    @pytest.mark.parametrize(
        "imported, name",
        [
            ("from repositories import EndUserRepository", "EndUserRepository"),
            ("from repositories import EndUserRepository as Customers", "Customers"),
        ],
    )
    def test_an_imported_class_is_taken_from_its_module_when_another_shares_its_name(self, tmp_path, imported, name):
        files = {
            "repositories.py": REPOSITORIES,
            "legacy.py": self._LEGACY_END_USERS,
            "module.py": f"{imported}\n\n\n" + _read(f"return await {name}(prisma_client).table.find_many()\n"),
        }
        assert tuple(f.table for f in _scan(tmp_path, files) if f.path.name == "module.py") == ("LiteLLM_EndUserTable",)

    def test_a_class_name_two_modules_share_is_not_guessed_without_an_import(self, tmp_path):
        files = {
            "repositories.py": REPOSITORIES,
            "legacy.py": self._LEGACY_END_USERS,
            "module.py": _read("return await EndUserRepository(prisma_client).table.find_many()\n"),
        }
        assert tuple(f for f in _scan(tmp_path, files) if f.path.name == "module.py") == ()

    _DAILY_TABLE = (
        "def _daily_table(c, kind):\n"
        '    if kind == "team":\n'
        "        return c.db.litellm_dailyteamspend\n"
        "    return c.db.litellm_spendlogs\n\n\n"
    )

    def test_a_helper_returning_one_of_several_growing_tables_is_checked_against_each(self, tmp_path):
        source = self._DAILY_TABLE + _read(
            "table = _daily_table(prisma_client, x)\nreturn await table.count(where={'date': x})\n"
        )
        assert _reported(tmp_path, source) == (
            ("prisma", "LiteLLM_DailyTeamSpend", 9),
            ("prisma", "LiteLLM_SpendLogs", 9),
        )

    def test_a_read_that_bounds_every_table_a_helper_returns_passes(self, tmp_path):
        source = self._DAILY_TABLE + _read("return await _daily_table(prisma_client, x).find_many(take=50)\n")
        assert _tables(tmp_path, source) == ()

    _WINDOW = (
        "def _window(prisma_client, flag):\n"
        "    if flag:\n"
        "        return 1, None, EndUserRepository(prisma_client)\n"
        "    return 2, None, EndUserRepository(prisma_client)\n\n\n"
    )

    @pytest.mark.parametrize(
        "unpack",
        [
            "start, _, repository = _window(prisma_client, x)",
            "[start, _, repository] = _window(prisma_client, x)",
            "*_, repository = _window(prisma_client, x)",
            "start, *_, repository = await _window(prisma_client, x)",
            "(start, _), repository = (_window(prisma_client, x)[0], None), _window(prisma_client, x)[2]",
        ],
    )
    def test_a_table_unpacked_from_a_returned_tuple_is_followed(self, tmp_path, unpack):
        source = self._WINDOW + _read(f"{unpack}\nreturn await repository.table.find_many()\n")
        assert _tables(tmp_path, source, with_repositories=True) == ("LiteLLM_EndUserTable",)

    def test_a_returned_tuple_subscripted_directly_is_followed(self, tmp_path):
        source = self._WINDOW + _read("return await _window(prisma_client, x)[2].table.find_many()\n")
        assert _tables(tmp_path, source, with_repositories=True) == ("LiteLLM_EndUserTable",)

    @pytest.mark.parametrize(
        "unpack, read",
        [
            ("start, _, repository = _window(prisma_client, x)", "repository.table.find_many(take=10)"),
            ("repository, _, start = _window(prisma_client, x)", "repository.table.find_many()"),
            ("start, repository = _window(prisma_client, x)", "repository.table.find_many()"),
        ],
    )
    def test_a_bounded_read_or_the_wrong_tuple_position_is_not_reported(self, tmp_path, unpack, read):
        source = self._WINDOW + _read(f"{unpack}\nreturn await {read}\n")
        assert _tables(tmp_path, source, with_repositories=True) == ()

    _PROVIDERS = (
        "from typing import Annotated, TypeAlias\n\n"
        "from fastapi import Depends\n\n\n"
        "def end_users(prisma_client=None):\n    return EndUserRepository(prisma_client)\n\n\n"
        "def teams(prisma_client=None):\n    return TeamRepository(prisma_client)\n\n\n"
        "def spend_logs(prisma_client=None):\n    return prisma_client.db.litellm_spendlogs\n\n\n"
        "EndUsers: TypeAlias = Annotated[EndUserRepository, Depends(end_users)]\n\n\n"
    )

    @pytest.mark.parametrize(
        "parameter, receiver, table",
        [
            (
                "repository: Annotated[EndUserRepository, Depends(end_users)]",
                "repository.table",
                "LiteLLM_EndUserTable",
            ),
            ("repository: EndUserRepository = Depends(end_users)", "repository.table", "LiteLLM_EndUserTable"),
            ("repository = Depends(dependency=end_users)", "repository.table", "LiteLLM_EndUserTable"),
            ("repository: EndUsers", "repository.table", "LiteLLM_EndUserTable"),
            ("logs: Annotated[object, Depends(spend_logs)]", "logs", "LiteLLM_SpendLogs"),
        ],
    )
    def test_a_fastapi_dependency_parameter_is_followed_to_its_provider(self, tmp_path, parameter, receiver, table):
        source = self._PROVIDERS + f"async def endpoint({parameter}):\n    return await {receiver}.find_many()\n"
        assert _tables(tmp_path, source, with_repositories=True) == (table,)

    @pytest.mark.parametrize(
        "parameter, read",
        [
            ("repository: Annotated[EndUserRepository, Depends(end_users)]", "repository.table.find_many(take=10)"),
            ("repository: Annotated[TeamRepository, Depends(teams)]", "repository.table.find_many()"),
            ("repository: EndUserRepository", "repository.table.find_many()"),
        ],
    )
    def test_a_bounded_or_untraceable_dependency_read_is_not_reported(self, tmp_path, parameter, read):
        source = self._PROVIDERS + f"async def endpoint({parameter}):\n    return await {read}\n"
        assert _tables(tmp_path, source, with_repositories=True) == ()

    def test_a_rebound_parameter_is_not_the_argument(self, tmp_path):
        source = "def _rebinding(repo):\n    repo = make_repo()\n    return repo.table\n\n\n" + _read(
            "return await _rebinding(EndUserRepository(prisma_client)).find_many()\n"
        )
        assert _tables(tmp_path, source, with_repositories=True) == ()

    def test_a_subclass_inherits_its_repository_table(self, tmp_path):
        source = _read("return await WriterEndUserRepository(prisma_client, use_writer=True).table.find_many()\n")
        assert _tables(tmp_path, source, with_repositories=True) == ("LiteLLM_EndUserTable",)

    def test_positional_arguments_are_not_guessed_at(self, tmp_path):
        assert _tables(tmp_path, _read("return await prisma_client.db.litellm_spendlogs.find_many(x)\n")) == ()

    def test_a_table_that_does_not_grow_is_never_reported(self, tmp_path):
        source = _read(
            "await prisma_client.db.litellm_teamtable.find_many()\n"
            "return await TeamRepository(prisma_client).table.find_many()\n"
        )
        assert _tables(tmp_path, source, with_repositories=True) == ()

    def test_an_unresolved_receiver_is_not_reported(self, tmp_path):
        assert _tables(tmp_path, _read("return await x.find_many()\n")) == ()

    def test_a_forwarding_helper_with_overloads_resolves_the_repository_it_is_given(self, tmp_path):
        source = (
            "from typing import overload\n\n\n"
            "@overload\ndef _typed_table(repo: EndUserRepository) -> object: ...\n"
            "@overload\ndef _typed_table(repo: TeamRepository) -> object: ...\n"
            "def _typed_table(repo):\n    return repo.table\n\n\n"
            + _read(
                "await _typed_table(TeamRepository(prisma_client)).find_many()\n"
                "return await _typed_table(EndUserRepository(prisma_client)).find_many()\n"
            )
        )
        assert _tables(tmp_path, source, with_repositories=True) == ("LiteLLM_EndUserTable",)

    def test_a_table_property_and_an_inherited_pass_through_find_many_resolve(self, tmp_path):
        source = _read(
            "await UserRepository(prisma_client).table.find_many()\n"
            "return await UserRepository(prisma_client).find_many()\n"
        )
        assert _tables(tmp_path, source, with_repositories=True) == ("LiteLLM_UserTable", "LiteLLM_UserTable")

    def test_a_repository_with_its_own_find_many_is_checked_inside_it(self, tmp_path):
        files = {
            "repositories.py": REPOSITORIES,
            "module.py": _read("return await SpendLogsRepository(prisma_client).find_many(request_ids=uids)\n"),
        }
        findings = _scan(tmp_path, files)
        assert tuple((f.path.name, f.table, f.scope) for f in findings) == (
            ("repositories.py", "LiteLLM_SpendLogs", "SpendLogsRepository.find_many"),
        )

    def test_a_table_assigned_to_self_is_followed(self, tmp_path):
        source = (
            "class Reader:\n"
            "    def __init__(self, prisma_client):\n"
            "        self.logs = prisma_client.db.litellm_spendlogs\n\n"
            "    async def everything(self):\n"
            "        return await self.logs.find_many()\n"
        )
        assert _reported(tmp_path, source) == (("prisma", "LiteLLM_SpendLogs", 6),)


class TestRawSql:
    @pytest.mark.parametrize(
        "sql",
        [
            'SELECT COUNT(*) FROM "LiteLLM_SpendLogDelivery" WHERE is_batch',
            'SELECT COUNT(*) FROM "LiteLLM_SpendLogDelivery" WHERE is_batch LIMIT 1',
            'SELECT * FROM "LiteLLM_SpendLogs" WHERE request_id LIKE $1',
            'SELECT * FROM "LiteLLM_SpendLogs" WHERE request_id NOT IN (SELECT 1)',
            'SELECT * FROM "LiteLLM_SpendLogs" sl, other o WHERE o.request_id = $1',
            'UPDATE "LiteLLM_UserTable" SET user_id = $1',
            'SELECT * FROM "LiteLLM_SpendLogs" -- WHERE request_id = $1',
            'SELECT * FROM "LiteLLM_SpendLogs" WHERE team_id IN (SELECT team_id FROM teams LIMIT 5)',
            'SELECT COUNT(*) FROM (SELECT * FROM "LiteLLM_SpendLogs") s LIMIT 1',
            'SELECT COUNT(*) FILTER (WHERE request_id = $1) FROM "LiteLLM_SpendLogs"',
            'SELECT * FROM "LiteLLM_UserTable" u JOIN "LiteLLM_TeamTable" t ON t.team_id = u.user_id',
            'SELECT model, COUNT(*) FROM "LiteLLM_SpendLogs" GROUP BY model LIMIT 10',
            'SELECT DISTINCT team_id FROM "LiteLLM_SpendLogs" LIMIT 10',
            'SELECT * FROM "LiteLLM_SpendLogs" WHERE request_id = $1 OR team_id = $2',
            'SELECT * FROM "LiteLLM_SpendLogs" WHERE (request_id = $1 OR team_id = $2)',
            'SELECT * FROM "LiteLLM_SpendLogs" WHERE (request_id = $1 OR team_id = $2) AND team_id <> $3',
            'SELECT * FROM "LiteLLM_SpendLogs" WHERE team_id = $2 OR (request_id = $1 AND api_key = $3)',
            'SELECT * FROM "LiteLLM_SpendLogs" WHERE request_id BETWEEN $1 AND $2',
            'SELECT * FROM "LiteLLM_SpendLogs" WHERE api_key = $1',
            'SELECT COUNT(*) FROM "LiteLLM_SpendLogs" WHERE api_key = $1',
            'SELECT * FROM "LiteLLM_DailyTeamSpend" WHERE date = $1',
            'SELECT * FROM "LiteLLM_SpendLogToolIndex" t JOIN "LiteLLM_DailyModelUsage" m ON m.model = t.tool_name',
            'SELECT * FROM "LiteLLM_SpendLogs" ORDER BY "startTime" DESC LIMIT ALL',
            'SELECT * FROM "LiteLLM_SpendLogs" LIMIT NULL',
            'SELECT array_agg(request_id) FROM "LiteLLM_SpendLogs" WHERE team_id = $1 LIMIT 1',
            'SELECT json_agg(s) FROM "LiteLLM_SpendLogs" s LIMIT 1',
            'SELECT jsonb_object_agg(request_id, team_id) FROM "LiteLLM_SpendLogs" LIMIT 1',
            "SELECT string_agg(request_id, ',') FROM \"LiteLLM_SpendLogs\" LIMIT 1",
            'SELECT xmlagg(request_id) FROM "LiteLLM_SpendLogs" LIMIT 1',
            'SELECT bool_or(team_id IS NULL) FROM "LiteLLM_SpendLogs" LIMIT 1',
            'SELECT percentile_cont(0.5) WITHIN GROUP (ORDER BY "startTime") FROM "LiteLLM_SpendLogs" LIMIT 1',
        ],
    )
    def test_unbounded_sql_is_reported(self, tmp_path, sql):
        assert _reported(tmp_path, f"QUERY = {sql!r}\n")[0][0] == "raw-sql"

    @pytest.mark.parametrize(
        "sql",
        [
            'SELECT * FROM "LiteLLM_SpendLogs" WHERE request_id = $1',
            'SELECT * FROM "LiteLLM_SpendLogs" ORDER BY "startTime" DESC LIMIT 50',
            'SELECT * FROM "LiteLLM_SpendLogs" sl WHERE sl.request_id = ANY($1::text[])',
            'SELECT * FROM "LiteLLM_SpendLogs" AS sl WHERE sl."request_id" IN ($1, $2)',
            'SELECT * FROM "LiteLLM_SpendLogs" WHERE "LiteLLM_SpendLogs".request_id = $1',
            'SELECT * FROM "LiteLLM_SpendLogs" WHERE team_id IS DISTINCT FROM $1 LIMIT 5',
            'SELECT DISTINCT model FROM (SELECT model FROM "LiteLLM_SpendLogs" ORDER BY "startTime" DESC LIMIT $1) r',
            'SELECT * FROM (SELECT * FROM "LiteLLM_SpendLogs" ORDER BY "startTime" DESC) recent LIMIT 10',
            'SELECT * FROM "LiteLLM_TeamTable" t JOIN "LiteLLM_UserTable" u ON t.team_id = u.user_id WHERE t.team_id = $1',
            'SELECT * FROM caller c JOIN "LiteLLM_UserTable" u USING (user_id)',
            "SELECT * FROM audit_log_rows WHERE audit_id = $1",
            'SELECT * FROM "LiteLLM_SpendLogsArchive"',
            'SELECT * FROM "LiteLLM_SpendLogDelivery" WHERE delivery_id = $1 FOR UPDATE',
            'SELECT * FROM "LiteLLM_SpendLogs" WHERE request_id = $1 OR request_id = $2',
            'SELECT * FROM "LiteLLM_SpendLogs" WHERE ((request_id = $1) OR (request_id = $2 AND team_id = $3))',
            'SELECT * FROM "LiteLLM_SpendLogs" WHERE (api_key = $1 OR team_id = $2) AND request_id = $3',
            'SELECT * FROM "LiteLLM_SpendLogs" WHERE team_id = $2 AND (request_id = $1 OR request_id = $3)',
            'SELECT * FROM "LiteLLM_ErrorLogs" WHERE error_id = $1',
            'SELECT * FROM "LiteLLM_SpendLogs" WHERE team_id = $2 OR request_id = $1 LIMIT 10',
            'SELECT aggregate_id FROM "LiteLLM_SpendLogs" ORDER BY "startTime" LIMIT $1',
        ],
    )
    def test_bounded_sql_is_not_reported(self, tmp_path, sql):
        assert _reported(tmp_path, f"QUERY = {sql!r}\n") == ()

    def test_the_column_name_of_a_mapped_field_is_what_bounds_sql(self, tmp_path):
        assert _tables(tmp_path, 'QUERY = "SELECT * FROM audit_log_rows WHERE id = $1"\n') == ("LiteLLM_AuditLog",)

    def test_each_unbounded_table_in_a_statement_is_its_own_finding(self, tmp_path):
        source = (
            'QUERY = """\nSELECT * FROM "LiteLLM_SpendLogs" s\nJOIN "LiteLLM_UserTable" u ON u.teams = s.team_id\n"""\n'
        )
        assert _reported(tmp_path, source) == (
            ("raw-sql", "LiteLLM_SpendLogs", 1),
            ("raw-sql", "LiteLLM_UserTable", 1),
        )

    def test_an_fstring_slot_never_bounds(self, tmp_path):
        filtered = "def q(clause):\n    return f'SELECT * FROM \"LiteLLM_SpendLogs\" WHERE {clause}'\n"
        limited = "def q(n):\n    return f'SELECT * FROM \"LiteLLM_SpendLogs\" ORDER BY request_id LIMIT {n}'\n"
        assert _tables(tmp_path / "filtered", filtered) == ("LiteLLM_SpendLogs",)
        assert _tables(tmp_path / "limited", limited) == ()

    def test_a_concatenated_statement_is_read_whole(self, tmp_path):
        bounded = 'SET = " SET spend = 0"\nQUERY = \'UPDATE "LiteLLM_UserTable"\' + SET + " WHERE user_id = $1"\n'
        unbounded = 'SET = " SET spend = 0"\nQUERY = \'UPDATE "LiteLLM_UserTable"\' + SET + " WHERE spend > 0"\n'
        assert _tables(tmp_path / "bounded", bounded) == ()
        assert _tables(tmp_path / "unbounded", unbounded) == ("LiteLLM_UserTable",)

    @pytest.mark.parametrize(
        "text",
        [
            "Could not delete rows from LiteLLM_SpendLogs, retrying",
            "Read every row from LiteLLM_UserTable where the alias matched",
            "Failed to update LiteLLM_SpendLogDelivery for the retried batch",
            'SELECT * FROM "litellm_spendlogs"',
        ],
    )
    def test_prose_and_a_quoted_name_in_another_case_are_not_reads(self, tmp_path, text):
        source = f"import logging\n\nlogging.getLogger(__name__).warning({text!r})\n"
        assert _reported(tmp_path, source) == ()

    @pytest.mark.parametrize(
        "sql",
        [
            'SELECT * FROM public."LiteLLM_SpendLogs"',
            'SELECT * FROM "public"."LiteLLM_SpendLogs" WHERE team_id = $1',
            "SELECT * FROM AUDIT_LOG_ROWS",
            "SELECT * FROM audit_log_rows WHERE table_name = $1",
        ],
    )
    def test_a_quoted_name_and_an_unquoted_lowercase_table_are_reads(self, tmp_path, sql):
        assert len(_reported(tmp_path, f"QUERY = {sql!r}\n")) == 1

    def test_a_docstring_is_not_sql(self, tmp_path):
        source = 'def f():\n    """Reads everything FROM LiteLLM_SpendLogs for the report."""\n'
        assert _reported(tmp_path, source) == ()

    def test_a_lower_expression_index_bounds_only_the_lowered_lookup(self, tmp_path):
        lowered = frozenset({("litellm_usertable", "user_email")})
        lookup = 'QUERY = "SELECT 1 FROM \\"LiteLLM_UserTable\\" WHERE lower(user_email) = lower($1)"\n'
        plain = 'QUERY = "SELECT 1 FROM \\"LiteLLM_UserTable\\" WHERE user_email = $1"\n'
        assert _scan(tmp_path / "indexed", {"module.py": lookup}, lowered) == ()
        assert len(_scan(tmp_path / "unindexed", {"module.py": lookup})) == 1
        assert len(_scan(tmp_path / "plain", {"module.py": plain}, lowered)) == 1

    def test_migrations_add_a_lower_index_until_one_drops_it(self):
        created = 'CREATE UNIQUE INDEX IF NOT EXISTS "u_email_lower" ON "LiteLLM_UserTable"(LOWER("user_email"));'
        dropped = 'DROP INDEX IF EXISTS "u_email_lower";'
        plain = 'CREATE INDEX "u_alias" ON "LiteLLM_UserTable"("user_alias");'
        assert checker.lower_indexes((created, plain)) == frozenset({("litellm_usertable", "user_email")})
        assert checker.lower_indexes((created, dropped)) == frozenset()
        assert checker.lower_indexes((dropped, created)) == frozenset({("litellm_usertable", "user_email")})
        assert checker.lower_indexes((f"{created}\n{dropped}",)) == frozenset()
        assert checker.lower_indexes((f"{dropped}\n{created}",)) == frozenset({("litellm_usertable", "user_email")})

    def test_a_lower_index_rows_share_is_no_bound(self):
        shared = 'CREATE INDEX IF NOT EXISTS "u_email_lower" ON "LiteLLM_UserTable"(LOWER("user_email"));'
        assert checker.lower_indexes((shared,)) == frozenset()


class TestTableNameFromAPythonValue:
    _LOGS = "LOGS = '\"LiteLLM_SpendLogs\"'\n"

    @pytest.mark.parametrize(
        "source",
        [
            'SPEND_LOGS_TABLE = "LiteLLM_SpendLogs"\n'
            "QUERY = f'SELECT * FROM \"{SPEND_LOGS_TABLE}\" WHERE team_id = $1'\n",
            _LOGS + 'def q():\n    return f"SELECT * FROM {LOGS}"\n',
            _LOGS + 'QUERY = "SELECT * FROM " + LOGS + " WHERE team_id = $1"\n',
            "class Repo:\n    TABLE = '\"LiteLLM_SpendLogs\"'\n\n"
            '    def q(self):\n        return f"SELECT * FROM {self.TABLE}"\n',
            'class Repo:\n    TABLE: str = \'"LiteLLM_SpendLogs"\'\n\n\nQUERY = f"SELECT * FROM {Repo.TABLE}"\n',
        ],
    )
    def test_a_table_named_by_a_constant_is_read(self, tmp_path, source):
        assert _tables(tmp_path, source) == ("LiteLLM_SpendLogs",)

    def test_a_constant_imported_from_another_module_names_the_table(self, tmp_path):
        files = {
            "names.py": 'SPEND_LOGS_TABLE = "LiteLLM_SpendLogs"\n',
            "module.py": (
                "from names import SPEND_LOGS_TABLE as LOGS\n\n\n"
                "def q():\n    return f'SELECT * FROM \"{LOGS}\" WHERE team_id = $1'\n"
            ),
        }
        assert tuple((f.path.name, f.table) for f in _scan(tmp_path, files)) == (("module.py", "LiteLLM_SpendLogs"),)

    _SOURCES = (
        "from dataclasses import dataclass\n\n\n"
        "@dataclass(frozen=True, slots=True)\nclass _Source:\n    table: str\n    column: str\n\n\n"
        "_SOURCES = {\n"
        '    "team": _Source(\'"LiteLLM_DailyTeamSpend"\', "team_id"),\n'
        '    "user": _Source(column="user_id", table=\'"LiteLLM_UserTable"\'),\n'
        '    "gateway": _Source(\'"LiteLLM_TeamTable"\', "team_id"),\n'
        "}\n"
        "_TUPLES = {\n"
        '    "team": (\'"LiteLLM_DailyTeamSpend"\', "team_id"),\n'
        '    "logs": (\'"LiteLLM_SpendLogs"\', "api_key"),\n'
        "}\n\n\n"
    )

    def test_a_record_picked_by_a_parameter_is_checked_against_every_table_it_can_name(self, tmp_path):
        source = self._SOURCES + (
            "def page(scope):\n    source = _SOURCES[scope]\n"
            '    return f"SELECT SUM(spend) FROM {source.table} LIMIT $1"\n'
        )
        assert sorted(_tables(tmp_path, source)) == ["LiteLLM_DailyTeamSpend", "LiteLLM_UserTable"]

    def test_a_tuple_unpacked_from_a_mapping_names_each_table(self, tmp_path):
        source = self._SOURCES + (
            "def history(scope):\n    table, column = _TUPLES[scope]\n"
            '    return f"SELECT * FROM requested r LEFT JOIN {table} d ON d.{column} = r.id"\n'
        )
        assert sorted(_tables(tmp_path, source)) == ["LiteLLM_DailyTeamSpend", "LiteLLM_SpendLogs"]

    def test_a_constant_key_picks_its_own_entry(self, tmp_path):
        source = self._SOURCES + "QUERY = f\"SELECT * FROM {_SOURCES['user'].table}\"\n"
        assert _tables(tmp_path, source) == ("LiteLLM_UserTable",)

    @pytest.mark.parametrize(
        "source",
        [
            _LOGS + 'QUERY = f"SELECT * FROM {LOGS} WHERE request_id = $1"\n',
            _LOGS + 'QUERY = f"SELECT * FROM {LOGS} ORDER BY request_id LIMIT 10"\n',
            _LOGS + 'QUERY = f"SELECT * FROM {LOGS} l JOIN teams t ON l.request_id = t.id WHERE t.id = $1"\n',
            'TEAMS = \'"LiteLLM_TeamTable"\'\nQUERY = f"SELECT * FROM {TEAMS}"\n',
            'def q(table):\n    return f"SELECT * FROM {table}"\n',
            _LOGS + 'LOGS = choose()\nQUERY = f"SELECT * FROM {LOGS}"\n',
        ],
    )
    def test_a_bounded_read_or_a_value_that_does_not_resolve_is_not_reported(self, tmp_path, source):
        assert _reported(tmp_path, source) == ()


_VIEWS = (
    'TAGS = """CREATE OR REPLACE VIEW "DailyTagSpend" AS\n'
    'SELECT tag, DATE("startTime") AS day, COUNT(*) AS requests FROM "LiteLLM_SpendLogs" GROUP BY tag, day;"""\n'
    'USERS = """CREATE VIEW "UserView" AS SELECT u.*, t.team_alias FROM "LiteLLM_UserTable" u\n'
    'LEFT JOIN "LiteLLM_TeamTable" t ON t.team_id = u.user_id"""\n'
    "NESTED = 'CREATE VIEW nested_tags AS SELECT * FROM \"DailyTagSpend\" WHERE requests > 0'\n"
    'SNAPSHOT = """CREATE MATERIALIZED VIEW "TagSnapshot" AS\n'
    'SELECT tag, COUNT(*) FROM "LiteLLM_SpendLogs" GROUP BY tag"""\n'
    'RECENT = \'CREATE VIEW "RecentLogs" AS SELECT * FROM "LiteLLM_SpendLogs" ORDER BY "startTime" DESC LIMIT 100\'\n'
)


class TestViews:
    def _found(self, tmp_path: Path, sql: str) -> tuple:
        files = {"views.py": _VIEWS, "module.py": f"QUERY = {sql!r}\n"}
        return tuple(f.table for f in _scan(tmp_path, files) if f.path.name == "module.py")

    @pytest.mark.parametrize(
        "sql",
        [
            'SELECT * FROM "DailyTagSpend"',
            'SELECT * FROM "DailyTagSpend" LIMIT 1',
            'SELECT * FROM "DailyTagSpend" WHERE tag = $1 AND day = $2',
        ],
    )
    def test_a_view_that_aggregates_a_growing_table_is_unbounded_whatever_the_outer_query_says(self, tmp_path, sql):
        assert self._found(tmp_path, sql) == ("DailyTagSpend",)

    def test_a_view_over_an_aggregating_view_aggregates_too(self, tmp_path):
        assert self._found(tmp_path, "SELECT * FROM nested_tags LIMIT 1") == ("nested_tags",)

    @pytest.mark.parametrize(
        "sql, view",
        [
            ('SELECT * FROM "UserView"', "UserView"),
            ('SELECT * FROM "UserView" WHERE team_alias = $1', "UserView"),
            ('SELECT * FROM "TagSnapshot" WHERE tag = $1', "TagSnapshot"),
        ],
    )
    def test_a_projecting_or_stored_view_with_no_bound_is_reported(self, tmp_path, sql, view):
        assert self._found(tmp_path, sql) == (view,)

    @pytest.mark.parametrize(
        "sql",
        [
            'SELECT * FROM "UserView" LIMIT 10',
            'SELECT * FROM "UserView" WHERE user_id = $1',
            'SELECT * FROM "TagSnapshot" LIMIT 10',
            'SELECT * FROM "RecentLogs"',
            'SELECT * FROM "UndefinedView"',
        ],
    )
    def test_a_projecting_or_stored_view_is_bounded_the_usual_ways_and_a_bounded_view_does_not_grow(
        self, tmp_path, sql
    ):
        assert self._found(tmp_path, sql) == ()

    def test_a_view_defined_in_a_sql_file_is_known(self, tmp_path):
        paths = _write(
            tmp_path,
            {
                "views.sql": (
                    'CREATE VIEW "TeamUsage" AS\nSELECT team_id, COUNT(*) FROM "LiteLLM_SpendLogs" GROUP BY 1;\n'
                ),
                "module.py": "QUERY = 'SELECT * FROM \"TeamUsage\" LIMIT 5'\n",
            },
        )
        findings = checker.scan(paths, checker.parse_schema(SCHEMA))
        assert tuple((f.path.name, f.table) for f in findings) == (
            ("module.py", "TeamUsage"),
            ("views.sql", "LiteLLM_SpendLogs"),
        )


class TestSqlFiles:
    def test_an_unbounded_query_file_is_reported_at_its_reference(self, tmp_path):
        (query,) = _write(tmp_path, {"q.sql": 'SELECT user_id\nFROM "LiteLLM_EndUserTable"\nWHERE blocked\n'})
        findings = checker.scan((query,), checker.parse_schema(SCHEMA))
        assert tuple((f.kind, f.table, f.line, f.scope) for f in findings) == (
            ("raw-sql", "LiteLLM_EndUserTable", 2, "<file>"),
        )

    def test_a_reasoned_marker_exempts_the_file(self, tmp_path):
        sql = '-- bounded-read-ok: one row per blocked customer, capped by the caller\nSELECT * FROM "LiteLLM_EndUserTable"\n'
        (query,) = _write(tmp_path, {"q.sql": sql})
        assert checker.scan((query,), checker.parse_schema(SCHEMA)) == ()

    def test_a_bare_marker_is_a_finding_and_exempts_nothing(self, tmp_path):
        (query,) = _write(tmp_path, {"q.sql": '-- bounded-read-ok\nSELECT * FROM "LiteLLM_EndUserTable"\n'})
        findings = checker.scan((query,), checker.parse_schema(SCHEMA))
        assert tuple((f.kind, f.line) for f in findings) == (("marker", 1), ("raw-sql", 2))


class TestRustFiles:
    _UNBOUNDED = 'r#"SELECT * FROM "LiteLLM_SpendLogs""#'

    def _found(self, tmp_path: Path, source: str) -> tuple:
        (path,) = _write(tmp_path, {"queries.rs": source})
        findings = checker.scan((path,), checker.parse_schema(SCHEMA))
        return tuple((f.kind, f.table, f.line, f.scope) for f in findings)

    def test_a_concat_with_a_macro_parameter_is_reported_in_its_macro(self, tmp_path):
        source = (
            "macro_rules! window_spend_sql {\n"
            "    ($column:literal) => {\n"
            "        concat!(\n"
            '            r#"SELECT COALESCE(SUM(spend), 0) FROM "LiteLLM_SpendLogs" WHERE "#,\n'
            "            $column,\n"
            '            r#" = $1 AND "startTime" >= $2"#\n'
            "        )\n"
            "    };\n"
            "}\n"
        )
        assert self._found(tmp_path, source) == (("raw-sql", "LiteLLM_SpendLogs", 3, "window_spend_sql"),)

    def test_a_concat_of_literals_is_read_whole(self, tmp_path):
        bounded = 'const Q: &str = concat!("SELECT * FROM \\"LiteLLM_SpendLogs\\" ", "WHERE request_id = $1");\n'
        unbounded = (
            'const Q: &str = concat!("SELECT * FROM \\"LiteLLM_SpendLogs\\" ", concat!("WHERE team_id = $1"));\n'
        )
        assert self._found(tmp_path / "bounded", bounded) == ()
        assert self._found(tmp_path / "unbounded", unbounded) == (("raw-sql", "LiteLLM_SpendLogs", 1, "<module>"),)

    @pytest.mark.parametrize(
        "literal",
        [
            '"SELECT * FROM \\"LiteLLM_SpendLogs\\""',
            'r#"SELECT * FROM "LiteLLM_SpendLogs""#',
            'r##"SELECT * FROM "LiteLLM_SpendLogs" WHERE note = "#x""##',
            '"SELECT * \\\n     FROM \\"LiteLLM_SpendLogs\\""',
        ],
    )
    def test_plain_and_raw_strings_are_read_in_their_method(self, tmp_path, literal):
        source = f"impl<'a> SpendLogs<'a> {{\n    fn everything() -> &'static str {{\n        {literal}\n    }}\n}}\n"
        assert self._found(tmp_path, source) == (("raw-sql", "LiteLLM_SpendLogs", 3, "SpendLogs.everything"),)

    @pytest.mark.parametrize(
        "literal",
        [
            'r#"SELECT * FROM "LiteLLM_SpendLogs" WHERE request_id = $1"#',
            'r##"SELECT * FROM "LiteLLM_SpendLogs" WHERE note = "#x" AND request_id = $1"##',
            '"SELECT * FROM \\"LiteLLM_SpendLogs\\" ORDER BY \\"startTime\\" LIMIT 50"',
            'r#"SELECT * FROM "LiteLLM_TeamTable""#',
        ],
    )
    def test_bounded_or_non_growing_rust_sql_is_not_reported(self, tmp_path, literal):
        assert self._found(tmp_path, f"fn read() -> &'static str {{\n    {literal}\n}}\n") == ()

    def test_an_impl_trait_return_type_opens_no_scope(self, tmp_path):
        source = f"fn rows() -> impl Iterator<Item = &'static str> {{\n    [{self._UNBOUNDED}].into_iter()\n}}\n"
        assert self._found(tmp_path, source) == (("raw-sql", "LiteLLM_SpendLogs", 2, "rows"),)

    def test_a_char_literal_holding_a_quote_does_not_start_a_string(self, tmp_path):
        source = f"fn quote<'a>(text: &'a str) -> char {{\n    let _ = '\"';\n    {self._UNBOUNDED};\n    '\\''\n}}\n"
        assert self._found(tmp_path, source) == (("raw-sql", "LiteLLM_SpendLogs", 3, "quote"),)

    def test_comments_and_test_only_items_are_not_read(self, tmp_path):
        source = (
            '//! Sums `LiteLLM_SpendLogs`: SELECT * FROM "LiteLLM_SpendLogs"\n'
            '/* SELECT * FROM "LiteLLM_SpendLogs" /* nested */ still a comment */\n'
            "#[cfg(test)]\n"
            "mod tests {\n"
            f"    const ALL: &str = {self._UNBOUNDED};\n"
            "}\n"
            "#[cfg(test)]\n"
            f"fn helper() -> &'static str {{\n    {self._UNBOUNDED}\n}}\n"
        )
        assert self._found(tmp_path, source) == ()

    def test_a_module_file_declared_under_cfg_test_is_skipped_with_its_directory(self, tmp_path):
        read = f"pub const ALL: &str = {self._UNBOUNDED};\n"
        paths = _write(
            tmp_path,
            {"lib.rs": "#[cfg(test)]\nmod test_support;\nmod queries;\n", "test_support.rs": read, "queries.rs": read},
        )
        nested = _write(tmp_path / "test_support", {"fixtures.rs": read})
        findings = checker.scan((*paths, *nested), checker.parse_schema(SCHEMA))
        assert tuple(f.path.name for f in findings) == ("queries.rs",)

    def test_only_rust_sources_outside_tests_and_build_output_are_collected(self):
        rust = checker.REPO_ROOT / "litellm" / "rust"
        assert checker.is_rust_source(rust / "crates" / "repositories" / "src" / "queries.rs")
        assert not checker.is_rust_source(rust / "crates" / "repositories" / "tests" / "queries.rs")
        assert not checker.is_rust_source(rust / "target" / "debug" / "build" / "out.rs")
        assert not checker.is_rust_source(checker.REPO_ROOT / "litellm" / "proxy" / "queries.rs")

    def test_a_reasoned_marker_exempts_and_a_bare_one_is_a_finding(self, tmp_path):
        above = f"fn all() -> &'static str {{\n    // bounded-read-ok: one test row\n    {self._UNBOUNDED}\n}}\n"
        bare = f"fn all() -> &'static str {{\n    {self._UNBOUNDED}  // bounded-read-ok\n}}\n"
        assert self._found(tmp_path / "above", above) == ()
        assert self._found(tmp_path / "bare", bare) == (
            ("marker", "", 2, "all"),
            ("raw-sql", "LiteLLM_SpendLogs", 2, "all"),
        )


class TestMarkers:
    _READ = "prisma_client.db.litellm_spendlogs.find_many()"

    def test_a_reasoned_marker_on_the_line_or_alone_above_exempts(self, tmp_path):
        same = f"async def f(prisma_client):\n    return await {self._READ}  # bounded-read-ok: test table\n"
        above = f"async def f(prisma_client):\n    # bounded-read-ok: test table\n    return await {self._READ}\n"
        assert _reported(tmp_path / "same", same) == ()
        assert _reported(tmp_path / "above", above) == ()

    def test_a_trailing_marker_does_not_reach_the_next_line(self, tmp_path):
        source = (
            f"async def f(prisma_client):\n    x = 1  # bounded-read-ok: test table\n    return await {self._READ}\n"
        )
        assert _reported(tmp_path, source) == (("prisma", "LiteLLM_SpendLogs", 3),)

    def test_a_bare_marker_is_a_finding_and_exempts_nothing(self, tmp_path):
        source = f"async def f(prisma_client):\n    return await {self._READ}  # bounded-read-ok\n"
        findings = _scan(tmp_path, {"module.py": source})
        assert tuple((f.kind, f.subject) for f in findings) == (("marker", "bounded-read-ok"), ("prisma", "find_many"))

    def test_the_sibling_marker_does_not_exempt_and_this_one_does_not_reach_the_sibling(self, tmp_path):
        source = f"async def f(prisma_client):\n    return await {self._READ}  # bounded-ok: test table\n"
        assert _reported(tmp_path, source) == (("prisma", "LiteLLM_SpendLogs", 2),)
        sibling_source = 'where = {"user_id": {"in": user_ids}}  # bounded-read-ok: not this check\n'
        target = tmp_path / "sibling.py"
        target.write_text(sibling_source, encoding="utf-8")
        assert tuple(f.kind for f in sibling.check_file(target)) == ("prisma",)


class TestBaseline:
    _UNBOUNDED = (
        "async def everything(prisma_client):\n    return await prisma_client.db.litellm_spendlogs.find_many()\n"
    )

    def _run(self, tmp_path: Path, *extra: str) -> int:
        schema = tmp_path / "schema.prisma"
        if not schema.exists():
            schema.write_text(SCHEMA, encoding="utf-8")
        return checker.main(
            [
                str(tmp_path / "src"),
                "--schema",
                str(schema),
                "--migrations",
                str(tmp_path / "no-migrations"),
                "--baseline",
                str(tmp_path / "baseline.txt"),
                *extra,
            ]
        )

    def test_a_baselined_finding_passes_and_a_new_one_fails(self, tmp_path, capsys):
        _write(tmp_path / "src", {"module.py": self._UNBOUNDED})
        assert self._run(tmp_path, "--update-baseline") == 0
        assert self._run(tmp_path) == 0
        _write(tmp_path / "src", {"other.py": self._UNBOUNDED})
        capsys.readouterr()
        assert self._run(tmp_path) == 1
        assert "other.py:2: prisma" in capsys.readouterr().out

    def test_a_stale_entry_fails(self, tmp_path, capsys):
        _write(tmp_path / "src", {"module.py": self._UNBOUNDED})
        assert self._run(tmp_path, "--update-baseline") == 0
        _write(tmp_path / "src", {"module.py": self._UNBOUNDED.replace("find_many()", "find_many(take=10)")})
        capsys.readouterr()
        assert self._run(tmp_path) == 1
        assert "stale entry" in capsys.readouterr().out

    def test_a_renamed_function_is_told_to_move_its_baseline_line(self, tmp_path, capsys):
        _write(tmp_path / "src", {"module.py": self._UNBOUNDED})
        assert self._run(tmp_path, "--update-baseline") == 0
        _write(tmp_path / "src", {"module.py": self._UNBOUNDED.replace("everything", "renamed")})
        capsys.readouterr()
        assert self._run(tmp_path) == 1
        assert "move its baseline line" in capsys.readouterr().out

    def test_a_new_read_alone_gets_no_rename_hint(self, tmp_path, capsys):
        _write(tmp_path / "src", {"module.py": self._UNBOUNDED})
        assert self._run(tmp_path, "--update-baseline") == 0
        _write(tmp_path / "src", {"other.py": self._UNBOUNDED})
        capsys.readouterr()
        assert self._run(tmp_path) == 1
        assert "move its baseline line" not in capsys.readouterr().out

    def test_a_new_read_beside_baselined_ones_names_every_candidate_line(self, tmp_path, capsys):
        bounded = "        await prisma_client.db.litellm_spendlogs.find_many(take=10)\n"
        unbounded = "        await prisma_client.db.litellm_spendlogs.find_many()\n"
        _write(tmp_path / "src", {"module.py": "async def reads(prisma_client):\n" + bounded + unbounded})
        assert self._run(tmp_path, "--update-baseline") == 0
        _write(tmp_path / "src", {"module.py": "async def reads(prisma_client):\n" + unbounded + unbounded})
        capsys.readouterr()
        assert self._run(tmp_path) == 1
        assert "(lines 2, 3)" in capsys.readouterr().out

    def test_a_new_read_alone_in_its_scope_names_no_other_lines(self, tmp_path, capsys):
        _write(tmp_path / "src", {"module.py": "import os\n"})
        assert self._run(tmp_path, "--update-baseline") == 0
        _write(tmp_path / "src", {"module.py": self._UNBOUNDED})
        capsys.readouterr()
        assert self._run(tmp_path) == 1
        assert "can be any of them" not in capsys.readouterr().out

    def test_moving_code_down_keeps_its_key(self, tmp_path):
        _write(tmp_path / "src", {"module.py": self._UNBOUNDED})
        assert self._run(tmp_path, "--update-baseline") == 0
        _write(tmp_path / "src", {"module.py": "import os\n\n\n\n" + self._UNBOUNDED})
        assert self._run(tmp_path) == 0

    def test_a_missing_schema_fails_loudly(self, tmp_path, capsys):
        _write(tmp_path / "src", {"module.py": self._UNBOUNDED})
        assert checker.main([str(tmp_path / "src"), "--schema", str(tmp_path / "missing.prisma")]) == 2
        assert "missing" in capsys.readouterr().err

    def test_a_schema_without_growing_tables_fails_loudly(self, tmp_path, capsys):
        _write(tmp_path / "src", {"module.py": self._UNBOUNDED})
        (tmp_path / "schema.prisma").write_text("model LiteLLM_TeamTable {\n  team_id String @id\n}\n")
        assert self._run(tmp_path) == 2
        assert "none of the growing tables" in capsys.readouterr().err

    def test_lower_indexes_come_from_the_migrations_directory(self, tmp_path):
        lookup = 'QUERY = "SELECT 1 FROM \\"LiteLLM_UserTable\\" WHERE lower(user_email) = lower($1)"\n'
        _write(tmp_path / "src", {"module.py": lookup})
        _write(
            tmp_path / "no-migrations" / "001_create",
            {"migration.sql": 'CREATE UNIQUE INDEX "u_lower" ON "LiteLLM_UserTable"(LOWER("user_email"));'},
        )
        assert self._run(tmp_path) == 0
        _write(tmp_path / "no-migrations" / "002_drop", {"migration.sql": 'DROP INDEX "u_lower";'})
        assert self._run(tmp_path) == 1

    def test_views_come_from_the_migrations_directory(self, tmp_path):
        _write(tmp_path / "src", {"module.py": "QUERY = 'SELECT * FROM \"TeamUsage\" LIMIT 5'\n"})
        assert self._run(tmp_path) == 0
        view = 'CREATE VIEW "TeamUsage" AS SELECT team_id, COUNT(*) FROM "LiteLLM_SpendLogs" GROUP BY team_id;'
        _write(tmp_path / "no-migrations" / "001_view", {"migration.sql": view})
        assert self._run(tmp_path) == 1
