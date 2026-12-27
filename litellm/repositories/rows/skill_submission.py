from collections.abc import Mapping, Sequence
from typing import Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustSkillSubmissionRepository


class SkillSubmissionRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustSkillSubmissionRepository, client)

    async def scan_result(self, submission_id: str) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.scan_result(submission_id)
        return rust_database.raw_rows(stored)
