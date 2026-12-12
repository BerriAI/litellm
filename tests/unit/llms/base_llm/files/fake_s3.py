"""An in-memory S3 that stands in for the SDK client the S3 storage backend uses."""

import io
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Final

from botocore.exceptions import ClientError

from litellm.llms.base_llm.files import s3_storage_backend

FAKE_S3_ENDPOINT: Final = "http://s3.test"


class StoredObjects(dict[str, bytes]):
    """The stored objects keyed by ``<bucket>/<key>``. ``content_types`` holds what each was uploaded as,
    ``uploads`` counts the uploads made, and ``failing`` makes every call fail the way the service does when it
    refuses one."""

    def __init__(self) -> None:
        super().__init__()
        self.content_types: Final[dict[str, str]] = {}
        self.uploads = 0
        self.failing = False
        self.before_download: Callable[[], None] | None = None


class FakeS3Client:
    def __init__(self, objects: StoredObjects) -> None:
        self.objects: Final = objects

    def _refused(self, operation: str, code: str) -> ClientError:
        return ClientError({"Error": {"Code": code, "Message": "secret-bucket"}}, operation)

    def _checked(self, operation: str) -> None:
        if self.objects.failing:
            raise self._refused(operation, "InternalError")

    def put_object(self, *, Bucket: str, Key: str, Body: bytes, ContentType: str) -> dict[str, object]:
        self._checked("PutObject")
        self.objects.uploads += 1
        self.objects[f"{Bucket}/{Key}"] = Body
        self.objects.content_types[f"{Bucket}/{Key}"] = ContentType
        return {}

    def get_object(self, *, Bucket: str, Key: str) -> dict[str, object]:
        if self.objects.before_download is not None:
            callback, self.objects.before_download = self.objects.before_download, None
            callback()
        self._checked("GetObject")
        if f"{Bucket}/{Key}" not in self.objects:
            raise self._refused("GetObject", "NoSuchKey")
        return {"Body": io.BytesIO(self.objects[f"{Bucket}/{Key}"])}

    def delete_object(self, *, Bucket: str, Key: str) -> dict[str, object]:
        self._checked("DeleteObject")
        self.objects.pop(f"{Bucket}/{Key}", None)
        return {}


@contextmanager
def fake_s3(monkeypatch) -> Iterator[StoredObjects]:
    objects: Final = StoredObjects()
    monkeypatch.setattr(s3_storage_backend, "s3_client", lambda settings: FakeS3Client(objects))
    yield objects
