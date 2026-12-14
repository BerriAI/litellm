from base64 import b64encode
from hashlib import sha256
from pathlib import Path
from typing import Final

import pytest
from pydantic import ValidationError

from litellm.proxy.artifacts.files import TOO_LARGE, FileSpec, Manifest, pack
from litellm.proxy.artifacts.service import MAX_ARTIFACT_BYTES, Refused

PNG: Final = (Path(__file__).resolve().parents[3] / "white_100x100.png").read_bytes()
URI: Final = "data:image/png;base64," + b64encode(PNG).decode()


def _file(name: str, data: bytes) -> FileSpec:
    return FileSpec(name=name, size=len(data), sha256=sha256(data).hexdigest())


def _pack(*items: tuple[str, bytes]) -> str | Refused:
    return pack(Manifest(files=tuple(_file(*item) for item in items)), tuple(data for _, data in items))


def test_local_images_are_embedded_without_changing_scripts_comments_or_existing_data() -> None:
    before: Final = f"""<!doctype html>\r\n<!-- <img src='missing.png'> -->
<script>const example = '<img src="missing.png">';</script>
<p>Cost &amp; usage</p><img src="{URI}">
<img src="https://images.example/chart.png">"""
    page: Final = (
        before + """<IMG alt="a &amp; b" SRC='./images/my%20chart.png?v=3'/>\n<img src="images/my chart.png">"""
    )
    assert _pack(("report.html", page.encode()), ("images/my chart.png", PNG)) == (
        before + f'<img src="{URI}" alt="a &amp; b">\n<img src="{URI}">'
    )


def test_standalone_screenshot_can_be_viewed_and_its_title_is_escaped() -> None:
    page: Final = _pack(('a"b.png', PNG))
    assert isinstance(page, str) and f'src="{URI}"' in page and 'alt="a&quot;b.png"' in page


@pytest.mark.parametrize("name,document", [("report.htm", f' <img src="{URI}">\n'), ("report.md", "   # Report\n")])
def test_self_contained_documents_keep_their_source(name: str, document: str) -> None:
    assert _pack((name, document.encode())) == document


@pytest.mark.parametrize(
    "name", ["../a.png", "a/../b.png", "/a.png", "https://example.org/a.png", "x.svg", ".a.png", "a\\b.png"]
)
def test_only_supported_relative_files_can_be_declared(name: str) -> None:
    with pytest.raises(ValidationError):
        _file(name, PNG)


@pytest.mark.parametrize("names", [("a.png", "b.png"), ("a.htm", "b.htm"), ("a.html", "b.png", "b.png")])
def test_upload_needs_a_single_entrypoint_and_unique_names(names: tuple[str, ...]) -> None:
    with pytest.raises(ValidationError):
        Manifest(files=tuple(_file(name, PNG) for name in names))


@pytest.mark.parametrize(
    "parts",
    [
        (("report.html", b'<img src="missing.png">'),),
        (("report.html", b"<p>No images</p>"), ("unrelated.png", PNG)),
        (("report.html", b'<img src="../chart.png">'), ("chart.png", PNG)),
        (("chart.jpg", PNG),),
        (("report.html", b" "),),
        (("report.html", b"invalid\x00text"),),
        (("report.html", b"\xff"),),
    ],
)
def test_invalid_or_incomplete_uploads_are_refused(parts: tuple[tuple[str, bytes], ...]) -> None:
    assert isinstance(_pack(*parts), Refused)


def test_bytes_must_match_the_declared_order_size_and_digest() -> None:
    manifest: Final = Manifest(files=(_file("report.html", b"report"), _file("chart.png", PNG)))
    for data in [(b"report",), (PNG, b"report"), (b"REPORT", PNG), (b"report", PNG + b"more")]:
        assert isinstance(pack(manifest, data), Refused)


def test_limit_applies_before_upload_and_after_embedding_repeated_images() -> None:
    with pytest.raises(ValidationError):
        Manifest(files=(_file("report.html", b"x" * MAX_ARTIFACT_BYTES), _file("chart.png", PNG)))
    large: Final = PNG + b"x" * (MAX_ARTIFACT_BYTES // 2)
    assert _pack(("report.html", b'<img src="chart.png">' * 2), ("chart.png", large)) == TOO_LARGE
    assert _pack(("chart.png", large + large[len(PNG) * 2 :])) == TOO_LARGE
