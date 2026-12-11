from functools import lru_cache
from html import escape
from importlib.resources import files
from string import Template
from typing import Final

from markdown_it import MarkdownIt


@lru_cache(maxsize=1)
def _template() -> Template:
    return Template(files("litellm.proxy.artifacts").joinpath("markdown.html").read_text(encoding="utf-8"))


def render_markdown(source: str, title: str) -> str:
    parser: Final = MarkdownIt("commonmark", {"html": False}).enable(["table", "strikethrough"])
    return _template().substitute(title=escape(title), body=parser.render(source))
