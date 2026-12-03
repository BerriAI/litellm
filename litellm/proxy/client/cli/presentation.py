import sys
from collections.abc import Mapping, Sequence
from shutil import get_terminal_size
from typing import Final
from urllib.parse import urlparse

import click
from InquirerPy import (
    get_style,  # pyright: ignore[reportUnknownVariableType]  # Optional CLI dependency outside the typecheck environment.
    inquirer,  # pyright: ignore[reportUnknownVariableType]  # Optional CLI dependency outside the typecheck environment.
)
from InquirerPy.base.control import (
    Choice,  # pyright: ignore[reportUnknownVariableType]  # Optional CLI dependency outside the typecheck environment.
)
from InquirerPy.separator import (
    Separator,  # pyright: ignore[reportUnknownVariableType]  # Optional CLI dependency outside the typecheck environment.
)
from pydantic import TypeAdapter

ACCENT: Final = (115, 153, 255)
_SELECTION: Final = TypeAdapter(str)
_FRAGMENTS: Final = TypeAdapter(tuple[tuple[str, str], ...])
_ASCII_GLYPHS: Final = str.maketrans(
    "\u2191\u2193\u00b7\u25c6\u2713\u276f\u273b\u2318\u039b\u25a1\u2039", "^v-*+>*@A[]"
)
_TOOL_COLORS: Final = (
    ("\u273b", "#d97757"),
    ("\u2318", "#e8e8e8"),
    ("\u039b", "#749bff"),
    ("\u25a1", "#cfcecd"),
)


def interactive_terminal() -> bool:
    return sys.stdin.isatty() and sys.stdout.isatty()


def _unicode_terminal() -> bool:
    try:
        "\u2588\u273b\u2318\u039b\u25a1\u276f".encode(sys.stdout.encoding or "utf-8")
    except UnicodeEncodeError:
        return False
    return True


def show_banner(description: str) -> None:
    unicode: Final = _unicode_terminal()
    mark: Final = click.style("▰▱" if unicode else "##", fg=ACCENT)
    title: Final = click.style("LiteLLM", fg=ACCENT, bold=True)
    subtitle: Final = click.style(description, dim=True)
    rule: Final = click.style(("─" if unicode else "-") * 42, dim=True)
    click.echo(f"\n  {mark}  {title}   {subtitle}\n  {rule}")
    click.echo()


def _color_tool_marks(fragments: Sequence[tuple[str, str]]) -> Sequence[tuple[str, str]]:
    styled: Final = list[tuple[str, str]]()
    for style, label in fragments:
        color = next((color for mark, color in _TOOL_COLORS if label.startswith(mark + "  ")), None)
        if color is None:
            styled.append((style, label))
        else:
            styled.extend(((f"{style} {color}", label[0]), (style, label[1:])))
    return styled


def _split_menu_columns(fragments: Sequence[tuple[str, str]]) -> Sequence[tuple[str, str]]:
    result: Final = list[tuple[str, str]]()
    for style, value in fragments:
        title, separator, description = value.partition("\t")
        result.append((style, title))
        if separator:
            result.append(("#858d9e", description))
    return result


def _panel_width() -> int:
    return min(get_terminal_size().columns - 2, 72)


def _aligned(left: str, right: str, width: int) -> str:
    return f"{left}{' ' * (width - len(left) - len(right))}{right}" if len(left) + len(right) + 2 <= width else left


def show_next(number: str) -> None:
    width: Final = _panel_width()
    unicode: Final = _unicode_terminal()
    lead: Final = f"{'▏' if unicode else '|'} {number}"
    click.echo(f"\n{click.style(lead, fg=ACCENT)}  {click.style('Next', bold=True)}")
    click.secho(("─" if unicode else "-") * width, dim=True)
    marker: Final = "❯" if unicode else ">"
    for command, description in (
        ("agy", "Open Antigravity with saved routing"),
        ("lite unconfigure antigravity", "Remove saved routing"),
    ):
        click.echo(f"{click.style(marker, fg=ACCENT)} {command:<30} {click.style(description, dim=True)}")


def select(
    message: str,
    options: Sequence[tuple[str, str]],
    *,
    separate_back: bool = False,
    section: str | None = None,
    descriptions: Mapping[str, str] | None = None,
    proxy_url: str | None = None,
) -> str:
    unicode: Final = _unicode_terminal()
    width: Final = _panel_width()
    lead: Final = f"{'▏' if unicode else '|'} {section} " if section else "  ◆"
    movement: Final = "↑↓ move · Enter select"
    host: Final = urlparse(proxy_url).hostname if proxy_url else None
    status: Final = _aligned(movement, f"LiteLLM · {host}" if host else "LiteLLM", width) if section else movement
    hint: Final = "select one"
    available: Final = width - len(lead) - len(message) - len(hint) - 3

    def display(value: str) -> str:
        return value if unicode else value.translate(_ASCII_GLYPHS).encode("ascii", errors="replace").decode()

    def choice_label(value: str, label: str) -> str:
        description: Final = descriptions.get(value) if descriptions else None
        if not description:
            return display(label)
        if width >= max(30, len(label) + 2) + len(description) + 2:
            return display(f"{label:<30}\t{description}")
        return display(f"{label}\n    \t{description}")

    def answer_label(label: str) -> str:
        return label.partition("\t")[0].rstrip()

    prompt: Final = inquirer.select(  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]  # Optional CLI dependency outside the typecheck environment.
        message=message,
        choices=[
            *(Choice(value, name=choice_label(value, label)) for value, label in options[:-1]),
            *((Separator(" "),) if separate_back else ()),
            Choice(options[-1][0], name=choice_label(*options[-1])),
        ],
        default=options[0][0],
        qmark=display(lead),
        amark=display("  \u2713"),
        pointer=display("\u276f " if section else "\u276f"),
        show_cursor=False,
        instruction=f"{' ' * available}{hint}" if section and available >= 0 else "",
        long_instruction=display(status),
        transformer=answer_label,
        style=get_style(
            {
                "questionmark": "#7399ff",
                "question": "bold",
                "instruction": "#858d9e",
                "answermark": "#8fe3a0",
                "pointer": "#7399ff bold",
                "answer": "#7399ff",
                "long_instruction": "#858d9e",
            },
            style_override=False,
        ),
    )
    if section or separate_back and unicode:
        control: Final = prompt.content_control  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]  # Optional CLI dependency outside the typecheck environment.
        fragments: Final = control.text  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]  # InquirerPy sets this to its list renderer.
        if callable(fragments):

            def render() -> Sequence[tuple[str, str]]:
                rows: Final = _split_menu_columns(_FRAGMENTS.validate_python(fragments()))
                styled: Final = _color_tool_marks(rows) if unicode else rows
                if not section:
                    return styled
                rule: Final = ("─" if unicode else "-") * (width - 2)
                bar: Final = "▏" if unicode else "|"
                return [("#7399ff", f"{bar} "), ("#858d9e", f"{rule}\n"), *styled]

            control.text = render
    return _SELECTION.validate_python(prompt.execute())  # pyright: ignore[reportUnknownMemberType]  # Optional CLI dependency; the result is validated here.
