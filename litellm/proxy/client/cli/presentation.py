import sys
from collections.abc import Sequence
from typing import Final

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


def select(message: str, options: Sequence[tuple[str, str]], *, separate_back: bool = False) -> str:
    unicode: Final = _unicode_terminal()

    def display(value: str) -> str:
        return value if unicode else value.translate(_ASCII_GLYPHS).encode("ascii", errors="replace").decode()

    prompt: Final = inquirer.select(  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]  # Optional CLI dependency outside the typecheck environment.
        message=message,
        choices=[
            *(Choice(value, name=display(label)) for value, label in options[:-1]),
            *((Separator(" "),) if separate_back else ()),
            Choice(options[-1][0], name=display(options[-1][1])),
        ],
        default=options[0][0],
        qmark=display("  \u25c6"),
        amark=display("  \u2713"),
        pointer=display("\u276f"),
        show_cursor=False,
        long_instruction=display("  \u2191 \u2193 move \u00b7 Enter select"),
        style=get_style(
            {
                "questionmark": "#7399ff",
                "answermark": "#8fe3a0",
                "pointer": "#7399ff bold",
                "answer": "#7399ff",
                "long_instruction": "#858d9e",
            },
            style_override=False,
        ),
    )
    if separate_back and unicode:
        control: Final = prompt.content_control  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]  # Optional CLI dependency outside the typecheck environment.
        fragments: Final = control.text  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]  # InquirerPy sets this to its list renderer.
        if callable(fragments):
            control.text = lambda: _color_tool_marks(_FRAGMENTS.validate_python(fragments()))
    return _SELECTION.validate_python(prompt.execute())  # pyright: ignore[reportUnknownMemberType]  # Optional CLI dependency; the result is validated here.
