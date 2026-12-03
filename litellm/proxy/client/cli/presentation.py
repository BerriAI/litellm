import shutil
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

# Alpha mask of the LiteLLM dashboard's assets/logos/litellm_monogram.svg.
_MONOGRAM: Final = (
    ".######################.",
    "########################",
    "########################",
    "########################",
    ".........###############",
    ".######.......##..######",
    "########.............###",
    "##########...........###",
    ".....................###",
    "..........####.......###",
    "########################",
    ".######################.",
)
ACCENT: Final = (115, 153, 255)
_BRAND_BLUE: Final = (1, 23, 190)
_SELECTION: Final = TypeAdapter(str)
_ASCII_GLYPHS: Final = str.maketrans(
    "\u2191\u2193\u00b7\u25c6\u2713\u276f\u273b\u25ce\u25ed\u25c7\u2039", "^v-*+>*o^<>"
)
_QUADRANTS: Final = " \u2597\u2596\u2584\u259d\u2590\u259e\u259f\u2598\u259a\u258c\u2599\u2580\u259c\u259b\u2588"
_TOOL_COLORS: Final = (
    ("\u273b", "#d97757"),
    ("\u25ce", "#e8e8e8"),
    ("\u25ed", "#749bff"),
    ("\u25c7", "#cfcecd"),
)


def interactive_terminal() -> bool:
    return sys.stdin.isatty() and sys.stdout.isatty()


def _unicode_terminal() -> bool:
    try:
        "\u2588\u273b\u25ed\u276f".encode(sys.stdout.encoding or "utf-8")
    except UnicodeEncodeError:
        return False
    return True


def _logo_row(top: str, bottom: str, unicode: bool) -> str:
    blocks: Final = _QUADRANTS if unicode else " " + "#" * 15
    return "".join(
        blocks[8 * (top[x] == "#") + 4 * (top[x + 1] == "#") + 2 * (bottom[x] == "#") + (bottom[x + 1] == "#")]
        for x in range(0, len(top), 2)
    )


def show_banner(description: str) -> None:
    unicode: Final = _unicode_terminal()
    title: Final = click.style("LiteLLM", bold=True)
    subtitle: Final = click.style(description, dim=True)
    wide: Final = shutil.get_terminal_size().columns >= len(_MONOGRAM[0]) // 2 + 8 + len(description)
    click.echo()
    for index, (top, bottom) in enumerate(zip(_MONOGRAM[::2], _MONOGRAM[1::2])):
        art = click.style(_logo_row(top, bottom, unicode), fg=_BRAND_BLUE)
        line = title if index == 2 else subtitle if index == 3 else ""
        click.echo(f"  {art}    {line}" if wide and line else f"  {art}")
    if not wide:
        click.echo(f"  {title}\n  {subtitle}")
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
                "pointer": "bg:#152445 #e8eeff",
                "answer": "#7399ff",
                "long_instruction": "#858d9e",
            },
            style_override=False,
        ),
    )
    if separate_back and unicode:
        control: Final = prompt.content_control  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]  # Optional CLI dependency outside the typecheck environment.
        fragments: Final = control.text  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]  # InquirerPy sets this to its list renderer.
        control.text = lambda: _color_tool_marks(fragments())  # pyright: ignore[reportUnknownArgumentType]  # InquirerPy renders a list of style/text pairs.
    return _SELECTION.validate_python(prompt.execute())  # pyright: ignore[reportUnknownMemberType]  # Optional CLI dependency; the result is validated here.
