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
from pydantic import TypeAdapter

ACCENT: Final = (214, 139, 255)
_SHADOW: Final = (110, 34, 154)
_LETTERS: Final = (
    ("#....", "#....", "#....", "#....", "#####"),
    ("#####", "..#..", "..#..", "..#..", "#####"),
    ("#####", "..#..", "..#..", "..#..", "..#.."),
    ("#####", "#....", "####.", "#....", "#####"),
)
_SELECTION: Final = TypeAdapter(str)
_ASCII_GLYPHS: Final = str.maketrans(
    "\u2191\u2193\u00b7\u25c6\u2713\u276f\u273b\u25ce\u25ed\u25c7\u2039", "^v-*+>*o^<>"
)


def interactive_terminal() -> bool:
    return sys.stdin.isatty() and sys.stdout.isatty()


def _unicode_terminal() -> bool:
    try:
        "\u2588\u273b\u25ed\u276f".encode(sys.stdout.encoding or "utf-8")
    except UnicodeEncodeError:
        return False
    return True


def _lit(y: int, x: int) -> bool:
    letter, column = divmod(x // 2, 6)
    return (
        y >= 0
        and x >= 0
        and y < 10
        and letter < len(_LETTERS)
        and column < 5
        and _LETTERS[letter][y // 2][column] == "#"
    )


def _pixel(y: int, x: int) -> tuple[int, int, int] | None:
    if _lit(y, x):
        return ACCENT
    return _SHADOW if _lit(y - 1, x - 1) else None


def _block(y: int, x: int, unicode: bool) -> str:
    top, bottom = _pixel(y, x), _pixel(y + 1, x)
    if not unicode:
        return "#" if ACCENT in (top, bottom) else "." if _SHADOW in (top, bottom) else " "
    if top is None:
        return click.style("\u2584", fg=bottom) if bottom is not None else " "
    if bottom is None:
        return click.style("\u2580", fg=top)
    return click.style("\u2588", fg=top) if top == bottom else click.style("\u2580", fg=top, bg=bottom)


def show_banner(description: str, gateway: str | None = None) -> None:
    unicode: Final = _unicode_terminal()
    copy: Final = (
        "",
        click.style("LiteLLM", fg=(238, 238, 238), bold=True),
        click.style(description if unicode else description.translate(_ASCII_GLYPHS), fg=(160, 160, 168)),
        click.style("AI tools through your gateway.", fg=(160, 160, 168)),
        "",
        "",
    )
    columns: Final = len(_LETTERS) * 12
    wide: Final = shutil.get_terminal_size().columns >= columns + 8 + max(len(description), 30)
    click.echo()
    for index, line in enumerate(copy):
        art = "".join(_block(index * 2, x, unicode) for x in range(columns))
        click.echo(f"  {art}      {line}" if wide else f"  {art.rstrip()}")
    if not wide:
        for line in copy:
            if line:
                click.echo(f"  {line}")
    if gateway:
        click.echo(f"\n  {click.style('Gateway', dim=True)}  {click.unstyle(gateway)}")
    click.echo()


def select(
    message: str, options: Sequence[tuple[str, str]], *, instructions: str = "\u2191 \u2193 move \u00b7 Enter select"
) -> str:
    unicode: Final = _unicode_terminal()

    def display(value: str) -> str:
        return value if unicode else value.translate(_ASCII_GLYPHS).encode("ascii", errors="replace").decode()

    return _SELECTION.validate_python(
        inquirer.select(  # pyright: ignore[reportUnknownMemberType]  # Optional CLI dependency; the result is validated below.
            message=message,
            choices=[Choice(value, name=display(label)) for value, label in options],
            default=options[0][0],
            qmark=display("  \u25c6"),
            amark=display("  \u2713"),
            pointer=display("\u276f"),
            instruction=display(instructions),
            style=get_style(
                {
                    "questionmark": "#d68bff",
                    "answermark": "#8fe3a0",
                    "pointer": "#d68bff",
                    "answer": "#d68bff",
                    "instruction": "#a0a0a8",
                    "highlighted": "bg:#22172e #eeeeee bold",
                },
                style_override=False,
            ),
        ).execute()
    )
