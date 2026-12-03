import shutil
import sys
from collections.abc import Sequence
from typing import Final

import click
from InquirerPy import get_style, inquirer
from InquirerPy.base.control import Choice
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


def interactive_terminal() -> bool:
    return sys.stdin.isatty() and sys.stdout.isatty()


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


def _block(y: int, x: int) -> str:
    top, bottom = _pixel(y, x), _pixel(y + 1, x)
    if top is None:
        return click.style("▄", fg=bottom) if bottom is not None else " "
    if bottom is None:
        return click.style("▀", fg=top)
    return click.style("█", fg=top) if top == bottom else click.style("▀", fg=top, bg=bottom)


def show_banner(description: str, gateway: str | None = None) -> None:
    copy: Final = (
        "",
        click.style("LiteLLM", fg=(238, 238, 238), bold=True),
        click.style(description, fg=(160, 160, 168)),
        click.style("AI tools through your gateway.", fg=(160, 160, 168)),
        "",
        "",
    )
    columns: Final = len(_LETTERS) * 12
    wide: Final = shutil.get_terminal_size().columns >= columns + 8 + max(len(description), 30)
    click.echo()
    for index, line in enumerate(copy):
        art = "".join(_block(index * 2, x) for x in range(columns))
        click.echo(f"  {art}      {line}" if wide else f"  {art.rstrip()}")
    if not wide:
        for line in copy:
            if line:
                click.echo(f"  {line}")
    if gateway:
        click.echo(f"\n  {click.style('Gateway', dim=True)}  {click.unstyle(gateway)}")
    click.echo()


def select(message: str, options: Sequence[tuple[str, str]], *, instructions: str = "↑ ↓ move · Enter select") -> str:
    return _SELECTION.validate_python(
        inquirer.select(
            message=message,
            choices=[Choice(value, name=label) for value, label in options],
            default=options[0][0],
            qmark="  ◆",
            amark="  ✓",
            pointer="❯",
            instruction=instructions,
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
