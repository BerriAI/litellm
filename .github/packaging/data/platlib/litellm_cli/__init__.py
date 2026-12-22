from pathlib import Path
from typing import Final

__path__: Final = [str(Path(__file__).resolve().parent.parent / "litellm" / "cli")]
