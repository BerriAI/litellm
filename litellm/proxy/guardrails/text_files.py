import codecs
import locale
from typing import Final

from litellm._logging import verbose_proxy_logger


def read_text_file(path: str) -> str:
    """UTF-8 goes first because a code page like cp1252 decodes most UTF-8 bytes without error and garbles them."""
    try:
        with open(path, encoding="utf-8-sig") as file:
            return file.read()
    except UnicodeDecodeError:
        encoding: Final = locale.getpreferredencoding(False)
        if codecs.lookup(encoding).name == "utf-8":
            raise
        verbose_proxy_logger.warning("%s is not valid UTF-8, reading it as %s", path, encoding)
        with open(path, encoding=encoding) as file:
            return file.read()
