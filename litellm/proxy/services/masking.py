"""Blanks a service's key wherever the API repeats it, without changing the length of the reply."""

import base64
import re
from collections.abc import Iterable
from itertools import chain
from typing import Final
from urllib.parse import quote, quote_plus


def _spellings(secret: str) -> tuple[str, ...]:
    return (
        secret,
        quote(secret, safe=""),
        quote_plus(secret),
        secret.replace("/", "\\/"),
        base64.b64encode(secret.encode()).decode(),
        base64.urlsafe_b64encode(secret.encode()).decode(),
    )


class KeyMask:
    __slots__ = ("_longest", "_needles", "_pattern")

    def __init__(self, secrets: Iterable[str]) -> None:
        spellings: Final = chain.from_iterable(_spellings(secret) for secret in secrets if secret)
        spelled: Final = frozenset(form.encode() for form in spellings)
        self._needles: Final = tuple(sorted(spelled, key=len, reverse=True))
        self._pattern: Final = re.compile(b"|".join(map(re.escape, self._needles)) or rb"(?!)", re.IGNORECASE)
        self._longest: Final = len(self._needles[0]) if self._needles else 0

    def blank(self, content: bytes) -> bytes:
        return self._pattern.sub(lambda found: b"*" * len(found[0]), content)

    def split(self, content: bytes) -> tuple[bytes, bytes]:
        """What can be sent on now, blanked, and a tail that may be the start of the key."""
        lowered: Final = content.lower()
        start: Final = max(0, len(content) - self._longest + 1)
        held: Final = next(
            (at for at in range(start, len(content)) if any(n.lower().startswith(lowered[at:]) for n in self._needles)),
            len(content),
        )
        blanked: Final = self.blank(content)
        cuts_a_key: Final = any(found.start() < held < found.end() for found in self._pattern.finditer(content))
        return blanked[:held], blanked[held:] if cuts_a_key else content[held:]
