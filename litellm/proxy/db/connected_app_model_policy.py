from hashlib import sha256
from json import dumps


def registry_input_digest(value: object) -> str:
    return sha256(dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
