from enum import Enum
from typing import Final

CODE_ASSIST_UPSTREAM_HEADER: Final = "x-litellm-code-assist-upstream"


class CodeAssistHost(str, Enum):
    STANDARD = "cloudcode-pa.googleapis.com"
    DAILY = "daily-cloudcode-pa.googleapis.com"
