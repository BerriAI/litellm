import os
import subprocess
import sys
from pathlib import Path
from typing import Final

import litellm

SCRIPT: Final = """
import sys
sys.path.insert(0, sys.argv[2])
import litellm
from fastapi import HTTPException
from litellm.enterprise.enterprise_hooks.banned_keywords import ENTERPRISE_BannedKeywords
litellm.banned_keywords_list = sys.argv[1]
try:
    ENTERPRISE_BannedKeywords().test_violation("\\u8fd9\\u91cc\\u6709\\u654f\\u611f\\u8bcd")
except HTTPException as blocked:
    sys.stdout.write(ascii(blocked.detail))
"""


def test_a_utf8_keywords_file_is_enforced_by_an_interpreter_whose_locale_encoding_is_ascii(tmp_path: Path) -> None:
    keyword_file: Final = tmp_path / "keywords.txt"
    keyword_file.write_text("敏感词\n", encoding="utf-8")

    result: Final = subprocess.run(
        [sys.executable, "-I", "-X", "utf8=0", "-c", SCRIPT, str(keyword_file), str(Path(litellm.__file__).parents[1])],
        env={**os.environ, "LC_ALL": "C"},
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.stdout == ascii({"error": "Keyword banned. Keyword=敏感词"}), result.stderr
