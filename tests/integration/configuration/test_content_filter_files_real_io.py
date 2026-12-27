import os
import subprocess
import sys
from pathlib import Path
from typing import Final

import litellm

SCRIPT: Final = """
import asyncio
import sys
sys.path.insert(0, sys.argv[3])
from fastapi import HTTPException
from litellm.proxy.guardrails.guardrail_hooks.litellm_content_filter.content_filter import ContentFilterGuardrail
from litellm.proxy.guardrails.guardrail_hooks.litellm_content_filter.patterns import get_available_content_categories
from litellm.types.guardrails import ContentFilterPattern


async def outcome(guard, text):
    try:
        await guard.apply_guardrail(inputs={"texts": [text]}, request_data={}, input_type="request")
    except HTTPException:
        return "blocked"
    return "allowed"


def category(name, **extra):
    return {"category": name, "enabled": True, "action": "BLOCK", "severity_threshold": "low", **extra}


async def main():
    data_root, blocked_words_file = sys.argv[1], sys.argv[2]
    bundled = ContentFilterGuardrail(guardrail_name="bundled", categories=[category("harm_toxic_abuse_fr")])
    user_category = ContentFilterGuardrail(
        guardrail_name="user_category",
        categories=[category("insultes", category_file=data_root + "/categories/insultes.yaml")],
    )
    user_words = ContentFilterGuardrail(guardrail_name="user_words", blocked_words_file=blocked_words_file)
    sin = ContentFilterGuardrail(
        guardrail_name="sin",
        patterns=[ContentFilterPattern(pattern_type="prebuilt", pattern_name="ca_sin", action="BLOCK")],
    )
    listed = {c["name"]: c["display_name"] for c in get_available_content_categories(roots=(data_root,))}
    sys.stdout.write(ascii({
        "bundled category keyword": await outcome(bundled, "tu es bourr\\u00e9"),
        "bundled pattern keyword": await outcome(sin, "num\\u00e9ro d'assurance sociale 123-456-789"),
        "user category keyword": await outcome(user_category, "quel cr\\u00e9tin"),
        "user category listed as": listed.get("insultes"),
        "user blocked word": await outcome(user_words, "\\u8fd9\\u662f\\u7981\\u6b62\\u7684"),
    }))


asyncio.run(main())
"""


def test_content_filter_files_are_enforced_by_an_interpreter_whose_locale_encoding_is_not_utf8(tmp_path: Path) -> None:
    categories_dir: Final = tmp_path / "categories"
    categories_dir.mkdir()
    (categories_dir / "insultes.yaml").write_text(
        'category_name: "insultes"\n'
        'display_name: "Insultes et grossièretés"\n'
        "always_block_keywords:\n"
        '  - keyword: "crétin"\n'
        '    severity: "high"\n',
        encoding="utf-8",
    )
    blocked_words_file: Final = tmp_path / "blocked_words.yaml"
    blocked_words_file.write_text('blocked_words:\n  - keyword: "禁止"\n    action: "BLOCK"\n', encoding="utf-8")

    result: Final = subprocess.run(
        [
            sys.executable,
            "-I",
            "-X",
            "utf8=0",
            "-c",
            SCRIPT,
            str(tmp_path),
            str(blocked_words_file),
            str(Path(litellm.__file__).parents[1]),
        ],
        env={
            **os.environ,
            "LC_ALL": "C",
            "LITELLM_LOCAL_MODEL_COST_MAP": "True",
            "LITELLM_CONTENT_FILTER_ALLOW_EXTERNAL_PATHS": "true",
        },
        capture_output=True,
        text=True,
        check=False,
        timeout=300,
    )

    assert result.stdout == ascii(
        {
            "bundled category keyword": "blocked",
            "bundled pattern keyword": "blocked",
            "user category keyword": "blocked",
            "user category listed as": "Insultes et grossièretés",
            "user blocked word": "blocked",
        }
    ), result.stderr
