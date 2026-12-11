#!/bin/sh
export LITELLM_LOCAL_MODEL_COST_MAP=True PYDANTIC_DISABLE_PLUGINS=1
M=${1:-litellm.llms.anthropic.chat.transformation}
.venv/bin/python -X importtime -c "
import litellm
import litellm.llms.custom_httpx.http_handler
import $M" 2>/tmp/at.txt || tail -3 /tmp/at.txt
.venv/bin/python poc/subtree.py /tmp/at.txt $M ${2:-20} | tac
