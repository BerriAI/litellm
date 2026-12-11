#!/bin/sh
export LITELLM_LOCAL_MODEL_COST_MAP=True PYDANTIC_DISABLE_PLUGINS=1
M=${1:-anthropic/claude-3-haiku}
.venv/bin/python -X importtime -c "
import litellm
print(litellm.completion(model='$M',messages=[{'role':'user','content':'hi'}],mock_response='x').choices[0].message.content)" 2>/tmp/it.txt
for i in 1 2 3; do .venv/bin/python -c "
import time,sys
t=time.perf_counter()
import litellm
a=time.perf_counter()
litellm.completion(model='$M',messages=[{'role':'user','content':'hi'}],mock_response='x')
print(f'import {a-t:.2f} first-call {time.perf_counter()-a:.2f} total {time.perf_counter()-t:.2f} mods {len(sys.modules)}')"; done
