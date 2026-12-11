#!/bin/sh
export LITELLM_LOCAL_MODEL_COST_MAP=True PYDANTIC_DISABLE_PLUGINS=1
LITELLM_TRACE_DEFERRED_PACKAGES=1 .venv/bin/python -c "
import time,sys
t=time.perf_counter()
import litellm
a=time.perf_counter()
r=litellm.completion(model='${1:-anthropic/claude-3-haiku}',messages=[{'role':'user','content':'hi'}],mock_response='x')
print(r.choices[0].message.content, f'import {a-t:.2f} first-call {time.perf_counter()-a:.2f} mods {len(sys.modules)} openai {len([m for m in sys.modules if m.startswith(\"openai\")])}',file=sys.stderr)" 2>&1 | python3 -c "
import sys
t=sys.stdin.read(); L=t.split('deferred package ')
print(L[0][-1500:] if len(L)==1 else L[-1].splitlines()[-1])
for b in L[1:]:
    fr=[l.strip() for l in b.splitlines() if l.strip().startswith('File') and '_deferred_packages' not in l and 'importlib' not in l]
    print(b.split(' by:')[0],'<-',fr[-1].split('site-packages/')[-1].replace('/home/ubuntu/repos/litellm/','') if fr else '?')
"
