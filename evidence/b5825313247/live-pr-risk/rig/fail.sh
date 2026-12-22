#!/usr/bin/env bash
# fail.sh: failure-mode leg against the running set-config proxies (both sides, 4 workers)
cd ~/rig-lpr93b || exit 1
PY=~/w/st93f/.venv/bin/python
ONLY=chat_basic,chat_stream_plain,chat_stream_end,chat_block,chat_provider_401,pt_header_forged,pt_stream,mcp_echo,mcp_block,responses,messages_stream
for p in 24706 24707; do kill $(cat pid-$p) 2>/dev/null; done
sleep 1
echo "sink ports listening: $(ss -tln | grep -cE '127.0.0.1:2470[67] ')"
RIG_ONLY=$ONLY timeout 900 $PY drive.py L5-sinkdown out/L5-sinkdown main > out/L5-sinkdown.log 2>&1; echo "sinkdown exit=$?"
python3 blackhole.py 24706 & B1=$!
python3 blackhole.py 24707 & B2=$!
sleep 1
RIG_ONLY=$ONLY timeout 900 $PY drive.py L5-sinkhung out/L5-sinkhung main > out/L5-sinkhung.log 2>&1; echo "sinkhung exit=$?"
kill $B1 $B2
bash infra.sh recorders > out/L5-recorders-restart.log 2>&1
RIG_WARM=1 RIG_PRE_HOOK='docker pause lpr93b-pg-a lpr93b-pg-b' RIG_POST_HOOK='docker unpause lpr93b-pg-a lpr93b-pg-b' \
  RIG_ONLY=chat_basic,chat_stream_plain,chat_block,pt_header_forged,mcp_echo,auth_badkey timeout 900 $PY drive.py L5-pgpause out/L5-pgpause main > out/L5-pgpause.log 2>&1; echo "pgpause exit=$?"
docker unpause lpr93b-pg-a lpr93b-pg-b 2>/dev/null
sleep 15
python3 collect.py out/L5-pgpause set > /dev/null 2>&1; python3 compare.py out/L5-pgpause set > /dev/null 2>&1
echo FAIL_DONE
