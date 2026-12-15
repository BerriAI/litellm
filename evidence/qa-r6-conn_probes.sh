#!/bin/bash
# usage: conn_probes.sh   One leg at a time: redact proxies base, head, head, base (mixed), then base, head (all plain),
# then the unset proxies base, head (mixed). 20 s apart. Touches /tmp/lit11195-qa-conn-done at the end.
P=/tmp/lit11195-qa-venv/bin/python; S=/tmp/lit11195-qa-conn_probe.py
for spec in "21600 b6-redact-main mixed" "21630 h6-redact-main mixed" "21630 h6-redact-main mixed" "21600 b6-redact-main mixed" \
            "21600 b6-redact-main plain" "21630 h6-redact-main plain" "21606 b6-unset-main mixed" "21636 h6-unset-main mixed"; do
  echo "##### $(date -u +%T) $spec"; timeout 200 $P -I -u $S $spec; echo "exit=$? load $(cut -d' ' -f1 /proc/loadavg)"; sleep 20
done
touch /tmp/lit11195-qa-conn-done
