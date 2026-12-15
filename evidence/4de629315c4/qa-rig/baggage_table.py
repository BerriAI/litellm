"""baggage_table.py <leg>...: one row per baggage cell per leg, then the service-wide sweep, then a diff of two legs."""

import json
import sys

OUT = "rig/cases-4de629315c4"


def load(leg):
    return [json.loads(x) for x in open(f"{OUT}/{leg}-baggage-observed.jsonl")]


def short(names):
    return str(len(names)) if names else "0"


for leg in sys.argv[1:]:
    print("=====", leg)
    print(f"{'cell':13} {'st':4} {'trace':6} {'callerTeam':10} {'ownTeam':8} {'callerUser':10} {'callerAlias':11} {'mixpanel user.id':22} {'spend session/tag/end_user':40} langfuse")
    for o in load(leg):
        if o["cell"] == "_service_sweep":
            print("  sweep:", json.dumps(o["sweep"]))
            continue
        sl = o.get("spend_log")
        sls = "-" if sl is None else sl if isinstance(sl, str) else f"{sl['session_id']}/{'tag' if sl['tenant_tag'] else 'NO-TAG'}/{sl['end_user']}/team={sl['team_id']}"
        lf = o.get("langfuse")
        lfs = "-" if lf is None else f"session={lf['sessionId']} user={lf['userId']}"
        st = o.get("status") or o.get("handshake")
        print(f"{o['cell']:13} {str(st)[:4]:4} {str(o.get('trace')):6} {short(o.get('caller_team_spans')):10} {short(o.get('own_team_spans')):8} {short(o.get('caller_user_spans')):10} {short(o.get('caller_alias_spans')):11} {','.join(o.get('mixpanel_user_id') or []) + ' (' + str(o.get('mixpanel_spans')) + ' spans)':22} {sls:40} {lfs}")
