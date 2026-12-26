"""Adds the user of a JWT to the team gateway-auth-core resolved for it, as a `user`. The Rust repository writes
the team onto the user, the member's budget, the membership row and the team's roster in one transaction. The
shared operation decides the member's budget before that write, and after it evicts caches, updates the team
members gauge and schedules the audit log.

TODO: moves to Rust one piece at a time, together with member budgets and the audit log.

Blocked on:
- `resolve_member_budget_id`, shared with `/team/member_add`, which Rust has no port of
- the audit log writer and the Prometheus team members gauge, which are Python-owned
- the auth cache, which Python evicts until the Rust host owns it

After the move:
- this module, `PythonAuthHost.add_team_member`, its `RustAuthStep` and its `answer.py` case are deleted"""

from litellm.proxy.management_helpers.team_membership_add import add_team_member

__all__ = ["add_team_member"]
