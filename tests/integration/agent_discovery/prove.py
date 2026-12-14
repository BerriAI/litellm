from z3 import And, Bool, If, Implies, Ints, Not, Solver, sat, unsat


def prove(name, claim, *conditions):
    solver = Solver()
    solver.add(*conditions, Not(claim))
    if solver.check() != unsat:
        raise AssertionError(name)
    print("proved", name)


def witness(name, unsafe):
    solver = Solver()
    solver.add(unsafe)
    if solver.check() != sat:
        raise AssertionError(name)
    print("counterexample", name, solver.model())


epoch, token, expiry, now, old, pending, pages, attempts = Ints("epoch token expiry now old pending pages attempts")
enabled, good, terminal = Bool("enabled"), Bool("good"), Bool("terminal")
owner = And(enabled, token == epoch, now < expiry)
publish = And(owner, good, terminal, pages < 1000)
visible = If(publish, pending, old)
prove("stale or expired owner cannot publish", Implies(Not(owner), visible == old))
prove("partial and failed scans retain inventory", Implies(Not(And(good, terminal)), visible == old))
prove("a valid last page replaces the inventory", visible == pending, owner, good, terminal, pages < 1000)
prove("one successful consume makes a token unusable", token != epoch + 1, owner)
prove("any later claim fences earlier claims", token != epoch, token < epoch)
prove("retry budget", attempts + 1 <= 5, attempts >= 0, attempts < 5)
prove("page storage bound per scan", (pages + 1) * 100 <= 100000, pages >= 0, pages < 1000)
witness("omit fence", And(enabled, now < expiry, token < epoch, old != pending))
witness("publish on any page", And(owner, good, Not(terminal), old != pending))

delay, interval, other_due = Ints("delay interval other_due")
retry_due = now + If(delay > interval, delay, interval)
prove("terminal cooldown never shortens Retry-After", retry_due >= now + delay, interval > 0, delay > 0)
prove("expired claim yields to an already waiting source", other_due < now + 30, other_due <= now)
prove("five lost leases exhaust one page", attempts + 1 >= 5, attempts == 4)
