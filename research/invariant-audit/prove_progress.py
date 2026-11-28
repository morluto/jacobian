"""Check the four rows of the progress bridge table against its history specification.

Run with the repository Python. A model printed by a failed obligation is a
one-step counterexample. Integers stand for arbitrary counters and message IDs.
"""

from itertools import product

from z3 import And, BoolVal, If, Implies, Ints, Not, Or, Solver, sat, unsat

IDLE, PENDING, FINAL, DONE = range(4)
REPORT, CLOSE, TAKE = range(3)
value, tag, high, first, delivered, incoming, message = Ints(
    "value tag high first delivered incoming message"
)


def represents(mode, stored, metadata, maximum, earliest, sent):
    queued = Or(mode == PENDING, mode == FINAL)
    return And(
        sent >= -1,
        maximum >= sent,
        queued == (sent < maximum),
        Implies(mode != DONE, stored == maximum),
        Implies(queued, metadata == earliest),
    )


def prove(label, hypotheses, conclusion):
    solver = Solver()
    solver.add(hypotheses, Not(conclusion))
    result = solver.check()
    if result == sat:
        raise AssertionError((label, solver.model()))
    if result != unsat:
        raise RuntimeError((label, solver.reason_unknown()))
    print(f"proved {label}")


prove("initialization", BoolVal(True), represents(IDLE, -1, 0, -1, 0, -1))
for state, action in product(range(4), range(3)):
    # Implementation transition table: compare the report to the STORED value.
    closed = state in (FINAL, DONE)
    take_value = action == TAKE and state in (PENDING, FINAL)
    next_state, stored, metadata = state, value, tag
    if action == REPORT and not closed:
        accept = incoming > value
        next_state = If(accept, PENDING, state)
        stored, metadata = If(accept, incoming, value), If(accept, message, tag)
    elif action == CLOSE and not closed:
        next_state = FINAL if state == PENDING else DONE
    elif take_value:
        next_state = IDLE if state == PENDING else DONE

    # Independent history specification: use the maximum and last taken counter.
    new_record = And(action == REPORT, not closed, incoming > high)
    next_high = If(new_record, incoming, high)
    next_first = If(new_record, message, first)
    should_take = And(action == TAKE, delivered < high)
    next_delivered = If(should_take, high, delivered)
    prove(
        f"{('idle', 'pending', 'closed-final', 'closed-empty')[state]} / {('report', 'close', 'take')[action]}",
        represents(state, value, tag, high, first, delivered),
        And(
            represents(
                next_state, stored, metadata, next_high, next_first, next_delivered
            ),
            take_value == should_take,
            Implies(take_value, And(value > delivered, value == high, tag == first)),
            Or(next_state == FINAL, next_state == DONE) == (closed or action == CLOSE),
        ),
    )
