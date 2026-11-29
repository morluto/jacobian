# How MCP progress reaches the caller

A worker can report several counters while the transport is still sending one
notification. The bridge holds one pending update. The next notification uses
the highest counter accepted so far and the metadata from the first report
with that counter. The first valid counter can be zero.

## States and transitions

Here, `u` is an update containing a counter, a total and a message. A pump
step takes an update under the lock and sends it after releasing the lock.

| State | Worker reports `u` | Owner closes | Pump step |
| --- | --- | --- | --- |
| Idle(h) | Enter Pending(u) if the counter exceeds h | Enter Closed(empty) | Wait for an update or close |
| Pending(v) | Replace v if the counter exceeds v.counter | Enter Closed(v) | Take v and enter Idle(v.counter) |
| Closed(v) | Ignore | Keep v | Take v, enter Closed(empty), then finish |
| Closed(empty) | Ignore | Stay closed | Finish |

The initial state is Idle(−1). An ignored report leaves the whole state intact,
including the message. The closed states use one Python type with an optional
final update.

## Inductive safety argument

Consider any finite sequence of lock acquisitions by reporters, the closer,
and the single pump. Let H be the maximum of −1 and all counters reported
before the first close in this sequence. Let D be the last counter taken by
the pump, initially −1. The invariant is

1. D ≤ H. An open idle slot stores H.
2. A pending update exists exactly when D < H. It contains H and the metadata
   of the earliest report that attained H.
3. After close, H stays fixed and the slot stays closed.

Initially D = H = −1 and the slot is empty. The following cases exhaust the
transitions in the table.

- **Report.** After close, the transition is the identity. While open, the
  stored counter equals H by (1) or (2). A counter ≤ H preserves every field.
  A counter greater than H establishes a new maximum, necessarily its first
  occurrence. Storing that report reestablishes (2), since D ≤ the old H.
- **Close.** Closing preserves the pending update or the empty slot. Repeated
  closes preserve the first close's state. No later transition reopens it.
- **Pump.** Taking a pending value emits H with its original metadata. By
  (2), this is strictly greater than D. Assigning D = H and emptying the slot
  reestablishes (1) and (2). Waiting or finishing on an empty slot changes
  neither counter.

Induction gives strictly increasing notifications and at most one take of the
final maximum for traces of arbitrary length. A single pump awaits each send
before taking another update, so callback invocations preserve take order.

## Wakeups and completion

Each open idle slot starts with an unset event. An accepted report or close
changes the state under the lock before signaling the event it captured. Only
the pump replaces that event, under the same lock, when taking an open pending
update. A delayed signal for a previous event therefore cannot wake a later
idle slot. If close wins the lock, the pump can still take the saved final
update. If the pump wins, close sees an idle slot or a newer pending value.

Final delivery assumes the worker's wakeup runs, the pump is scheduled, and
the transport accepts the notification. A transport error or cancellation can
interrupt a send after its update has been taken.
